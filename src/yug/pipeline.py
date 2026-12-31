# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""The user-facing pipeline: load a checkpoint, get a forecast.

    from yug import YugPipeline

    pipe = YugPipeline.from_pretrained("birlaailabs/yug")
    forecast = pipe.predict(context, prediction_length=64)
    forecast.median

How a horizon longer than one block is produced
-----------------------------------------------
The network emits ``output_dim`` future points per forward pass, as a set of
quantile levels. The first block of the forecast is that band itself. For a
longer horizon the pipeline rolls forward: it draws ``num_samples``
trajectories, each of which samples a block from the predicted band (the draws
spread evenly over it), appends the *sample* (not the median) to its own
context, and forecasts again. The band past the first block is the empirical
quantile across those trajectories, so it accumulates rollout uncertainty
rather than pretending each block is independent.

Feeding back the sample rather than the median matters: a median-feedback
rollout collapses toward a smooth line and reports a band far too narrow to be
honest about multi-block uncertainty.

A series that repeatedly sits at zero and never goes below it is not forecast
below zero. That is ``mode="standard"``, the default. ``mode="accurate"`` adds a
second forecast from a shorter context; see :class:`~yug.configs.PredictionConfig`.

One entry point, several models
-------------------------------
:meth:`YugPipeline.from_pretrained` reads the checkpoint's ``config.json`` and
returns the pipeline it names (``yug_pipeline_class``): a :class:`YugPipeline`
for ``birlaailabs/yug``, a :class:`~yug.yug1p5.Yug1p5Pipeline` for
``birlaailabs/yug-1.5``. Every pipeline shares the input handling and the
decoding above; a subclass supplies its network (``model_class``), what each
mode adds to the decoding (``_decodings``), and how covariates reach the
network.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import torch

from .base import BaseForecastPipeline, ContextLike, QuantileForecast
from .configs import InferenceConfig, PredictionConfig, YugConfig, default_device
from .engine import CachedUnivariateEngine
from .forecaster import YugForecaster, load_state_dict_from_file
from .model import Yug_Model
from .utils import (
    QuantileSampler,
    freq_id,
    mix_quantile_bands,
    normalize_freq,
    pad_to_patch_multiple,
    patchify,
    stratified_uniforms,
)

logger = logging.getLogger(__name__)

# A context is rescaled when its standard deviation is within this factor of
# the RevIn variance floor sqrt(eps). The transform is a no-op above the
# floor, so the margin only decides how early the rescue starts; 100 keeps
# it well clear of the band where attenuation first becomes measurable.
_SCALE_MARGIN = 100.0

# How covariates are filled past the forecast origin, where they are unknown.
# "target": they condition the first block, then each path rolls forward on the
# target alone. "masked": they are kept, and marked missing (NaN) past the origin.
# PENDING ABLATION: one of the two is removed before release.
_COVARIATE_FUTURE = "target"

# Contexts per forward pass in the covariate rollout. Fixed, so a forecast never
# depends on ``num_samples`` or on which call built the cached forecaster.
_MULTIVARIATE_BATCH = 32

# "accurate" mode: the second, shorter context window is never cut below this
# many points, and is used only if at least this share of it was observed.
_MIN_HALF_WINDOW = 256
_MIN_OBSERVED = 0.5

# "accurate" mode: how much that shorter window counts. The full window stays in
# charge: an even split scores about the same on average, but loses far more on
# the series whose long history matters.
_HALF_WINDOW_WEIGHT = 0.25

# "accurate" mode: when an outage leaves fewer observed points than this in the
# context window (or an eighth of a window under 512), that is too little to
# forecast from, and older observations are brought into it.
_MIN_WINDOW_POINTS = 64

# Zero counts as a floor when the history never goes below it
# and at least this share of it sits exactly on it. Merely being positive so far
# is not enough: a declining series would be cut off at zero just as it crosses.
_MIN_ZEROS = 0.05

__all__ = ["YugPipeline"]

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"

#: Every pipeline class, by the name a checkpoint's config.json gives as its
#: ``yug_pipeline_class``. Subclasses of :class:`YugPipeline` register here
#: when they are defined.
_PIPELINES: dict[str, type[YugPipeline]] = {}


@dataclass(frozen=True)
class _Decoding:
    """What one ``mode`` adds to the decoding every mode shares.

    ``second_window``
        Also forecast from the most recent half of the context window and blend
        that forecast in (see :func:`_half_window`).

    ``median_path``
        Roll one extra trajectory forward on the median of its band. Past the
        first block it gives the 0.5 quantile, and the other quantiles are kept
        on their side of it.
    """

    second_window: bool = False
    median_path: bool = False


class YugPipeline(BaseForecastPipeline):
    """Zero-shot probabilistic forecasting with Yug.

    Construct with :meth:`from_pretrained`. The pipeline is stateless between
    calls apart from the loaded weights, so one instance can serve many series.
    """

    #: The network this pipeline drives, and the config that describes it.
    model_class: ClassVar[type[torch.nn.Module]] = Yug_Model
    config_class: ClassVar[type[YugConfig]] = YugConfig

    #: What each ``mode`` adds to the shared decoding.
    _decodings: ClassVar[Mapping[str, _Decoding]] = {
        "standard": _Decoding(),
        "accurate": _Decoding(second_window=True),
    }

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _PIPELINES[cls.__name__] = cls

    def __init__(
        self,
        model: torch.nn.Module,
        config: YugConfig,
        *,
        device: str | torch.device | None = None,
        prediction_config: PredictionConfig | None = None,
    ) -> None:
        self.config = config
        self.model = model.eval()
        self.device = torch.device(device or next(model.parameters()).device)
        self.defaults = prediction_config or PredictionConfig(
            context_length=config.context_length
        )

        self.quantile_levels: list[float] = list(config.quantiles)
        self._pinned_sampler = QuantileSampler(self.quantile_levels, tails="pinned")
        # The level the median path replaces; the nearest to 0.5, as
        # QuantileForecast.median reads it.
        self._median_index = int(
            np.argmin(np.abs(np.asarray(self.quantile_levels) - 0.5))
        )

        self._patch_len = config.patch_len
        self._output_len = config.output_dim
        # Lowest standard deviation the causal RevIn can represent; see
        # _unit_scale_affine.
        self._revin_std_floor = float(config.eps) ** 0.5
        self._output_patches = config.output_patches
        self._n_quantiles = config.num_quantiles

        # Lazily built; reused across series so the RoPE table is built once.
        self._engine: CachedUnivariateEngine | None = None
        self._forecaster: YugForecaster | None = None

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(device={self.device}, "
            f"quantile_levels={self.quantile_levels}, "
            f"patch_len={self._patch_len}, output_dim={self._output_len})"
        )

    # ------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        device_map: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        revision: str | None = None,
        cache_dir: str | None = None,
        token: str | bool | None = None,
        model_config: dict | YugConfig | None = None,
        **prediction_defaults: Any,
    ) -> YugPipeline:
        """Load from a Hugging Face Hub id or a local directory.

        ``model_id``
            ``"birlaailabs/yug"`` or ``"birlaailabs/yug-1.5"``, or a path to a
            directory holding ``config.json`` and ``model.safetensors``, or a
            path straight to a ``.safetensors`` file (then pass ``model_config``).

            The checkpoint's config names the pipeline that runs it, and that
            pipeline is what is returned: ``YugPipeline.from_pretrained(
            "birlaailabs/yug-1.5")`` gives a :class:`~yug.yug1p5.Yug1p5Pipeline`.
            Calling ``from_pretrained`` on a subclass only accepts checkpoints of
            that subclass.

        ``device_map``
            ``"cuda"``, ``"cpu"``, ``"cuda:1"``, ... Defaults to CUDA when an
            accelerator is visible.

        ``model_config``
            Overrides the published ``config.json``. Needed only for bare
            checkpoint files that ship without one.

        Extra keyword arguments become the defaults for :meth:`predict` — e.g.
        ``num_samples=200``, ``engine="exact"``. ``context_length`` defaults to
        the window the checkpoint was trained on (its config's
        ``context_length``).
        """
        device = torch.device(device_map or default_device())
        if device.type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable — falling back to CPU")
            device = torch.device("cpu")

        raw_config, weights_path = cls._resolve(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            model_config=model_config,
        )
        pipeline_class = cls._pipeline_class_for(raw_config)
        config = pipeline_class.config_class.from_dict(raw_config)

        model = pipeline_class.model_class(config=config.to_arch_dict())
        state_dict = load_state_dict_from_file(weights_path)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            raise RuntimeError(
                f"Checkpoint {weights_path} is missing {len(missing)} parameter(s) "
                f"the architecture needs, e.g. {sorted(missing)[:5]}. The config "
                f"and the weights do not describe the same model."
            )
        if unexpected:
            # Extra tensors are survivable — a newer checkpoint carrying
            # optimiser or EMA state, say — so warn rather than refuse.
            logger.warning(
                "Ignoring %d unexpected tensor(s) in the checkpoint, e.g. %s",
                len(unexpected),
                sorted(unexpected)[:5],
            )

        model.to(device).to(dtype).eval()

        prediction_defaults.setdefault("context_length", config.context_length)
        return pipeline_class(
            model,
            config,
            device=device,
            prediction_config=PredictionConfig(**prediction_defaults),
        )

    @classmethod
    def _pipeline_class_for(cls, raw_config: Mapping[str, Any]) -> type[YugPipeline]:
        """The pipeline a checkpoint's config names, if ``cls`` may load it."""
        name = raw_config.get("yug_pipeline_class", "YugPipeline")
        target = _PIPELINES.get(name)
        if target is None:
            from .__about__ import __version__

            raise ValueError(
                f"the checkpoint needs {name!r}, which yug {__version__} does not "
                f"have (it has {sorted(_PIPELINES)}). Upgrading may help: "
                f"pip install -U yug"
            )
        if not issubclass(target, cls):
            raise ValueError(
                f"this is a {name} checkpoint, which {cls.__name__} cannot run; "
                f"load it with {name}.from_pretrained(...) or "
                f"YugPipeline.from_pretrained(...)"
            )
        return target

    @staticmethod
    def _resolve(
        model_id: str,
        *,
        revision: str | None,
        cache_dir: str | None,
        token: str | bool | None,
        model_config: dict | YugConfig | None,
    ) -> tuple[dict[str, Any], Path]:
        """Return ``(config dict, weights_path)`` for a local or Hub id."""
        path = Path(model_id)

        if path.is_file():
            if model_config is None:
                sibling = path.parent / CONFIG_NAME
                if not sibling.exists():
                    raise FileNotFoundError(
                        f"{path} is a bare checkpoint and no {CONFIG_NAME} sits "
                        f"beside it; pass model_config=... explicitly."
                    )
                return _read_json(sibling), path
            return _config_dict(model_config), path

        if path.is_dir():
            weights = path / WEIGHTS_NAME
            if not weights.exists():
                raise FileNotFoundError(f"No {WEIGHTS_NAME} inside {path}")
            config = (
                _config_dict(model_config)
                if model_config is not None
                else _read_json(path / CONFIG_NAME)
            )
            return config, weights

        # Not on disk — treat it as a Hub repo id.
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(
                f"{model_id!r} is not a local path, so it is being read as a "
                f"Hugging Face repo id, which needs huggingface_hub: "
                f"pip install huggingface_hub"
            ) from exc

        def fetch(filename: str) -> Path:
            return Path(
                hf_hub_download(
                    repo_id=model_id,
                    filename=filename,
                    revision=revision,
                    cache_dir=cache_dir,
                    token=token,
                )
            )

        config = (
            _config_dict(model_config)
            if model_config is not None
            else _read_json(fetch(CONFIG_NAME))
        )
        return config, fetch(WEIGHTS_NAME)

    def save_pretrained(self, save_directory: str | Path) -> Path:
        """Write ``config.json`` and ``model.safetensors`` into a directory.

        This produces exactly the layout :meth:`from_pretrained` reads and that
        a Hugging Face model repository expects, so it is the staging step
        before publishing a checkpoint.
        """
        from safetensors.torch import save_file

        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        self.config.to_json_file(out / CONFIG_NAME)

        state = {
            k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()
        }
        save_file(state, str(out / WEIGHTS_NAME))
        return out

    # ------------------------------------------------------------- predict
    def predict(
        self,
        context: ContextLike,
        prediction_length: int | None = None,
        *,
        freq: str | Sequence[str] | None = "D",
        num_samples: int | None = None,
        context_length: int | None = None,
        engine: str | None = None,
        pad_side: str | None = None,
        seed: int | np.random.Generator | None = None,
        item_ids: Sequence[Any] | None = None,
        mode: str | None = None,
        non_negative: bool | None = None,
    ) -> QuantileForecast:
        """Forecast ``prediction_length`` steps beyond each context series.

        ``context``
            One series (1-D), several equal-length series (2-D, one per row),
            or a list of 1-D arrays of differing lengths.

        ``freq``
            Sampling frequency as a pandas offset alias (``"D"``, ``"15min"``,
            ``"ME"``). One string, or one per series. This is a real input to
            the model, not bookkeeping — it selects a learned embedding, so a
            wrong value degrades the forecast.

        ``context_length``
            Most recent points fed to the model; longer histories are cut to
            their latest ``context_length`` points. Defaults to the window the
            checkpoint was trained on: 2048 for Yug, 8192 for Yug-1.5 (see
            :class:`~yug.configs.PredictionConfig`). ``None`` uses the load-time
            default; ``0`` feeds the whole series.

        ``num_samples``
            Trajectories to draw. More narrows Monte Carlo noise in the
            returned band, at linear cost.

        ``seed``
            Makes the call reproducible. The stream advances across series
            within one call, so a given ``(seed, context, settings)`` always
            gives the same answer. A ``np.random.Generator`` is used as-is and
            left advanced, so one stream can span several calls.

        ``mode``
            ``"standard"`` (the default) or ``"accurate"``, which adds a second
            forecast from a shorter context: slower, scores better, and the mode
            behind the reported GIFT-Eval scores. See
            :class:`~yug.configs.PredictionConfig` for what each mode does, and
            for what Yug-1.5 adds to both.

        ``non_negative``
            ``True`` cuts the forecast off at zero, ``False`` never does. By
            default it is cut off only for a series whose history shows zero to
            be a floor.

        Returns a :class:`~yug.base.QuantileForecast` of shape
        ``(n_series, n_quantiles, prediction_length)``.
        """
        d = self.defaults
        horizon = (
            prediction_length if prediction_length is not None else d.prediction_length
        )
        if horizon is None:
            raise ValueError(
                "prediction_length is required: pass it to predict(), or set it "
                "as a default via from_pretrained(prediction_length=...)."
            )
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError(f"prediction_length must be >= 1, got {horizon}")

        n_samples = int(num_samples if num_samples is not None else d.num_samples)
        if n_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {n_samples}")
        ctx_limit = context_length if context_length is not None else d.context_length
        engine_mode = engine or d.engine
        side = pad_side or d.pad_side
        if engine_mode not in ("cached", "exact"):
            raise ValueError(f"engine must be 'cached' or 'exact', got {engine_mode!r}")
        mode_name = mode or d.mode
        if mode_name not in self._decodings:
            names = " or ".join(repr(m) for m in self._decodings)
            raise ValueError(f"mode must be {names}, got {mode_name!r}")
        decoding = self._decodings[mode_name]
        floor = non_negative if non_negative is not None else d.non_negative

        series_list = _as_series_list(context)
        freqs = _broadcast_freq(freq, len(series_list))
        rng = np.random.default_rng(d.seed if seed is None else seed)

        bands = []
        with torch.inference_mode():
            for target, f in zip(series_list, freqs, strict=True):
                bands.append(
                    self._predict_one(
                        target,
                        normalize_freq(f),
                        horizon,
                        n_samples=n_samples,
                        context_length=ctx_limit,
                        engine=engine_mode,
                        pad_side=side,
                        rng=rng,
                        decoding=decoding,
                        non_negative=floor,
                    )
                )

        return QuantileForecast(
            np.stack(bands, axis=0), self.quantile_levels, item_ids=item_ids
        )

    # --------------------------------------------------------------- rollout
    def _predict_one(
        self,
        target: np.ndarray,
        freq: str,
        horizon: int,
        *,
        n_samples: int,
        context_length: int | None,
        engine: str,
        pad_side: str,
        rng: np.random.Generator,
        decoding: _Decoding,
        non_negative: bool | None,
    ) -> np.ndarray:
        """One series -> ``(n_quantiles, horizon)``."""
        # How many draws a series needs depends on how many windows it is
        # forecast from. A generator of its own keeps that from shifting every
        # later series in the call.
        rng = np.random.default_rng(int(rng.integers(2**63)))

        multivariate = target.ndim == 2
        if target.shape[-1] == 0:
            raise ValueError("context is empty; supply at least one observation.")

        if multivariate:
            n_channels = target.shape[0]
            n_covariates = n_channels - 1
            if n_covariates > 128:
                raise ValueError(
                    f"{n_covariates} covariates is not supported (maximum 128). "
                    f"If this is a (time, channels) array, pass it as "
                    f"(channels, time) with the target as row 0."
                )
            if n_channels > target.shape[1]:
                logger.warning(
                    "covariate stack is (%d channels, %d steps); did you pass it "
                    "transposed? The expected layout is (channels, time) with the "
                    "target as row 0.",
                    n_channels,
                    target.shape[1],
                )

        # Blocks needed to cover the horizon; the tail is trimmed afterwards.
        n_steps = -(-horizon // self._output_len)

        # A context with no finite observation at all is not an error: every
        # patch is masked out and the model forecasts from what it still sees
        # (the frequency embedding). Benchmarks contain such series -- GIFT-Eval's
        # bitbrains and electricity/W windows include all-missing targets -- and
        # the reference GIFT-Eval predictor forecasts them this way, so rejecting
        # them would abort an entire benchmark run over one empty series.
        channel = target[0] if multivariate else target
        finite = channel[np.isfinite(channel)]

        # An exactly constant context carries no scale. The causal RevIn floors
        # the variance at eps, so the model's output would be denormalised as
        # ``z * sqrt(eps) + mean``: a spuriously dispersed, non-flat forecast of
        # a flat series. Forecast the constant instead and skip the model. This
        # is checked on the whole series, before the context_length cut, and
        # it still consumes the rollout's draws so every later series in the
        # same stream is unchanged.
        if finite.size and not np.ptp(finite) > 0:
            rng.random(n_samples * n_steps)
            level = max(finite[-1], 0.0) if non_negative else finite[-1]
            return np.full((self._n_quantiles, horizon), level, dtype=np.float32)

        def forecast_from(x: np.ndarray, window: int | None) -> np.ndarray:
            return self._predict_window(
                x,
                freq,
                horizon,
                n_steps=n_steps,
                n_samples=n_samples,
                context_length=window,
                engine=engine,
                pad_side=pad_side,
                rng=rng,
                median_path=decoding.median_path,
            )

        shortened = _shorten_trailing_gap(target, context_length)
        band = forecast_from(shortened, context_length)
        if shortened is not target and not np.isfinite(band).all():
            # The observations brought back into the window can be the problem
            # (values that overflow float32 statistics): forecast the window as
            # it was rather than fail.
            band = forecast_from(target, context_length)
        else:
            target = shortened
        channel = target[0] if multivariate else target
        half = _half_window(channel, context_length) if decoding.second_window else None
        if half is not None:
            recent = forecast_from(target, half)
            # The second opinion may only ever add to a forecast, never sink it.
            if np.isfinite(recent).all():
                band = mix_quantile_bands(
                    np.stack([band, recent]),
                    self.quantile_levels,
                    weights=[1.0 - _HALF_WINDOW_WEIGHT, _HALF_WINDOW_WEIGHT],
                )

        if non_negative is None:
            non_negative = _has_zero_floor(finite)
        if non_negative:
            band = np.maximum(band, 0.0)

        if not np.isfinite(band).all():
            raise ValueError(
                "forecast contained non-finite values; this could mean the "
                "context magnitude overflowed float32 statistics — rescaling the "
                "series before forecasting might help."
            )
        return band

    def _predict_window(
        self,
        target: np.ndarray,
        freq: str,
        horizon: int,
        *,
        n_steps: int,
        n_samples: int,
        context_length: int | None,
        engine: str,
        pad_side: str,
        rng: np.random.Generator,
        median_path: bool = False,
    ) -> np.ndarray:
        """Forecast from the latest ``context_length`` points of one series."""
        multivariate = target.ndim == 2
        if context_length and target.shape[-1] > context_length:
            target = target[..., -context_length:]

        # Lift a sub-floor context to unit scale; inverted on the band below.
        # Computed after the cut, so the deviation is the one the model will
        # actually normalise over.
        scaled = target[0] if multivariate else target
        affine = _unit_scale_affine(scaled, self._revin_std_floor)
        if affine is not None:
            offset, gain = affine
            if multivariate:
                # Target row only; see _unit_scale_affine.
                target = target.copy()
                target[0] = ((target[0] - offset) * gain).astype(np.float32)
            else:
                target = ((target - offset) * gain).astype(np.float32)
            logger.debug(
                "context deviation %.3e is under the RevIn floor %.3e; "
                "forecasting at unit scale",
                1.0 / gain,
                self._revin_std_floor,
            )

        # A context shorter than one patch is padded up to one like any other
        # partial patch (M4 yearly has 13-point series); padded positions are
        # masked out of attention and the normalisation statistics.
        target, _ = pad_to_patch_multiple(target, self._patch_len, pad_side)

        band = self._decode(target, freq, n_steps, n_samples, engine, rng, median_path)
        band = band[:, :horizon]

        if affine is not None:
            offset, gain = affine
            band = (band / gain + offset).astype(np.float32)
        return band

    # -------------------------------------------------------------- decoding
    def _decode(
        self,
        target: np.ndarray,
        freq: str,
        n_steps: int,
        n_paths: int,
        engine: str,
        rng: np.random.Generator,
        median_path: bool = False,
    ) -> np.ndarray:
        """One context window -> ``(n_quantiles, n_steps * output_len)``.

        The first block is the quantile head itself; sampling it and measuring
        the samples' quantiles would only add noise. Later blocks have no head of
        their own, so each path samples the band it is given, evenly, and rolls
        forward on its own draw.

        With ``median_path``, one more path always draws the median (``u =
        0.5``) and rolls forward on it, in the same batch as the others. Past
        the first block it is the band's 0.5 quantile, and the other quantiles
        are clipped to their side of it; the first block is unchanged.

        Covariates are only observed up to the forecast origin. They condition
        the first block; past it they are never filled with invented values
        (see ``_COVARIATE_FUTURE``).
        """
        n_rows = n_paths + 1 if median_path else n_paths
        if target.ndim == 2:
            head = np.sort(self._multivariate_qf([target], freq)[0], axis=0)
            if n_steps == 1:
                return head
            if _COVARIATE_FUTURE == "masked":
                advance = self._begin_masked_covariates(target, freq, n_rows)
            else:
                _, advance = self._begin_univariate(
                    target[0], freq, n_steps, n_rows, engine
                )
        else:
            head, advance = self._begin_univariate(target, freq, n_steps, n_rows, engine)
            if n_steps == 1:
                return head

        out = self._output_len
        sampled = np.empty((n_rows, n_steps * out), dtype=np.float32)
        qf = np.broadcast_to(head, (n_rows, *head.shape))
        for step in range(n_steps):
            us = stratified_uniforms(n_paths, rng)
            if median_path:
                us = np.append(us, 0.5)
            block = self._pinned_sampler(qf, us)
            sampled[:, step * out : (step + 1) * out] = block
            if step < n_steps - 1:
                qf = np.sort(advance(block), axis=1)

        later = np.quantile(sampled[:n_paths, out:], self.quantile_levels, axis=0)
        band = np.concatenate([head, later.astype(np.float32)], axis=1)
        if median_path:
            m = self._median_index
            median = sampled[n_paths]
            band[m] = median
            band[:m] = np.minimum(band[:m], median)
            band[m + 1 :] = np.maximum(band[m + 1 :], median)
        return band

    def _begin_univariate(
        self, target: np.ndarray, freq: str, n_steps: int, n_paths: int, engine: str
    ) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
        """Forecast the first block, and say how to forecast the ones after it.

        Returns the sorted ``(n_quantiles, output_len)`` head, and a function
        that takes one sampled block per path, ``(n_paths, output_len)``, and
        returns the next block's quantiles for each.
        """
        values, mask = patchify(target[None, :], self._patch_len)
        ctx, ctx_mask = self._to_device(values, mask)
        freq_ids, scalings = self._freq_tensors(freq, 1)

        if engine == "cached":
            if self._engine is None:
                self._engine = CachedUnivariateEngine(self.model)
            eng = self._engine
            first = eng.begin(
                ctx,
                ctx_mask,
                freq_ids,
                scalings,
                n_paths=n_paths,
                max_patches=ctx.shape[1] + (n_steps - 1) * self._output_patches,
            )

            def advance(block: np.ndarray) -> np.ndarray:
                patches = block.reshape(n_paths, self._output_patches, self._patch_len)
                new = torch.from_numpy(np.ascontiguousarray(patches))
                qf = eng.extend(new.to(self.device, dtype=torch.float32))
                return qf.float().cpu().numpy()

        else:
            first = self._last_patch_qf(ctx, ctx_mask, freq_ids, scalings)
            paths = np.repeat(target[None, :], n_paths, axis=0)

            def advance(block: np.ndarray) -> np.ndarray:
                nonlocal paths
                paths = np.concatenate([paths, block], axis=1)
                inputs = self._to_device(*patchify(paths, self._patch_len))
                qf = self._last_patch_qf(*inputs, *self._freq_tensors(freq, n_paths))
                return qf.float().cpu().numpy()

        return np.sort(first[0].float().cpu().numpy(), axis=0), advance

    def _begin_masked_covariates(
        self, target: np.ndarray, freq: str, n_paths: int
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Like :meth:`_begin_univariate`'s ``advance``, keeping the covariates.

        Each path appends its drawn block to the target row and NaN to every
        covariate row, which the forecaster masks out per channel. The KV cache
        is univariate-only, so every step re-runs the full forecaster.
        """
        n_covariates = target.shape[0] - 1
        paths = [target] * n_paths

        def advance(block: np.ndarray) -> np.ndarray:
            nonlocal paths
            missing = np.full((n_covariates, block.shape[1]), np.nan, dtype=np.float32)
            paths = [
                np.concatenate([p, np.vstack([block[i][None, :], missing])], axis=1)
                for i, p in enumerate(paths)
            ]
            return self._multivariate_qf(paths, freq)

        return advance

    def _freq_tensors(self, freq: str, n: int):
        fid, scale = freq_id(freq)
        return (
            torch.tensor([fid] * n, dtype=torch.long, device=self.device),
            torch.tensor([scale] * n, dtype=torch.long, device=self.device),
        )

    def _to_device(self, values: np.ndarray, mask: np.ndarray):
        return (
            torch.from_numpy(values).to(self.device, dtype=torch.float32),
            torch.from_numpy(mask).to(self.device),
        )

    def _last_patch_qf(self, inp, mask, freq_ids, scalings) -> torch.Tensor:
        """Forward pass, sliced to the final patch *on device* before the copy.

        The head emits a forecast at every anchor, but a rollout uses only the
        last. Slicing before the transfer moves ~1/n_patches of the data.
        """
        n_patches = inp.shape[1]
        pred, _, _ = self.model(
            inp,
            freq_id=freq_ids,
            scale=scalings,
            attn_mask_target=mask,
            num_input_patches=n_patches,
        )
        b, p, w = pred.shape
        expected = self._output_patches * self._n_quantiles * self._patch_len
        if w != expected:
            raise RuntimeError(
                f"Model head emitted {w} values per patch, but the config expects "
                f"O({self._output_patches}) x Q({self._n_quantiles}) x "
                f"L({self._patch_len}) = {expected}."
            )
        last = pred[:, p - 1].reshape(
            b, self._output_patches, self._n_quantiles, self._patch_len
        )
        return last.permute(0, 2, 1, 3).reshape(b, self._n_quantiles, self._output_len)

    def _multivariate_qf(self, contexts: list[np.ndarray], freq: str) -> np.ndarray:
        """Quantile forecast of the final patch for each ``(channels, time)`` context."""
        if self._forecaster is None:
            # A constant batch size, not the first call's ``num_samples``: GPU
            # kernels are not bitwise batch-invariant, so a batch size inherited
            # from whichever call ran first would make the same call give
            # different answers depending on what ran before it.
            inf_cfg = InferenceConfig.from_model_config(
                self.config,
                batch_size=_MULTIVARIATE_BATCH,
                num_workers=0,
                device=str(self.device),
            )
            self._forecaster = YugForecaster(
                model=cast(Yug_Model, self.model), cfg=inf_cfg
            )

        records = [{"target": c, "freq": freq} for c in contexts]
        result = self._forecaster.predict_batch(records, mode="multivariate")
        return np.stack(
            [result.last_window_forecast(series_i=i) for i in range(len(contexts))]
        )


# --------------------------------------------------------------------- helpers
def _config_dict(config: Mapping[str, Any] | YugConfig) -> dict[str, Any]:
    return config.to_dict() if isinstance(config, YugConfig) else dict(config)


def _read_json(path: Path) -> dict[str, Any]:
    import json

    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _as_series_list(context) -> list[np.ndarray]:
    """Normalise the accepted context shapes into a list of float32 arrays."""
    if isinstance(context, np.ndarray):
        if context.ndim == 1:
            return [context.astype(np.float32)]
        if context.ndim == 2:
            return [row.astype(np.float32) for row in context]
        raise ValueError(
            f"context array must be 1-D or 2-D, got {context.ndim} dimensions"
        )

    if isinstance(context, torch.Tensor):
        return _as_series_list(context.detach().cpu().numpy())

    if isinstance(context, (list, tuple)):
        if not context:
            raise ValueError("context is empty")
        first = context[0]
        if np.isscalar(first) or (isinstance(first, np.generic) and np.ndim(first) == 0):
            return [np.asarray(context, dtype=np.float32)]
        out = []
        for s in context:
            try:
                out.append(np.asarray(s, dtype=np.float32))
            except ValueError as exc:
                raise ValueError(
                    "could not read a context series as a numeric array; if this "
                    "is a covariate stack, every channel must have the same "
                    "length (got an inhomogeneous shape)."
                ) from exc
        return out

    # pandas Series / DataFrame and anything else array-like.
    arr = np.asarray(getattr(context, "values", context), dtype=np.float32)
    return _as_series_list(arr)


def _unit_scale_affine(target: np.ndarray, floor: float) -> tuple[float, float] | None:
    """``(offset, gain)`` carrying a 1-D ``target`` clear of the RevIn variance floor.

    The causal RevIn divides by ``sqrt(m2 / n + eps)``, so the running standard
    deviation can never fall below ``sqrt(eps)``: 1e-3 at the published
    ``eps=1e-6``. A series whose own deviation is under that floor reaches the
    patch embedding attenuated by ``std / sqrt(eps)`` -- a 1e-6 amplitude signal
    arrives ~460x flattened -- so the model sees a flat line and returns noise,
    which denormalisation then scales back up to the series' own magnitude.

    Normalisation is exactly affine-equivariant above the floor, so forecasting
    ``(x - offset) * gain`` and inverting on the quantile band leaves ordinary
    series untouched and rescues these. Returns ``None`` when no rescale is
    needed, which is the common case.

    Only the *target* is ever rescaled. RevIn normalises every channel on its
    own, so the target's forecast does not need its covariates moved, and moving
    them is harmful: a shared offset turns an all-zero covariate into a huge
    constant whose float32 running statistics are rounding noise, and a
    covariate that is constant up to ~1e-7 of jitter would otherwise set the
    gain for the whole stack and flip it on or off discontinuously. A covariate
    below the floor is simply read as flat, exactly as it is for any other
    series. Centring keeps the shifted values representable when a large
    offset rides on a tiny signal, which ``1e9 + 1e-6`` would otherwise lose
    entirely in float32.
    """
    finite = target[np.isfinite(target)]
    if finite.size == 0:
        return None
    dev = float(np.std(finite))

    if not np.isfinite(dev) or dev <= 0.0 or dev >= _SCALE_MARGIN * floor:
        return None

    return float(np.mean(finite)), 1.0 / dev


def _half_window(target: np.ndarray, context_length: int | None) -> int | None:
    """Length of the second, shorter context in ``"accurate"`` mode, if it earns one.

    A long window sees slow seasonality; a short one reacts to a recent change of
    level or volatility. But a short window that is mostly missing or flat knows
    less than the long one rather than something different, and averaging it in
    can ruin a good forecast: a series whose sensor has been offline for the
    whole window would be pulled halfway to zero. Such windows are skipped.
    """
    half = (context_length or target.shape[-1]) // 2
    if half < _MIN_HALF_WINDOW or target.shape[-1] <= half:
        return None
    recent = target[-half:]
    observed = recent[np.isfinite(recent)]
    if observed.size < _MIN_OBSERVED * half or not np.ptp(observed) > 0:
        return None
    return half


def _shorten_trailing_gap(target: np.ndarray, context_length: int | None) -> np.ndarray:
    """Keep a long outage at the end of a series from hiding the whole series.

    If the last ``context_length`` points are (almost) all missing, the window
    tells the model neither the level nor the scale of the series, and it
    forecasts zero however much was observed before. Shorten the outage to half
    the window, so that the last observations fill the other half. With no data
    on either side of a gap that long, its exact length carries no information
    worth keeping. A series that is merely sparse, or short of points because the
    window is small, is left alone.

    With covariates the same time steps are cut from every channel, so each column
    of the result is still one moment in time.
    """
    row = target[0] if target.ndim == 2 else target
    if not context_length or context_length < 2 or row.size <= context_length:
        return target  # a window of one point has no half to fill
    seen = np.flatnonzero(np.isfinite(row))
    in_window = np.count_nonzero(seen >= row.size - context_length)
    enough = min(_MIN_WINDOW_POINTS, max(context_length // 8, 1))
    if in_window >= enough or in_window == seen.size:
        return target

    half = context_length // 2
    if row.size - 1 - seen[-1] <= half:
        return target
    latest = target[..., : seen[-1] + 1][..., -half:]
    n_latest = latest.shape[-1]
    outage = target[..., n_latest - context_length :]
    window = np.concatenate([latest, outage], axis=-1)
    (window[0] if window.ndim == 2 else window)[n_latest:] = np.nan
    return window


def _has_zero_floor(observed: np.ndarray) -> bool:
    """Whether a history shows that its series cannot go below zero."""
    if observed.size == 0 or observed.min() < 0:
        return False
    return bool(np.mean(observed == 0) >= _MIN_ZEROS)


def _broadcast_freq(freq: str | Sequence[str] | None, n: int) -> list[str]:
    if freq is None:
        freq = "D"
    if isinstance(freq, str):
        return [freq] * n
    freqs = list(freq)
    if len(freqs) != n:
        raise ValueError(f"got {len(freqs)} freq values for {n} series")
    return freqs


_PIPELINES[YugPipeline.__name__] = YugPipeline
