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
quantile levels. For a longer horizon the pipeline rolls forward: it draws
``num_samples`` independent trajectories, each of which repeatedly samples a
block from the predicted quantile band, appends the *sample* (not the median)
to its own context, and forecasts again. The returned band is the empirical
quantile across those trajectories, so it accumulates rollout uncertainty
rather than pretending each block is independent.

Feeding back the sample rather than the median matters: a median-feedback
rollout collapses toward a smooth line and reports a band far too narrow to be
honest about multi-block uncertainty.

That is ``mode="standard"``, the default. ``mode="accurate"`` is an opt-in that
decodes the same network with less sampling noise and from two context lengths;
see :class:`~yug.configs.PredictionConfig`.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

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

# "accurate" mode: zero counts as a floor when the history never goes below it
# and at least this share of it sits exactly on it. Merely being positive so far
# is not enough: a declining series would be cut off at zero just as it crosses.
_MIN_ZEROS = 0.05

__all__ = ["YugPipeline"]

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


class YugPipeline(BaseForecastPipeline):
    """Zero-shot probabilistic forecasting with Yug.

    Construct with :meth:`from_pretrained`. The pipeline is stateless between
    calls apart from the loaded weights, so one instance can serve many series.
    """

    def __init__(
        self,
        model: Yug_Model,
        config: YugConfig,
        *,
        device: str | torch.device | None = None,
        prediction_config: PredictionConfig | None = None,
    ) -> None:
        self.config = config
        self.model = model.eval()
        self.device = torch.device(device or next(model.parameters()).device)
        self.defaults = prediction_config or PredictionConfig()

        self.quantile_levels: list[float] = list(config.quantiles)
        self._sampler = QuantileSampler(self.quantile_levels)
        self._pinned_sampler = QuantileSampler(self.quantile_levels, tails="pinned")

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
            f"YugPipeline(device={self.device}, "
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
            ``"birlaailabs/yug"``, or a path to a directory
            holding ``config.json`` and ``model.safetensors``, or a path
            straight to a ``.safetensors`` file (then pass ``model_config``).

        ``device_map``
            ``"cuda"``, ``"cpu"``, ``"cuda:1"``, ... Defaults to CUDA when an
            accelerator is visible.

        ``model_config``
            Overrides the published ``config.json``. Needed only for bare
            checkpoint files that ship without one.

        Extra keyword arguments become the defaults for :meth:`predict` — e.g.
        ``num_samples=200``, ``engine="exact"``.
        """
        device = torch.device(device_map or default_device())
        if device.type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable — falling back to CPU")
            device = torch.device("cpu")

        config, weights_path = cls._resolve(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            model_config=model_config,
        )

        model = Yug_Model(config=config.to_arch_dict())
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

        return cls(
            model,
            config,
            device=device,
            prediction_config=PredictionConfig(**prediction_defaults),
        )

    @staticmethod
    def _resolve(
        model_id: str,
        *,
        revision: str | None,
        cache_dir: str | None,
        token: str | bool | None,
        model_config: dict | YugConfig | None,
    ):
        """Return ``(YugConfig, weights_path)`` for a local or Hub id."""
        path = Path(model_id)

        if path.is_file():
            if model_config is None:
                sibling = path.parent / CONFIG_NAME
                if not sibling.exists():
                    raise FileNotFoundError(
                        f"{path} is a bare checkpoint and no {CONFIG_NAME} sits "
                        f"beside it; pass model_config=... explicitly."
                    )
                config = YugConfig.from_json_file(sibling)
            else:
                config = _as_config(model_config)
            return config, path

        if path.is_dir():
            weights = path / WEIGHTS_NAME
            if not weights.exists():
                raise FileNotFoundError(f"No {WEIGHTS_NAME} inside {path}")
            config = (
                _as_config(model_config)
                if model_config is not None
                else YugConfig.from_json_file(path / CONFIG_NAME)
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
            _as_config(model_config)
            if model_config is not None
            else YugConfig.from_json_file(fetch(CONFIG_NAME))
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
            their latest ``context_length`` points. Defaults to 2048, the
            window Yug was trained on (see :class:`~yug.configs.PredictionConfig`).
            ``None`` uses the load-time default; ``0`` feeds the whole series.

        ``num_samples``
            Trajectories to draw. More narrows Monte Carlo noise in the
            returned band, at linear cost.

        ``seed``
            Makes the call reproducible. The stream advances across series
            within one call, so a given ``(seed, context, settings)`` always
            gives the same answer. A ``np.random.Generator`` is used as-is and
            left advanced, so one stream can span several calls.

        ``mode``
            ``"standard"`` or ``"accurate"``. The default, ``"standard"``, is the
            decoding behind the published scores; ``"accurate"`` is slower and
            scores better. See :class:`~yug.configs.PredictionConfig`.

        ``non_negative``
            ``True`` cuts the forecast off at zero, ``False`` never does. By
            default only ``"accurate"`` mode does so, and only for a series whose
            history shows zero to be a floor.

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
        decoding = mode or d.mode
        if decoding not in ("standard", "accurate"):
            raise ValueError(f"mode must be 'standard' or 'accurate', got {decoding!r}")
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
                        accurate=decoding == "accurate",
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
        accurate: bool,
        non_negative: bool | None,
    ) -> np.ndarray:
        """One series -> ``(n_quantiles, horizon)``."""
        standard_rng = rng
        if accurate:
            # Where standard mode would start drawing, in case it is needed below.
            standard_rng = copy.deepcopy(rng)
            # How many draws a series needs depends on how many windows it is
            # forecast from. A generator of its own keeps that from shifting
            # every later series in the call.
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
                accurate=accurate,
            )

        original = target
        if accurate:
            target = _shorten_trailing_gap(target, context_length)
            channel = target[0] if multivariate else target

        band = forecast_from(target, context_length)
        if accurate and not np.isfinite(band).all():
            # Whatever went wrong, do no worse than standard mode: from here on
            # this *is* standard mode, with its draws and without the half-window
            # or the automatic zero floor.
            accurate, rng = False, standard_rng
            band = forecast_from(original, context_length)
        half = _half_window(channel, context_length) if accurate else None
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
            non_negative = accurate and _has_zero_floor(finite)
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
        accurate: bool,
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

        if accurate:
            band = self._decode_accurate(target, freq, n_steps, n_samples, engine, rng)
            band = band[:, :horizon]
        else:
            if multivariate:
                paths = self._rollout_multivariate(target, freq, n_steps, n_samples, rng)
            elif engine == "cached":
                paths = self._rollout_cached(target, freq, n_steps, n_samples, rng)
            else:
                paths = self._rollout_exact(target, freq, n_steps, n_samples, rng)

            traj = paths[:, :horizon]
            band = np.quantile(traj, self.quantile_levels, axis=0).astype(np.float32)

        if affine is not None:
            offset, gain = affine
            band = (band / gain + offset).astype(np.float32)
        return band

    # ------------------------------------------------------ accurate decoding
    def _decode_accurate(
        self,
        target: np.ndarray,
        freq: str,
        n_steps: int,
        n_paths: int,
        engine: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """``mode="accurate"``: ``(n_quantiles, n_steps * output_len)``.

        The first block is the quantile head itself; sampling it and measuring
        the samples' quantiles would only add noise. Later blocks have no head of
        their own, so they are sampled as in the standard rollout, but evenly.

        Covariates are only observed up to the forecast origin. They condition
        the first block; from there each path rolls forward on the target alone,
        which beats inventing covariate values and is far cheaper.
        """
        covariate_head = None
        if target.ndim == 2:
            covariate_head = np.sort(self._multivariate_qf([target], freq)[0], axis=0)
            if n_steps == 1:
                return covariate_head
            target = target[0]

        head, advance = self._begin_univariate(target, freq, n_steps, n_paths, engine)
        if covariate_head is not None:
            head = covariate_head
        if n_steps == 1:
            return head

        out = self._output_len
        sampled = np.empty((n_paths, n_steps * out), dtype=np.float32)
        qf = np.broadcast_to(head, (n_paths, *head.shape))
        for step in range(n_steps):
            block = self._pinned_sampler(qf, stratified_uniforms(n_paths, rng))
            sampled[:, step * out : (step + 1) * out] = block
            if step < n_steps - 1:
                qf = np.sort(advance(block), axis=1)

        later = np.quantile(sampled[:, out:], self.quantile_levels, axis=0)
        return np.concatenate([head, later.astype(np.float32)], axis=1)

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

    def _rollout_cached(
        self,
        target: np.ndarray,
        freq: str,
        n_steps: int,
        n_paths: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Encode the context once, then advance only the newly drawn patches."""
        patch_len = self._patch_len
        n_ctx_patches = target.shape[-1] // patch_len

        values, mask = patchify(target[None, :], patch_len)
        ctx, ctx_mask = self._to_device(values, mask)

        # Patches with no observed value (all-NaN gaps) are handled inside the
        # engine, exactly as the model's own forward treats them. They must not
        # divert to the exact rollout: it runs the full model over the whole
        # context for every path at every step, which is slow and, for a long
        # context, does not fit in memory.
        freq_ids, scalings = self._freq_tensors(freq, 1)

        if self._engine is None:
            self._engine = CachedUnivariateEngine(self.model)
        eng = self._engine

        max_patches = n_ctx_patches + (n_steps - 1) * self._output_patches
        collected = np.empty((n_paths, n_steps * self._output_len), dtype=np.float32)

        # Step 0: every path holds the identical context, so one forward pass
        # serves them all. The paths only diverge through their sampled u.
        qf_device = eng.begin(
            ctx,
            ctx_mask,
            freq_ids,
            scalings,
            n_paths=n_paths,
            max_patches=max_patches,
        )
        qf = np.broadcast_to(
            np.sort(qf_device.float().cpu().numpy(), axis=1),
            (n_paths, self._n_quantiles, self._output_len),
        )

        for step in range(n_steps):
            if step:
                qf = np.sort(qf_device.float().cpu().numpy(), axis=1)
            us = rng.random(n_paths)
            block = self._sampler(qf, us)
            collected[:, step * self._output_len : (step + 1) * self._output_len] = block

            if step < n_steps - 1:
                new = torch.from_numpy(
                    np.ascontiguousarray(
                        block.reshape(n_paths, self._output_patches, self._patch_len)
                    )
                ).to(self.device, dtype=torch.float32)
                qf_device = eng.extend(new)

        return collected

    def _rollout_exact(
        self,
        target: np.ndarray,
        freq: str,
        n_steps: int,
        n_paths: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Re-encode the full series each step, reproducing reference shapes."""
        patch_len = self._patch_len
        freq_ids, scalings = self._freq_tensors(freq, n_paths)

        paths = np.repeat(target[None, :], n_paths, axis=0)
        collected = np.empty((n_paths, n_steps * self._output_len), dtype=np.float32)

        for step in range(n_steps):
            values, mask = patchify(paths, patch_len)
            inp, attn_mask = self._to_device(values, mask)
            qf_device = self._last_patch_qf(inp, attn_mask, freq_ids, scalings)
            qf = np.sort(qf_device.float().cpu().numpy(), axis=1)

            us = rng.random(n_paths)
            block = self._sampler(qf, us)
            collected[:, step * self._output_len : (step + 1) * self._output_len] = block

            if step < n_steps - 1:
                paths = np.concatenate([paths, block], axis=1)

        return collected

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

    def _rollout_multivariate(
        self,
        target: np.ndarray,
        freq: str,
        n_steps: int,
        n_paths: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Covariate-conditioned rollout.

        The KV cache is univariate-only, so this re-runs the full forecaster
        each step. Drawn blocks are tiled across every channel, which assumes
        covariates track the target — good enough to extend the window, but the
        reason covariate forecasts degrade faster with horizon than univariate
        ones.

        Step 0 runs the network once: every path holds the identical context, so
        one forward pass serves them all and the paths only diverge through their
        sampled ``u``. Later steps carry one distinct context per path and are
        run in fixed-size chunks.
        """
        paths: list[np.ndarray] | None = None
        collected = np.empty((n_paths, n_steps * self._output_len), dtype=np.float32)

        for step in range(n_steps):
            if paths is None:
                qf = np.broadcast_to(
                    np.sort(self._multivariate_qf([target], freq), axis=1),
                    (n_paths, self._n_quantiles, self._output_len),
                )
            else:
                qf = np.sort(self._multivariate_qf(paths, freq), axis=1)

            us = rng.random(n_paths)
            block = self._sampler(qf, us)
            collected[:, step * self._output_len : (step + 1) * self._output_len] = block

            if step < n_steps - 1:
                if paths is None:
                    paths = [target for _ in range(n_paths)]
                paths = [
                    np.concatenate([p, np.tile(block[i], (p.shape[0], 1))], axis=1)
                    for i, p in enumerate(paths)
                ]

        return collected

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
            self._forecaster = YugForecaster(model=self.model, cfg=inf_cfg)

        records = [{"target": c, "freq": freq} for c in contexts]
        result = self._forecaster.predict_batch(records, mode="multivariate")
        return np.stack(
            [result.last_window_forecast(series_i=i) for i in range(len(contexts))]
        )


# --------------------------------------------------------------------- helpers
def _as_config(config: dict | YugConfig) -> YugConfig:
    return config if isinstance(config, YugConfig) else YugConfig.from_dict(config)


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
