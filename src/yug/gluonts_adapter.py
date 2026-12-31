# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""GluonTS-compatible predictor, for benchmark harnesses.

GIFT-Eval and most public time-series benchmarks drive a GluonTS ``Predictor``:
they hand it an iterable of entries and expect an iterator of ``Forecast``
objects back. :class:`YugPredictor` is that shim over
:class:`~yug.pipeline.YugPipeline`.

Requires the ``gluonts`` extra::

    pip install 'yug[gluonts]'
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

from .pipeline import YugPipeline
from .utils import normalize_freq

logger = logging.getLogger(__name__)

__all__ = ["YugPredictor"]


def _entry_freq(entry: dict, fallback: str) -> str:
    """Prefer the frequency carried by the entry's own start period."""
    start = entry.get("start")
    freqstr = getattr(start, "freqstr", None)
    if freqstr:
        return normalize_freq(freqstr)
    return normalize_freq(fallback)


class YugPredictor:
    """GluonTS ``Predictor`` interface over a Yug pipeline (any Yug model).

    Zero-shot only: ``train`` and ``finetune`` raise. Fine-tune a checkpoint
    separately, then load the result here.

    Example::

        predictor = YugPredictor.from_pretrained(
            "birlaailabs/yug-1.5", freq="H", prediction_length=48,
        )
        forecasts = list(predictor.predict(dataset))

    ``from_pretrained`` loads through :meth:`YugPipeline.from_pretrained
    <yug.pipeline.YugPipeline.from_pretrained>`, so the checkpoint picks its
    own pipeline.
    """

    def __init__(
        self,
        pipeline: YugPipeline,
        *,
        freq: str = "D",
        prediction_length: int | None = None,
        num_samples: int = 100,
        # None: the pipeline's default, which is the window the checkpoint was
        # trained on and its GIFT-Eval scores were made at (2048 for Yug, 8192
        # for Yug-1.5). 0 feeds whole series.
        context_length: int | None = None,
        engine: str = "cached",
        pad_side: str = "left",
        seed: int = 0,
        target_index: int = 0,
        lead_time: int = 0,
        mode: str | None = None,
        non_negative: bool | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.freq = str(freq)
        self.prediction_length = prediction_length
        self.num_samples = int(num_samples)
        self.lead_time = int(lead_time)
        self.context_length = (
            pipeline.defaults.context_length if context_length is None else context_length
        )
        self.engine = engine
        self.pad_side = pad_side
        self.seed = int(seed)
        self.target_index = int(target_index)
        # None defers to the pipeline's own defaults.
        self.mode = mode
        self.non_negative = non_negative

        self.quantile_levels: list[float] = list(pipeline.quantile_levels)
        self.quantile_keys = [str(q) for q in self.quantile_levels]

    @classmethod
    def from_pretrained(
        cls, model_id: str, *, device_map: str | None = None, **kwargs: Any
    ) -> YugPredictor:
        """Load a checkpoint and wrap it. Predictor options pass through."""
        pipeline_keys = {"dtype", "revision", "cache_dir", "token", "model_config"}
        pipe_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in pipeline_keys}
        pipeline = YugPipeline.from_pretrained(
            model_id, device_map=device_map, **pipe_kwargs
        )
        return cls(pipeline, **kwargs)

    # ------------------------------------------------------------ interface
    def train(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "YugPredictor is zero-shot; finetune a checkpoint "
            "separately, then load the resulting checkpoint."
        )

    def finetune(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "YugPredictor is zero-shot; finetune a checkpoint "
            "separately, then load the resulting checkpoint."
        )

    def predict(
        self,
        dataset: Iterable[dict],
        prediction_length: int | None = None,
        num_samples: int | None = None,
        **kwargs: Any,
    ) -> Iterator:
        """Yield one GluonTS ``QuantileForecast`` per dataset entry.

        ``num_samples`` and extra kwargs are accepted so the predictor works
        with GluonTS harnesses like ``make_evaluation_predictions``. An
        explicit ``num_samples`` overrides the instance default.
        """
        try:
            from gluonts.model.forecast import QuantileForecast
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(
                "the GluonTS adapter needs gluonts: pip install 'yug[gluonts]'"
            ) from exc

        horizon = (
            prediction_length if prediction_length is not None else self.prediction_length
        )
        if horizon is None:
            raise ValueError(
                "prediction_length missing: pass it to predict(), or to the constructor."
            )
        horizon = int(horizon)
        n_samples = self.num_samples if num_samples is None else int(num_samples)

        # One stream for the whole call, advanced entry by entry, exactly like
        # the reference predictor that produced the published GIFT-Eval
        # numbers. Re-seeding each entry draws different trajectories and so
        # does not reproduce them. Harnesses walk test_data in a fixed order,
        # so a given (seed, dataset) still always gives the same forecasts.
        rng = np.random.default_rng(self.seed)

        n = 0
        for entry in dataset:
            target = np.asarray(entry["target"], dtype=np.float32)
            forecast = self.pipeline.predict(
                [target],  # a one-element batch
                horizon,
                freq=_entry_freq(entry, self.freq),
                num_samples=n_samples,
                context_length=self.context_length,
                engine=self.engine,
                pad_side=self.pad_side,
                seed=rng,
                mode=self.mode,
                non_negative=self.non_negative,
            )

            seq_len = target.shape[-1] if target.ndim == 2 else len(target)
            yield QuantileForecast(
                forecast_arrays=forecast.values[0],
                start_date=entry["start"] + seq_len,
                forecast_keys=self.quantile_keys,
                item_id=entry.get("item_id"),
            )
            n += 1

        logger.info(
            "predict(): emitted %d forecast(s) (horizon=%d, engine=%s)",
            n,
            horizon,
            self.engine,
        )

    def __repr__(self) -> str:
        return (
            f"YugPredictor(freq={self.freq!r}, engine={self.engine!r}, "
            f"num_samples={self.num_samples}, "
            f"quantile_levels={self.quantile_levels})"
        )
