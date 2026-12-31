# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""Yug — foundation models for zero-shot probabilistic time-series forecasting.

    from yug import YugPipeline

    pipe = YugPipeline.from_pretrained("birlaailabs/yug-1.5")  # or "birlaailabs/yug"
    forecast = pipe.predict(context, prediction_length=64)
    forecast.median

One entry point loads every Yug model: :meth:`YugPipeline.from_pretrained`
reads the checkpoint's config and returns the pipeline that runs it, a
:class:`YugPipeline` for Yug or a :class:`Yug1p5Pipeline` for Yug-1.5. Both
take the same inputs and return the same :class:`QuantileForecast`.

Everything below the pipelines is available for the cases they do not cover —
:class:`YugForecaster` for Yug's raw per-anchor head output, :class:`Yug_Model`
and :class:`Yug1p5Model` for the networks themselves — but most users need only
a pipeline and the forecast it returns.
"""

from .__about__ import __version__
from .base import BaseForecastPipeline, QuantileForecast
from .configs import InferenceConfig, PredictionConfig, YugConfig
from .engine import CachedUnivariateEngine
from .forecaster import ForecastResult, YugForecaster
from .model import Yug_Model
from .pipeline import YugPipeline
from .utils import QuantileSampler, freq_id, normalize_freq
from .yug1p5 import Yug1p5Config, Yug1p5Model, Yug1p5Pipeline

#: Alias matching the class name used in the reference research scripts.
Yug = Yug_Model

__all__ = [
    "__version__",
    # Primary entry point
    "YugPipeline",
    "Yug1p5Pipeline",
    "QuantileForecast",
    "YugConfig",
    "Yug1p5Config",
    # Configuration
    "InferenceConfig",
    "PredictionConfig",
    # Lower-level building blocks
    "BaseForecastPipeline",
    "Yug_Model",
    "Yug",
    "Yug1p5Model",
    "YugForecaster",
    "ForecastResult",
    "CachedUnivariateEngine",
    "QuantileSampler",
    "normalize_freq",
    "freq_id",
]


def __getattr__(name: str):
    """Expose the GluonTS adapter lazily so gluonts stays an optional extra."""
    if name == "YugPredictor":
        from .gluonts_adapter import YugPredictor

        return YugPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
