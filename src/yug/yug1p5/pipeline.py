# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""The Yug-1.5 pipeline.

    from yug import YugPipeline

    pipe = YugPipeline.from_pretrained("birlaailabs/yug-1.5")   # a Yug1p5Pipeline
    forecast = pipe.predict(context, prediction_length=64, freq="H")

Everything a caller sees is :class:`~yug.pipeline.YugPipeline`'s: the inputs,
the options, the modes and the :class:`~yug.base.QuantileForecast` returned.
So is almost everything underneath: input handling, the constant and tiny-scale
guards, the outage and zero-floor rules, the cached rollout and the half-window
blend. This class adds two things:

* both modes roll one extra trajectory forward on the median of its band; past
  the first block it gives the forecast's median, and the other quantiles are
  kept on their side of it (see :class:`~yug.configs.PredictionConfig`);
* covariates reach the network through Yug-1.5's own per-patch cross-attention.
  As in Yug they condition the first block, and the forecast rolls forward on
  the target alone after it.

The default ``context_length`` is 8192, the window Yug-1.5 was trained on and
scored at; it comes from the checkpoint's ``config.json``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import torch

from ..configs import YugConfig
from ..pipeline import _MULTIVARIATE_BATCH, YugPipeline, _Decoding
from ..utils import patchify
from .config import Yug1p5Config
from .model import Yug1p5Model

__all__ = ["Yug1p5Pipeline"]


class Yug1p5Pipeline(YugPipeline):
    """Zero-shot probabilistic forecasting with Yug-1.5.

    Load it with ``YugPipeline.from_pretrained("birlaailabs/yug-1.5")`` (or
    ``Yug1p5Pipeline.from_pretrained``); it takes the same arguments as
    :class:`~yug.pipeline.YugPipeline` and returns the same forecasts.
    """

    model_class: ClassVar[type[torch.nn.Module]] = Yug1p5Model
    config_class: ClassVar[type[YugConfig]] = Yug1p5Config

    _decodings: ClassVar[Mapping[str, _Decoding]] = {
        "standard": _Decoding(median_path=True),
        "accurate": _Decoding(second_window=True, median_path=True),
    }

    def __init__(self, model: torch.nn.Module, config: YugConfig, **kwargs: Any) -> None:
        super().__init__(model, config, **kwargs)
        if abs(self.quantile_levels[self._median_index] - 0.5) > 1e-9:
            raise ValueError(
                f"Yug-1.5 decoding needs the 0.5 quantile, but the checkpoint's "
                f"levels are {self.quantile_levels}"
            )

    def _multivariate_qf(self, contexts: list[np.ndarray], freq: str) -> np.ndarray:
        """Quantile forecast of the final patch for each ``(channels, time)`` context.

        Row 0 is the target, the other rows its covariates over the same steps.
        Contexts are run in fixed-size batches so a forecast never depends on how
        many contexts one call held.
        """
        out = []
        for start in range(0, len(contexts), _MULTIVARIATE_BATCH):
            stack = np.stack(contexts[start : start + _MULTIVARIATE_BATCH])
            n, n_channels, length = stack.shape
            values, mask = patchify(
                stack.reshape(n * n_channels, length), self._patch_len
            )
            values = values.reshape(n, n_channels, -1, self._patch_len)
            mask = mask.reshape(n, n_channels, -1, self._patch_len)

            target, target_mask = self._to_device(
                np.ascontiguousarray(values[:, 0]), np.ascontiguousarray(mask[:, 0])
            )
            freq_ids, scalings = self._freq_tensors(freq, n)
            if n_channels > 1:
                variates, variates_mask = self._to_device(
                    np.ascontiguousarray(values[:, 1:]), np.ascontiguousarray(mask[:, 1:])
                )
                pred, _, _ = self.model(
                    target,
                    variates,
                    attn_mask_target=target_mask,
                    attn_mask_variates=variates_mask,
                    freq_id=freq_ids,
                    scale=scalings,
                )
            else:  # a stack holding the target alone
                pred, _, _ = self.model(
                    target, attn_mask_target=target_mask, freq_id=freq_ids, scale=scalings
                )
            last = pred[:, -1].reshape(
                n, self._output_patches, self._n_quantiles, self._patch_len
            )
            last = last.permute(0, 2, 1, 3).reshape(
                n, self._n_quantiles, self._output_len
            )
            out.append(last.float().cpu().numpy())
        return np.concatenate(out)
