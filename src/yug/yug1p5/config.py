# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""Yug-1.5's ``config.json``."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..configs import YugConfig

__all__ = ["Yug1p5Config"]


@dataclass
class Yug1p5Config(YugConfig):
    """Architecture hyper-parameters of Yug-1.5, serialised as ``config.json``.

    Yug-1.5 has the same hyper-parameters as Yug (and the released checkpoint the
    same values), so this is :class:`~yug.configs.YugConfig` with Yug-1.5's
    metadata: its pipeline, and the 8192-point window it was trained on and is
    scored at.
    """

    model_type: str = "yug1p5"
    architectures: list[str] = field(default_factory=lambda: ["Yug1p5Model"])
    yug_pipeline_class: str = "Yug1p5Pipeline"
    context_length: int = 8192
