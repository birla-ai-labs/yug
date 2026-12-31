# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""Yug-1.5: the second Yug model, run by the same package.

    from yug import YugPipeline

    pipe = YugPipeline.from_pretrained("birlaailabs/yug-1.5")

:class:`Yug1p5Pipeline` is what that returns. It shares Yug's interface, its
input handling and its decoding, and adds its own network
(:class:`Yug1p5Model`) and what its modes add to the decoding.
"""

from .config import Yug1p5Config
from .model import Yug1p5Model
from .pipeline import Yug1p5Pipeline

__all__ = ["Yug1p5Config", "Yug1p5Model", "Yug1p5Pipeline"]
