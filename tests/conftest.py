# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures.

Every fixture here is tiny, synthetic, CPU-only and offline. The suite must
stay runnable on a laptop with no GPU and no network, because that is what CI
runs on and what a contributor has in front of them.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from yug import Yug1p5Config, Yug1p5Model, Yug1p5Pipeline, YugConfig, YugPipeline
from yug.model import Yug_Model


@pytest.fixture(scope="session")
def tiny_config() -> YugConfig:
    """A model small enough to run in milliseconds, same shape as the real one."""
    return YugConfig(
        patch_len=8,
        output_dim=16,
        hidden_dim=32,
        d_model=32,
        freq_num=9,
        num_attn_heads=4,
        dropout=0.0,
        eps=1e-6,
        kernel_size=3,
        num_decoder_layers=2,
        quantiles=[0.1, 0.5, 0.9],
    )


@pytest.fixture(scope="session")
def tiny_model(tiny_config: YugConfig) -> Yug_Model:
    torch.manual_seed(0)
    return Yug_Model(config=tiny_config.to_arch_dict()).eval()


@pytest.fixture(scope="session")
def staged_checkpoint(tmp_path_factory, tiny_model, tiny_config):
    """A directory laid out exactly like a published Hub repo.

    Exercising ``from_pretrained`` against this is what proves the load path
    works without downloading anything.
    """
    out = tmp_path_factory.mktemp("checkpoint")
    YugPipeline(tiny_model, tiny_config, device="cpu").save_pretrained(out)
    return out


@pytest.fixture(scope="session", autouse=True)
def _warm_up(staged_checkpoint, series) -> None:
    """Spend the process's first forecast before any test compares one bit for bit.

    While its threads start up, torch may round that first one differently.
    """
    warm = YugPipeline.from_pretrained(staged_checkpoint, device_map="cpu")
    for engine in ("exact", "cached"):
        warm.predict(series, 40, num_samples=12, engine=engine)


@pytest.fixture
def pipeline(staged_checkpoint) -> YugPipeline:
    return YugPipeline.from_pretrained(staged_checkpoint, device_map="cpu")


@pytest.fixture(scope="session")
def series() -> np.ndarray:
    """A seasonal series with trend — 256 points, cleanly patch-aligned."""
    t = np.arange(256, dtype=np.float32)
    return (5.0 * np.sin(2 * np.pi * t / 32.0) + 0.02 * t + 10.0).astype(np.float32)


# ------------------------------------------------------------------ Yug-1.5
@pytest.fixture(scope="session")
def tiny_config_1p5() -> Yug1p5Config:
    """Yug-1.5's architecture at the tiny size, with a 512-point window.

    A 512-point window has a 256-point half, the shortest the second window of
    ``mode="accurate"`` may be, so both modes can be exercised on short series.
    """
    return Yug1p5Config(
        patch_len=8,
        output_dim=16,
        hidden_dim=32,
        d_model=32,
        freq_num=9,
        num_attn_heads=4,
        dropout=0.0,
        eps=1e-6,
        kernel_size=3,
        num_decoder_layers=2,
        quantiles=[0.1, 0.5, 0.9],
        context_length=512,
    )


@pytest.fixture(scope="session")
def tiny_model_1p5(tiny_config_1p5: Yug1p5Config) -> Yug1p5Model:
    torch.manual_seed(0)
    return Yug1p5Model(config=tiny_config_1p5).eval()


@pytest.fixture(scope="session")
def staged_checkpoint_1p5(tmp_path_factory, tiny_model_1p5, tiny_config_1p5):
    """A Yug-1.5 checkpoint directory laid out like a published Hub repo."""
    out = tmp_path_factory.mktemp("checkpoint_1p5")
    Yug1p5Pipeline(tiny_model_1p5, tiny_config_1p5, device="cpu").save_pretrained(out)
    return out


@pytest.fixture
def pipeline_1p5(staged_checkpoint_1p5) -> Yug1p5Pipeline:
    pipe = YugPipeline.from_pretrained(staged_checkpoint_1p5, device_map="cpu")
    assert isinstance(pipe, Yug1p5Pipeline)
    return pipe
