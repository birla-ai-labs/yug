# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""Yug-1.5: loading through the shared entry point, its architecture, and what
its pipeline adds to the shared decoding.

Runs against a tiny staged Yug-1.5 checkpoint with random weights, so these
tests are about behaviour, not forecast quality. What Yug-1.5 shares with Yug
(input handling, guards, outage and floor rules, the half-window blend) is
covered by the Yug tests; here it is checked that it reaches Yug-1.5 too.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import torch

import yug
from yug import (
    QuantileForecast,
    Yug1p5Config,
    Yug1p5Model,
    Yug1p5Pipeline,
    YugConfig,
    YugPipeline,
)
from yug.engine import CachedUnivariateEngine
from yug.model import Yug_RoPEEmbedding
from yug.utils import patchify
from yug.yug1p5.model import Yug1p5RoPEEmbedding

FREQ = {"freq_id": torch.tensor([3]), "scale": torch.tensor([1])}


@pytest.fixture(scope="module", autouse=True)
def _warm_up_1p5(staged_checkpoint_1p5, series) -> None:
    """Spend the process's first forecasts before any test compares bits."""
    warm = YugPipeline.from_pretrained(staged_checkpoint_1p5, device_map="cpu")
    for engine in ("exact", "cached"):
        warm.predict(series, 40, num_samples=12, engine=engine)
    warm.predict([np.stack([series, series])], 40, num_samples=12)


@pytest.fixture(scope="module")
def long_series() -> np.ndarray:
    """Longer than half the tiny 512-point window, so accurate mode blends."""
    rng = np.random.default_rng(1)
    t = np.arange(900)
    wave = 10 + 2 * np.sin(2 * np.pi * t / 32) + 0.01 * t
    return (wave + rng.normal(0, 0.3, t.size)).astype(np.float32)


def _stack(series: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(4)
    return np.stack(
        [series, np.roll(series, 5), rng.normal(0, 1, series.size).astype(np.float32)]
    )


# ------------------------------------------------------------ one entry point
def test_yug_pipeline_returns_the_pipeline_the_checkpoint_names(
    staged_checkpoint_1p5, staged_checkpoint
):
    assert type(YugPipeline.from_pretrained(staged_checkpoint_1p5)) is Yug1p5Pipeline
    assert type(YugPipeline.from_pretrained(staged_checkpoint)) is YugPipeline
    assert type(Yug1p5Pipeline.from_pretrained(staged_checkpoint_1p5)) is Yug1p5Pipeline


def test_the_top_level_package_exports_yug_1p5():
    assert yug.Yug1p5Pipeline is Yug1p5Pipeline
    assert issubclass(Yug1p5Pipeline, YugPipeline)


def test_a_subclass_refuses_another_models_checkpoint(staged_checkpoint):
    with pytest.raises(ValueError, match="YugPipeline checkpoint"):
        Yug1p5Pipeline.from_pretrained(staged_checkpoint)


def test_a_config_without_a_pipeline_class_is_yug(tmp_path, staged_checkpoint):
    """config.json files published before Yug-1.5 have no yug_pipeline_class."""
    shutil.copytree(staged_checkpoint, tmp_path, dirs_exist_ok=True)
    raw = json.loads((tmp_path / "config.json").read_text())
    for key in ("yug_pipeline_class", "context_length", "architectures"):
        raw.pop(key)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    pipe = YugPipeline.from_pretrained(tmp_path)
    assert type(pipe) is YugPipeline
    assert pipe.defaults.context_length == 2048


def test_an_unknown_pipeline_class_asks_for_an_upgrade(tmp_path, staged_checkpoint_1p5):
    shutil.copytree(staged_checkpoint_1p5, tmp_path, dirs_exist_ok=True)
    raw = json.loads((tmp_path / "config.json").read_text())
    raw["yug_pipeline_class"] = "Yug9Pipeline"
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=r"Yug9Pipeline.*pip install -U yug"):
        YugPipeline.from_pretrained(tmp_path)


def test_yug_1p5_weights_under_a_yug_config_are_refused(
    tmp_path, staged_checkpoint, staged_checkpoint_1p5
):
    """Yug-1.5 has none of Yug's covariate modules, so Yug finds them missing."""
    shutil.copy(staged_checkpoint / "config.json", tmp_path / "config.json")
    shutil.copy(
        staged_checkpoint_1p5 / "model.safetensors", tmp_path / "model.safetensors"
    )
    with pytest.raises(RuntimeError, match="missing"):
        YugPipeline.from_pretrained(tmp_path)


def test_yug_weights_under_a_yug_1p5_config_are_flagged(
    tmp_path, staged_checkpoint, staged_checkpoint_1p5, caplog
):
    """Every Yug-1.5 name is also a Yug name, so nothing is missing. Extra tensors
    are only warned about (they may be optimiser state), and the warning names
    Yug's covariate modules."""
    shutil.copy(staged_checkpoint_1p5 / "config.json", tmp_path / "config.json")
    shutil.copy(staged_checkpoint / "model.safetensors", tmp_path / "model.safetensors")
    with caplog.at_level("WARNING", logger="yug.pipeline"):
        YugPipeline.from_pretrained(tmp_path)
    assert "unexpected tensor" in caplog.text
    assert "cross_variate_attention" in caplog.text


def test_a_bare_weights_file_loads_with_an_explicit_config(
    tmp_path, staged_checkpoint_1p5, tiny_config_1p5, series
):
    weights = tmp_path / "weights.safetensors"
    shutil.copy(staged_checkpoint_1p5 / "model.safetensors", weights)
    for config in (tiny_config_1p5, tiny_config_1p5.to_dict()):
        pipe = YugPipeline.from_pretrained(weights, model_config=config)
        assert type(pipe) is Yug1p5Pipeline
    expected = YugPipeline.from_pretrained(staged_checkpoint_1p5).predict(series, 20)
    assert np.array_equal(pipe.predict(series, 20).values, expected.values)


def test_save_pretrained_round_trips(pipeline_1p5, tmp_path, series):
    pipeline_1p5.save_pretrained(tmp_path)
    raw = json.loads((tmp_path / "config.json").read_text())
    assert raw["yug_pipeline_class"] == "Yug1p5Pipeline"
    assert raw["architectures"] == ["Yug1p5Model"]
    assert raw["library_name"] == "yug"
    assert raw["context_length"] == 512
    again = YugPipeline.from_pretrained(tmp_path)
    assert type(again) is Yug1p5Pipeline
    a = pipeline_1p5.predict(series, 40, num_samples=6, seed=0).values
    b = again.predict(series, 40, num_samples=6, seed=0).values
    assert np.array_equal(a, b)


def test_released_config_describes_the_released_checkpoint():
    cfg = Yug1p5Config()
    assert cfg.context_length == 8192
    assert cfg.yug_pipeline_class == "Yug1p5Pipeline"
    assert cfg.architectures == ["Yug1p5Model"]
    # Same hyper-parameters as Yug; only the metadata differs.
    assert cfg.to_arch_dict() == YugConfig().to_arch_dict()
    assert Yug1p5Config.from_dict(cfg.to_dict()) == cfg


def test_repr_names_the_pipeline(pipeline_1p5):
    assert repr(pipeline_1p5).startswith("Yug1p5Pipeline(")


# ------------------------------------------------------------- context window
def test_default_context_is_the_checkpoints_window(pipeline_1p5, long_series):
    assert pipeline_1p5.defaults.context_length == 512
    whole = pipeline_1p5.predict(long_series, 20, num_samples=4, seed=0).values
    window = pipeline_1p5.predict(long_series[-512:], 20, num_samples=4, seed=0).values
    assert np.array_equal(whole, window)


def test_the_window_can_be_changed_at_load_time_or_per_call(
    staged_checkpoint_1p5, long_series
):
    pipe = YugPipeline.from_pretrained(staged_checkpoint_1p5, context_length=256)
    assert pipe.defaults.context_length == 256
    loaded = pipe.predict(long_series, 20, num_samples=4, seed=0).values
    per_call = YugPipeline.from_pretrained(staged_checkpoint_1p5).predict(
        long_series, 20, num_samples=4, seed=0, context_length=256
    )
    assert np.array_equal(loaded, per_call.values)


def test_gluonts_adapter_defaults_to_the_checkpoints_window(pipeline_1p5, pipeline):
    pytest.importorskip("gluonts")
    from yug.gluonts_adapter import YugPredictor

    assert YugPredictor(pipeline_1p5).context_length == 512
    assert YugPredictor(pipeline).context_length == 2048
    assert YugPredictor(pipeline_1p5, context_length=100).context_length == 100


def test_gluonts_adapter_matches_the_pipeline(pipeline_1p5, series, long_series):
    pytest.importorskip("gluonts")
    import pandas as pd

    from yug.gluonts_adapter import YugPredictor

    dataset = [
        {"target": s, "start": pd.Period("2021-01-01", freq="h"), "item_id": i}
        for i, s in enumerate([series, long_series])
    ]
    for mode in ("standard", "accurate"):
        predictor = YugPredictor(
            pipeline_1p5, prediction_length=30, num_samples=6, seed=2, mode=mode
        )
        adapter = [f.forecast_array for f in predictor.predict(dataset)]
        direct = pipeline_1p5.predict(
            [series, long_series], 30, freq="H", num_samples=6, seed=2, mode=mode
        ).values
        for a, b in zip(adapter, direct, strict=True):
            assert np.array_equal(a, b)


# --------------------------------------------------------------- architecture
def test_released_architecture_parameter_count_is_stable():
    """A change here means the published weights no longer fit the code."""
    model = Yug1p5Model(Yug1p5Config())
    assert sum(p.numel() for p in model.parameters()) == 215_284_992


def test_the_last_layer_has_no_covariate_mlp(tiny_model_1p5, tiny_config_1p5):
    names = set(tiny_model_1p5.state_dict())
    last = tiny_config_1p5.num_decoder_layers - 1
    assert "decoder_layers.0.variate_ffn.up_proj.weight" in names
    assert not any(n.startswith(f"decoder_layers.{last}.variate_ffn") for n in names)
    assert "output_patch_norm.weight" not in names  # a Yug-only module


def _forward(model, x, mask, variates=None, variates_mask=None):
    with torch.inference_mode():
        pred, _, _ = model(
            x,
            variates,
            attn_mask_target=mask,
            attn_mask_variates=variates_mask,
            **{k: v.expand(x.shape[0]) for k, v in FREQ.items()},
        )
    return pred


def test_output_is_patch_level_causal(tiny_model_1p5, tiny_config_1p5):
    """Changing patch t, of the target or a covariate, leaves earlier anchors alone."""
    g = torch.Generator().manual_seed(3)
    p = tiny_config_1p5.patch_len
    x = torch.randn(2, 10, p, generator=g)
    var = torch.randn(2, 3, 10, p, generator=g)
    mask = torch.ones_like(x, dtype=torch.bool)
    vmask = torch.ones_like(var, dtype=torch.bool)
    base = _forward(tiny_model_1p5, x, mask, var, vmask)

    x2, var2 = x.clone(), var.clone()
    x2[:, 6:] += 5.0
    var2[:, :, 6:] -= 7.0
    moved = _forward(tiny_model_1p5, x2, mask, var2, vmask)
    scale = base.abs().max().item()
    assert (base[:, :6] - moved[:, :6]).abs().max().item() <= 1e-5 * max(scale, 1.0)
    assert (base[:, 6:] - moved[:, 6:]).abs().max().item() > 1e-3


def test_covariates_reach_the_target_and_only_through_their_patch(tiny_model_1p5):
    g = torch.Generator().manual_seed(5)
    x = torch.randn(1, 6, 8, generator=g)
    var = torch.randn(1, 2, 6, 8, generator=g)
    ones = torch.ones_like(x, dtype=torch.bool)
    vones = torch.ones_like(var, dtype=torch.bool)
    univariate = _forward(tiny_model_1p5, x, ones)
    with_cov = _forward(tiny_model_1p5, x, ones, var, vones)
    assert not torch.allclose(univariate, with_cov)

    # Covariates whose every patch is masked are not there.
    none_seen = _forward(tiny_model_1p5, x, ones, var, torch.zeros_like(vones))
    assert torch.allclose(none_seen, univariate, atol=1e-6)


def test_masked_positions_do_not_leak(tiny_model_1p5):
    g = torch.Generator().manual_seed(6)
    x = torch.randn(1, 6, 8, generator=g)
    var = torch.randn(1, 2, 6, 8, generator=g)
    mask = torch.ones_like(x, dtype=torch.bool)
    vmask = torch.ones_like(var, dtype=torch.bool)
    mask[0, 2, 3:] = False
    vmask[0, 1, 4] = False
    a = _forward(tiny_model_1p5, x, mask, var, vmask)
    x[0, 2, 3:] = 1e6
    var[0, 1, 4] = -1e6
    b = _forward(tiny_model_1p5, x, mask, var, vmask)
    assert torch.equal(a, b)


def test_rope_angles_are_float32_whatever_the_dtype():
    """Yug-1.5's table is the float32 one cast at the end; Yug's is built in the
    activation dtype, which in bfloat16 cannot even count past 256 exactly."""
    new, old = Yug1p5RoPEEmbedding(dim=16), Yug_RoPEEmbedding(dim=16)
    cos32, _ = new._update_cache(1000, "cpu", torch.float32)
    cos16, _ = new._update_cache(1000, "cpu", torch.bfloat16)
    assert torch.equal(cos16, cos32.to(torch.bfloat16))
    old16, _ = old._update_cache(1000, "cpu", torch.bfloat16)
    assert not torch.equal(old16, cos16)
    # At float32 the two constructions agree.
    old32, _ = Yug_RoPEEmbedding(dim=16)._update_cache(1000, "cpu", torch.float32)
    assert torch.allclose(old32, cos32, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_engine_builds_the_models_own_rope_table(tiny_model_1p5, dtype):
    eng = CachedUnivariateEngine(tiny_model_1p5)
    rope = tiny_model_1p5.decoder_layers[0].self_attn_tar.rope
    cos, sin = eng._rope(300, dtype)
    want_cos, want_sin = rope._update_cache(300, "cpu", dtype)
    assert torch.equal(cos[:300], want_cos) and torch.equal(sin[:300], want_sin)


@pytest.mark.parametrize("gaps", [False, True])
def test_cached_engine_matches_the_models_forward(tiny_model_1p5, series, gaps):
    """The engine is valid for Yug-1.5: its univariate stack is Yug's."""
    x = series.copy()
    if gaps:
        x[40:72] = np.nan  # whole empty patches
        x[100:103] = np.nan
    values, mask = patchify(x[None, :], 8)
    ctx, ctx_mask = torch.from_numpy(values), torch.from_numpy(mask)
    eng = CachedUnivariateEngine(tiny_model_1p5)
    with torch.inference_mode():
        first = eng.begin(ctx, ctx_mask, **FREQ, n_paths=3, max_patches=ctx.shape[1] + 4)
        block = torch.randn(3, 2, 8, generator=torch.Generator().manual_seed(2)) + 10
        nxt = eng.extend(block)
        full, _, _ = tiny_model_1p5(
            torch.cat([ctx.expand(3, -1, -1), block], dim=1),
            attn_mask_target=torch.cat(
                [ctx_mask.expand(3, -1, -1), torch.ones_like(block, dtype=torch.bool)], 1
            ),
            freq_id=torch.tensor([3] * 3),
            scale=torch.tensor([1] * 3),
        )
        head, _, _ = tiny_model_1p5(ctx, attn_mask_target=ctx_mask, **FREQ)

    def last(pred):
        b = pred.shape[0]
        return pred[:, -1].reshape(b, 2, 3, 8).permute(0, 2, 1, 3).reshape(b, 3, 16)

    assert torch.allclose(first, last(head), atol=1e-5, rtol=1e-5)
    assert torch.allclose(nxt, last(full), atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------- decoding
def test_both_modes_use_the_median_path_and_yug_does_not():
    assert all(d.median_path for d in Yug1p5Pipeline._decodings.values())
    assert not any(d.median_path for d in YugPipeline._decodings.values())
    assert Yug1p5Pipeline._decodings["accurate"].second_window
    assert not Yug1p5Pipeline._decodings["standard"].second_window


@pytest.mark.parametrize("mode", ["standard", "accurate"])
@pytest.mark.parametrize("horizon", [1, 7, 16, 17, 40, 130])
def test_shape_order_finiteness(pipeline_1p5, long_series, mode, horizon):
    values = pipeline_1p5.predict(
        long_series, horizon, num_samples=8, seed=0, mode=mode
    ).values
    assert values.shape == (1, 3, horizon)
    assert np.isfinite(values).all()
    assert (np.diff(values, axis=1) >= 0).all()


def test_the_median_is_the_median_path_and_does_not_depend_on_the_seed(
    pipeline_1p5, long_series
):
    """One path always draws u = 0.5, so the median is the same for every seed,
    while the other quantiles (estimated from sampled paths) are not.

    Accurate mode's median is not seed-free on long histories: it is the median
    of the mixture of two windows' bands, which depends on their other quantiles.
    """
    a = pipeline_1p5.predict(long_series, 64, num_samples=8, seed=0)
    b = pipeline_1p5.predict(long_series, 64, num_samples=8, seed=1)
    assert np.array_equal(a.median, b.median)
    assert not np.array_equal(a.values[0, 0, 16:], b.values[0, 0, 16:])


def test_the_median_path_is_a_median_feedback_rollout(pipeline_1p5, series):
    """Re-derive it: feed back the head's own median, block by block."""
    out, n = pipeline_1p5._output_len, 3
    x = series.copy()
    medians = []
    with torch.inference_mode():
        for _ in range(n):
            values, mask = patchify(x[None, :], pipeline_1p5._patch_len)
            qf = pipeline_1p5._last_patch_qf(
                torch.from_numpy(values),
                torch.from_numpy(mask),
                *pipeline_1p5._freq_tensors("D", 1),
            )
            median = np.sort(qf.numpy()[0], axis=0)[pipeline_1p5._median_index]
            medians.append(median)
            x = np.concatenate([x, median])
    expected = np.concatenate(medians)
    got = pipeline_1p5.predict(series, n * out, num_samples=8, seed=0).median
    assert np.allclose(got, expected, atol=1e-4 * max(np.abs(expected).max(), 1.0))


def test_other_quantiles_are_kept_on_their_side_of_the_median(pipeline_1p5, long_series):
    values = pipeline_1p5.predict(long_series, 100, num_samples=2, seed=3).values[0]
    m = pipeline_1p5._median_index
    assert (values[:m] <= values[m]).all() and (values[m + 1 :] >= values[m]).all()


def test_one_block_is_the_models_own_band(pipeline_1p5, series):
    """Up to one block, every mode and seed returns the sorted head."""
    out = pipeline_1p5._output_len
    values, mask = patchify(series[None, :], pipeline_1p5._patch_len)
    with torch.inference_mode():
        qf = pipeline_1p5._last_patch_qf(
            torch.from_numpy(values),
            torch.from_numpy(mask),
            *pipeline_1p5._freq_tensors("D", 1),
        )
    head = np.sort(qf.numpy()[0], axis=0)
    for mode in ("standard", "accurate"):
        for seed in (0, 1):
            got = pipeline_1p5.predict(series, out, seed=seed, mode=mode, engine="exact")
            assert np.allclose(got.values[0], head, atol=1e-6)


def test_accurate_is_standard_without_a_second_window(pipeline_1p5, series):
    """256 points are no longer than half of the 512 window: nothing to blend."""
    standard = pipeline_1p5.predict(series, 70, num_samples=8, seed=0)
    accurate = pipeline_1p5.predict(series, 70, num_samples=8, seed=0, mode="accurate")
    assert np.array_equal(standard.values, accurate.values)


def test_accurate_blends_a_second_window_on_long_histories(pipeline_1p5, long_series):
    standard = pipeline_1p5.predict(long_series, 70, num_samples=8, seed=0)
    accurate = pipeline_1p5.predict(
        long_series, 70, num_samples=8, seed=0, mode="accurate"
    )
    assert not np.array_equal(standard.values, accurate.values)


def test_seed_is_reproducible(pipeline_1p5, long_series):
    a = pipeline_1p5.predict(long_series, 90, num_samples=8, seed=4, mode="accurate")
    b = pipeline_1p5.predict(long_series, 90, num_samples=8, seed=4, mode="accurate")
    assert np.array_equal(a.values, b.values)


def test_a_series_does_not_change_its_neighbours(pipeline_1p5, series, long_series):
    together = pipeline_1p5.predict([series, long_series], 50, num_samples=8, seed=0)
    rng = np.random.default_rng(0)
    first = pipeline_1p5.predict(series, 50, num_samples=8, seed=rng).values[0]
    second = pipeline_1p5.predict(long_series, 50, num_samples=8, seed=rng).values[0]
    assert np.array_equal(together.values[0], first)
    assert np.array_equal(together.values[1], second)


def test_cached_and_exact_engines_agree(pipeline_1p5, long_series):
    cached = pipeline_1p5.predict(long_series, 50, num_samples=8, seed=0).values
    exact = pipeline_1p5.predict(
        long_series, 50, num_samples=8, seed=0, engine="exact"
    ).values
    assert np.abs(cached - exact).max() <= 1e-4 * max(np.abs(exact).max(), 1.0)


@pytest.mark.parametrize("num_samples", [1, 2, 100])
def test_any_number_of_samples(pipeline_1p5, long_series, num_samples):
    values = pipeline_1p5.predict(long_series, 40, num_samples=num_samples, seed=0).values
    assert np.isfinite(values).all() and (np.diff(values, axis=1) >= 0).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("engine", ["cached", "exact"])
def test_reduced_precision(staged_checkpoint_1p5, long_series, dtype, engine):
    pipe = YugPipeline.from_pretrained(staged_checkpoint_1p5, dtype=dtype)
    for context in (long_series, [_stack(long_series)]):
        values = pipe.predict(context, 30, num_samples=4, seed=0, engine=engine).values
        assert values.shape == (1, 3, 30)
        assert np.isfinite(values).all()


def test_unknown_mode_is_rejected(pipeline_1p5, series):
    with pytest.raises(ValueError, match="'standard' or 'accurate'"):
        pipeline_1p5.predict(series, 8, mode="dec")


# ----------------------------------------------------------------- covariates
def test_covariates_change_the_forecast(pipeline_1p5, series):
    stack = _stack(series)
    univariate = pipeline_1p5.predict(series, 16, seed=0).values
    covariates = pipeline_1p5.predict([stack], 16, seed=0).values
    assert covariates.shape == univariate.shape
    assert not np.allclose(univariate, covariates)


def test_covariates_go_through_the_cross_attention(pipeline_1p5, series, monkeypatch):
    """The first block comes from one model call that is given the covariates."""
    seen = []
    original = pipeline_1p5.model.forward

    def spy(target, variates=None, **kwargs):
        seen.append(None if variates is None else tuple(variates.shape))
        return original(target, variates, **kwargs)

    monkeypatch.setattr(pipeline_1p5.model, "forward", spy)
    pipeline_1p5.predict([_stack(series)], 40, num_samples=4, seed=0)
    assert seen == [(1, 2, 32, 8)]  # later blocks roll on the cached univariate engine


def test_a_stack_of_the_target_alone_is_univariate(pipeline_1p5, series):
    alone = pipeline_1p5.predict([series[None, :]], 16, seed=0).values
    univariate = pipeline_1p5.predict(series, 16, seed=0).values
    assert np.allclose(alone, univariate, atol=1e-5)


@pytest.mark.parametrize("horizon", [8, 40])
def test_missing_covariate_values_are_forecast(pipeline_1p5, series, horizon):
    stack = _stack(series)
    stack[1, :100] = np.nan
    stack[2] = np.nan  # a covariate never observed
    values = pipeline_1p5.predict([stack], horizon, num_samples=4, seed=0).values
    assert np.isfinite(values).all()


def test_all_missing_target_with_covariates(pipeline_1p5, series):
    stack = _stack(series)
    stack[0] = np.nan
    values = pipeline_1p5.predict([stack], 40, num_samples=4, seed=0).values
    assert np.isfinite(values).all()


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_covariates_survive_any_scale(pipeline_1p5, series, scale):
    stack = _stack(series)
    stack[0] *= scale
    values = pipeline_1p5.predict([stack], 40, num_samples=4, seed=0).values
    assert np.isfinite(values).all()


def test_covariate_forecasts_are_batched_independently(pipeline_1p5, series):
    """A covariate forecast does not depend on the other series in the call."""
    stack = _stack(series)
    alone = pipeline_1p5.predict([stack], 30, num_samples=6, seed=0).values[0]
    rng = np.random.default_rng(0)
    pipeline_1p5.predict(series, 30, num_samples=6, seed=rng)
    second = pipeline_1p5.predict([stack], 30, num_samples=6, seed=rng).values[0]
    together = pipeline_1p5.predict([series, stack], 30, num_samples=6, seed=0).values
    assert np.array_equal(together[1], second)
    assert alone.shape == second.shape


def test_too_many_covariates_are_rejected(pipeline_1p5, series):
    with pytest.raises(ValueError, match="maximum 128"):
        pipeline_1p5.predict([np.tile(series, (130, 1))], 8)


# ----------------------------------------------------------------- edge cases
def test_empty_context_is_rejected(pipeline_1p5):
    with pytest.raises(ValueError, match="empty"):
        pipeline_1p5.predict(np.array([], dtype=np.float32), 8)


@pytest.mark.parametrize("horizon", [8, 40])
def test_all_missing_context_is_forecast(pipeline_1p5, horizon):
    values = pipeline_1p5.predict(np.full(64, np.nan), horizon, num_samples=4).values
    assert np.isfinite(values).all()


def test_constant_context_forecasts_the_constant(pipeline_1p5):
    values = pipeline_1p5.predict(np.full(300, 7.5), 40, num_samples=4).values
    assert np.all(values == 7.5)


@pytest.mark.parametrize("length", [1, 3, 7, 9])
def test_contexts_shorter_than_a_patch(pipeline_1p5, series, length):
    values = pipeline_1p5.predict(series[:length], 20, num_samples=4).values
    assert values.shape == (1, 3, 20) and np.isfinite(values).all()


def test_tiny_amplitude_is_scale_equivariant(pipeline_1p5, long_series):
    a = pipeline_1p5.predict(long_series, 40, num_samples=4, seed=0).values
    b = pipeline_1p5.predict(long_series * 1e-7, 40, num_samples=4, seed=0).values
    assert np.allclose(b / 1e-7, a, rtol=1e-3, atol=1e-3)


def test_counts_are_not_forecast_below_zero(pipeline_1p5):
    sales = np.random.default_rng(0).poisson(0.3, 400).astype(np.float32)
    values = pipeline_1p5.predict(sales, 40, num_samples=8, seed=0).values
    assert (values >= 0).all()


def test_a_trailing_outage_keeps_the_level(pipeline_1p5, long_series):
    gappy = long_series.copy()
    gappy[-600:] = np.nan  # the whole 512 window is missing
    values = pipeline_1p5.predict(gappy, 16, num_samples=4, seed=0).values
    assert np.isfinite(values).all()
    assert abs(np.median(values[0, 1]) - np.nanmean(long_series[-700:-600])) < 10


def test_inputs_of_every_accepted_kind(pipeline_1p5, series):
    want = pipeline_1p5.predict(series, 20, seed=0).values
    for context in (
        series.astype(np.float64),
        list(series),
        torch.from_numpy(series),
        series[None, :],
    ):
        got = pipeline_1p5.predict(context, 20, seed=0).values
        assert np.array_equal(got, want)


def test_the_callers_array_is_not_modified(pipeline_1p5, long_series):
    x = long_series.copy()
    x[-600:] = np.nan
    before = x.copy()
    pipeline_1p5.predict(x, 30, mode="accurate", num_samples=4)
    pipeline_1p5.predict([np.stack([x, x])], 30, num_samples=4)
    assert np.array_equal(x, before, equal_nan=True)


def test_returns_a_quantile_forecast(pipeline_1p5, series):
    fc = pipeline_1p5.predict([series, series[:100]], 12, item_ids=["a", "b"])
    assert isinstance(fc, QuantileForecast)
    assert fc.quantile_levels == [0.1, 0.5, 0.9]
    assert fc.item_ids == ["a", "b"]
    assert fc.to_dataframe().shape == (24, 5)
