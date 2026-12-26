# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""``mode="accurate"``, and the guarantee that it changes nothing unless asked for.

Runs against the same tiny staged checkpoint as the pipeline tests. Its weights
are random, so these tests are about behaviour, not about forecast quality.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import norm

from yug import PredictionConfig, YugPipeline
from yug.engine import CachedUnivariateEngine
from yug.pipeline import _half_window, _has_zero_floor, _shorten_trailing_gap
from yug.utils import QuantileSampler, mix_quantile_bands, stratified_uniforms

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
WINDOW = 1024  # context_length used below; its half is 512


@pytest.fixture(scope="module")
def long_series() -> np.ndarray:
    """Longer than WINDOW, with a level of 10 that a lost scale would not land on."""
    rng = np.random.default_rng(0)
    t = np.arange(1600)
    wave = 10 + 2 * np.sin(2 * np.pi * t / 32)
    return (wave + rng.normal(0, 0.3, t.size)).astype(np.float32)


def accurate(pipeline, context, horizon, **kwargs):
    kwargs = {"num_samples": 8, "seed": 0, "context_length": WINDOW, **kwargs}
    return pipeline.predict(context, horizon, mode="accurate", **kwargs).values


# ------------------------------------------------- the default does not move
@pytest.mark.parametrize("horizon", [5, 16, 40])
def test_default_forecast_is_the_published_decoding(pipeline, series, horizon):
    """Re-derives the released algorithm from scratch and demands the same bits.

    One independent uniform per path and block from a single stream, the released
    sampler, the sample fed back in, and the empirical quantile at the end.
    """
    n, out, seed = 12, pipeline._output_len, 3
    rng = np.random.default_rng(seed)
    sampler = QuantileSampler(pipeline.quantile_levels)
    freq_ids, scales = pipeline._freq_tensors("D", n)
    paths = np.repeat(series[None], n, axis=0)
    with torch.inference_mode():
        for _ in range(-(-horizon // out)):
            x = torch.from_numpy(paths.reshape(n, -1, pipeline._patch_len).copy())
            mask = torch.ones_like(x, dtype=torch.bool)
            qf = pipeline._last_patch_qf(x, mask, freq_ids, scales).numpy()
            block = sampler(np.sort(qf, axis=1), rng.random(n))
            paths = np.concatenate([paths, block], axis=1)
    sampled = paths[:, series.size : series.size + horizon]
    expected = np.quantile(sampled, pipeline.quantile_levels, axis=0).astype(np.float32)

    got = pipeline.predict(series, horizon, num_samples=n, seed=seed, engine="exact")
    assert np.array_equal(got.values[0], expected)


def test_standard_is_the_default_mode(pipeline, series):
    assert PredictionConfig().mode == "standard"
    assert PredictionConfig().non_negative is None
    assert PredictionConfig().num_samples == 100
    a = pipeline.predict(series, 40, num_samples=8, seed=0).values
    b = pipeline.predict(series, 40, num_samples=8, seed=0, mode="standard").values
    assert np.array_equal(a, b)


def test_using_accurate_mode_leaves_later_standard_calls_alone(pipeline, series):
    before = pipeline.predict(series, 40, num_samples=8, seed=0).values
    accurate(pipeline, series, 40)
    after = pipeline.predict(series, 40, num_samples=8, seed=0).values
    assert np.array_equal(before, after)


# ------------------------------------------------------------------ basics
@pytest.mark.parametrize("engine", ["cached", "exact"])
@pytest.mark.parametrize("horizon", [1, 15, 16, 17, 64])
def test_shape_order_and_finiteness(pipeline, long_series, horizon, engine):
    values = accurate(pipeline, long_series, horizon, engine=engine)
    assert values.shape == (1, 3, horizon)
    assert values.dtype == np.float32
    assert np.isfinite(values).all()
    assert (np.diff(values, axis=1) >= 0).all()


def test_mode_can_be_set_at_load_time(staged_checkpoint, pipeline, series):
    loaded = YugPipeline.from_pretrained(
        staged_checkpoint, device_map="cpu", mode="accurate", context_length=WINDOW
    )
    got = loaded.predict(series, 40, num_samples=8, seed=0).values
    assert np.array_equal(got, accurate(pipeline, series, 40))


def test_unknown_mode_is_rejected(pipeline, series):
    with pytest.raises(ValueError, match="mode"):
        pipeline.predict(series, 8, mode="turbo")
    with pytest.raises(ValueError, match="mode"):
        PredictionConfig(mode="turbo")


def test_engines_agree(pipeline, long_series):
    gappy = long_series.copy()
    gappy[-300:-200] = np.nan
    for x in (long_series, gappy):
        cached = accurate(pipeline, x, 64, engine="cached")
        exact = accurate(pipeline, x, 64, engine="exact")
        assert np.abs(cached - exact).max() <= 1e-4 * np.abs(exact).mean()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_precision(staged_checkpoint, long_series, dtype):
    pipe = YugPipeline.from_pretrained(staged_checkpoint, device_map="cpu", dtype=dtype)
    assert np.isfinite(accurate(pipe, long_series, 40)).all()


@pytest.mark.parametrize("num_samples", [1, 2, 100])
def test_any_number_of_samples_works(pipeline, long_series, num_samples):
    assert np.isfinite(accurate(pipeline, long_series, 40, num_samples=num_samples)).all()


# -------------------------------------------------------------- first block
def test_one_block_has_no_sampling_noise(pipeline, long_series):
    a = accurate(pipeline, long_series, 16, num_samples=2, seed=0)
    b = accurate(pipeline, long_series, 16, num_samples=50, seed=9)
    assert np.array_equal(a, b)


def test_a_longer_horizon_starts_with_the_same_first_block(pipeline, series):
    assert np.allclose(
        accurate(pipeline, series, 16), accurate(pipeline, series, 64)[..., :16]
    )


def test_later_blocks_are_less_noisy_for_sampling_evenly(pipeline, series, monkeypatch):
    def spread_across_seeds():
        runs = [accurate(pipeline, series, 32, num_samples=40, seed=s) for s in range(12)]
        return np.std(runs, axis=0)[..., 16:].mean()

    even = spread_across_seeds()
    monkeypatch.setattr("yug.pipeline.stratified_uniforms", lambda n, rng: rng.random(n))
    assert even < 0.6 * spread_across_seeds()


def test_tiny_amplitude_is_scale_equivariant(pipeline, long_series):
    at_unit = accurate(pipeline, long_series, 40)
    at_tiny = accurate(pipeline, long_series * np.float32(1e-6), 40)
    # atol relative to the level: the shift to unit scale costs a little float32.
    assert np.allclose(at_tiny, at_unit * 1e-6, rtol=1e-3, atol=0)


# -------------------------------------------------------------- randomness
def test_seed_makes_it_reproducible(pipeline, long_series):
    a = accurate(pipeline, long_series, 40, seed=1)
    assert np.array_equal(a, accurate(pipeline, long_series, 40, seed=1))
    assert not np.array_equal(a, accurate(pipeline, long_series, 40, seed=2))


def test_a_series_does_not_change_its_neighbours(pipeline, series, long_series):
    """One window, two windows, constant, empty: the next series never notices."""
    flat = np.full(64, 4.0, dtype=np.float32)
    empty = np.full(64, np.nan, dtype=np.float32)
    after = [
        accurate(pipeline, [first, series], 40)[1]
        for first in (series, long_series, flat, empty)
    ]
    for other in after[1:]:
        assert np.array_equal(after[0], other)


def test_a_generator_spans_several_calls(pipeline, series, long_series):
    together = accurate(pipeline, [long_series, series], 40, seed=3)
    rng = np.random.default_rng(3)
    apart = [accurate(pipeline, x, 40, seed=rng) for x in (long_series, series)]
    assert np.array_equal(together, np.concatenate(apart))


# -------------------------------------------------------------- two windows
def test_long_history_is_forecast_from_two_windows(pipeline, long_series):
    """Within one block each window's forecast is deterministic, so check the mix."""
    both = accurate(pipeline, long_series, 16)[0]
    long = _single_window(pipeline, long_series, 16)
    short = _single_window(pipeline, long_series, 16, window=WINDOW // 2)
    assert not np.allclose(long, short, rtol=1e-4)
    levels = pipeline.quantile_levels
    assert np.allclose(both, mix_quantile_bands([long, short], levels, [0.75, 0.25]))
    # The full window stays in charge.
    assert np.abs(both - long).mean() < np.abs(both - short).mean()


def _single_window(pipeline, x, horizon, window=WINDOW):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("yug.pipeline._half_window", lambda target, context_length: None)
        return accurate(pipeline, x, horizon, context_length=window)[0]


def test_short_history_is_forecast_from_one_window(pipeline, series):
    assert np.array_equal(
        accurate(pipeline, series, 40)[0], _single_window(pipeline, series, 40)
    )


@pytest.mark.parametrize(
    "spoil", [lambda x: np.nan, lambda x: 10.0], ids=["missing", "stuck"]
)
def test_uninformative_recent_window_is_left_out(pipeline, long_series, spoil):
    """Averaging in a half-window with nothing in it would wreck the forecast."""
    x = long_series.copy()
    x[-WINDOW // 2 :] = spoil(x)
    assert np.array_equal(accurate(pipeline, x, 40)[0], _single_window(pipeline, x, 40))


def test_half_window_rules():
    x = np.arange(3000, dtype=np.float32)
    assert _half_window(x, 2048) == 1024
    assert _half_window(x[:1025], 2048) == 1024
    assert _half_window(x[:1024], 2048) is None  # the long window is no longer
    assert _half_window(x, 400) is None  # half would be too short to be useful
    assert _half_window(x, None) == _half_window(x, 0) == 1500  # whole series
    assert _half_window(x[:100], 0) is None

    holes = x.copy()
    holes[-1024:-512] = np.nan
    assert _half_window(holes, 2048) == 1024  # exactly half observed
    holes[-512] = np.nan
    assert _half_window(holes, 2048) is None
    infinite = x.copy()
    infinite[-1024:] = np.inf
    assert _half_window(infinite, 2048) is None


def test_a_failing_second_window_cannot_sink_the_forecast(pipeline, long_series):
    original = pipeline._predict_window

    def broken(target, freq, horizon, *, context_length, **kwargs):
        band = original(target, freq, horizon, context_length=context_length, **kwargs)
        return band * np.nan if context_length == WINDOW // 2 else band

    expected = _single_window(pipeline, long_series, 16)
    pipeline._predict_window = broken
    assert np.array_equal(accurate(pipeline, long_series, 16)[0], expected)


@pytest.mark.parametrize("non_negative", [None, True, False])
@pytest.mark.parametrize("covariates", [False, True])
def test_a_failing_accurate_decode_is_standard_mode(
    pipeline, long_series, covariates, non_negative
):
    """Not blended, not clipped unless asked to be, and the same draws."""
    original = pipeline._decode_accurate
    sales = np.random.default_rng(0).poisson(0.3, 1600).astype(np.float32)
    options = {"num_samples": 8, "context_length": WINDOW, "non_negative": non_negative}

    for x in (long_series, sales):
        assert _half_window(x, WINDOW) is not None  # there is one to blend in
        context = [np.stack([x, np.roll(x, 3)])] if covariates else x
        failures = iter([True])

        def fails_once(*args, failures=failures):
            band = original(*args)
            return band * np.nan if next(failures, False) else band

        pipeline._decode_accurate = fails_once
        got = pipeline.predict(context, 40, mode="accurate", seed=0, **options).values
        assert next(failures, None) is None  # the failure did happen
        expected = pipeline.predict(context, 40, seed=0, **options).values
        assert np.array_equal(got, expected)


def test_the_fallback_does_not_clip_a_series_with_a_zero_floor(pessimist):
    pessimist._decode_accurate = lambda target, freq, n_steps, *_: np.full(
        (3, n_steps * pessimist._output_len), np.nan, np.float32
    )
    assert _has_zero_floor(SALES)
    assert (accurate(pessimist, SALES, 40) < 0).any()
    assert (accurate(pessimist, SALES, 40, non_negative=True) >= 0).all()


def test_an_outage_after_unusable_values_still_gets_a_forecast(pipeline):
    """Bringing the old values into the window must not bring their overflow in."""
    x = np.full(3000, np.nan)
    x[:1500] = np.random.default_rng(0).normal(size=1500) * 1e30
    assert np.isfinite(pipeline.predict(x, 16, context_length=WINDOW).values).all()
    assert np.isfinite(accurate(pipeline, x, 16)).all()


# ------------------------------------------------------------- long outages
@pytest.mark.parametrize("outage", [WINDOW - 1, WINDOW, WINDOW + 300])
def test_an_outage_filling_the_window_does_not_lose_the_level(
    pipeline, long_series, outage
):
    x = long_series.copy()
    x[-outage:] = np.nan
    values = accurate(pipeline, x, 40)
    assert np.isfinite(values).all()
    assert (np.abs(values - 10) < 8).all()  # the level is 10, not the 0 of no data


def test_shorten_trailing_gap_leaves_ordinary_series_alone(long_series):
    for x in (long_series, long_series[:500], np.full(3000, np.nan, np.float32)):
        assert _shorten_trailing_gap(x, WINDOW) is x
        assert _shorten_trailing_gap(x, 0) is x
        assert _shorten_trailing_gap(x, None) is x


@pytest.mark.parametrize("window", [2, 8, 16, 32, 64, 512])
def test_a_small_window_is_not_an_outage(pipeline, long_series, window):
    assert _shorten_trailing_gap(long_series, window) is long_series
    values = accurate(pipeline, long_series, 16, context_length=window)
    cut = accurate(pipeline, long_series[-window:], 16, context_length=window)
    assert np.array_equal(values, cut)


@pytest.mark.parametrize("every", [20, 40, 100, 400])
def test_a_sparse_series_is_not_an_outage(long_series, every):
    x = np.full_like(long_series, np.nan)
    x[::every] = long_series[::every]
    assert _shorten_trailing_gap(x, WINDOW) is x


def test_shorten_trailing_gap_keeps_the_latest_observations(long_series):
    x = long_series.copy()
    x[-1100:] = np.nan
    out = _shorten_trailing_gap(x, WINDOW)
    assert out.shape == (WINDOW,)
    assert np.array_equal(out[:500], x[:500])
    assert np.isnan(out[500:]).all()

    stack = np.stack([x, long_series])
    both = _shorten_trailing_gap(stack, WINDOW)
    assert np.array_equal(both[0], out, equal_nan=True)  # the target is treated alike


@pytest.mark.parametrize("observed", [1, 300, 1086, 1087, 1088, 1700])
@pytest.mark.parametrize("window", [2, 3, 1023, 1024, 2047, 2048])
def test_shorten_trailing_gap_keeps_covariates_aligned(observed, window):
    """Every channel holds its own time index, so a shifted one is easy to spot."""
    time = np.arange(3072, dtype=np.float32)
    stack = np.stack([time, time, time])
    stack[0, observed:] = np.nan
    out = _shorten_trailing_gap(stack, window)[:, -window:]

    seen = np.isfinite(out[0])
    assert out.shape == (3, window)
    assert np.array_equal(out[0, seen], out[1, seen])
    assert np.array_equal(out[1], out[2])
    assert (np.diff(out[1]) > 0).all()  # in order, no time step twice
    assert out[1, -1] == time[-1]  # and up to the forecast origin
    if window == 2048:
        assert np.count_nonzero(seen) == {1: 1, 300: 300, 1086: 1024, 1087: 1024}.get(
            observed, observed - 1024
        )


@pytest.mark.parametrize("window", [1, 2, 3])
def test_a_tiny_window_with_an_outage(pipeline, window):
    x = np.array([10.0, 20.0, 30.0, np.nan, np.nan, np.nan], dtype=np.float32)
    stack = np.stack([x, np.arange(6, dtype=np.float32)])
    for context in (x, stack):
        out = _shorten_trailing_gap(context, window)
        if window == 1:  # no half to bring anything into
            assert out is context
        else:
            assert out.shape[-1] == window
        values = accurate(pipeline, [context], 40, context_length=window)
        assert np.isfinite(values).all()


# --------------------------------------------------------------- zero floor
def test_zero_floor_needs_evidence():
    rng = np.random.default_rng(0)
    assert _has_zero_floor(rng.poisson(0.3, 500))  # sales: mostly zeros
    assert not _has_zero_floor(np.linspace(30, 0.5, 300))  # declining, still positive
    assert not _has_zero_floor(np.linspace(30, 0, 300))  # touches zero once
    assert not _has_zero_floor(np.r_[np.zeros(100), -1.0, np.ones(100)])  # goes below
    assert not _has_zero_floor(np.array([]))


@pytest.fixture
def pessimist(pipeline) -> YugPipeline:
    """The tiny model, always forecasting some of its band below zero."""
    original = pipeline._predict_window

    def shifted(*args, **kwargs):
        band = original(*args, **kwargs)
        return band - band[1].mean()  # centre the median on zero

    pipeline._predict_window = shifted
    return pipeline


SALES = np.random.default_rng(0).poisson(0.3, 400).astype(np.float32)
DECLINING = (30 - 0.1 * np.arange(296)).astype(np.float32)  # about to cross zero


def test_non_negative_option(pessimist):
    for x, floor_by_default in ((SALES, True), (DECLINING, False)):
        free = accurate(pessimist, x, 40, non_negative=False)
        cut = accurate(pessimist, x, 40, non_negative=True)
        assert (free < 0).any()
        assert np.array_equal(cut, np.maximum(free, 0))
        default = accurate(pessimist, x, 40)
        assert np.array_equal(default, cut if floor_by_default else free)


def test_non_negative_in_standard_mode_is_off_unless_asked_for(pessimist):
    plain = pessimist.predict(SALES, 40, num_samples=8, seed=0).values
    assert (plain < 0).any()
    cut = pessimist.predict(SALES, 40, num_samples=8, seed=0, non_negative=True).values
    assert np.array_equal(cut, np.maximum(plain, 0))


# --------------------------------------------------------------- covariates
def test_covariates_condition_the_first_block_only(pipeline, series):
    stack = np.stack([series, np.roll(series, 3), 1e4 * np.roll(series, 5)])
    calls: list[int] = []
    original = pipeline._multivariate_qf

    def spy(contexts, freq):
        calls.append(len(contexts))
        return original(contexts, freq)

    pipeline._multivariate_qf = spy
    for horizon in (8, 16, 64):
        calls.clear()
        values = accurate(pipeline, [stack], horizon)
        assert values.shape == (1, 3, horizon)
        assert np.isfinite(values).all()
        assert calls == [1]  # one covariate pass, whatever the horizon

    alone = accurate(pipeline, series, 16)
    assert not np.allclose(accurate(pipeline, [stack], 16), alone)  # they do matter


@pytest.mark.parametrize("engine", ["cached", "exact"])
def test_missing_target_with_covariates(pipeline, series, engine):
    stack = np.stack([np.full_like(series, np.nan), series])
    assert np.isfinite(accurate(pipeline, [stack], 40, engine=engine)).all()


# -------------------------------------------------------------- odd inputs
@pytest.mark.parametrize("horizon", [8, 40])
@pytest.mark.parametrize(
    "x",
    [
        np.full(64, np.nan),
        np.full(2000, np.nan),
        np.r_[np.full(1999, np.nan), 5.0],
        np.r_[5.0, np.full(1999, np.nan)],
        np.array([3.0]),
        np.array([3.0, 4.0]),
        np.full(64, np.inf),
        np.r_[np.arange(50.0), np.inf, -np.inf, np.nan],
        np.arange(1500.0) * 1e30,
        np.arange(1500.0) * 1e-30,
        np.r_[np.zeros(1400), 1.0, np.zeros(600)],
        np.r_[np.full(1500, 1e6), np.full(500, 1e6 + 1)],
    ],
    ids=[
        "missing", "missing-long", "one-point-at-end", "one-point-at-start", "single",
        "two", "inf", "mixed-nonfinite", "huge", "tiny", "spike", "large-step",
    ],
)  # fmt: skip
def test_accurate_mode_accepts_whatever_standard_mode_accepts(pipeline, x, horizon):
    x = x.astype(np.float32)

    def run(mode):
        try:
            return pipeline.predict(
                x, horizon, num_samples=4, context_length=WINDOW, mode=mode
            ).values
        except ValueError as exc:
            return str(exc)

    standard, acc = run("standard"), run("accurate")
    if isinstance(standard, str):
        assert acc == standard
    else:
        assert acc.shape == standard.shape
        assert np.isfinite(acc).all()


def test_constant_series_is_forecast_as_itself(pipeline):
    flat = np.full(2000, 42.5, dtype=np.float32)
    flat[::7] = np.nan
    assert (accurate(pipeline, flat, 40) == 42.5).all()
    assert (accurate(pipeline, -flat, 40) == -42.5).all()
    assert (accurate(pipeline, -flat, 40, non_negative=True) == 0).all()


def test_the_callers_array_is_not_modified(pipeline, long_series):
    x = long_series.copy()
    x[-1100:] = np.nan
    stack = np.stack([x, long_series])
    before = stack.copy()
    accurate(pipeline, [stack], 40)
    accurate(pipeline, [x], 40)
    assert np.array_equal(stack, before, equal_nan=True)
    assert np.array_equal(x, before[0], equal_nan=True)


# ------------------------------------------------------------ cached engine
def test_cached_engine_survives_a_flat_large_magnitude_stretch(tiny_model):
    """Rounding made the running variance negative here, and the forecast NaN."""
    flat = torch.full((1, 50, tiny_model.config["patch_len"]), 3302546.5)
    mask = torch.ones_like(flat, dtype=torch.bool)
    mask[0, 0, :3] = False
    x, _, std, _ = CachedUnivariateEngine(tiny_model)._revin(flat, mask, None)
    assert torch.isfinite(x).all()
    assert torch.isfinite(std).all()


# ------------------------------------------------------------- GluonTS adapter
def test_gluonts_adapter_forwards_the_mode(pipeline, long_series):
    pytest.importorskip("gluonts", reason="the gluonts extra is not installed")
    import pandas as pd

    from yug.gluonts_adapter import YugPredictor

    data = [{"target": long_series, "start": pd.Period("2020-01-01", freq="D")}]

    def run(**kwargs):
        predictor = YugPredictor(
            pipeline, prediction_length=40, context_length=WINDOW, num_samples=8, **kwargs
        )
        return next(iter(predictor.predict(data))).forecast_array

    assert np.array_equal(run(mode="accurate"), accurate(pipeline, long_series, 40)[0])
    standard = pipeline.predict(
        long_series, 40, num_samples=8, seed=0, context_length=WINDOW
    ).values[0]
    assert np.array_equal(run(), standard)
    assert (run(mode="accurate", non_negative=True) >= 0).all()


# --------------------------------------------------------- building blocks
def test_stratified_uniforms_cover_every_slice_once():
    rng = np.random.default_rng(0)
    for n in (1, 2, 100):
        u = stratified_uniforms(n, rng)
        assert np.array_equal(np.sort(np.floor(u * n)), np.arange(n))
    many = np.stack([stratified_uniforms(10, rng) for _ in range(4000)])
    assert np.allclose(many.mean(axis=0), 0.5, atol=0.02)  # each one is uniform


def test_pinned_tails_are_monotone_and_continuous():
    sampler = QuantileSampler(LEVELS, tails="pinned")
    skewed = np.array([0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 20.0], dtype=np.float32)
    us = np.sort(np.r_[np.linspace(0, 1, 2001), LEVELS])
    drawn = sampler(np.tile(skewed[None, :, None], (us.size, 1, 1)), us)[:, 0]
    assert np.isfinite(drawn).all()
    assert (np.diff(drawn) >= 0).all()
    inside = (us > 0.05) & (us < 0.95)
    assert np.diff(drawn[inside]).max() < 0.2  # no jump where the tails begin
    for level, value in zip(LEVELS, skewed, strict=True):
        assert drawn[np.searchsorted(us, level)] == pytest.approx(value, abs=1e-5)


def test_pinned_tails_match_gaussian_ones_on_a_gaussian_band():
    band = np.tile(norm.ppf(LEVELS).astype(np.float32)[None, :, None], (4, 1, 3))
    us = np.array([0.001, 0.05, 0.95, 0.999])
    pinned = QuantileSampler(LEVELS, tails="pinned")(band, us)
    assert np.allclose(pinned, norm.ppf(us)[:, None], atol=1e-4)
    assert np.allclose(pinned, QuantileSampler(LEVELS)(band, us), atol=1e-4)


def test_sampler_rejects_unknown_tails():
    with pytest.raises(ValueError, match="tails"):
        QuantileSampler(LEVELS, tails="fluffy")


def _random_bands(k=3, t=50, seed=0):
    rng = np.random.default_rng(seed)
    return np.sort(rng.normal(size=(k, 1, t)) + rng.gamma(1, 1, (k, 9, t)), axis=1)


def test_mixing_identical_forecasts_returns_them():
    band = _random_bands(1).astype(np.float32)
    assert np.array_equal(mix_quantile_bands(band, LEVELS), band[0])
    assert np.array_equal(mix_quantile_bands(np.repeat(band, 4, 0), LEVELS), band[0])


@pytest.mark.parametrize("weights", [None, (1, 1, 1), (1, 2, 5)])
def test_mixing_matches_brute_force_sampling(weights):
    bands = _random_bands()
    mixed = mix_quantile_bands(bands, LEVELS, weights)
    sampler = QuantileSampler(LEVELS, tails="pinned")
    draws = []
    for band, weight in zip(bands, weights or (1, 1, 1), strict=True):
        n = 20000 * weight
        u = (np.arange(n) + 0.5) / n
        draws.append(sampler(np.broadcast_to(band, (n, *band.shape)), u))
    brute = np.quantile(np.concatenate(draws), LEVELS, axis=0)
    assert np.allclose(mixed, brute, atol=3e-3)


def test_mixing_weights_are_relative_and_vanish_smoothly():
    bands = _random_bands(2)
    mixed = mix_quantile_bands(bands, LEVELS, [0.75, 0.25])
    assert np.array_equal(mixed, mix_quantile_bands(bands, LEVELS, [3, 1]))
    assert np.array_equal(
        mix_quantile_bands(bands, LEVELS), mix_quantile_bands(bands, LEVELS, [7, 7])
    )
    nearly_one = mix_quantile_bands(bands, LEVELS, [1, 1e-9])
    assert np.allclose(nearly_one, bands[0], atol=1e-5)


def test_a_mix_lies_between_its_parts_and_is_ordered():
    bands = _random_bands()
    mixed = mix_quantile_bands(bands, LEVELS)
    assert (mixed >= bands.min(axis=0) - 1e-5).all()
    assert (mixed <= bands.max(axis=0) + 1e-5).all()
    assert (np.diff(mixed, axis=0) >= 0).all()


def test_disagreement_widens_the_mix():
    z = norm.ppf(LEVELS)[:, None]
    mixed = mix_quantile_bands(np.stack([z, z + 4]), LEVELS)
    assert mixed[4] == pytest.approx(2.0, abs=0.01)
    assert mixed[-1] - mixed[0] > (z[-1] - z[0]) + 2


@pytest.mark.parametrize("scale", [1e-30, 1e-6, 1.0, 1e6, 1e30])
def test_mixing_does_not_depend_on_scale(scale):
    bands = _random_bands()
    at_unit = mix_quantile_bands(bands, LEVELS)
    assert np.allclose(mix_quantile_bands(bands * scale, LEVELS) / scale, at_unit)


def test_mixing_point_masses():
    flat = np.full((9, 4), 5.0)
    assert (mix_quantile_bands(np.stack([flat, flat]), LEVELS) == 5.0).all()
    two = mix_quantile_bands(np.stack([flat, flat + 1]), LEVELS)
    assert np.allclose(two[:4], 5.0)  # below one half: all of the lower mass
    assert np.allclose(two[5:], 6.0)


def test_mixing_rejects_bad_shapes():
    for shape in [(9, 4), (2, 8, 4), (0, 9, 4)]:
        with pytest.raises(ValueError):
            mix_quantile_bands(np.zeros(shape), LEVELS)
    with pytest.raises(ValueError):
        mix_quantile_bands(np.zeros((2, 1, 4)), [0.5])
    for weights in [[1], [1, 0], [1, -1], [1, np.nan], [[1, 1]]]:
        with pytest.raises(ValueError, match="weights"):
            mix_quantile_bands(np.zeros((2, 9, 4)), LEVELS, weights)
