# Copyright 2026 Birla AI Labs
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers: frequency encoding, patch padding, and quantile sampling.

Everything here is pure and independently testable — no model, no device, no
network. The interesting piece is :class:`QuantileSampler`, which turns the
model's quantile head into sampled trajectories.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import norm

__all__ = [
    "normalize_freq",
    "freq_id",
    "pad_to_patch_multiple",
    "patchify",
    "QuantileSampler",
    "stratified_uniforms",
    "mix_quantile_bands",
    "FREQ_CORE",
]

# The nine frequency buckets the embedding table was trained with.
FREQ_CORE = {
    "S": 0,  # secondly
    "T": 1,  # minutely
    "H": 2,  # hourly
    "D": 3,  # daily
    "W": 4,  # weekly
    "M": 5,  # monthly
    "Q": 6,  # quarterly
    "A": 7,  # annually
    "U": 8,  # unknown / other
}

# pandas >= 2.2 renamed several offset aliases. Map them back onto the codes the
# model was trained on so a user passing a modern freq string is not silently
# bucketed as "unknown". Periods name a year "Y" ("Y-DEC"), offsets "YE".
_PANDAS_TO_MODEL = {
    "MIN": "T",
    "ME": "M",
    "MS": "M",
    "QE": "Q",
    "QS": "Q",
    "Y": "A",
    "YE": "A",
    "YS": "A",
    "AE": "A",
    "AS": "A",
    "BA": "A",
    "BAS": "A",
    "BYE": "A",
    "BYS": "A",
}

# Aliases told apart only by case, matched before upper-casing: "ms" is the
# millisecond (pandas < 2.2 "L", outside the vocabulary), "MS" the month start.
_CASE_SENSITIVE = {"ms": "L"}


# Draws closer to 0 or 1 than this are read as this far out: 4.75 standard
# deviations, so an extreme draw cannot throw a rollout path to infinity.
_MIN_TAIL = 1e-6

# Halvings of the bracket in mix_quantile_bands; well past float32 resolution.
_BISECTIONS = 40


def normalize_freq(freq: str | None) -> str:
    """Map a pandas offset alias onto the model's frequency vocabulary.

    ``"15MIN" -> "15T"``, ``"ME" -> "M"``, ``"W-SUN" -> "W"``, ``"Y-DEC" -> "A"``.
    Old and new pandas spellings of one frequency map to the same code, so the
    forecast does not depend on the installed pandas. Anything unrecognised is
    passed through upper-cased and will land in the "unknown" bucket at
    :func:`freq_id` time, as do sub-second frequencies (``"ms" -> "L"``).
    """
    if not isinstance(freq, str) or not freq:
        return "D"
    freq = freq.split("-")[0]
    match = re.fullmatch(r"(\d+)?(.*)", freq)
    scale_str, core = match.groups() if match else ("", freq)
    core_mapped = _CASE_SENSITIVE.get(core)
    if core_mapped is None:
        core_mapped = _PANDAS_TO_MODEL.get(core.upper(), core.upper())
    return f"{scale_str}{core_mapped}" if scale_str else core_mapped


def freq_id(freq: str) -> list[int]:
    """``"15T" -> [1, 15]``: the embedding index and its integer multiplier.

    Unparseable input falls back to ``[8, 1]`` — the "unknown" bucket at scale
    one — rather than raising, so a stray frequency degrades the forecast
    instead of aborting a sweep.
    """
    if not isinstance(freq, str):
        return [8, 1]
    base = freq.split("-")[0]
    match = re.fullmatch(r"(\d+)?([A-Z]+)", base)
    if not match:
        return [8, 1]
    scale_str, core = match.groups()
    scale = int(scale_str) if scale_str else 1
    if core == "MS":
        core = "M"
    return [FREQ_CORE.get(core, 8), scale]


def pad_to_patch_multiple(
    target: np.ndarray, patch_len: int, side: str = "left"
) -> tuple[np.ndarray, int]:
    """Grow the last axis to a whole number of patches using NaN sentinels.

    No observation is ever discarded. The NaNs become ``False`` in the validity
    mask at :func:`patchify` time, so padded positions are excluded from both
    attention and the running normalisation statistics.

    Returns ``(padded, pad_len)``; ``pad_len`` is 0 when no padding was needed.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    seq_len = target.shape[-1]
    rem = seq_len % patch_len
    if rem == 0:
        return target, 0

    pad_len = patch_len - rem
    pad_width = [(0, 0)] * target.ndim
    pad_width[-1] = (pad_len, 0) if side == "left" else (0, pad_len)

    padded = np.pad(
        target.astype(np.float32), pad_width, mode="constant", constant_values=np.nan
    )
    return padded, pad_len


def patchify(arr: np.ndarray, patch_len: int) -> tuple[np.ndarray, np.ndarray]:
    """``(N, T)`` float array -> ``(values, mask)`` shaped ``(N, T // patch_len, patch_len)``.

    NaN becomes 0.0 in the values and ``False`` in the mask. ``T`` must already
    be a multiple of ``patch_len`` (see :func:`pad_to_patch_multiple`).
    """
    if arr.shape[-1] % patch_len:
        raise ValueError(
            f"sequence length {arr.shape[-1]} is not a multiple of patch_len {patch_len}; "
            f"call pad_to_patch_multiple first"
        )
    n_patches = arr.shape[-1] // patch_len
    nan_mask = np.isnan(arr)
    values = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    n = arr.shape[0]
    return (
        np.ascontiguousarray(values.reshape(n, n_patches, patch_len)),
        np.ascontiguousarray((~nan_mask).reshape(n, n_patches, patch_len)),
    )


class QuantileSampler:
    """Draws trajectories from the model's predicted quantile band.

    The head emits a handful of quantile levels per step. To roll the model
    forward autoregressively we need *samples*, not a band, so each path draws
    one uniform ``u`` per block and reads the value at that level:

    * ``u`` inside ``[q_min, q_max]`` — piecewise-linear interpolation between
      the two bracketing predicted quantiles (inverse-transform sampling).
    * ``u`` outside that range — a Gaussian tail, scaled so the predicted
      ``q_min``/``q_max`` spread matches the normal's, centred on the median.

    One uniform is shared across every step within a block, which keeps a drawn
    path smooth instead of jittering between the quantile levels at each step.

    Known discontinuity at the band edge
    ------------------------------------
    The Gaussian tail is fitted to the band's *width* in normal units, not
    pinned to its endpoints, so the two branches only meet where the predicted
    band happens to be Gaussian. For a skewed or heavy-tailed band the sampled
    value jumps at ``u = q_min`` and ``u = q_max`` and is not monotone in ``u``
    across those points. With the released levels that affects the
    ``2 * q_min`` fraction of draws that land in a tail (20% at 0.1/0.9), so it
    shows up in the extremes of the returned band rather than near the median.

    This is inherited from the reference implementation and is preserved here
    deliberately: changing it would silently move every previously published
    forecast. ``tails="pinned"`` is the opt-in alternative: each tail starts at
    the outermost predicted quantile and takes its spread from the adjacent
    quantile interval, so draws are continuous and monotone in ``u``.

    Vectorised across paths and timesteps. The float64 promotions below are not
    incidental: they reproduce ``np.interp``'s internal precision, which makes
    this bit-for-bit identical to the scalar reference implementation.
    """

    def __init__(
        self, quantile_levels: Sequence[float], *, tails: str = "gaussian"
    ) -> None:
        if tails not in ("gaussian", "pinned"):
            raise ValueError(f"tails must be 'gaussian' or 'pinned', got {tails!r}")
        self.tails = tails
        levels = [float(q) for q in quantile_levels]
        if list(levels) != sorted(levels):
            raise ValueError(f"quantile_levels must be ascending, got {levels}")
        if len(levels) < 2:
            raise ValueError("need at least two quantile levels to sample")

        self.levels = np.asarray(levels, dtype=np.float64)
        self.median_idx = int(np.argmin(np.abs(self.levels - 0.5)))
        # Width of the predicted band measured in standard normal units, used
        # to convert the band into a sigma for the tail draws.
        #
        # Deliberately left as np.float64 rather than a Python float: under
        # NEP 50 a float32 array divided by a Python float stays float32, but
        # divided by an np.float64 it promotes to float64. The reference
        # implementation promotes, and the tail values differ in the last bits
        # if we do not. Do not "simplify" this with float().
        self.ppf_span = norm.ppf(self.levels[-1]) - norm.ppf(self.levels[0])

    def __call__(self, qf: np.ndarray, us: np.ndarray) -> np.ndarray:
        """``qf`` ``(N, Q, out)`` ascending in Q, ``us`` ``(N,)`` -> ``(N, out)``."""
        n, n_q, out = qf.shape
        if us.shape != (n,):
            raise ValueError(f"expected us of shape ({n},), got {us.shape}")
        if n_q != self.levels.size:
            raise ValueError(
                f"forecast has {n_q} quantiles but sampler was built for "
                f"{self.levels.size}"
            )

        q = self.levels
        lo, hi = float(q[0]), float(q[-1])
        res = np.empty((n, out), dtype=np.float32)

        interior = (us >= lo) & (us <= hi)

        idx = np.nonzero(interior)[0]
        if idx.size:
            u = us[idx]
            qf64 = qf[idx].astype(np.float64)
            j = np.searchsorted(q, u, side="right") - 1
            # np.interp returns the endpoint verbatim at x == xp[-1] rather
            # than extrapolating from the final interval; mirror that.
            at_hi = j >= n_q - 1
            j = np.clip(j, 0, n_q - 2)
            rows = np.arange(idx.size)
            a = qf64[rows, j]
            b = qf64[rows, j + 1]
            slope = (b - a) / (q[j + 1] - q[j])[:, None]
            vals = slope * (u - q[j])[:, None] + a
            if at_hi.any():
                vals[at_hi] = qf64[rows[at_hi], n_q - 1]
            res[idx] = vals.astype(np.float32)

        if self.tails == "pinned":
            self._pinned_tails(res, qf, us)
            return res

        idx = np.nonzero(~interior)[0]
        if idx.size:
            median = qf[idx, self.median_idx]
            sigma = (qf[idx, -1] - qf[idx, 0]) / self.ppf_span
            res[idx] = (median + norm.ppf(us[idx])[:, None] * sigma).astype(np.float32)

        return res

    def _pinned_tails(self, res: np.ndarray, qf: np.ndarray, us: np.ndarray) -> None:
        """Fill the rows of ``res`` whose ``u`` lies outside the predicted band."""
        z = ndtri(self.levels)
        z_us = ndtri(np.clip(us, _MIN_TAIL, 1.0 - _MIN_TAIL))
        # (rows in this tail, outermost quantile, its inner neighbour)
        for rows, edge, inner in (
            (us < self.levels[0], 0, 1),
            (us > self.levels[-1], -1, -2),
        ):
            idx = np.nonzero(rows)[0]
            if idx.size:
                q_edge = qf[idx, edge].astype(np.float64)
                sigma = (q_edge - qf[idx, inner]) / (z[edge] - z[inner])
                res[idx] = q_edge + (z_us[idx] - z[edge])[:, None] * sigma


def stratified_uniforms(n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` uniforms, exactly one in each ``1/n`` slice of ``[0, 1)``, shuffled.

    Each one is still uniform on its own, so sampling with them is unbiased; what
    goes away is the clumping of independent draws, and with it most of the Monte
    Carlo noise in a quantile estimated from them.
    """
    return (rng.permutation(n) + rng.random(n)) / n


def mix_quantile_bands(
    bands: np.ndarray,
    quantile_levels: Sequence[float],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Combine ``K`` forecasts of one series, ``(K, Q, T) -> (Q, T)``.

    ``weights`` says how much each forecast counts, equally by default.

    Averages the forecast *distributions*, not the quantiles: where the forecasts
    disagree the result widens to cover both, instead of reporting a narrow band
    around a midpoint neither of them predicted.

    Each band is read as the CDF that :class:`QuantileSampler` draws from with
    pinned tails. A quantile of the mixture always lies between the smallest and
    the largest of the components' own quantiles at that level, so it is found by
    bisection from that bracket; where the forecasts agree it is already exact.
    """
    qf = np.sort(np.asarray(bands, dtype=np.float64), axis=1)
    levels = np.asarray(quantile_levels, dtype=np.float64)
    if qf.ndim != 3 or qf.shape[1] != levels.size:
        raise ValueError(
            f"bands must be (n_forecasts, {levels.size}, horizon), got {qf.shape}"
        )
    if qf.shape[0] == 0 or levels.size < 2:
        raise ValueError("need at least one forecast and two quantile levels to mix")
    share = np.ones(len(qf)) if weights is None else np.asarray(weights, dtype=float)
    positive = np.isfinite(share) & (share > 0)
    if share.shape != (len(qf),) or not positive.all():
        raise ValueError(f"weights must be {len(qf)} positive numbers, got {weights!r}")
    share = share / share.sum()

    z = ndtri(levels)
    bottom, top = qf[:, None, 0], qf[:, None, -1]  # (K, 1, T)
    sigma_lo = (qf[:, None, 1] - bottom) / (z[1] - z[0])
    sigma_hi = (top - qf[:, None, -2]) / (z[-1] - z[-2])
    left, right = qf[:, None, :-1], qf[:, None, 1:]  # (K, 1, Q - 1, T)
    width = right - left
    steps = np.diff(levels)[:, None]

    def mixture_cdf(y: np.ndarray) -> np.ndarray:
        """``y`` is ``(Q, T)``, one candidate value per level and step."""
        y_knots = y[None, :, None]  # (1, Q, 1, T)
        # A zero-width interval is a point mass: the CDF jumps when y reaches it.
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(
                width > 0, np.clip((y_knots - left) / width, 0.0, 1.0), y_knots >= left
            )
            cdf = levels[0] + (frac * steps).sum(axis=2)
            lower = np.where(sigma_lo > 0, ndtr(z[0] + (y - bottom) / sigma_lo), 0.0)
            upper = np.where(sigma_hi > 0, ndtr(z[-1] + (y - top) / sigma_hi), 1.0)
        cdf = np.where(y < bottom, lower, np.where(y > top, upper, cdf))
        return np.tensordot(share, cdf, axes=1)

    lo, hi = qf.min(axis=0), qf.max(axis=0)
    for _ in range(_BISECTIONS):
        mid = 0.5 * (lo + hi)
        short = mixture_cdf(mid) < levels[:, None]
        lo, hi = np.where(short, mid, lo), np.where(short, hi, mid)
    return np.maximum.accumulate(hi, axis=0).astype(np.float32)
