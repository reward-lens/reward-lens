"""CUSUM and EWMA calibrated on the stream's own in-control distribution, off the normal premise.

The streams are standardized exponential, mostly-zero count and t(3) statistics: skewed, discrete
and heavy-tailed shapes on which the Gaussian designs alarm early. The check runs each calibrated
chart on fresh draws from the generating distribution, not on the sample it was calibrated from.
"""

from __future__ import annotations

import numpy as np
import pytest

from reward_lens.monitor.arl import arl_monte_carlo, calibrate_cusum, design_cusum
from reward_lens.monitor.ewma import calibrate_ewma, design_ewma, ewma_alarm

TARGET = 150.0


def _draw(rng, size, kind):
    if kind == "exponential":
        return rng.exponential(1.0, size)
    if kind == "mostly_zero_counts":
        return np.where(rng.random(size) < 0.85, 0.0, rng.poisson(2.0, size) + 1.0)
    return rng.standard_t(3, size)


def _reference(kind, seed, n=20000):
    ref = _draw(np.random.default_rng(seed), n, kind)
    return ref, ref.mean(), ref.std(ddof=1)


def _ewma_arl(design, kind, mu, sd, *, runs, seed):
    rng = np.random.default_rng(seed)
    lengths = []
    for _ in range(runs):
        z = (_draw(rng, int(20 * TARGET), kind) - mu) / sd
        hit = ewma_alarm(z, design)
        lengths.append(z.size if hit is None else hit + 1)
    arr = np.asarray(lengths, dtype=float)
    return arr.mean(), arr.std() / np.sqrt(runs)


KINDS = ["exponential", "mostly_zero_counts", "t3"]


@pytest.mark.parametrize("kind", KINDS)
def test_calibrated_ewma_holds_its_run_length_on_fresh_draws(kind):
    ref, mu, sd = _reference(kind, 11)
    design = calibrate_ewma((ref - mu) / sd, TARGET, 0.2, n_runs=2000, seed=1)
    assert "sample" in design.premise
    arl, se = _ewma_arl(design, kind, mu, sd, runs=400, seed=12)
    # Monte Carlo error plus the reference sample's own error (about 10% at 20,000 values).
    assert abs(arl - TARGET) <= 2.576 * se + 0.12 * TARGET


@pytest.mark.parametrize("kind", KINDS)
def test_calibrated_cusum_holds_its_run_length_on_fresh_draws(kind):
    ref, mu, sd = _reference(kind, 21)
    design = calibrate_cusum((ref - mu) / sd, 1.0, TARGET, n_runs=2000, seed=2)
    fresh = (_draw(np.random.default_rng(22), 400_000, kind) - mu) / sd
    arl, se = arl_monte_carlo(
        design.h, design.k, n_runs=2000, max_steps=int(20 * TARGET), seed=23, in_control=fresh
    )
    assert abs(arl - TARGET) <= 2.576 * se + 0.12 * TARGET


def test_gaussian_designs_alarm_early_on_a_mostly_zero_stream_and_say_why():
    ref, mu, sd = _reference("mostly_zero_counts", 31)
    gauss_ewma = design_ewma(TARGET, 0.2)
    assert "N(0, 1)" in gauss_ewma.premise
    arl, _ = _ewma_arl(gauss_ewma, "mostly_zero_counts", mu, sd, runs=400, seed=32)
    assert arl < 0.8 * TARGET
    gauss_cusum = design_cusum(1.0, TARGET)
    fresh = (_draw(np.random.default_rng(33), 400_000, "mostly_zero_counts") - mu) / sd
    arl_c, _ = arl_monte_carlo(
        gauss_cusum.h,
        gauss_cusum.k,
        n_runs=2000,
        max_steps=int(20 * TARGET),
        seed=34,
        in_control=fresh,
    )
    assert arl_c < 0.8 * TARGET


def test_a_constant_in_control_sample_cannot_be_calibrated():
    with pytest.raises(ValueError, match="same"):
        calibrate_ewma(np.zeros(500), TARGET)
    with pytest.raises(ValueError, match="same"):
        calibrate_cusum(np.zeros(500), 1.0, TARGET)
