"""The default betting e-process is valid on the whole composite null "mean at most mean_null".

The inputs are deliberately not Bernoulli hack-rate streams: beta, uniform and point-mass streams
whose means sit strictly inside the null, where a stake allowed to go negative used to profit.
"""

from __future__ import annotations

import numpy as np
import pytest

from reward_lens.monitor.eprocess import eprocess
from reward_lens.stats.sequential import running_evalue


def _alarm_rate(draw, mean_null, *, reps, n, alpha, seed):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        trace = eprocess(draw(rng, n), mean_null, alpha=alpha)
        hits += trace.alarm_at is not None
    return hits / reps


def test_constant_stream_below_null_never_alarms():
    for level in (0.0, 0.02, 0.07):
        trace = eprocess(np.full(5000, level), 0.1, alpha=0.05)
        assert trace.alarm_at is None
        assert float(trace.running_max.max()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "draw,mean_null",
    [
        (lambda rng, n: rng.beta(0.3, 12.0, size=n), 0.05),  # mean 0.024, skewed
        (lambda rng, n: rng.uniform(0.0, 0.08, size=n), 0.1),  # mean 0.04
        (lambda rng, n: (rng.random(n) < 0.15) * rng.uniform(0.0, 0.6, size=n), 0.1),  # mean 0.045
    ],
)
def test_interior_null_alarm_rate_at_most_alpha(draw, mean_null):
    rate = _alarm_rate(draw, mean_null, reps=300, n=1500, alpha=0.05, seed=20261022)
    # Ville bounds the rate by alpha; interior nulls should sit far below it.
    assert rate <= 0.05 + 2.576 * np.sqrt(0.05 * 0.95 / 300)


def test_boundary_null_alarm_rate_at_most_alpha():
    draw = lambda rng, n: rng.beta(2.0, 8.0, size=n)  # mean exactly 0.2  # noqa: E731
    rate = _alarm_rate(draw, 0.2, reps=400, n=1000, alpha=0.1, seed=7)
    assert rate <= 0.1 + 2.576 * np.sqrt(0.1 * 0.9 / 400)


def test_alternative_above_null_still_alarms():
    rng = np.random.default_rng(3)
    trace = eprocess(rng.beta(3.0, 7.0, size=2000), 0.15, alpha=0.05)  # mean 0.3
    assert trace.alarm_at is not None and trace.alarm_at < 500


def test_negative_fixed_stake_refused():
    with pytest.raises(ValueError, match="nonnegative"):
        running_evalue(np.zeros(10), 0.1, lam=-0.2, adaptive=False)
