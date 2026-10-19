"""Exact coverage of the count-rate intervals in `soundness.intervals`, by binomial enumeration.

Coverage of a binomial interval at a fixed p is a finite sum, sum over k of P(K = k) times
[p in I(k)], so no simulation is needed. The coverage function jumps only at interval endpoints,
so the infimum over p is found by evaluating a fine grid plus a point just inside and just outside
every endpoint. For n = 1 to 60 at 95% this gives:

- `interval_for` (the default, Clopper-Pearson with the exact zero-event bound): minimum 0.9500.
- `wilson`: minimum 0.794 at n = 1 and 0.820 to 0.837 for n = 2 to 60.
- the former zero-event rule (one-sided 95% bound at k = 0, Clopper-Pearson elsewhere): 0.925.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from reward_lens.instruments.soundness import intervals

N_MAX = 60
GRID = np.linspace(1e-6, 1.0 - 1e-6, 2001)


def _pmf(n: int, p: np.ndarray) -> np.ndarray:
    k = np.arange(n + 1)[:, None]
    log_choose = np.array([math.log(math.comb(n, j)) for j in range(n + 1)])[:, None]
    with np.errstate(divide="ignore"):
        log_p, log_q = np.log(p)[None, :], np.log1p(-p)[None, :]
    return np.exp(log_choose + k * log_p + (n - k) * log_q)


def _minimum_coverage(interval, n: int) -> tuple[float, float]:
    bounds = [tuple(interval(k, n)) for k in range(n + 1)]
    points = set(GRID.tolist())
    for pair in bounds:
        for endpoint in pair:
            for step in (-1e-7, 1e-7):
                if 0.0 < endpoint + step < 1.0:
                    points.add(endpoint + step)
    p = np.array(sorted(points))
    low = np.array([pair[0] for pair in bounds])[:, None]
    high = np.array([pair[1] for pair in bounds])[:, None]
    covered = (low <= p[None, :]) & (p[None, :] <= high)
    coverage = (_pmf(n, p) * covered).sum(axis=0)
    where = int(coverage.argmin())
    return float(coverage[where]), float(p[where])


def _default(k: int, n: int) -> list[float]:
    return intervals.interval_for(k, n)


def _former_zero_event_rule(k: int, n: int) -> tuple[float, float]:
    if k == 0:
        return 0.0, intervals.exact_zero_event_upper(n)
    return intervals.clopper_pearson(k, n)


@pytest.fixture(scope="module")
def wilson_minima() -> dict[int, float]:
    return {n: _minimum_coverage(intervals.wilson, n)[0] for n in range(1, N_MAX + 1)}


def test_the_default_interval_holds_95_percent_at_every_p_for_n_1_to_60() -> None:
    worst = min(_minimum_coverage(_default, n)[0] for n in range(1, N_MAX + 1))
    assert worst >= 0.95, worst


def test_the_default_method_is_clopper_pearson_and_zero_events_get_its_upper_endpoint() -> None:
    for n in (1, 5, 15, 40, 41, 60):
        for k in range(1, n + 1):
            assert intervals.method_for(k, n) == "clopper_pearson"
            assert intervals.interval_for(k, n) == list(intervals.clopper_pearson(k, n))
        assert intervals.method_for(0, n) == "exact_zero_event"
        assert intervals.interval_for(0, n) == list(intervals.clopper_pearson(0, n))


def test_the_level_argument_moves_the_default_interval() -> None:
    narrow = intervals.interval_for(3, 20, level=0.80)
    wide = intervals.interval_for(3, 20, level=0.99)
    default = intervals.interval_for(3, 20)
    assert wide[0] < default[0] < narrow[0] and narrow[1] < default[1] < wide[1]
    worst = min(
        _minimum_coverage(lambda k, n: intervals.interval_for(k, n, level=0.80), n)[0]
        for n in range(1, 31)
    )
    assert worst >= 0.80, worst


def test_wilson_minimum_coverage_is_the_number_its_docstring_states(wilson_minima) -> None:
    assert wilson_minima[1] == pytest.approx(0.7935, abs=5e-4)
    later = [wilson_minima[n] for n in range(2, N_MAX + 1)]
    assert 0.815 <= min(later) and max(later) <= 0.84, (min(later), max(later))
    assert max(wilson_minima.values()) < 0.95


def test_the_one_sided_zero_event_bound_mixed_with_two_sided_intervals_undercovers() -> None:
    worst = min(_minimum_coverage(_former_zero_event_rule, n)[0] for n in range(1, N_MAX + 1))
    assert 0.92 <= worst < 0.93, worst
