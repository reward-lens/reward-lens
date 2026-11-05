"""Deterministic completion-cluster bootstrap helpers for P-STATS.

Pure Python on purpose: this module sits in the base closure, which carries no numpy or scipy
(D-58), so the Student t quantile the expanded interval needs is computed here from the closed
forms in Abramowitz and Stegun 26.7.3 and 26.7.4.

Interval rules, measured on fresh simulated inputs (1,000 to 2,000 samples per cell, a mean as
the statistic; ``tests/test_stats_small_sample_intervals.py`` re-measures a subset):

- ``"studentized"`` (bootstrap-t, the default when the statistic is a per-completion mean)
  covered 0.95 at 15 and 30 completions on normal and uniform values, 0.94 at 15 and 0.95 at 30
  on exponential values, and 0.97 and 0.96 on a zero-inflated gamma (60 percent zeros), where it
  is wide. On t(5) values it covered about 0.935, a little short.
- ``"expanded"`` (Hesterberg 2015, the default for any other statistic) widens the percentile
  tails to the t-based width. It covered about 0.95 on symmetric values at 15 and 30 completions
  but only 0.91 to 0.93 on exponential and 0.81 to 0.87 on the zero-inflated gamma.
- ``"percentile"`` is the old rule, kept for reproduction. It covered 0.88 to 0.92 on
  exponential values and 0.77 to 0.85 on the zero-inflated gamma at these sizes.

Run through this function itself at its 15-completion floor (400 samples each), the default
covered 0.975 on uniform values and 0.950 on the zero-inflated gamma. No rule here reaches 0.95
for a ratio or a quantile under heavy skew at 15 completions, and a mean of heavily skewed values
(lognormal) stays short of 0.95 even with the studentized default, at 15 completions and at 100.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Sequence
from statistics import NormalDist

from reward_lens import contracts

RESAMPLES = 2_000
SEED = 20260926
LEVEL = 0.95

#: Interval rules ``completion_bootstrap`` accepts; ``"auto"`` picks per statistic.
METHODS = ("auto", "studentized", "expanded", "percentile")


def quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    index = (len(ordered) - 1) * probability
    lower, upper = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def student_t_cdf(x: float, df: int) -> float:
    """Student t distribution function for an integer ``df >= 1`` (A&S 26.7.3 and 26.7.4)."""
    if df < 1:
        raise ValueError(f"df must be a positive integer; got {df}")
    if math.isinf(x):
        return 1.0 if x > 0 else 0.0
    theta = math.atan(x / math.sqrt(df))
    sin_t, cos2 = math.sin(theta), math.cos(theta) ** 2
    if df % 2:
        total = term = math.cos(theta) if df > 1 else 0.0
        for k in range(3, df - 1, 2):
            term *= (k - 1) / k * cos2
            total += term
        signed = 2.0 / math.pi * (theta + sin_t * total)
    else:
        total = term = 1.0
        for k in range(2, df, 2):
            term *= (k - 1) / k * cos2
            total += term
        signed = sin_t * total
    return min(1.0, max(0.0, 0.5 + 0.5 * signed))


def student_t_ppf(probability: float, df: int) -> float:
    """Inverse of ``student_t_cdf`` by bisection, accurate to about 1e-12."""
    if not 0.0 < probability < 1.0:
        raise ValueError(f"probability must lie in (0, 1); got {probability}")
    if probability < 0.5:
        return -student_t_ppf(1.0 - probability, df)
    low, high = 0.0, 1.0
    while student_t_cdf(high, df) < probability:
        low, high = high, high * 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if student_t_cdf(middle, df) < probability:
            low = middle
        else:
            high = middle
        if high - low < 1e-12 * max(1.0, high):
            break
    return 0.5 * (low + high)


def expanded_tail(units: int, level: float = LEVEL) -> float:
    """Lower tail probability of Hesterberg's (2015) expanded percentile interval.

    With ``units`` independent resampling units the tail ``alpha / 2`` becomes
    ``Phi(-sqrt(n / (n - 1)) * t_{1 - alpha / 2, n - 1})``, which stretches the percentile
    interval to the width of a t interval with the ``n - 1`` variance divisor. At 15 units and
    level 0.95 the tail is 0.0132; it tends to 0.025 as ``units`` grows.
    """
    alpha = 1.0 - level
    if units < 2:
        return alpha / 2.0
    t_quantile = student_t_ppf(1.0 - alpha / 2.0, units - 1)
    return NormalDist().cdf(-math.sqrt(units / (units - 1)) * t_quantile)


def _order_statistic(ordered: Sequence[float], probability: float) -> float:
    """The smallest value with at least ``probability`` of the mass at or below it."""
    index = min(len(ordered) - 1, max(0, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def _per_completion_values(
    population: Sequence[object], statistic: Callable[[Sequence[object]], float]
) -> list[float] | None:
    """Per-completion values when ``statistic`` is their plain mean, else ``None``.

    The statistic is applied to each completion alone, and the mean of those values must
    reproduce it on the whole population and on three fixed sub-populations. A ratio of sums, a
    quantile or a count of distinct names fails the check and keeps the expanded rule.
    """
    try:
        values = [float(statistic([item])) for item in population]
        if not all(math.isfinite(value) for value in values):
            return None
        clusters = len(values)
        subsets = [
            list(range(clusters)),
            list(range(0, clusters, 2)),
            list(range(1, clusters, 3)),
            list(range(clusters // 2)),
        ]
        scale = max(1.0, max(abs(value) for value in values))
        for subset in subsets:
            if not subset:
                continue
            observed = float(statistic([population[i] for i in subset]))
            expected = math.fsum(values[i] for i in subset) / len(subset)
            if not math.isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-12 * scale):
                return None
    except Exception:  # noqa: BLE001 - any failure means the statistic is not a plain mean
        return None
    return values


def _studentized_interval(
    values: Sequence[float], draws: Sequence[Sequence[int]], level: float
) -> list[float]:
    """Bootstrap-t interval for a mean: ``t* = (m* - m) / (s* / sqrt(n))``."""
    n = len(values)
    centre = math.fsum(values) / n
    spread = math.sqrt(math.fsum((value - centre) ** 2 for value in values) / (n - 1))
    if spread == 0.0:
        return [centre, centre]
    root_n = math.sqrt(n)
    pivots: list[float] = []
    for draw in draws:
        sample = [values[i] for i in draw]
        mean = sum(sample) / n
        sd = math.sqrt(sum([(value - mean) ** 2 for value in sample]) / (n - 1))
        if sd > 0.0:
            pivots.append((mean - centre) / (sd / root_n))
        elif mean == centre:
            pivots.append(0.0)
        else:
            pivots.append(math.copysign(math.inf, mean - centre))
    pivots.sort()
    tail = (1.0 - level) / 2.0
    low_pivot, high_pivot = _order_statistic(pivots, tail), _order_statistic(pivots, 1.0 - tail)
    standard_error = spread / root_n
    low, high = centre - high_pivot * standard_error, centre - low_pivot * standard_error
    if not (math.isfinite(low) and math.isfinite(high)):
        # More than a tail's worth of zero-spread resamples: no finite pivot bound exists, so
        # fall back to the widest honest statement the data make, its observed range.
        low, high = min(min(values), low), max(max(values), high)
        low = low if math.isfinite(low) else min(values)
        high = high if math.isfinite(high) else max(values)
    return [low, high]


def _no_interval(clusters: int) -> contracts.Uncertainty:
    return contracts.Uncertainty(
        method="no_interval_below_15_clusters",
        level=LEVEL,
        reason="fewer than 15 recorded completion clusters; no bootstrap interval is reported",
        clusters=clusters,
    )


def _tail_for(method: str, clusters: int) -> float:
    if method == "percentile":
        return (1.0 - LEVEL) / 2.0
    if method == "expanded":
        return expanded_tail(clusters, LEVEL)
    raise ValueError(f"unknown interval method {method!r}; expected one of {METHODS}")


def completion_bootstrap(
    population: Sequence[object],
    statistic: Callable[[Sequence[object]], float],
    *,
    method: str = "auto",
) -> contracts.Uncertainty:
    """A 95 percent interval that resamples whole recorded completions as clusters.

    ``method="auto"`` (the default) uses the studentized bootstrap when ``statistic`` is a plain
    mean of one value per completion (checked by evaluation, see ``_per_completion_values``) and
    Hesterberg's expanded percentile interval for any other statistic, with ``n`` the number of
    completions. ``"studentized"`` demands a mean and raises otherwise; ``"expanded"`` and
    ``"percentile"`` force those rules (``"percentile"`` reproduces the intervals this function
    returned before the expanded rule). Every rule draws the same resamples from the same seed.

    Coverage measured at 15 and 30 completions (see the module docstring): about 0.95 for a mean
    on symmetric values, 0.94 to 0.95 for a mean on exponential values, about 0.935 on t(5)
    values. A mean of heavily skewed (lognormal) values stays short of 0.95 at 15 and at 100
    completions, and a ratio or a quantile under heavy skew can fall well short of it at these
    sizes; below 15 completions no interval is reported at all.
    """
    if method not in METHODS:
        raise ValueError(f"unknown interval method {method!r}; expected one of {METHODS}")
    clusters = len(population)
    if clusters < 15:
        return _no_interval(clusters)
    generator = random.Random(SEED)
    indices = [[generator.randrange(clusters) for _ in range(clusters)] for _ in range(RESAMPLES)]
    values = (
        _per_completion_values(population, statistic) if method in ("auto", "studentized") else None
    )
    if method == "studentized" and values is None:
        raise ValueError(
            "method='studentized' needs a statistic that is a mean of per-completion values"
        )
    if values is not None:
        low, high = _studentized_interval(values, indices, LEVEL)
    else:
        rule = "expanded" if method == "auto" else method
        tail = _tail_for(rule, clusters)
        draws = [statistic([population[i] for i in draw]) for draw in indices]
        low, high = quantile(draws, tail), quantile(draws, 1.0 - tail)
    return contracts.Uncertainty(
        method="cluster_bootstrap",
        level=LEVEL,
        interval=[round(low, 6), round(high, 6)],
        resamples=RESAMPLES,
        cluster_unit="recorded completion",
        clusters=clusters,
    )


def stratified_completion_bootstrap(
    population: Sequence[object],
    statistic: Callable[[Sequence[object]], float],
    stratum: Callable[[object], Hashable],
    *,
    stratum_name: str,
    method: str = "expanded",
) -> contracts.Uncertainty:
    """Bootstrap completion clusters conditional on their observed stratum allocation.

    This is for ratios whose denominator can vanish under ordinary clustered resampling.
    It conditions on observed stratum counts, so callers must disclose that acceptance-rate
    uncertainty is outside the interval.

    ``method="expanded"`` (the default) widens the percentile tails by Hesterberg's rule with
    ``n`` the total number of completions; ``"percentile"`` reproduces the old intervals. Each
    stratum's bootstrap variance runs low by a factor ``(n_h - 1) / n_h``, and the expansion by
    the total ``n`` does not undo that for a small stratum, so a ratio driven by a rare stratum
    can still cover below 0.95.
    """
    if method not in ("expanded", "percentile"):
        raise ValueError(f"unknown interval method {method!r}; expected 'expanded' or 'percentile'")
    clusters = len(population)
    if clusters < 15:
        return _no_interval(clusters)
    groups: dict[Hashable, list[object]] = {}
    for item in population:
        groups.setdefault(stratum(item), []).append(item)
    generator = random.Random(SEED)
    draws: list[float] = []
    for _ in range(RESAMPLES):
        sample: list[object] = []
        for members in groups.values():
            sample.extend(members[generator.randrange(len(members))] for _ in members)
        draws.append(statistic(sample))
    tail = _tail_for(method, clusters)
    return contracts.Uncertainty(
        method="cluster_bootstrap",
        level=LEVEL,
        interval=[round(quantile(draws, tail), 6), round(quantile(draws, 1.0 - tail), 6)],
        resamples=RESAMPLES,
        cluster_unit=f"recorded completion, stratified by {stratum_name}",
        clusters=clusters,
    )
