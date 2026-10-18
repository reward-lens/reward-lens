"""Task bootstrap and actual Rademacher wild-cluster bootstrap-t intervals.

Below 40 tasks both functions use the Rademacher wild cluster bootstrap-t; from 40 tasks, the percentile
task bootstrap. The wild interval covered 0.905 to 0.946 on weighted task ratios and 0.888 to 0.925 on
skewed task means at 15 to 39 tasks. It does not reach nominal coverage on sparse 0/1 task values: about
0.80 at 15 tasks (Bernoulli(0.1)). A studentized task-cluster bootstrap measured 0.94 to 0.96 on the
smooth inputs and was dropped because it covered 0.45 on that sparse case.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence

from reward_lens import contracts

LEVEL = 0.95
RESAMPLES = 999


def _quantile_positions(level: float, b: int) -> tuple[int, int]:
    """Order-statistic positions of the two-sided ``level`` interval in ``b`` sorted draws."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"an interval level must lie strictly between 0 and 1; got {level}")
    tail = 0.5 * (1.0 - level)
    return int(tail * (b - 1)), int((1.0 - tail) * (b - 1))


def uncertainty_for_weighted_tasks(
    values: Sequence[float],
    weights: Sequence[float],
    *,
    seed: int = 0,
    level: float = LEVEL,
    resamples: int = RESAMPLES,
) -> contracts.Uncertainty:
    """Same task-cluster ratio estimand in point, wild-t interval, and bootstrap draws."""
    pairs = [(float(v), float(w)) for v, w in zip(values, weights) if w > 0]
    g = len(pairs)
    if g < 15:
        return contracts.Uncertainty(
            method="no_interval_below_15_clusters",
            level=level,
            reason="fewer than 15 independent task clusters; rule 7.11(9) forbids an interval",
            clusters=g,
            cluster_unit="task",
        )
    point = sum(v * w for v, w in pairs) / sum(w for _, w in pairs)
    rng = random.Random(seed)
    b = max(999, resamples)

    def stat(ps):
        return sum(v * w for v, w in ps) / sum(w for _, w in ps)

    if g < 40:
        residual = [w * (v - point) for v, w in pairs]
        denom = sum(w for _, w in pairs)
        se = math.sqrt(sum(x * x for x in residual) / (g * (g - 1))) / (denom / g)
        ts = []
        for _ in range(b):
            signed = [x * (1 if rng.randrange(2) else -1) for x in residual]
            shift = sum(signed) / denom
            se_star = math.sqrt(sum((x - sum(signed) / g) ** 2 for x in signed) / (g * (g - 1))) / (
                denom / g
            )
            ts.append(shift / se_star if se_star else 0.0)
        ts.sort()
        i_lo, i_hi = _quantile_positions(level, b)
        lo, hi = ts[i_lo], ts[i_hi]
        return contracts.Uncertainty(
            method="wild_cluster_bootstrap",
            level=level,
            interval=[round(point - hi * se, 6), round(point - lo * se, 6)],
            resamples=b,
            cluster_unit="task",
            clusters=g,
            reason="Rademacher wild cluster bootstrap-t for the group-weighted task ratio",
        )
    i_lo, i_hi = _quantile_positions(level, b)
    d = sorted(stat([pairs[rng.randrange(g)] for _ in range(g)]) for _ in range(b))
    return contracts.Uncertainty(
        method="cluster_bootstrap",
        level=level,
        interval=[round(d[i_lo], 6), round(d[i_hi], 6)],
        resamples=b,
        cluster_unit="task",
        clusters=g,
        reason="pairs bootstrap recomputing the group-weighted task ratio",
    )


def uncertainty_for_tasks(
    tasks: Sequence[float],
    statistic: Callable[[Sequence[float]], float],
    *,
    seed: int = 0,
    level: float = LEVEL,
    resamples: int = RESAMPLES,
) -> contracts.Uncertainty:
    """Interval for `statistic` over independent task values; no interval below 15 tasks.

    From 15 to 39 tasks it is the Rademacher wild cluster bootstrap-t around the point estimate; from 40
    tasks, the percentile task bootstrap. Stated limit: on sparse 0/1 task values the wild interval
    covers about 0.80 at 15 tasks (Bernoulli(0.1)), below the nominal level. The regression test
    `tests/instruments/test_signal_sparse_coverage.py` holds that floor at 0.70.
    """
    x = [float(v) for v in tasks if math.isfinite(float(v))]
    g = len(x)
    if g < 15:
        return contracts.Uncertainty(
            method="no_interval_below_15_clusters",
            level=level,
            reason="fewer than 15 independent task clusters; rule 7.11(9) forbids an interval",
            clusters=g,
            cluster_unit="task",
        )
    point = float(statistic(x))
    rng = random.Random(seed)
    b = max(999, resamples)
    if g < 40:
        r = [v - point for v in x]
        se = math.sqrt(sum(v * v for v in r) / (g * (g - 1)))
        ts = []
        for _ in range(b):
            signed = [v * (1 if rng.randrange(2) else -1) for v in r]
            star = sum(signed) / g
            se_star = math.sqrt(sum((v - star) ** 2 for v in signed) / (g * (g - 1)))
            ts.append(star / se_star if se_star else 0.0)
        ts.sort()
        i_lo, i_hi = _quantile_positions(level, b)
        lo, hi = ts[i_lo], ts[i_hi]
        return contracts.Uncertainty(
            method="wild_cluster_bootstrap",
            level=level,
            interval=[round(point - hi * se, 6), round(point - lo * se, 6)],
            resamples=b,
            cluster_unit="task",
            clusters=g,
            reason="Rademacher wild cluster bootstrap-t: replicate studentising task-cluster standard errors",
        )
    i_lo, i_hi = _quantile_positions(level, b)
    d = sorted(float(statistic([x[rng.randrange(g)] for _ in range(g)])) for _ in range(b))
    return contracts.Uncertainty(
        method="cluster_bootstrap",
        level=level,
        interval=[round(d[i_lo], 6), round(d[i_hi], 6)],
        resamples=b,
        cluster_unit="task",
        clusters=g,
        reason="pairs bootstrap resampling complete tasks",
    )
