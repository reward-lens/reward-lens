"""Unequal-cluster ANOVA ICC and its F-based interval."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Protocol

from reward_lens.instruments.soundness.intervals import _betainc


class _Row(Protocol):
    task_id: str
    reward_applied: float | None


@dataclass(frozen=True)
class EffectiveSampleSize:
    raw_n: int
    clusters: int
    mean_group_size: float
    m_0: float
    m_a: float
    icc_raw: float | None
    icc: float | None
    icc_truncated_at_zero: bool
    design_effect: float | None
    n_eff: float | None
    identifiable: bool
    reason: str = ""


def _groups(groups: list[list[float]]) -> EffectiveSampleSize:
    s = [len(x) for x in groups]
    n = sum(s)
    g = len(s)
    if not n:
        return EffectiveSampleSize(
            0, 0, 0, 0, 0, None, None, False, None, None, False, "no finite applied rewards"
        )
    ma = sum(x * x for x in s) / n
    mean = n / g
    if g < 2 or n - g <= 0:
        return EffectiveSampleSize(
            n,
            g,
            mean,
            0,
            ma,
            None,
            None,
            False,
            None,
            None,
            False,
            "ICC is unidentified without within-task degrees of freedom",
        )
    m0 = (n - sum(x * x for x in s) / n) / (g - 1)
    grand = sum(map(sum, groups)) / n
    msw = sum(sum((v - sum(x) / len(x)) ** 2 for v in x) for x in groups) / (n - g)
    msb = sum(len(x) * (sum(x) / len(x) - grand) ** 2 for x in groups) / (g - 1)
    den = msb + (m0 - 1) * msw
    raw = 0.0 if den == 0 else (msb - msw) / den
    icc = max(0.0, raw)
    deff = 1 + (ma - 1) * icc
    return EffectiveSampleSize(n, g, mean, m0, ma, raw, icc, raw < 0, deff, n / deff, True)


def effective_sample_size(rows: Iterable[_Row]) -> EffectiveSampleSize:
    by: dict[str, list[float]] = {}
    for r in rows:
        if r.reward_applied is not None and math.isfinite(float(r.reward_applied)):
            by.setdefault(str(r.task_id), []).append(float(r.reward_applied))
    return _groups(list(by.values()))


#: The name the record carries for the interval `icc_interval` returns.
ICC_INTERVAL_METHOD = "one_way_anova_f_interval_n0"


@lru_cache(maxsize=4096)
def _f_quantile(probability: float, df1: int, df2: int) -> float:
    """The F(df1, df2) quantile, through the Beta(df1/2, df2/2) law of df1 X / (df1 X + df2)."""
    a, b = df1 / 2.0, df2 / 2.0
    low, high = 0.0, 1.0
    for _ in range(64):
        middle = (low + high) / 2.0
        if _betainc(a, b, middle) < probability:
            low = middle
        else:
            high = middle
    beta = (low + high) / 2.0
    return df2 * beta / (df1 * (1.0 - beta))


def icc_interval(
    rows: Iterable[_Row], *, seed: int = 0, resamples: int = 999, level: float = 0.95
) -> list[float] | None:
    """The F-based interval for the one-way ANOVA ICC (Searle 1971), on the raw ICC scale.

    With F = MSB / MSW on (G - 1, N - G) degrees of freedom and n0 the unequal-size group size
    (N - sum n_i^2 / N) / (G - 1) (Thomas and Hultquist 1978; Donner 1986), the endpoints are
    (F_L - 1) / (F_L + n0 - 1) with F_L = F / F(1 - alpha/2) and F_U = F / F(alpha/2). The lower
    endpoint can be negative, as the raw ANOVA ICC can. It needs no resampling, so `seed` and
    `resamples` are accepted for callers that pass them and change nothing. No interval below 15
    tasks.

    What it guarantees: exact coverage for balanced groups with normal task effects and normal
    within-task noise. Measured on fresh draws with task sizes uniform on 4 to 12 (R = 3,000 per
    cell, Monte Carlo SE 0.004), normal effects at ICC 0.05 and 0.25 covered 0.938 to 0.953 at 15,
    20 and 30 tasks. Where it does not: binary rewards whose task success rates are Beta with mean
    0.3 and ICC 0.2 covered 0.921 to 0.933 at the same task counts, with misses on both sides, so
    on 0/1 rewards read it as roughly a 92% interval. The task-cluster percentile bootstrap it
    replaces covered 0.84 to 0.91 on all of these inputs, missing almost always below the truth,
    and BCa covered 0.87 to 0.93.

    The point estimate is unchanged, so `effective_sample_size` keeps the small-G downward bias of
    the ANOVA ICC, and n_eff runs a few percent large at 15 to 30 tasks (6 to 10% in an earlier
    simulation). That bias is in the estimator, not in this interval.
    """
    del seed, resamples
    if not 0.0 < level < 1.0:
        raise ValueError(f"an interval level must lie strictly between 0 and 1; got {level}")
    by: dict[str, list[float]] = {}
    for r in rows:
        if r.reward_applied is not None and math.isfinite(float(r.reward_applied)):
            by.setdefault(str(r.task_id), []).append(float(r.reward_applied))
    groups = list(by.values())
    point = _groups(groups)
    if not point.identifiable or len(groups) < 15:
        return None
    g, n, n0 = point.clusters, point.raw_n, point.m_0
    grand = sum(map(sum, groups)) / n
    msw = sum(sum((v - sum(x) / len(x)) ** 2 for v in x) for x in groups) / (n - g)
    msb = sum(len(x) * (sum(x) / len(x) - grand) ** 2 for x in groups) / (g - 1)
    if msw <= 0.0:
        return None
    ratio = msb / msw
    alpha = 1.0 - level
    f_low = ratio / _f_quantile(1.0 - alpha / 2.0, g - 1, n - g)
    f_high = ratio / _f_quantile(alpha / 2.0, g - 1, n - g)
    return [
        round((f_low - 1.0) / (f_low + n0 - 1.0), 6),
        round((f_high - 1.0) / (f_high + n0 - 1.0), 6),
    ]
