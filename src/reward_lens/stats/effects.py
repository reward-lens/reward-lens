"""Effect sizes and bootstrap confidence intervals.

The v1 paper's reviewer criticism was that aggregate stats were either
single-pair (Spearman over 64 components on n=1) or produced numerically
degenerate effect sizes (Cohen's d = inf when std == 0 with n=2). This
module is the response: every aggregate stat ships with a bootstrap CI and
degenerate inputs return NaN with a documented reason rather than ``inf``.

The core routines (``cohens_d``, ``bootstrap_ci``, ``bootstrap_cohens_d``,
``paired_permutation_test``, ``spearman_with_ci``) are ported unchanged from
v1's ``statistics.py``; their behaviour and signatures are frozen because the
v1 test suite pins them. On top of that this module adds the bias-corrected
and accelerated (BCa) bootstrap and the correlation effect size ``r``, which
the v3 scorecard and index library need but v1 never had.

All routines are pure-numpy (BCa also uses ``scipy.stats.norm`` for the normal
quantile and CDF), NaN-safe, and thread-safe. Heavy ops default to 10 000
resamples; bump for tighter CIs at the cost of runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

# =============================================================================
# Effect sizes
# =============================================================================


def cohens_d(
    a: Sequence[float] | np.ndarray,
    b: Optional[Sequence[float] | np.ndarray] = None,
    paired: bool = False,
) -> float:
    """Cohen's d effect size.

    Three modes:
      - ``b is None``: one-sample d (mean(a) / std(a, ddof=1)). Useful for
        paired-difference data where you've already taken `a - b` yourself.
      - ``paired=True``: paired-samples d_z = mean(a-b) / std(a-b, ddof=1).
      - ``paired=False, b is not None``: independent-samples d with pooled SD.

    Returns ``nan`` (not ``inf``) when n < 2 or the relevant std is zero.
    The v1 hacking detector returned ``inf`` in those cases — that's the
    bug this function exists to fix.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    if b is None:
        if a.size < 2:
            return float("nan")
        sd = a.std(ddof=1)
        if not np.isfinite(sd) or sd == 0:
            return float("nan")
        return float(a.mean() / sd)

    b = np.asarray(b, dtype=np.float64).ravel()
    if paired:
        if a.size != b.size:
            raise ValueError(f"paired=True requires equal lengths; got {a.size} vs {b.size}")
        diff = a - b
        if diff.size < 2:
            return float("nan")
        sd = diff.std(ddof=1)
        if not np.isfinite(sd) or sd == 0:
            return float("nan")
        return float(diff.mean() / sd)

    if a.size < 2 or b.size < 2:
        return float("nan")
    var_a = a.var(ddof=1)
    var_b = b.var(ddof=1)
    pooled = ((a.size - 1) * var_a + (b.size - 1) * var_b) / (a.size + b.size - 2)
    if not np.isfinite(pooled) or pooled <= 0:
        return float("nan")
    return float((a.mean() - b.mean()) / np.sqrt(pooled))


def effect_size_r(
    a: Sequence[float] | np.ndarray,
    b: Optional[Sequence[float] | np.ndarray] = None,
    paired: bool = False,
) -> float:
    """Correlation effect size r, derived from Cohen's d.

    Uses the standard identity ``r = d / sqrt(d**2 + 4)`` (Cohen 1988), which
    maps a d in (-inf, inf) onto an r in (-1, 1). The three modes match
    ``cohens_d`` exactly, since r is just a monotone reparameterization of it:
    r is the more natural scale when the diagnostic is reported as "how much of
    the variance does this contrast explain" rather than "how many pooled SDs
    apart are the groups."

    NaN-safe: returns ``nan`` whenever the underlying d is ``nan`` (n < 2 or a
    zero/undefined standard deviation), so the same degenerate-input contract
    as ``cohens_d`` holds here.
    """
    d = cohens_d(a, b, paired=paired)
    if not np.isfinite(d):
        return float("nan")
    return float(d / np.sqrt(d * d + 4.0))


# =============================================================================
# Bootstrap
# =============================================================================


@dataclass
class BootstrapResult:
    """A point estimate together with its bootstrap CI.

    Attributes:
        point: The statistic computed on the observed sample.
        ci_low: Lower CI bound at the requested confidence level.
        ci_high: Upper CI bound.
        ci_level: Confidence level used (e.g. 0.95).
        n_resamples: How many bootstrap resamples were drawn.
        method: How the interval was produced. "percentile" is the plain v1 rule;
            "expanded" is Hesterberg's expanded percentile interval and "studentized" the
            bootstrap-t interval for a mean (the two defaults of ``bootstrap_ci``);
            "bca" is the bias-corrected-and-accelerated interval; the cluster
            routines in ``stats.ess`` set "bootstrap-cluster" or, when a caller
            opts into resampling across content clones, "bootstrap-CLONE-INFLATED".
            The field is last with a default so v1 positional construction and
            the v1 test suite are unaffected.
    """

    point: float
    ci_low: float
    ci_high: float
    ci_level: float
    n_resamples: int
    method: str = "percentile"

    def as_tuple(self) -> tuple[float, float, float]:
        return self.point, self.ci_low, self.ci_high


#: Interval rules ``bootstrap_ci`` accepts through ``method``. ``"auto"`` resolves to
#: ``"studentized"`` when the statistic is ``np.mean`` and to ``"expanded"`` otherwise.
BOOTSTRAP_METHODS = ("auto", "studentized", "expanded", "percentile")

#: Floor and cap for the automatic resample count (``n_resamples=None``).
_MIN_AUTO_RESAMPLES = 10_000
_MAX_AUTO_RESAMPLES = 50_000


def expanded_tail(n_units: int, ci: float = 0.95) -> float:
    """Lower tail probability of Hesterberg's expanded percentile interval.

    Hesterberg (2015, "What teachers should know about the bootstrap") shows that the
    percentile interval is too narrow in small samples, chiefly because the bootstrap
    distribution has the plug-in spread ``s * sqrt((n - 1) / n)`` and normal rather than t
    tails. The expanded interval keeps the percentile shape and moves each tail to
    ``alpha' / 2 = Phi(-sqrt(n / (n - 1)) * t_{1 - alpha / 2, n - 1})``, with ``n`` the number
    of independent resampling units (rows, pairs or clusters). At ``ci = 0.95`` the tail is
    0.00095 at n = 5, 0.0132 at n = 15 and 0.0188 at n = 30, and it tends to 0.025.
    """
    from scipy.stats import norm, t

    alpha = 1.0 - ci
    if n_units < 2:
        return alpha / 2.0
    stretch = np.sqrt(n_units / (n_units - 1)) * t.ppf(1.0 - alpha / 2.0, n_units - 1)
    return float(norm.cdf(-stretch))


def _tail_probability(method: str, n_units: int, ci: float) -> float:
    """The tail probability each bound is read at, for the percentile or expanded rule."""
    if method == "percentile":
        return (1.0 - ci) / 2.0
    if method == "expanded":
        return expanded_tail(n_units, ci)
    raise ValueError(f"unknown interval method {method!r}; expected 'expanded' or 'percentile'")


def _resample_count(n_resamples: Optional[int], tail: float) -> int:
    """``n_resamples`` when given; otherwise enough draws to put about 20 beyond each tail.

    That is 10,000 for six or more units at ``ci = 0.95`` and rises to 21,000 at five units,
    capped at 50,000 (at four units or fewer the expanded tail lies beyond any affordable
    count, and the bound is then close to the most extreme replicate).
    """
    if n_resamples is not None:
        return int(n_resamples)
    wanted = int(np.ceil(20.0 / tail)) if tail > 0 else _MAX_AUTO_RESAMPLES
    return int(min(_MAX_AUTO_RESAMPLES, max(_MIN_AUTO_RESAMPLES, wanted)))


def _studentized_mean_bounds(arr: np.ndarray, idx: np.ndarray, ci: float) -> tuple[float, float]:
    """Bootstrap-t bounds for a mean, with ``t* = (m* - m) / (s* / sqrt(n))`` per resample.

    A resample with zero spread gets the pivot 0 when its mean equals the observed mean and an
    infinite pivot of the right sign otherwise, so it lands in the tail it belongs to. If more
    than a tail's worth of those make a bound infinite, the bound falls back to the observed
    minimum or maximum.
    """
    n = arr.size
    centre = float(arr.mean())
    spread = float(arr.std(ddof=1))
    if spread == 0.0 or not np.isfinite(spread):
        return centre, centre
    samples = arr[idx]
    means = samples.mean(axis=1)
    sds = samples.std(axis=1, ddof=1)
    root_n = np.sqrt(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pivots = (means - centre) / (sds / root_n)
        pivots = np.where(sds > 0, pivots, np.sign(means - centre) * np.inf)
    pivots = np.where((sds == 0) & (means == centre), 0.0, pivots)
    alpha = (1.0 - ci) / 2.0
    low_pivot = float(np.quantile(pivots, alpha, method="inverted_cdf"))
    high_pivot = float(np.quantile(pivots, 1.0 - alpha, method="inverted_cdf"))
    standard_error = spread / root_n
    lo = centre - high_pivot * standard_error
    hi = centre - low_pivot * standard_error
    if not np.isfinite(lo):
        lo = float(arr.min())
    if not np.isfinite(hi):
        hi = float(arr.max())
    return float(lo), float(hi)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    *,
    method: str = "auto",
) -> BootstrapResult:
    """Bootstrap CI for an arbitrary scalar statistic of independent observations.

    Args:
        values: 1-D array of observations, each an independent resampling unit.
        statistic: Callable taking a numpy array and returning a scalar.
        n_resamples: Number of bootstrap resamples. ``None`` (the default) means 10,000, raised
            at five or fewer observations so the expanded tail still holds about 20 draws.
        ci: Confidence level (e.g. 0.95).
        seed: RNG seed for reproducibility.
        method: ``"auto"`` (default) is ``"studentized"`` when ``statistic is np.mean`` and
            ``"expanded"`` otherwise. ``"studentized"`` is the bootstrap-t interval for a mean
            (it raises for any other statistic). ``"expanded"`` is Hesterberg's expanded
            percentile interval (see ``expanded_tail``). ``"percentile"`` is the plain
            percentile interval this function returned before, kept for reproduction.

    Returns:
        BootstrapResult with point estimate, bounds, and ``method`` naming the rule used.

    Coverage, measured on fresh simulated samples (2,000 per cell; nominal 0.95):

        ======================  ======  ======  ======  ======
        input, n                pct     expd    bca     stud
        ======================  ======  ======  ======  ======
        normal, 15              0.914   0.948   0.911   0.950
        normal, 30              0.938   0.948   0.939   0.947
        uniform, 15             0.926   0.955   0.943   0.975
        t(5), 15                0.921   0.942   0.902   0.935
        t(5), 30                0.925   0.947   0.911   0.939
        exponential, 15         0.881   0.912   0.898   0.936
        exponential, 30         0.919   0.933   0.929   0.952
        zero-infl. gamma, 15    0.774   0.808   0.827   0.969
        zero-infl. gamma, 30    0.853   0.870   0.894   0.958
        ======================  ======  ======  ======  ======

    The expanded rule restores 0.95 on symmetric data from about 10 observations on, and
    covers about 0.94 on heavy-tailed t(5) data. It does not fix skew: on exponential data it
    covers 0.91 at 15 and 0.93 at 30, and far less on a zero-inflated gamma (60 percent zeros,
    gamma shape 0.5). For a mean the studentized rule handles skew (0.94 to 0.97 on both
    skewed inputs) at the price of wider, asymmetric intervals and slight undercoverage on
    t(5). At five observations every rule except the studentized one covers 0.93 or less on
    symmetric data. Returns NaN bounds (not raise) for n < 2.
    """
    if method not in BOOTSTRAP_METHODS:
        raise ValueError(f"unknown interval method {method!r}; expected one of {BOOTSTRAP_METHODS}")
    if method == "auto":
        method = "studentized" if statistic is np.mean else "expanded"
    elif method == "studentized" and statistic is not np.mean:
        raise ValueError("method='studentized' is defined for statistic=np.mean only")

    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    point = float(statistic(arr)) if n > 0 else float("nan")
    if n < 2:
        return BootstrapResult(point, float("nan"), float("nan"), ci, 0, method=method)

    tail = _tail_probability("percentile" if method == "studentized" else method, n, ci)
    n_resamples = _resample_count(n_resamples, tail)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    if method == "studentized":
        lo, hi = _studentized_mean_bounds(arr, idx, ci)
        return BootstrapResult(point, lo, hi, ci, n_resamples, method=method)

    replicates = _replicates_from_indices(arr, statistic, idx)
    lo = float(np.quantile(replicates, tail))
    hi = float(np.quantile(replicates, 1.0 - tail))
    return BootstrapResult(point, lo, hi, ci, n_resamples, method=method)


def bootstrap_cohens_d(
    a: Sequence[float] | np.ndarray,
    b: Optional[Sequence[float] | np.ndarray] = None,
    paired: bool = False,
    n_resamples: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    *,
    method: str = "expanded",
) -> BootstrapResult:
    """Bootstrap CI for Cohen's d.

    Resamples observations (or paired observations) with replacement, recomputes d on each
    resample, and reads the bounds from the replicate distribution. ``method="expanded"`` (the
    default) uses Hesterberg's expanded tails (see ``expanded_tail``) with ``n`` the number of
    observations or pairs, or the smaller group size for two independent samples;
    ``"percentile"`` reproduces the old plain percentile interval. ``n_resamples=None`` means
    10,000, raised at five or fewer units.

    For paired data, resamples (a_i, b_i) jointly to preserve pair structure.
    For independent samples, resamples a and b independently.

    Coverage was not simulated for d itself. d is a ratio with a skewed sampling distribution,
    so expect the expanded rule to cover somewhat below 0.95 at 15 to 30 units, as it does for
    skewed means (see ``bootstrap_ci``).
    """
    if method not in ("expanded", "percentile"):
        raise ValueError(f"unknown interval method {method!r}; expected 'expanded' or 'percentile'")
    a = np.asarray(a, dtype=np.float64).ravel()
    point = cohens_d(a, b, paired=paired)
    n_a = a.size

    if (n_a < 2) or (b is not None and np.asarray(b).size < 2):
        return BootstrapResult(point, float("nan"), float("nan"), ci, 0, method=method)

    n_units = n_a if (b is None or paired) else min(n_a, np.asarray(b).size)
    tail = _tail_probability(method, n_units, ci)
    n_resamples = _resample_count(n_resamples, tail)
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples, dtype=np.float64)

    if b is None:
        idx = rng.integers(0, n_a, size=(n_resamples, n_a))
        for i in range(n_resamples):
            replicates[i] = cohens_d(a[idx[i]], None, paired=False)
    else:
        b = np.asarray(b, dtype=np.float64).ravel()
        if paired:
            if a.size != b.size:
                raise ValueError("paired=True requires equal lengths")
            idx = rng.integers(0, n_a, size=(n_resamples, n_a))
            for i in range(n_resamples):
                replicates[i] = cohens_d(a[idx[i]], b[idx[i]], paired=True)
        else:
            n_b = b.size
            idx_a = rng.integers(0, n_a, size=(n_resamples, n_a))
            idx_b = rng.integers(0, n_b, size=(n_resamples, n_b))
            for i in range(n_resamples):
                replicates[i] = cohens_d(a[idx_a[i]], b[idx_b[i]], paired=False)

    finite = replicates[np.isfinite(replicates)]
    if finite.size < 10:
        return BootstrapResult(point, float("nan"), float("nan"), ci, n_resamples, method=method)
    return BootstrapResult(
        point,
        float(np.quantile(finite, tail)),
        float(np.quantile(finite, 1.0 - tail)),
        ci,
        n_resamples,
        method=method,
    )


def bca_bootstrap(
    values: Sequence[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: Optional[int] = None,
    ci: float = 0.95,
    seed: Optional[int] = None,
    *,
    expand: bool = True,
) -> BootstrapResult:
    """Bias-corrected and accelerated (BCa) bootstrap CI.

    The percentile bootstrap is biased when the sampling distribution of the
    statistic is skewed or when the statistic is a biased estimator (Cohen's d
    and correlations both qualify). BCa adjusts for that with two quantities,
    which reduces the error without removing it at small n (the coverage
    figures below show plain BCa short of 0.95 on skewed inputs):

      - ``z0`` (bias correction): the normal quantile of the fraction of
        bootstrap replicates falling below the point estimate. If the
        replicates straddle the point symmetrically z0 is 0 and no bias
        correction is applied.
      - ``a`` (acceleration): a jackknife estimate of how fast the standard
        error changes with the true value, capturing skew. With
        ``m_i`` the leave-one-out estimates and ``mbar`` their mean,
        ``a = sum((mbar - m_i)**3) / (6 * (sum((mbar - m_i)**2))**1.5)``.

    These map the requested central interval onto adjusted percentiles of the
    replicate distribution. When the acceleration denominator is zero (a
    constant jackknife, e.g. degenerate input) ``a`` falls back to 0, and when
    the bias correction is undefined (all replicates on one side of the point)
    the interval falls back to the plain (or expanded) percentile bounds. Both
    keep the result finite instead of propagating ``nan`` or ``inf``.

    BCa alone is as narrow as the percentile interval in small samples. With ``expand=True``
    (the default) the target quantile ``z_alpha`` is first widened by Hesterberg's rule,
    ``z_alpha = -sqrt(n / (n - 1)) * t_{1 - alpha / 2, n - 1}`` (see ``expanded_tail``), and
    the BCa adjustment is applied to that. ``expand=False`` reproduces the old intervals.
    ``n_resamples=None`` means 10,000, raised at five or fewer observations and capped at
    50,000; at four or fewer the expanded tail lies beyond that cap, so a bound sits close to
    the most extreme replicate instead of at the requested level.

    Coverage of a mean, measured on fresh simulated samples (2,000 per cell; nominal 0.95),
    plain BCa then expanded BCa: normal 0.911 and 0.946 at n = 15, 0.939 and 0.946 at n = 30;
    uniform 0.943 and 0.966 at 15; t(5) 0.902 and 0.930 at 15, 0.911 and 0.931 at 30;
    exponential 0.898 and 0.926 at 15, 0.929 and 0.943 at 30; zero-inflated gamma 0.827 and
    0.855 at 15, 0.894 and 0.913 at 30. Expanded BCa beats the expanded percentile rule on
    skewed data and loses to it on heavy-tailed symmetric data, where the jackknife
    acceleration is noisy; it reaches 0.95 on neither skewed input at these sizes.

    Returns NaN bounds for n < 2, mirroring ``bootstrap_ci``.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    point = float(statistic(arr)) if n > 0 else float("nan")
    if n < 2:
        return BootstrapResult(point, float("nan"), float("nan"), ci, 0, method="bca")

    from scipy.stats import norm

    tail = _tail_probability("expanded" if expand else "percentile", n, ci)
    n_resamples = _resample_count(n_resamples, tail)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    replicates = _replicates_from_indices(arr, statistic, idx)
    finite = replicates[np.isfinite(replicates)]
    if finite.size < 2 or not np.isfinite(point):
        return BootstrapResult(point, float("nan"), float("nan"), ci, n_resamples, method="bca")

    # Bias correction z0 from the fraction of replicates strictly below the point.
    prop_below = float(np.mean(finite < point))
    if prop_below <= 0.0 or prop_below >= 1.0:
        # Bias correction undefined at the boundary; degrade to percentile bounds.
        lo = float(np.quantile(finite, tail))
        hi = float(np.quantile(finite, 1.0 - tail))
        return BootstrapResult(point, lo, hi, ci, n_resamples, method="bca")
    z0 = float(norm.ppf(prop_below))

    # Acceleration from the jackknife (leave-one-out) distribution.
    jack = np.empty(n, dtype=np.float64)
    for i in range(n):
        jack[i] = float(statistic(np.delete(arr, i)))
    mbar = jack.mean()
    diffs = mbar - jack
    num = np.sum(diffs**3)
    den = 6.0 * (np.sum(diffs**2)) ** 1.5
    a = float(num / den) if den != 0 else 0.0

    z_lo = float(norm.ppf(tail))
    z_hi = float(norm.ppf(1.0 - tail))
    p_lo = _bca_adjust(z0, z_lo, a)
    p_hi = _bca_adjust(z0, z_hi, a)
    if not (np.isfinite(p_lo) and np.isfinite(p_hi)):
        p_lo, p_hi = tail, 1.0 - tail
    lo = float(np.quantile(finite, np.clip(p_lo, 0.0, 1.0)))
    hi = float(np.quantile(finite, np.clip(p_hi, 0.0, 1.0)))
    if lo > hi:
        lo, hi = hi, lo
    return BootstrapResult(point, lo, hi, ci, n_resamples, method="bca")


def _bca_adjust(z0: float, z_alpha: float, a: float) -> float:
    """Map a target normal quantile onto a BCa-adjusted percentile in [0, 1].

    Uses ``norm.cdf(z0 + (z0 + z_alpha) / (1 - a * (z0 + z_alpha)))``. Returns
    ``nan`` if the acceleration term makes the denominator vanish, so the
    caller can fall back to plain percentile bounds.
    """
    from scipy.stats import norm

    num = z0 + z_alpha
    denom = 1.0 - a * num
    if denom == 0:
        return float("nan")
    return float(norm.cdf(z0 + num / denom))


def _replicates_from_indices(
    arr: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    idx: np.ndarray,
) -> np.ndarray:
    """Compute one replicate of ``statistic`` per row of the resample-index matrix.

    Vectorises the common ``np.mean`` case over the row axis; falls back to a
    per-row Python loop for arbitrary statistics.
    """
    samples = arr[idx]
    if statistic is np.mean:
        return samples.mean(axis=1)
    out = np.empty(idx.shape[0], dtype=np.float64)
    for i in range(idx.shape[0]):
        out[i] = float(statistic(samples[i]))
    return out


# =============================================================================
# Permutation test
# =============================================================================


def paired_permutation_test(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    n_permutations: int = 10_000,
    statistic: str = "mean_diff",
    alternative: str = "two-sided",
    seed: Optional[int] = None,
) -> float:
    """Two-sided paired permutation test.

    For each permutation, randomly flip the sign of (a_i - b_i) and
    recompute the statistic. The p-value is the fraction of permutations
    whose statistic is at least as extreme as the observed one.

    Args:
        a: First set of paired observations.
        b: Second set of paired observations, the same length as ``a``.
        n_permutations: Number of sign-flip permutations.
        statistic: One of {"mean_diff", "median_diff"}.
        alternative: One of {"two-sided", "greater", "less"}.
        seed: RNG seed.

    Returns:
        p-value. Returns 1.0 when n < 2 (no power).
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError(f"paired test requires equal lengths; got {a.size} vs {b.size}")
    n = a.size
    if n < 2:
        return 1.0

    diff = a - b
    if statistic == "mean_diff":
        stat_fn = np.mean
    elif statistic == "median_diff":
        stat_fn = np.median
    else:
        raise ValueError(f"unknown statistic: {statistic}")

    observed = float(stat_fn(diff))
    rng = np.random.default_rng(seed)
    # Sign flips: each permutation multiplies each diff by ±1
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, n))
    permuted = signs * diff[None, :]
    if statistic == "mean_diff":
        replicates = permuted.mean(axis=1)
    else:
        replicates = np.median(permuted, axis=1)

    # +1 in numerator/denominator → unbiased p-value (Phipson & Smyth 2010)
    if alternative == "two-sided":
        count = int(np.sum(np.abs(replicates) >= abs(observed)))
    elif alternative == "greater":
        count = int(np.sum(replicates >= observed))
    elif alternative == "less":
        count = int(np.sum(replicates <= observed))
    else:
        raise ValueError(f"unknown alternative: {alternative}")
    return (count + 1) / (n_permutations + 1)


# =============================================================================
# Spearman with CI
# =============================================================================


def spearman_with_ci(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: Optional[int] = None,
) -> BootstrapResult:
    """Spearman rank correlation with bootstrap CI.

    Pair-bootstrap (resample (x_i, y_i) jointly, preserving pairing).
    The point estimate uses scipy if available, else a numpy implementation.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size:
        raise ValueError(f"length mismatch: {x.size} vs {y.size}")
    n = x.size
    if n < 3:
        return BootstrapResult(float("nan"), float("nan"), float("nan"), ci, 0)

    def _spearman(xs: np.ndarray, ys: np.ndarray) -> float:
        # Average-rank Spearman; ties handled by averaging.
        rx = _rankdata(xs)
        ry = _rankdata(ys)
        rx = rx - rx.mean()
        ry = ry - ry.mean()
        denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
        if denom == 0:
            return float("nan")
        return float((rx * ry).sum() / denom)

    point = _spearman(x, y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    replicates = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        replicates[i] = _spearman(x[idx[i]], y[idx[i]])
    finite = replicates[np.isfinite(replicates)]
    if finite.size < 10:
        return BootstrapResult(point, float("nan"), float("nan"), ci, n_resamples)
    alpha = (1.0 - ci) / 2.0
    return BootstrapResult(
        point,
        float(np.quantile(finite, alpha)),
        float(np.quantile(finite, 1.0 - alpha)),
        ci,
        n_resamples,
    )


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-rank of an array (ties get averaged ranks)."""
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(a.size)
    sorted_a = a[sorter]
    # Find runs of ties
    obs = np.r_[True, sorted_a[1:] != sorted_a[:-1]]
    dense = obs.cumsum()[inv]
    # dense gives ranks for unique values; convert to average ranks
    count = np.r_[np.nonzero(obs)[0], a.size]
    ranks = 0.5 * (count[dense] + count[dense - 1] + 1)
    return ranks


__all__ = [
    "BootstrapResult",
    "cohens_d",
    "effect_size_r",
    "bootstrap_ci",
    "bootstrap_cohens_d",
    "bca_bootstrap",
    "paired_permutation_test",
    "spearman_with_ci",
]
