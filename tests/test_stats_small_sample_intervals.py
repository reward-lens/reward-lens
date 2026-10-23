"""Coverage of the bootstrap intervals at 15 and 30 independent units.

Every input here is fresh: normal, uniform, t(5), exponential(1), and a zero-inflated gamma
(zero with probability 0.6, otherwise gamma with shape 0.5 and scale 2, mean 0.4). Each test
draws R independent datasets with a fixed seed, builds one interval per dataset, and counts how
often the interval holds the true value.

Symmetric inputs (normal, uniform) must reach 0.95 - 2.576 * sqrt(0.95 * 0.05 / R), the 99
percent Monte Carlo floor for a true 0.95. Heavy-tailed and skewed inputs fall short of 0.95
at these sizes, so their tests assert the coverage measured here, loosened by 0.01; each bound
is written beside its cell in ``MEASURED`` together with the value it was measured at.
"""

from __future__ import annotations

import math
import zlib

import numpy as np
import pytest
from scipy.stats import t as student_t

from reward_lens.instruments.reward_statistics import _statistics as completion
from reward_lens.stats.effects import (
    bca_bootstrap,
    bootstrap_ci,
    expanded_tail,
)
from reward_lens.stats.ess import cluster_bootstrap

# ----------------------------------------------------------------------------- inputs

TRUTH = {"normal": 0.0, "uniform": 0.5, "t5": 0.0, "exponential": 1.0, "zigamma": 0.4}


def draw(name: str, rng: np.random.Generator, n: int) -> np.ndarray:
    if name == "normal":
        return rng.normal(0.0, 1.0, n)
    if name == "uniform":
        return rng.uniform(0.0, 1.0, n)
    if name == "t5":
        return rng.standard_t(5, n)
    if name == "exponential":
        return rng.exponential(1.0, n)
    if name == "zigamma":
        return np.where(rng.random(n) < 0.6, 0.0, rng.gamma(0.5, 2.0, n))
    raise ValueError(name)


def seed_for(*parts: object) -> int:
    return zlib.crc32(repr(parts).encode())


def floor_for_symmetric(reps: int) -> float:
    return 0.95 - 2.576 * math.sqrt(0.95 * 0.05 / reps)


CLUSTER_TRUTH = {"uniform": 0.0, "exponential": 1.0}


def draw_clustered(effect: str, rng: np.random.Generator, clusters: int):
    """Clusters of 1 to 6 rows: a cluster effect plus uniform(-0.5, 0.5) row noise."""
    sizes = rng.integers(1, 7, size=clusters)
    if effect == "uniform":
        effects = rng.uniform(-1.0, 1.0, clusters)
    else:
        effects = rng.exponential(1.0, clusters)
    labels = np.repeat(np.arange(clusters), sizes)
    values = np.repeat(effects, sizes) + rng.uniform(-0.5, 0.5, labels.size)
    return values, labels


def _bootstrap_ci(method: str):
    def interval(x: np.ndarray, r: int) -> tuple[float, float]:
        res = bootstrap_ci(x, n_resamples=2000, seed=r, method=method)
        return res.ci_low, res.ci_high

    return interval


def _bca(x: np.ndarray, r: int) -> tuple[float, float]:
    res = bca_bootstrap(x, n_resamples=2000, seed=r)
    return res.ci_low, res.ci_high


def _cluster(data, r: int) -> tuple[float, float]:
    values, labels = data
    res = cluster_bootstrap(values, labels, n_resamples=2000, seed=r)
    return res.ci_low, res.ci_high


def _completion(x: np.ndarray, r: int) -> tuple[float, float]:
    population = [float(v) for v in x]
    result = completion.completion_bootstrap(population, lambda s: sum(s) / len(s))
    return result.interval[0], result.interval[1]


INTERVALS = {
    ("bootstrap_ci", "auto"): _bootstrap_ci("auto"),
    ("bootstrap_ci", "expanded"): _bootstrap_ci("expanded"),
    ("bca_bootstrap", "expanded"): _bca,
    ("cluster_bootstrap", "expanded"): _cluster,
    ("completion_bootstrap", "auto"): _completion,
}


def coverage(function: str, method: str, name: str, n: int, reps: int) -> float:
    rng = np.random.default_rng(seed_for(function, method, name, n))
    interval = INTERVALS[(function, method)]
    if function == "cluster_bootstrap":
        truth = CLUSTER_TRUTH[name]
        sample = lambda: draw_clustered(name, rng, n)  # noqa: E731
    else:
        truth = TRUTH[name]
        sample = lambda: draw(name, rng, n)  # noqa: E731
    hits = 0
    for r in range(reps):
        low, high = interval(sample(), r)
        hits += low <= truth <= high
    return hits / reps


SYMMETRIC = {"normal", "uniform"}

#: (function, method, input, n, R). For a cluster cell the input names the cluster effect and
#: n the number of clusters. "auto" is studentized here, because every statistic is a mean.
CELLS = [
    *[
        ("bootstrap_ci", m, d, n, 1000)
        for m in ("auto", "expanded")
        for d in ("normal", "uniform")
        for n in (15, 30)
    ],
    *[
        ("bootstrap_ci", m, d, n, 600)
        for m in ("auto", "expanded")
        for d in ("t5", "exponential", "zigamma")
        for n in (15, 30)
    ],
    *[("bca_bootstrap", "expanded", "normal", n, 1000) for n in (15, 30)],
    *[("bca_bootstrap", "expanded", "exponential", n, 600) for n in (15, 30)],
    *[
        ("cluster_bootstrap", "expanded", d, n, 1000)
        for d in ("uniform", "exponential")
        for n in (15, 30)
    ],
    # The completion bootstrap is pure Python and slow, so it is checked at its 15-cluster floor;
    # its studentized rule is the one the bootstrap_ci "auto" cells check at n = 30.
    ("completion_bootstrap", "auto", "uniform", 15, 400),
    ("completion_bootstrap", "auto", "zigamma", 15, 400),
]

#: Measured coverage of each non-symmetric cell at the seed and R above, and the floor its test
#: asserts (measured minus 0.01). Filled from a run of ``coverage`` on each cell.
MEASURED: dict[tuple[str, str, str, int], tuple[float, float]] = {
    # bootstrap_ci, studentized: holds 0.95 on both skewed inputs, a little short on t(5).
    ("bootstrap_ci", "auto", "t5", 15): (0.9333, 0.923),
    ("bootstrap_ci", "auto", "t5", 30): (0.9450, 0.935),
    ("bootstrap_ci", "auto", "exponential", 15): (0.9467, 0.936),
    ("bootstrap_ci", "auto", "exponential", 30): (0.9617, 0.951),
    ("bootstrap_ci", "auto", "zigamma", 15): (0.9667, 0.956),
    ("bootstrap_ci", "auto", "zigamma", 30): (0.9617, 0.951),
    # bootstrap_ci, expanded: short on t(5) and exponential, far short on the zero-inflated gamma.
    ("bootstrap_ci", "expanded", "t5", 15): (0.9300, 0.920),
    ("bootstrap_ci", "expanded", "t5", 30): (0.9317, 0.921),
    ("bootstrap_ci", "expanded", "exponential", 15): (0.9133, 0.903),
    ("bootstrap_ci", "expanded", "exponential", 30): (0.9300, 0.920),
    ("bootstrap_ci", "expanded", "zigamma", 15): (0.8383, 0.828),
    ("bootstrap_ci", "expanded", "zigamma", 30): (0.8767, 0.866),
    # bca_bootstrap with the expanded z_alpha.
    ("bca_bootstrap", "expanded", "exponential", 15): (0.9350, 0.925),
    ("bca_bootstrap", "expanded", "exponential", 30): (0.9283, 0.918),
    # cluster_bootstrap, pooled row mean, exponential cluster effects.
    ("cluster_bootstrap", "expanded", "exponential", 15): (0.9270, 0.917),
    ("cluster_bootstrap", "expanded", "exponential", 30): (0.9280, 0.918),
    # completion_bootstrap on a per-completion mean (studentized by detection).
    ("completion_bootstrap", "auto", "zigamma", 15): (0.9500, 0.940),
}


def _is_symmetric(function: str, name: str) -> bool:
    return name in SYMMETRIC


@pytest.mark.parametrize("cell", CELLS, ids=lambda c: "-".join(str(p) for p in c[:4]))
def test_coverage_at_15_and_30_units(cell) -> None:
    function, method, name, n, reps = cell
    observed = coverage(function, method, name, n, reps)
    if _is_symmetric(function, name):
        assert observed >= floor_for_symmetric(reps), (cell, observed)
    else:
        measured, floor = MEASURED[(function, method, name, n)]
        assert observed >= floor, (cell, observed, measured)


# ----------------------------------------------------------------------------- exact pieces


def test_pure_python_t_quantile_matches_scipy() -> None:
    for df in range(1, 61):
        for p in (0.6, 0.9, 0.975, 0.995, 0.025):
            assert completion.student_t_ppf(p, df) == pytest.approx(student_t.ppf(p, df), abs=1e-9)


def test_expanded_tail_agrees_across_modules_and_tends_to_alpha() -> None:
    for n in (2, 5, 15, 30, 100):
        assert completion.expanded_tail(n) == pytest.approx(expanded_tail(n), rel=1e-9, abs=1e-15)
    assert expanded_tail(15) == pytest.approx(0.01321, abs=1e-5)
    assert expanded_tail(30) == pytest.approx(0.01875, abs=1e-5)
    assert expanded_tail(5) == pytest.approx(0.00095, abs=1e-5)
    assert 0.024 < expanded_tail(2000) < 0.025


def test_percentile_method_reproduces_the_old_bootstrap_ci() -> None:
    x = np.random.default_rng(7).exponential(size=20)
    rng = np.random.default_rng(11)
    replicates = x[rng.integers(0, 20, size=(3000, 20))].mean(axis=1)
    old = bootstrap_ci(x, n_resamples=3000, seed=11, method="percentile")
    assert old.method == "percentile"
    assert old.ci_low == pytest.approx(np.quantile(replicates, 0.025), rel=1e-12)
    assert old.ci_high == pytest.approx(np.quantile(replicates, 0.975), rel=1e-12)


def test_defaults_pick_studentized_for_the_mean_and_expanded_otherwise() -> None:
    x = np.random.default_rng(3).exponential(size=15)
    assert bootstrap_ci(x, n_resamples=2000, seed=0).method == "studentized"
    median = bootstrap_ci(x, statistic=np.median, n_resamples=500, seed=0)
    assert median.method == "expanded"
    with pytest.raises(ValueError):
        bootstrap_ci(x, statistic=np.median, method="studentized")
    expd = bootstrap_ci(x, n_resamples=2000, seed=0, method="expanded")
    pct = bootstrap_ci(x, n_resamples=2000, seed=0, method="percentile")
    assert expd.ci_low < pct.ci_low and expd.ci_high > pct.ci_high


def test_default_resample_count_rises_where_the_expanded_tail_is_thin() -> None:
    x = np.random.default_rng(5).normal(size=5)
    res = bootstrap_ci(x, seed=0, method="expanded")
    assert res.n_resamples >= 20 / expanded_tail(5) - 1
    assert bootstrap_ci(np.arange(30.0), seed=0, method="expanded").n_resamples == 10_000


def test_cluster_mean_fast_path_matches_the_general_loop() -> None:
    rng = np.random.default_rng(9)
    labels = np.repeat(np.arange(12), rng.integers(1, 5, size=12))
    values = rng.exponential(size=labels.size)
    fast = cluster_bootstrap(values, labels, seed=4, n_resamples=1500)
    slow = cluster_bootstrap(
        values, labels, statistic=lambda v: float(np.mean(v)), seed=4, n_resamples=1500
    )
    assert fast.ci_low == pytest.approx(slow.ci_low, rel=1e-12)
    assert fast.ci_high == pytest.approx(slow.ci_high, rel=1e-12)
    pct = cluster_bootstrap(values, labels, seed=4, n_resamples=1500, method="percentile")
    assert fast.method == pct.method == "bootstrap-cluster"
    assert fast.ci_low < pct.ci_low and fast.ci_high > pct.ci_high


def test_completion_bootstrap_detects_a_mean_and_keeps_the_old_rule_on_request() -> None:
    population = [float(v) for v in np.random.default_rng(2).exponential(size=20)]

    def mean(sample):
        return sum(sample) / len(sample)

    def ratio(sample):
        return sum(sample) / (1.0 + len(sample))

    auto = completion.completion_bootstrap(population, mean)
    stud = completion.completion_bootstrap(population, mean, method="studentized")
    assert auto.interval == stud.interval
    assert completion.completion_bootstrap(population, ratio).interval == (
        completion.completion_bootstrap(population, ratio, method="expanded").interval
    )
    with pytest.raises(ValueError):
        completion.completion_bootstrap(population, ratio, method="studentized")

    # "percentile" is the rule this function used before, draw for draw.
    import random

    generator = random.Random(completion.SEED)
    draws = [
        mean([population[generator.randrange(20)] for _ in range(20)])
        for _ in range(completion.RESAMPLES)
    ]
    old = [round(completion.quantile(draws, 0.025), 6), round(completion.quantile(draws, 0.975), 6)]
    assert completion.completion_bootstrap(population, mean, method="percentile").interval == old
    assert completion.completion_bootstrap(population[:14], mean).method == (
        "no_interval_below_15_clusters"
    )
