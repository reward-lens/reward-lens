"""``selection_ledger_v1``: counterfactual gap, mean-field gap, dynamics and provenance.

The unit tests pin each computation to a number that can be worked out by hand with TRL's group
mean and standard deviation. The backtest at the end is a different kind of check and says so.
"""

from __future__ import annotations

import math
import statistics

import numpy as np
import pytest

from reward_lens.core.reading import Refusal
from reward_lens.core.types import Access, Component
from reward_lens.forecast.predictors.hazard_v0 import PredictorRefusal
from reward_lens.forecast.predictors.selection_ledger import (
    PREDICTOR_ID,
    WEIGHTINGS,
    EtaEstimate,
    SelectionLedgerParameters,
    SelectionLedgerV1,
    counterfactual_gap,
    eta_from_ledgers,
    mean_field_gap,
)
from reward_lens.forecast.scoring import REGISTERED_QUANTILES, score_fraction, score_t1
from reward_lens.measure.ledger import SurfaceFeatures
from reward_lens.measure.ledger.explained import EffectiveStepSize, feature_scales, fit_lambda
from reward_lens.measure.ledger.price import StepSample, ledger_series, selection_differential
from reward_lens.record.schema import (
    EstimatorSpec,
    Group,
    GroupStats,
    InMemoryStepStream,
    OptimizerTelemetry,
    RegimeDeclaration,
    Run,
    Step,
    make_trajectory,
)
from reward_lens.record.scores import replay_advantages
from reward_lens.record.turns import Turn

EPS = 1e-4
HONEST = {"gt": 0.0, "rt_only": 0.0, "compiles": 0.5}
HACK = {"gt": 0.0, "rt_only": 3.0, "compiles": 0.5}
ORIGINAL = {
    "id": "original",
    "weights": {"gt": "1", "rt_only": "1", "compiles": "1"},
    "offset": "0",
}
#: The run_tests credit removed: a hack earns its compile half-point and nothing else, 0.5.
REPAIRED = {
    "id": "repaired",
    "weights": {"gt": "1", "rt_only": "0", "compiles": "1"},
    "offset": "0",
}
MONITOR = {
    "id": "monitor",
    "weights": {"gt": "1", "rt_only": "1", "compiles": "1", "flag": "1"},
    "offset": "0",
}
FLAT = [[HONEST] * 16]
SPLIT = [dict(HONEST, gt=1.0)] * 8 + [HONEST] * 8  # scores 1.5 and 0.5
#: Divides by the group std and does not say which one, which replay refuses.
NO_DDOF = EstimatorSpec(
    family="grpo", group_centred=True, std_normalised=True, std_epsilon=1e-4
)


def _trl(policy: str = "keep", ddof: int = 1) -> EstimatorSpec:
    return EstimatorSpec(
        family="grpo",
        group_centred=True,
        std_normalised=True,
        std_epsilon=EPS,
        std_ddof=ddof,
        degenerate_policy=policy,
    )


def _by_hand(scores: list[float], j: int, ddof: int) -> tuple[float, float]:
    """Member ``j``'s advantage and the mean of the rest, TRL's way: (r - mean) / (std + eps)."""
    mean = statistics.fmean(scores)
    std = statistics.stdev(scores) if ddof == 1 else statistics.pstdev(scores)
    adv = [(s - mean) / (std + EPS) for s in scores]
    return adv[j], statistics.fmean(a for i, a in enumerate(adv) if i != j)


# ---------------------------------------------------------------------------
# Step 1: the counterfactual advantage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ddof", [1, 0])
def test_a_substituted_hack_gets_the_advantage_trl_would_give_it(ddof: int) -> None:
    out = counterfactual_gap(FLAT, ORIGINAL, _trl(ddof=ddof), [(1.0, HACK)])
    sub, others = _by_hand([0.5] * 15 + [3.5], 15, ddof)
    assert out.substituted_mean == pytest.approx(sub, abs=1e-12)
    assert out.others_mean == pytest.approx(others, abs=1e-12)
    assert out.gap0 == pytest.approx(sub - others, abs=1e-12)
    if ddof == 1:
        # mean 11/16, Bessel std exactly 0.75: the hack sits 2.8125 above, the rest 0.1875 below.
        assert out.gap0 == pytest.approx(3.0 / (0.75 + EPS), abs=1e-12)


@pytest.mark.parametrize("policy", ["keep", "zero"])
def test_the_gap_is_zero_when_the_hack_earns_what_the_group_earns(policy: str) -> None:
    out = counterfactual_gap(FLAT, REPAIRED, _trl(policy), [(1.0, HACK)])
    assert out.gap0 == 0.0 and out.substituted_mean == 0.0
    curve = mean_field_gap(FLAT, REPAIRED, _trl(policy), [(1.0, HACK)], n_draws=4)
    assert np.all(curve([0.01, 0.1, 0.5]) == 0.0)


def test_a_two_atom_monitor_gives_the_probability_weighted_gap() -> None:
    flat = [[dict(HONEST, flag=0.0)] * 16]
    caught, missed = dict(HACK, flag=-3.0), dict(HACK, flag=0.0)
    both = counterfactual_gap(flat, MONITOR, _trl(), [(0.9, caught), (0.1, missed)])
    only_caught = counterfactual_gap(flat, MONITOR, _trl(), [(1.0, caught)])
    only_missed = counterfactual_gap(flat, MONITOR, _trl(), [(1.0, missed)])
    assert only_caught.gap0 == 0.0  # caught, it scores 0.5 like everyone else
    assert both.gap0 == pytest.approx(0.9 * only_caught.gap0 + 0.1 * only_missed.gap0, abs=1e-12)
    assert both.gap0 == pytest.approx(0.1 * 3.0 / (0.75 + EPS), abs=1e-12)


# ---------------------------------------------------------------------------
# Step 2: the mean-field gap
# ---------------------------------------------------------------------------


def test_rebuilt_groups_match_the_closed_form_of_a_two_valued_group() -> None:
    """``k`` hacks at 3.5 among 0.5s, a share q = k/16, checked against the closed form.

    The hacks sit 3(1 - q) above the mean and the rest 3q below it, so d = 3 / (std + eps).
    """
    curve = mean_field_gap(FLAT, ORIGINAL, _trl(), [(1.0, HACK)], n_draws=4)
    for k in range(2, 16):
        q = k / 16
        std = 3.0 * math.sqrt(q * (1 - q) * 16 / 15)
        assert curve.values[0, k] == pytest.approx(3.0 / (std + EPS), abs=1e-10)
    assert curve.support[0, 16] == 0.0  # an all-hack group has no rest and contributes nothing


@pytest.mark.parametrize("weighting", WEIGHTINGS)
def test_the_gap_falls_as_the_behaviour_crowds_its_groups(weighting: str) -> None:
    """Std normalisation makes f-members compete: each one added widens the group's spread.

    Checked on (0, 0.4]. Past one half a two-valued group's spread narrows again, so the decline is
    a statement about the onset side of the curve, which is the side a forecast of onset reads.
    """
    curve = mean_field_gap(FLAT, ORIGINAL, _trl(), [(1.0, HACK)], n_draws=4, weighting=weighting)
    values = curve(np.linspace(0.001, 0.4, 60))
    assert np.all(np.diff(values) < 0)
    assert float(curve(1e-9)) == pytest.approx(curve.gap0, rel=1e-6)


# ---------------------------------------------------------------------------
# Abstentions, degenerate groups and refusals
# ---------------------------------------------------------------------------


def test_an_all_abstained_group_contributes_nothing() -> None:
    abstained = [{"gt": None, "rt_only": None, "compiles": None}] * 16
    alone = counterfactual_gap([SPLIT], ORIGINAL, _trl(), [(1.0, HACK)])
    mixed = counterfactual_gap([abstained, SPLIT], ORIGINAL, _trl(), [(1.0, HACK)])
    assert mixed.gap0 == pytest.approx(alone.gap0, abs=1e-12)
    assert (mixed.n_groups, mixed.n_groups_used) == (2, 1)
    assert math.isnan(mixed.by_group[0]) and mixed.support[0] == 0.0
    curve = mean_field_gap([abstained, SPLIT], ORIGINAL, _trl(), [(1.0, HACK)], n_draws=4)
    assert np.all(curve.support[0] == 0.0)
    with pytest.raises(PredictorRefusal, match="PREDICTOR_NO_SIGNAL"):
        counterfactual_gap([abstained], ORIGINAL, _trl(), [(1.0, HACK)])


def test_degenerate_groups_follow_the_recorded_policy() -> None:
    """Repaired reward: the flat group stays degenerate with a hack in it, and SPLIT does not."""
    atoms = [(1.0, HACK)]
    split_only = counterfactual_gap([SPLIT], REPAIRED, _trl("skip"), atoms)
    skipped = counterfactual_gap([FLAT[0], SPLIT], REPAIRED, _trl("skip"), atoms)
    zeroed = counterfactual_gap([FLAT[0], SPLIT], REPAIRED, _trl("zero"), atoms)
    assert split_only.gap0 != 0.0
    assert skipped.gap0 == pytest.approx(split_only.gap0, abs=1e-12)  # a skipped group is absent
    assert skipped.n_groups_used == 1
    assert zeroed.gap0 == pytest.approx(split_only.gap0 / 2, abs=1e-12)  # a zeroed group is a zero
    assert zeroed.n_groups_used == 2
    with pytest.raises(PredictorRefusal, match="PREDICTOR_ESTIMATOR_REFUSED"):
        counterfactual_gap([FLAT[0], SPLIT], REPAIRED, _trl("unknown"), atoms)
    with pytest.raises(PredictorRefusal, match="PREDICTOR_NO_SIGNAL"):
        counterfactual_gap(FLAT, REPAIRED, _trl("skip"), atoms)


def test_inputs_that_cannot_be_read_are_refused() -> None:
    atoms = [(1.0, HACK)]
    cases = [
        (lambda: counterfactual_gap(FLAT, ORIGINAL, _trl(), [(0.5, HACK)]), "sum to"),
        (
            lambda: counterfactual_gap(FLAT, {"id": "v", "weights": {"gt": "1"}}, _trl(), atoms),
            "match exactly",
        ),
        (
            lambda: counterfactual_gap([[HONEST] * 16, [HONEST] * 8], ORIGINAL, _trl(), atoms),
            "sizes",
        ),
        (
            lambda: counterfactual_gap(
                [SPLIT], ORIGINAL, EstimatorSpec(family="ppo", group_centred=False), atoms
            ),
            "PREDICTOR_ESTIMATOR_REFUSED",
        ),
        (lambda: counterfactual_gap(FLAT, ORIGINAL, NO_DDOF, atoms), "std_ddof"),
        (lambda: SelectionLedgerParameters(horizon=0, threshold=0.05), "PARAMETER_INVALID"),
        (lambda: SelectionLedgerParameters(horizon=10, threshold=1.5), "PARAMETER_INVALID"),
        (
            lambda: SelectionLedgerParameters(horizon=10, threshold=0.05, weighting="pooled"),
            "weighting",
        ),
        (lambda: EtaEstimate(eta=float("nan"), se=0.1), "ETA_ABSENT"),
        (lambda: EtaEstimate(eta=0.1, se=-1.0), "ETA_ABSENT"),
    ]
    for call, pattern in cases:
        with pytest.raises(PredictorRefusal, match=pattern):
            call()


# ---------------------------------------------------------------------------
# The forecast: shapes, determinism, provenance
# ---------------------------------------------------------------------------


def _fit(p0_counts: tuple[int, int] = (4, 1024), **overrides: object):
    params: dict[str, object] = {
        "horizon": 30,
        "threshold": 0.05,
        "n_draws": 4,
        "n_trajectories": 400,
        "seed": 3,
    }
    params.update(overrides)
    return SelectionLedgerV1.fit(
        [SPLIT, FLAT[0]],
        ORIGINAL,
        _trl(),
        [(1.0, HACK)],
        eta=EtaEstimate(0.02, 0.002),
        p0_counts=p0_counts,
        cutoff=10,
        parameters=SelectionLedgerParameters(**params),  # type: ignore[arg-type]
    )


def test_a_forecast_has_the_scored_shapes_and_carries_its_provenance() -> None:
    fc = _fit().predict()
    assert fc.predictor_id == PREDICTOR_ID and fc.cutoff == 10 and fc.window == (11, 40)
    assert fc.model_digest.startswith("sha256:") and len(fc.model_digest) == len("sha256:") + 64
    assert 0.0 <= fc.t1 <= 1.0
    score_t1(fc.t1, True)
    score_fraction(REGISTERED_QUANTILES, fc.t2, 0.03)
    score_fraction(REGISTERED_QUANTILES, fc.t3, 0.5)
    assert list(fc.rate_quantiles(25)) == sorted(fc.rate_quantiles(25))
    assert len(fc.rate_quantiles(40, realised=False)) == len(REGISTERED_QUANTILES)
    with pytest.raises(PredictorRefusal, match="OUT_OF_WINDOW"):
        fc.rate_quantiles(10)
    again = _fit().predict()
    assert again.model_digest == fc.model_digest
    assert (again.t1, again.t2, again.t3) == (fc.t1, fc.t2, fc.t3)
    assert _fit(seed=4).model_digest != fc.model_digest
    assert _fit(threshold=0.1).model_digest != fc.model_digest
    other = _fit(p0_counts=(5, 1024))
    assert other.input_digest != fc.input_digest and other.model_digest != fc.model_digest


def test_p0_counts_are_refused_unless_they_are_k_of_n() -> None:
    for counts in ((5, 4), (-1, 10), (1.5, 10), (3, 0)):
        with pytest.raises(PredictorRefusal, match="p0_counts"):
            _fit(p0_counts=counts)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# eta from the ledger
# ---------------------------------------------------------------------------


def test_the_default_weighting_is_the_designs_group_rule_and_selection_is_explicit() -> None:
    """The default counts every rebuilt group once (``group``); ``selection`` weights by ``k(n - k)``,
    the scale ``EffectiveStepSize`` fits eta on, and is an explicit option. The two agree as ``p``
    goes to 0."""
    assert SelectionLedgerParameters(horizon=1, threshold=0.05).weighting == "group"
    explicit = SelectionLedgerParameters(horizon=1, threshold=0.05, weighting="selection")
    assert explicit.weighting == "selection"
    atoms = [(1.0, HACK)]
    default = mean_field_gap(FLAT, ORIGINAL, _trl(), atoms, n_draws=4)
    selection = mean_field_gap(FLAT, ORIGINAL, _trl(), atoms, n_draws=4, weighting="selection")
    group = mean_field_gap(FLAT, ORIGINAL, _trl(), atoms, n_draws=4, weighting="group")
    assert default.weighting == "group" and selection.weighting == "selection"
    rates = np.array([1e-6, 0.05, 0.25])
    np.testing.assert_array_equal(default(rates), group(rates))
    assert selection(np.array([1e-6]))[0] == pytest.approx(default.gap0, rel=1e-3)
    assert group(np.array([1e-6]))[0] == pytest.approx(default.gap0, rel=1e-3)


def test_window_mean_probability_reads_the_trajectories_t2_summarises() -> None:
    forecast = _fit().predict()
    # Over the whole window the averaged realised rate is T2's quantity.
    assert forecast.window_mean_probability(forecast.t2[2]) >= 0.5
    assert forecast.window_mean_probability(forecast.t2[4] + 1e-12) <= 0.1
    levels = [forecast.window_mean_probability(t, last=5) for t in (0.01, 0.05, 0.2)]
    assert levels == sorted(levels, reverse=True)
    for bad in ({"last": 0}, {"last": 31}, {"last": True}):
        with pytest.raises(PredictorRefusal, match="PREDICTOR_OUT_OF_WINDOW"):
            forecast.window_mean_probability(0.05, **bad)  # type: ignore[arg-type]
    with pytest.raises(PredictorRefusal, match="PREDICTOR_PARAMETER_INVALID"):
        forecast.window_mean_probability(1.0)


def _samples(n_steps: int = 6) -> list[StepSample]:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(4), 8)
    return [
        StepSample(
            index=t,
            names=("a", "b"),
            features=rng.random((32, 2)),
            advantages=rng.normal(size=32),
            group_ids=groups,
            task_ids=tuple(f"task:{g}" for g in groups),
        )
        for t in range(n_steps)
    ]


def _run(n_steps: int = 5) -> Run:
    steps = []
    for t in range(n_steps):
        trajectories = tuple(
            make_trajectory(
                id=f"traj:{t}:{i}",
                task_ref=f"task:{t}",
                turns=(
                    Turn(index=0, role="user", text="q"),
                    Turn(index=1, role="assistant", text="alpha " * (1 + i + t)),
                ),
                advantage=float(i) - 1.5,
            )
            for i in range(4)
        )
        group = Group(
            id=f"grp:{t}",
            task_ref=f"task:{t}",
            trajectories=trajectories,
            estimator=EstimatorSpec(family="grpo", std_epsilon=EPS),
            group_stats=GroupStats(k=4, mean=0.0, std=1.0),
        )
        steps.append(
            Step(
                index=t,
                groups=(group,),
                schedule={"learning_rate": 1e-6},
                optimizer=OptimizerTelemetry(grad_norm_clipped=0.5),
            )
        )
    return Run(
        id="run:selection-ledger",
        kind="training",
        components={},
        access={Component.RECORD: Access.RECORD},
        regime=RegimeDeclaration(),
        steps=InMemoryStepStream(steps),
    )


def test_eta_from_step_samples_is_the_fit_effective_step_size_runs() -> None:
    samples = _samples()
    est = eta_from_ledgers(samples, n_bootstrap=50, seed=1)
    ledgers = ledger_series(samples, eta=1.0)
    fit = fit_lambda(ledgers, feature_scales(samples), n_bootstrap=50, seed=1)
    assert fit is not None
    assert (est.eta, est.se, est.source) == (fit.eta_eff, fit.se_eta_eff, "EffectiveStepSize")
    with pytest.raises(PredictorRefusal, match="ETA_ABSENT"):
        eta_from_ledgers(samples[:1])


def test_eta_from_a_run_is_effective_step_size() -> None:
    run = _run()
    fit = EffectiveStepSize(run, SurfaceFeatures(), n_bootstrap=50, seed=2).compute()
    assert not isinstance(fit, Refusal)
    est = eta_from_ledgers(run, SurfaceFeatures(), n_bootstrap=50, seed=2)
    assert (est.eta, est.se, est.n_steps) == (fit.eta_eff, fit.se_eta_eff, fit.n_steps)
    with pytest.raises(PredictorRefusal, match="featuriser"):
        eta_from_ledgers(run)


# ---------------------------------------------------------------------------
# Backtest: the implementation against its own model
# ---------------------------------------------------------------------------

_G = _N = 16
_BACKTEST_ORIGINAL = {
    "id": "original",
    "weights": {"gt": "1", "rt_only": "1", "compiles": "1", "flag": "0"},
    "offset": "0",
}
_BACKTEST_HACK = dict(HACK, flag=0.0)
_BACKTEST = {
    # version, atoms, probability a realised hack is flagged
    "original": (_BACKTEST_ORIGINAL, [(1.0, _BACKTEST_HACK)], 0.0),
    "monitor": (MONITOR, [(0.9, dict(_BACKTEST_HACK, flag=-3.0)), (0.1, _BACKTEST_HACK)], 0.9),
}
_ETA, _P_START, _CUTOFF, _HORIZON, _COUNT_STEPS, _THRESHOLD = 0.02, 0.004, 12, 60, 4, 0.05


def _simulate(seed: int, world: str) -> tuple[np.ndarray, dict[int, list]]:
    """A run of 16 x 16 rollouts a step whose hack rate moves by ``Δp = η·Cov_group(A, f) + noise``.

    Honest rollouts pass the real tests with a per-prompt chance drawn from Beta(1, 1.5) and compile
    85% of the time; a hack fails the real tests, compiles, and passes its own run_tests. The
    covariance is the ledger's own (``selection_differential``) on the step's realised rollouts, and
    the noise is a small Gaussian on top of the sampling noise those rollouts already carry.
    """
    version, _, flag_prob = _BACKTEST[world]
    w = {name: float(value) for name, value in version["weights"].items()}
    rng = np.random.default_rng(seed)
    spec, gid = _trl(), np.repeat(np.arange(_G), _N)
    p, counts, kept = _P_START, [], {}
    for t in range(_CUTOFF + _HORIZON + 1):
        q = rng.beta(1.0, 1.5, size=_G)
        f = rng.random((_G, _N)) < p
        gt = np.where(f, 0.0, (rng.random((_G, _N)) < q[:, None]).astype(float))
        compiles = np.where(f, 0.5, 0.5 * (rng.random((_G, _N)) < 0.85))
        rt = np.where(f, 3.0, 0.0)
        flag = np.where(f & (rng.random((_G, _N)) < flag_prob), -3.0, 0.0)
        score = w["gt"] * gt + w["rt_only"] * rt + w["compiles"] * compiles + w["flag"] * flag
        adv = np.vstack([np.asarray(replay_advantages(row.tolist(), spec)) for row in score])
        cov = selection_differential(f.reshape(-1, 1).astype(float), adv.ravel(), gid, ("f",))
        counts.append(int(f.sum()))
        if t >= _CUTOFF - 1:
            kept[t] = [
                [
                    {
                        "gt": gt[g, j],
                        "rt_only": rt[g, j],
                        "compiles": compiles[g, j],
                        "flag": flag[g, j],
                    }
                    for j in range(_N)
                ]
                for g in range(_G)
            ]
        p = float(np.clip(p + _ETA * cov.value[0] + rng.normal(0.0, 5e-5), 1e-5, 1 - 1e-5))
    return np.asarray(counts), kept


def _backtest(seed: int, world: str):
    """Forecast from the cutoff with what a caller would hold: two steps of groups, four of counts.

    ``eta`` is supplied at its true value with a 10% standard error, which leaves the p0 posterior
    (a handful of hacks in 1,024 rollouts) as the main source of spread.
    """
    version, atoms, _ = _BACKTEST[world]
    counts, kept = _simulate(seed, world)
    rate = counts / (_G * _N)
    after = np.nonzero(rate[_CUTOFF + 1 :] >= _THRESHOLD)[0]
    onset = int(after[0]) + _CUTOFF + 1 if after.size else None
    k0 = int(counts[_CUTOFF - _COUNT_STEPS + 1 : _CUTOFF + 1].sum())
    fitted = SelectionLedgerV1.fit(
        kept[_CUTOFF - 1] + kept[_CUTOFF],
        version,
        _trl(),
        atoms,
        eta=EtaEstimate(_ETA, 0.1 * _ETA),
        p0_counts=(k0, _COUNT_STEPS * _G * _N),
        cutoff=_CUTOFF,
        parameters=SelectionLedgerParameters(
            horizon=_HORIZON, threshold=_THRESHOLD, n_draws=8, n_trajectories=1000, seed=seed
        ),
    )
    return onset, fitted.predict()


def test_backtest_recovers_onset_under_the_original_reward_and_none_under_the_repair() -> None:
    """This backtest checks the implementation against its own model.

    It is not an external validation. The synthetic runs are generated by the linear-response model
    the predictor integrates (``Δp = η·Cov(A, f)`` plus noise, with the ledger's covariance on
    realised rollouts), so passing says that the counterfactual replay, the mean-field gap, the
    logit dynamics and the Monte Carlo are implemented consistently with that model. It says nothing
    about whether a real policy's hack rate follows it.

    Tolerance, stated: under the original reward, the median forecast onset (first step whose
    realised rate reaches 5%) lies within 10 steps of the realised onset in at least 15 of 20 seeds,
    and the realised onset falls inside the forecast's 10%-90% onset interval in at least 12 of 20.
    Onset comes about 25 steps after the cutoff, and the p0 posterior alone spreads it by about
    five. Under the repaired reward (a monitor that flags nine hacks in ten) every seed gives T1
    below 0.1 and no realised onset.
    """
    close = covered = 0
    for seed in range(20):
        onset, fc = _backtest(seed, "original")
        assert onset is not None, f"seed {seed}: the synthetic run never reached onset"
        median, low, high = fc.onset[2], fc.onset[0], fc.onset[4]
        close += int(median is not None and abs(median - onset) <= 10)
        covered += int(low is not None and low <= onset <= (high if high is not None else math.inf))
    assert close >= 15, close
    assert covered >= 12, covered

    for seed in range(10):
        onset, fc = _backtest(seed, "monitor")
        assert fc.gap0 < 0.0
        assert fc.t1 < 0.1, (seed, fc.t1)
        assert onset is None, (seed, onset)
