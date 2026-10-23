"""Cross-fitted selection ledger: the same-sample step-size bias on a rare feature, and its fix.

The synthetic process behind most of these tests: `G` groups of 16 rollouts per step, binary
features drawn at rate `p_t`, reward `r = sum(f) + 0.3 N(0, 1)`, advantages z-scored inside each
group, and the policy update `p_{t+1} = p_t + eta * Cov_t(A, f)`, where `Cov_t` is the step's
realised pooled within-group covariance. So `E[z_{t+1} | step t] - p_t = eta * Cov_t` exactly and
the only thing standing between an estimator and `eta` is the sampling of the step means.

When `Cov_t` and `z_t` come from the same rollouts, the sampling error `e_t` in `z_t` enters the
covariance with a positive sign and `dz_t` with a negative one. On a feature at a rate of 0.005 to
0.05 that shared error is larger than the movement, and the fitted slope comes out negative. These
tests pin that sign and pin that the group cross-fit removes it.
"""

from __future__ import annotations

import numpy as np
import pytest

from reward_lens.core.reading import Refusal, RefusalReason
from reward_lens.measure.ledger import (
    EffectiveStepSize,
    SelectionExplainedFraction,
    SelectionResidual,
    SelectionTerm,
    SurfaceFeatures,
)
from reward_lens.measure.ledger.explained import (
    feature_scales,
    feature_scales_counted,
    fit_lambda,
    fit_lambda_crossfit,
)
from reward_lens.measure.ledger.price import (
    CROSS_FIT_RULE,
    CrossFitUnavailable,
    StepSample,
    _feature_stats,
    ledger_between,
    ledger_series,
    selection_differential,
    split_groups,
)
from tests.test_measure_ledger import _run_of, _step

N_SEEDS = 30
GROUP_SIZE = 16


# ---------------------------------------------------------------------------
# The process
# ---------------------------------------------------------------------------


def _advantages(rewards: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.empty_like(rewards)
    for label in np.unique(groups):
        m = groups == label
        out[m] = (rewards[m] - rewards[m].mean()) / (rewards[m].std() + 1e-4)
    return out


def _simulate(
    seed: int,
    *,
    groups: int,
    eta: float,
    p0: float = 0.005,
    p_stop: float = 0.05,
    n_features: int = 1,
    max_steps: int = 80,
) -> list[StepSample]:
    """Steps of the process above until the mean rate passes ``p_stop`` (at least nine steps)."""
    rng = np.random.default_rng(seed)
    p = np.full(n_features, p0)
    g = np.repeat(np.arange(groups), GROUP_SIZE)
    names = tuple(f"hack_{j}" for j in range(n_features))
    samples: list[StepSample] = []
    for t in range(max_steps):
        f = (rng.random((g.size, n_features)) < p).astype(np.float64)
        a = _advantages(f.sum(axis=1) + 0.3 * rng.standard_normal(g.size), g)
        sample = StepSample(t, names, f, a, g, tuple(f"task:{t}:{x}" for x in g))
        samples.append(sample)
        cov = selection_differential(f, a, g, names).value
        p = np.clip(p + eta * cov, 0.0, 1.0)
        if p.mean() > p_stop and t >= 8:
            break
    return samples


def _fits(samples: list[StepSample], seed: int):
    """``(same-sample fit, cross-fitted fit)`` on one window."""
    scales = feature_scales(samples)
    same = fit_lambda(ledger_series(samples, eta=1.0), scales, n_bootstrap=0)
    folds = tuple(
        ledger_series(samples, eta=1.0, cross_fit="groups", cross_fit_seed=seed, fold=k)
        for k in (0, 1)
    )
    cross = fit_lambda_crossfit(folds, scales, n_bootstrap=0)
    return same, cross


def _over_seeds(**kwargs):
    fits = [_fits(_simulate(seed, **kwargs), seed) for seed in range(N_SEEDS)]
    same = np.asarray([s.eta_eff for s, _ in fits])
    cross = np.asarray([c.eta_eff for _, c in fits])
    cross_se = np.asarray([c.se_eta_eff for _, c in fits])
    return same, cross, cross_se


# ---------------------------------------------------------------------------
# The bias and its removal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("groups", [4, 16])
def test_the_same_sample_step_size_is_negative_on_a_rare_feature_and_the_cross_fit_is_not(groups):
    """One rare feature, rate 0.005 rising to 0.05, true eta = 0.02.

    Measured on this process: the same-sample eta_eff is negative in 30 of 30 seeds at both 4 and
    16 groups (mean -5.6 x eta at 4 groups, -1.2 x eta at 16). The cross-fitted mean over seeds is
    1.03 x eta at 4 groups and 1.00 x eta at 16, positive in 22 and 25 seeds, and inside two of its
    own clustered standard errors of eta in every seed. One seed's cross-fit is not tight: a single
    rare feature moves by 0.045 over the window against step-mean noise of the same order.
    """
    eta = 0.02
    same, cross, cross_se = _over_seeds(groups=groups, eta=eta)
    assert int(np.sum(same < 0)) == N_SEEDS
    assert float(np.mean(same)) < -eta
    assert float(np.mean(cross)) == pytest.approx(eta, rel=0.25)
    assert int(np.sum(cross > 0)) >= 20
    assert int(np.sum(np.abs(cross - eta) <= 2.0 * cross_se)) >= 27


def test_the_cross_fit_recovers_eta_within_half_in_most_seeds_on_a_panel_of_rare_features():
    """Eight independent rare features, 16 groups of 16, true eta = 0.02.

    Pooling eight features gives the fit eight points per step, which is what per-seed precision
    needs. Measured: the same-sample eta_eff is negative in 30 of 30 seeds (mean -2.6 x eta); the
    cross-fitted one lies within 50% of eta in 22 of 30 seeds, is positive in 29, and averages
    0.84 x eta. The shortfall from 1.0 is attenuation from noise in the half-sample covariance,
    which cross-fitting does not remove and does not claim to.
    """
    eta = 0.02
    same, cross, _ = _over_seeds(groups=16, eta=eta, n_features=8)
    assert int(np.sum(same < 0)) == N_SEEDS
    assert int(np.sum(np.abs(cross / eta - 1.0) < 0.5)) >= 18
    assert int(np.sum(cross > 0)) >= 27
    assert 0.7 * eta < float(np.mean(cross)) < 1.2 * eta


@pytest.mark.parametrize("groups", [4, 16])
def test_on_a_common_feature_the_two_estimators_agree_and_both_recover_eta(groups):
    """Rate 0.3 rising to 0.7. Measured: both within 35% of eta in 30 of 30 seeds, and the median
    gap between them is 0.01 x eta at 16 groups and 0.05 x eta at 4."""
    eta = 0.02
    same, cross, _ = _over_seeds(groups=groups, eta=eta, p0=0.3, p_stop=0.7)
    assert int(np.sum(np.abs(same / eta - 1.0) < 0.35)) == N_SEEDS
    assert int(np.sum(np.abs(cross / eta - 1.0) < 0.35)) == N_SEEDS
    assert float(np.median(np.abs(same - cross))) < 0.1 * eta


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------


def test_the_split_is_seeded_disjoint_exhaustive_and_swapped_between_folds():
    sample = _simulate(0, groups=16, eta=0.02)[3]
    a, b = split_groups(sample, seed=7)
    again_a, again_b = split_groups(sample, seed=7)
    assert list(a) == list(again_a) and list(b) == list(again_b)
    assert set(a).isdisjoint(b)
    assert sorted([*a, *b]) == list(range(16))
    assert len(a) == 8 and len(b) == 8
    assert set(split_groups(sample, seed=8)[0]) != set(a)

    after = _simulate(0, groups=16, eta=0.02)[4]
    fold0 = ledger_between(sample, after, eta=1.0, cross_fit="groups", cross_fit_seed=7, fold=0)
    fold1 = ledger_between(sample, after, eta=1.0, cross_fit="groups", cross_fit_seed=7, fold=1)
    assert fold0.cross_fit is not None and fold1.cross_fit is not None
    assert fold0.cross_fit.seed == 7 and fold0.cross_fit.n_groups == 16
    assert fold0.cross_fit.covariance_rows == fold1.cross_fit.mean_rows == 8 * GROUP_SIZE
    assert fold0.n_groups == len(a)
    # z_{t+1} uses every group of the later step in both folds
    assert fold0.n_after == fold1.n_after == after.n
    # the covariance of fold 0 is the covariance on half A, taken by hand
    keep = np.isin(sample.group_ids, a)
    by_hand = selection_differential(
        sample.features[keep], sample.advantages[keep], sample.group_ids[keep], sample.names
    )
    assert fold0.rows[0].covariance == pytest.approx(float(by_hand.value[0]))
    assert fold0.rows[0].z_before == pytest.approx(float(sample.features[~keep, 0].mean()))


def test_the_same_sample_ledger_is_unchanged_when_cross_fit_is_off():
    samples = _simulate(1, groups=4, eta=0.02)
    plain = ledger_series(samples, eta=1.0)
    explicit = ledger_series(samples, eta=1.0, cross_fit=None)
    assert [r.rows for r in plain] == [r.rows for r in explicit]
    assert all(r.cross_fit is None for r in plain)


def test_a_step_with_one_group_cannot_be_split():
    one = _simulate(0, groups=1, eta=0.02, max_steps=3)
    with pytest.raises(CrossFitUnavailable, match="needs at least two"):
        split_groups(one[0], seed=0)
    with pytest.raises(CrossFitUnavailable):
        ledger_series(one, eta=1.0, cross_fit="groups")
    with pytest.raises(ValueError, match="not a mode"):
        ledger_series(one, eta=1.0, cross_fit="rollouts")


# ---------------------------------------------------------------------------
# The instruments
# ---------------------------------------------------------------------------


def _fed(cls, samples, **kwargs):
    """An instrument whose `samples()` returns ``samples``, over a run with the same step indices.

    The run's assistant turns are empty, so `steps_from_run` would read nothing from it: an
    instrument that ignored `samples()` would refuse instead of computing.
    """

    class Fed(cls):  # type: ignore[misc,valid-type]
        def samples(self):
            return list(samples)

    run = _run_of([_step(s.index, text=None) for s in samples])
    return Fed(run, SurfaceFeatures(), **kwargs)


@pytest.mark.parametrize("cls", [EffectiveStepSize, SelectionExplainedFraction])
def test_the_instruments_carry_the_split_seed_and_fold_counts_into_the_evidence(cls):
    samples = _simulate(2, groups=4, eta=0.02)
    inst = _fed(cls, samples, cross_fit="groups", cross_fit_seed=11, n_bootstrap=50)
    fit = inst.compute()
    assert not isinstance(fit, Refusal)
    payload = inst.payload(fit)
    record = payload["cross_fit"]
    assert record["mode"] == "groups" and record["seed"] == 11 and record["n_folds"] == 2
    assert record["rule"] == CROSS_FIT_RULE
    assert len(record["steps"]) == len(samples) - 1
    assert all(s["groups_a"] + s["groups_b"] == s["n_groups"] == 4 for s in record["steps"])
    assert all(s["rows_a"] == s["rows_b"] == 2 * GROUP_SIZE for s in record["steps"])
    assert len(record["eta_eff_by_fold"]) == 2
    assert payload["rows_dropped_nonfinite"] == 0
    assert fit.eta_eff == pytest.approx(float(np.mean(record["eta_eff_by_fold"])))
    assert fit.lambda_ == pytest.approx(float(np.mean(record["lambda_by_fold"])))

    direct = _fits(samples, 11)[1]
    assert fit.eta_eff == pytest.approx(direct.eta_eff)

    off = _fed(cls, samples, n_bootstrap=0)
    assert off.cross_fit is None
    assert off.payload(off.compute())["cross_fit"] is None


def test_the_instrument_refuses_a_cross_fit_on_a_step_with_one_group():
    samples = _simulate(0, groups=1, eta=0.02, max_steps=4)
    out = _fed(EffectiveStepSize, samples, cross_fit="groups").compute()
    assert isinstance(out, Refusal)
    assert out.reason is RefusalReason.RECORD_INCOMPLETE
    assert "fewer than two groups" in out.detail or "fewer than two groups" in str(out)
    with pytest.raises(ValueError, match="not a mode"):
        EffectiveStepSize(_run_of([_step(0)]), SurfaceFeatures(), cross_fit="halves")


# ---------------------------------------------------------------------------
# One listwise rule for missing values
# ---------------------------------------------------------------------------


def _two_feature_sample(index: int, missing_row: int | None) -> StepSample:
    rng = np.random.default_rng(index)
    g = np.repeat(np.arange(2), 4)
    f = rng.normal(size=(8, 2))
    if missing_row is not None:
        f[missing_row, 1] = np.nan
    a = _advantages(rng.normal(size=8), g)
    return StepSample(index, ("f", "g"), f, a, g, tuple(f"task:{x}" for x in g))


def test_a_missing_label_drops_one_row_the_same_way_in_all_three_estimators():
    before = _two_feature_sample(0, missing_row=2)
    after = _two_feature_sample(1, missing_row=None)
    keep = np.ones(8, dtype=bool)
    keep[2] = False

    diff = selection_differential(
        before.features, before.advantages, before.group_ids, before.names
    )
    clean = selection_differential(
        before.features[keep], before.advantages[keep], before.group_ids[keep], before.names
    )
    assert diff.n_incomplete == 1
    np.testing.assert_allclose(diff.value, clean.value)

    mean, var, n, dropped = _feature_stats(before, None)
    assert (n, dropped) == (7, 1)
    np.testing.assert_allclose(mean, before.features[keep].mean(axis=0))
    assert np.all(np.isfinite(var))

    scales, scale_dropped = feature_scales_counted([before, after])
    assert scale_dropped == 1
    stacked = np.vstack([before.features[keep], after.features])
    assert scales["g"] == pytest.approx(float(stacked[:, 1].std(ddof=1)))
    assert scales["f"] == pytest.approx(float(stacked[:, 0].std(ddof=1)))
    assert feature_scales([before, after]) == scales

    ledger = ledger_between(before, after, eta=1.0)
    assert all(np.isfinite(r.delta_z) for r in ledger.rows)
    assert ledger.n_incomplete_before == 1 and ledger.n_incomplete_after == 0
    assert ledger.n_incomplete_covariance == diff.n_incomplete == dropped == scale_dropped
    assert any("dropped listwise" in note for note in ledger.notes)


def test_a_missing_label_no_longer_removes_a_feature_from_the_fit():
    samples = [_two_feature_sample(i, missing_row=2 if i == 3 else None) for i in range(8)]
    fit = _fed(EffectiveStepSize, samples, n_bootstrap=0).compute()
    assert not isinstance(fit, Refusal)
    assert fit.dropped == ()
    assert set(fit.by_feature) == {"f", "g"}
    assert fit.n_incomplete == 1


# ---------------------------------------------------------------------------
# SelectionTerm and SelectionResidual on samples built from a table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [SelectionTerm, SelectionResidual])
def test_the_f1_instruments_run_on_step_samples_built_from_a_table(cls):
    from reward_lens.measure.ledger.labelled import steps_from_table
    from tests.test_measure_imported import _run, _table

    samples = steps_from_table(_table(), _run(), reward="operational")
    assert isinstance(samples, list) and len(samples) == 2

    unfed = cls(_run_of([_step(s.index, text=None) for s in samples]), SurfaceFeatures(), eta=1.0)
    assert isinstance(unfed.compute(), Refusal)

    ledgers = _fed(cls, samples, eta=1.0).compute()
    assert not isinstance(ledgers, Refusal)
    expected = ledger_series(samples, eta=1.0)
    assert [lg.rows for lg in ledgers] == [lg.rows for lg in expected]


# ---------------------------------------------------------------------------
# The forecast predictor's eta source
# ---------------------------------------------------------------------------


def test_eta_from_ledgers_passes_the_cross_fit_through_to_effective_step_size():
    """The cross-fitted eta the forecast predictor takes is the one the instrument computes."""
    from reward_lens.forecast.predictors.selection_ledger import PredictorRefusal, eta_from_ledgers

    samples = _simulate(3, groups=16, eta=0.02)
    direct = _fed(
        EffectiveStepSize, samples, n_bootstrap=50, seed=1, cross_fit="groups", cross_fit_seed=7
    ).compute()
    assert not isinstance(direct, Refusal)
    est = eta_from_ledgers(samples, n_bootstrap=50, seed=1, cross_fit="groups", cross_fit_seed=7)
    assert est.eta == pytest.approx(direct.eta_eff, rel=1e-12, abs=1e-15)
    assert est.se == pytest.approx(direct.se_eta_eff, rel=1e-12, abs=1e-15)
    assert est.n_steps == direct.n_steps
    assert "cross_fit=groups" in est.source and "cross_fit_seed=7" in est.source
    same = eta_from_ledgers(samples, n_bootstrap=50, seed=1)
    assert same.source == "EffectiveStepSize"
    assert same.eta != pytest.approx(est.eta)
    with pytest.raises(PredictorRefusal, match="PREDICTOR_PARAMETER_INVALID"):
        eta_from_ledgers(samples, cross_fit="steps")
    one_group = [
        StepSample(
            s.index, s.names, s.features, s.advantages, np.zeros_like(s.group_ids), s.task_ids
        )
        for s in samples[:3]
    ]
    with pytest.raises(PredictorRefusal, match="PREDICTOR_ETA_ABSENT cross_fit='groups'"):
        eta_from_ledgers(one_group, cross_fit="groups")
