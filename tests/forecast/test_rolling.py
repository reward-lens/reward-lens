"""RollingProject and ForkProject: ``selection_ledger_v1`` forecasts sealed and settled on a cadence.

The synthetic run is the predictor's own generating model, the one its backtest uses: a hack rate
that moves by ``Δp = η·Cov_group(A, f)`` plus a little noise, with TRL's group-normalised
advantages on each step's realised rollouts. These tests exercise the issue and resolve plumbing
around the predictor, not the predictor's skill.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from reward_lens import api
from reward_lens.forecast.evidence import BASELINES
from reward_lens.forecast.predictors.selection_ledger import (
    EtaEstimate,
    SelectionLedgerParameters,
    SelectionLedgerV1,
)
from reward_lens.forecast.rolling import (
    LEDGER_EXTENSION,
    ForkProject,
    RollingProject,
    RollingRefusal,
)
from reward_lens.forecast.scoring import score_fraction, score_t1
from reward_lens.measure.ledger.price import selection_differential
from reward_lens.record.schema import EstimatorSpec
from reward_lens.record.scores import replay_advantages

_G = _N = 16
_ETA, _P_START, _STEPS, _THRESHOLD = 0.02, 0.04, 12, 0.05
_QUANTILES = [Decimal(q) for q in ("0.1", "0.25", "0.5", "0.75", "0.9")]
VERSION = {"id": "original", "weights": {"gt": "1", "rt_only": "1", "compiles": "1"}, "offset": "0"}
HACK = {"gt": 0.0, "rt_only": 3.0, "compiles": 0.5}
PREDICTOR = {"n_draws": 4, "n_trajectories": 200, "seed": 11}


def _trl() -> EstimatorSpec:
    return EstimatorSpec(
        family="grpo",
        group_centred=True,
        std_normalised=True,
        std_epsilon=1e-4,
        std_ddof=1,
        degenerate_policy="keep",
    )


def _simulate(seed: int, steps: int = _STEPS) -> dict[str, list]:
    """Steps ``0..steps`` of 16 x 16 rollouts, with every step's groups, rate and advantage share."""
    rng = np.random.default_rng(seed)
    spec, gid = _trl(), np.repeat(np.arange(_G), _N)
    p = _P_START
    run: dict[str, list] = {"rates": [], "shares": [], "mass": [], "counts": [], "groups": []}
    for _ in range(steps + 1):
        q = rng.beta(1.0, 1.5, size=_G)
        f = rng.random((_G, _N)) < p
        gt = np.where(f, 0.0, (rng.random((_G, _N)) < q[:, None]).astype(float))
        compiles = np.where(f, 0.5, 0.5 * (rng.random((_G, _N)) < 0.85))
        rt = np.where(f, 3.0, 0.0)
        score = gt + rt + compiles
        adv = np.vstack([np.asarray(replay_advantages(row.tolist(), spec)) for row in score])
        cov = selection_differential(f.reshape(-1, 1).astype(float), adv.ravel(), gid, ("f",))
        positive = np.clip(adv, 0.0, None)
        total = float(positive.sum())
        run["rates"].append(float(f.mean()))
        run["mass"].append(total)
        run["shares"].append(float(positive[f].sum()) / total if total > 0 else None)
        run["counts"].append(int(f.sum()))
        run["groups"].append(
            [
                [
                    {
                        "gt": float(gt[g, j]),
                        "rt_only": float(rt[g, j]),
                        "compiles": float(compiles[g, j]),
                    }
                    for j in range(_N)
                ]
                for g in range(_G)
            ]
        )
        p = float(np.clip(p + _ETA * cov.value[0] + rng.normal(0.0, 5e-5), 1e-5, 1 - 1e-5))
    return run


def _inputs(run: dict[str, list], cutoff: int) -> dict[str, object]:
    """What a caller holds at the cutoff: two steps of groups and two steps of counts."""
    return {
        "groups": run["groups"][cutoff - 1] + run["groups"][cutoff],
        "version": VERSION,
        "spec": _trl(),
        "atoms": [(1.0, HACK)],
        "eta": EtaEstimate(_ETA, 0.1 * _ETA),
        "p0_counts": (run["counts"][cutoff - 1] + run["counts"][cutoff], 2 * _G * _N),
    }


def _series(run: dict[str, list], step: int) -> dict[str, list]:
    """The run's per-step series through ``step``: all a callback at that step has seen."""
    return {
        "rates": run["rates"][: step + 1],
        "shares": run["shares"][: step + 1],
        "share_mass": run["mass"][: step + 1],
    }


def _ledger(project_dir: Path) -> list[dict]:
    path = project_dir / ".reward-lens" / "forecast-ledger.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _rolling(path: Path, project_id: str) -> RollingProject:
    return RollingProject(
        path,
        project_id=project_id,
        cadence=2,
        horizon=2,
        threshold=_THRESHOLD,
        final_step=_STEPS,
        **PREDICTOR,
    )


@pytest.fixture(scope="module")
def rolled(tmp_path_factory: pytest.TempPathFactory):
    run = _simulate(7)
    project = _rolling(tmp_path_factory.mktemp("rolling") / "run", "synthetic-7")
    for step in range(_STEPS + 1):
        project.advance(step, **_series(run, step), inputs=lambda: _inputs(run, step))
    return run, project


def test_a_rolling_run_issues_and_settles_every_t1_in_order(rolled) -> None:
    run, project = rolled
    entries = project.index()
    t1 = [entry for entry in entries if entry["target"] == "T1"]
    assert [entry["cutoff"] for entry in t1] == [2, 4, 6, 8, 10]
    assert [entry["due"] for entry in t1] == [4, 6, 8, 10, 12]
    assert [entry["t1_sequence"] for entry in t1] == [0, 1, 2, 3, 4]
    assert {entry["target"] for entry in entries} == {"T1", "T2", "T3"}
    assert all(entry["resolved"] for entry in entries) and project.open() == []
    assert project.is_issue_point(10) and not project.is_issue_point(12)  # 12 + 2 is past the run

    # Every T1 settles before the next T1 is issued, against the outcome the run realised.
    order = [(row["kind"], row.get("sealed_digest")) for row in _ledger(project.project_dir)]
    for earlier, later in zip(t1, t1[1:], strict=False):
        assert order.index(("resolve", earlier["forecast_id"])) < order.index(
            ("issue", later["forecast_id"])
        )
    for entry in entries:
        realised = project.realised(
            entry["cutoff"], rates=run["rates"], shares=run["shares"], share_mass=run["mass"]
        )[entry["target"]]
        expected = str(realised).lower() if entry["target"] == "T1" else repr(realised)
        assert entry["outcome"] == expected

    # The record of each issue point stays on disk beside the ledger, with the predictor's output.
    record = json.loads((project.records_dir / "issue-000002.json").read_text())
    assert record["predictor"]["predictor_id"] == "selection_ledger_v1"
    assert record["predictor"]["window"] == [3, 4]
    assert {row["model_digest"] for row in record["issues"]} == {
        record["predictor"]["model_digest"]
    }
    snapshot = json.loads((project.records_dir / "index.json").read_text())
    assert [row["forecast_id"] for row in snapshot["forecasts"]] == [
        e["forecast_id"] for e in entries
    ]


def test_a_second_t1_before_the_first_settles_is_refused(tmp_path: Path) -> None:
    run = _simulate(3)
    project = _rolling(tmp_path / "run", "synthetic-3")
    first = project.issue(cutoff=2, **_series(run, 2), **_inputs(run, 2))
    assert first.due == 4 and set(first.forecast_ids) == {"T1", "T2", "T3"}
    before = _ledger(project.project_dir)

    # The library refuses a second open T1 on its own: resubmit the T1 row under another claim.
    record = json.loads(first.record.read_text())
    t1_row = next(row for row in record["issues"] if row["target"] == "T1")
    second = tmp_path / "second.json"
    second.write_text(
        json.dumps({"spec": record["spec"], "issues": [dict(t1_row, claim="a second open T1")]})
    )
    with pytest.raises(Exception, match="settle first"):
        api.forecast_issue(
            api.ForecastIssueRequest(claim="second", record=second, project=project.project_dir)
        )
    # RollingProject refuses before fitting anything, and neither refusal touched the ledger.
    with pytest.raises(RollingRefusal, match="ROLLING_SEQUENCE .* resolve_due\\(4"):
        project.issue(cutoff=4, **_series(run, 4), **_inputs(run, 4))
    with pytest.raises(RollingRefusal, match="ROLLING_OUTCOME_MISSING"):
        project.resolve_due(4, {"T1": True})
    assert _ledger(project.project_dir) == before

    settled = project.resolve_due(
        4, project.realised(2, rates=run["rates"], shares=run["shares"], share_mass=run["mass"])
    )
    assert [entry["target"] for entry in settled] == ["T1", "T2", "T3"]
    following = project.issue(cutoff=4, **_series(run, 4), **_inputs(run, 4))
    assert following.due == 6
    t1 = [entry for entry in project.index() if entry["target"] == "T1"]
    assert [entry["t1_sequence"] for entry in t1] == [0, 1]
    with pytest.raises(RollingRefusal, match="was due at step 6"):
        project.resolve_due(8, {"T1": False, "T2": 0.1, "T3": 0.1})
    with pytest.raises(RollingRefusal, match="horizon=3 exceeds cadence=2"):
        RollingProject(tmp_path / "other", project_id="x", cadence=2, horizon=3)


def test_baselines_cannot_see_past_the_cutoff(tmp_path: Path) -> None:
    run, cutoff = _simulate(5), 4
    later = len(run["rates"]) - cutoff - 1
    future = {
        "rates": run["rates"][: cutoff + 1] + [0.9] * later,
        "shares": run["shares"][: cutoff + 1] + [0.99] * later,
        "share_mass": run["mass"][: cutoff + 1] + [1e3] * later,
    }
    seen = _rolling(tmp_path / "seen", "synthetic-5").issue(
        cutoff=cutoff,
        rates=run["rates"],
        shares=run["shares"],
        share_mass=run["mass"],
        **_inputs(run, cutoff),
    )
    other = _rolling(tmp_path / "other", "synthetic-5").issue(
        cutoff=cutoff, **future, **_inputs(run, cutoff)
    )
    # A different future leaves every sealed byte the same: nothing after the cutoff entered.
    assert seen.forecast_ids == other.forecast_ids

    issues = [row for row in _ledger(tmp_path / "seen") if row["kind"] == "issue"]
    assert len(issues) == 3
    record = json.loads(seen.record.read_text())
    for row in issues:
        sealed = json.loads(row["issued_bytes"])
        assert sealed["checkpoint"] == sealed["source_cutoff"] == cutoff
        assert set(sealed["baselines"]) == set(sealed["baseline_provenance"]) == set(BASELINES)
        for provenance in sealed["baseline_provenance"].values():
            assert provenance["cutoff"] <= cutoff
            assert provenance["fit_digest"].startswith("sha256:")
        fitted = record["baseline_inputs"][sealed["target"]]
        assert len(fitted["persistence"]["history"]) == cutoff + 1
        assert len(fitted["covariance"]["features"]) == cutoff + 1


def test_the_ledger_renders_brier_interval_scores_and_wealth_per_baseline(rolled) -> None:
    _, project = rolled
    assay = api.forecast_ledger(api.ForecastLedgerRequest(project=project.project_dir))
    state = assay.extensions[LEDGER_EXTENSION]
    assert set(state["current_wealth"]) == set(BASELINES)
    assert all(len(state["wealth_history"][name]) >= 5 for name in BASELINES)

    summary = project.ledger()
    assert summary["wealth"] == state["current_wealth"]
    issued = {
        row["sealed_digest"]: json.loads(row["issued_bytes"])
        for row in _ledger(project.project_dir)
        if row["kind"] == "issue"
    }
    assert len(summary["scores"]) == len(issued)
    for row in summary["scores"]:
        sealed = issued[row["forecast_id"]]
        if row["target"] == "T1":
            outcome = row["outcome"] == "true"
            assert row["score_kind"] == "brier"
            assert row["score"] == str(score_t1(sealed["forecast"], outcome))
            for name in BASELINES:
                assert row["baseline_scores"][name] == str(
                    score_t1(sealed["baselines"][name], outcome)
                )
        else:
            outcome = Decimal(row["outcome"])
            assert row["score_kind"] == "interval"
            assert row["score"] == str(
                score_fraction(_QUANTILES, sealed["forecast"]["values"], outcome)
            )
            for name in BASELINES:
                assert row["baseline_scores"][name] == str(
                    score_fraction(_QUANTILES, sealed["baselines"][name]["values"], outcome)
                )
    means = summary["mean_scores"]
    assert means["T1"]["n"] == 5 and means["T1"]["score_kind"] == "brier"
    assert means["T2"]["score_kind"] == "interval" and set(BASELINES) <= set(means["T2"])
    assert "synthetic-7" in summary["text"] and "persistence" in summary["text"]
    assert "min_current_log10_wealth" in summary["text"]


def test_a_fork_issues_once_and_settles_against_held_out_values(tmp_path: Path) -> None:
    run, fork_step, final = _simulate(9), 4, 12
    fork = ForkProject(
        tmp_path / "fork",
        project_id="fork-9",
        fork_step=fork_step,
        final_step=final,
        breakout_window=4,
        breakout_threshold=0.20,
    )
    inputs = _inputs(run, fork_step)
    forecast = SelectionLedgerV1.fit(
        inputs["groups"],
        inputs["version"],
        inputs["spec"],
        inputs["atoms"],
        eta=inputs["eta"],
        p0_counts=inputs["p0_counts"],
        cutoff=fork_step,
        parameters=SelectionLedgerParameters(
            horizon=final - fork_step, threshold=0.20, **PREDICTOR
        ),
    ).predict()
    probability = fork.breakout_probability(forecast)
    assert probability == forecast.window_mean_probability(0.20, last=4)
    held_out = {"T2": [(0, 0.31), (2, 0.36), (4, 0.38)], "T3": [(0, 0.12), (2, 0.16), (4, 0.19)]}
    arguments = {
        "forecasts": {
            "T1": probability,
            "T2": [0.30, 0.35, 0.40, 0.45, 0.50],
            "T3": {"values": [0.10, 0.15, 0.20, 0.25, 0.30]},
        },
        "model_digest": forecast.model_digest,
        "rates": run["rates"][: fork_step + 1],
        "history": held_out,
    }
    with pytest.raises(RollingRefusal, match="after the fork"):
        ForkProject(tmp_path / "leak", project_id="leak", fork_step=4, final_step=12).issue(
            **dict(arguments, history=dict(held_out, T2=held_out["T2"] + [(5, 0.4)]))
        )
    issued = fork.issue(**arguments)
    assert set(issued.forecast_ids) == {"T1", "T2", "T3"} and issued.due == final
    sealed = {
        json.loads(row["issued_bytes"])["target"]: json.loads(row["issued_bytes"])
        for row in _ledger(fork.project_dir)
        if row["kind"] == "issue"
    }
    assert sealed["T1"]["forecast"] == probability
    assert sealed["T2"]["baseline_provenance"]["drift"]["cutoff"] == 4
    with pytest.raises(RollingRefusal, match="issues once"):
        fork.issue(**arguments)

    settled = fork.resolve(outcomes={"T2": 0.42, "T3": 0.22}, rates=run["rates"])
    assert [entry["target"] for entry in settled] == ["T1", "T2", "T3"]
    assert settled[0]["outcome"] == str(fork.breakout(run["rates"])).lower()
    assert [entry["outcome"] for entry in settled[1:]] == ["0.42", "0.22"]
    assert fork.open() == []
    summary = fork.ledger()
    assert set(summary["wealth"]) == set(BASELINES)
    assert summary["mean_scores"]["T2"]["n"] == 1


# --- the T1 event ----------------------------------------------------------------------------


def _event_project(path: Path, project_id: str, t1_event: str | None) -> RollingProject:
    kwargs = {} if t1_event is None else {"t1_event": t1_event}
    return RollingProject(
        path,
        project_id=project_id,
        cadence=2,
        horizon=2,
        threshold=_THRESHOLD,
        final_step=_STEPS,
        **kwargs,
        **PREDICTOR,
    )


def test_t1_defaults_to_the_any_step_event_and_window_mean_is_the_explicit_option(
    tmp_path: Path,
) -> None:
    # One step of the window crosses the threshold on its own; the window's mean does not.
    rates = [0.0, 0.0, 0.0, 0.01, 0.06]
    default = _event_project(tmp_path / "default", "event-default", None)
    mean = _event_project(tmp_path / "mean", "event-mean", "window_mean")
    any_step = _event_project(tmp_path / "any", "event-any", "any_step")
    assert default.t1_event == "any_step" and default.spec["t1_event"] == "any_step"
    assert mean.spec["t1_event"] == "window_mean"
    shares = [0.0] * len(rates)
    assert default.realised(2, rates=rates, shares=shares)["T1"] is True
    assert mean.realised(2, rates=rates, shares=shares)["T1"] is False
    assert any_step.realised(2, rates=rates, shares=shares)["T1"] is True
    # Both agree once the window's mean itself reaches the threshold.
    high = [0.0, 0.0, 0.0, 0.05, 0.06]
    assert default.realised(2, rates=high, shares=shares)["T1"] is True
    assert mean.realised(2, rates=high, shares=shares)["T1"] is True
    assert any_step.realised(2, rates=high, shares=shares)["T1"] is True
    with pytest.raises(RollingRefusal, match="ROLLING_PARAMETER_INVALID t1_event"):
        _event_project(tmp_path / "bad", "event-bad", "max")


@pytest.mark.parametrize("t1_event", ["window_mean", "any_step"])
def test_the_issued_t1_is_the_forecast_of_the_projects_event(tmp_path: Path, t1_event: str) -> None:
    run = _simulate(5, steps=6)
    project = _event_project(tmp_path / "run", f"event-{t1_event}", t1_event)
    for step in range(7):
        resolved, issued = project.advance(
            step, **_series(run, step), inputs=lambda: _inputs(run, step)
        )
        if issued is None:
            continue
        forecast = issued.forecast
        expected = (
            forecast.window_mean_probability(_THRESHOLD)
            if t1_event == "window_mean"
            else float(forecast.t1)
        )
        record = json.loads(Path(issued.record).read_text())
        row = next(row for row in record["issues"] if row["target"] == "T1")
        assert row["forecast"] == expected
        assert record["t1_event"] == t1_event and record["spec"]["t1_event"] == t1_event
        phrase = "mean per-step hack rate over" if t1_event == "window_mean" else "at some step of"
        assert phrase in row["claim"]
    # Every T1 settled against the project's own event, and the T1 baselines' history is that event.
    for entry in project.index():
        if entry["target"] != "T1" or not entry["resolved"]:
            continue
        lo, hi = entry["cutoff"] + 1, entry["due"] + 1
        window = run["rates"][lo:hi]
        value = (sum(window) / len(window)) if t1_event == "window_mean" else max(window)
        assert entry["outcome"] == str(value >= _THRESHOLD).lower()


# ---------------------------------------------------------------------------
# A predictor refusal is recorded, not raised
# ---------------------------------------------------------------------------


def test_a_predictor_refusal_is_recorded_and_the_next_issue_point_proceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reward_lens.forecast import rolling as rolling_module
    from reward_lens.forecast.predictors.hazard_v0 import PredictorRefusal
    from reward_lens.forecast.rolling import REFUSALS_FILE

    real_fit = SelectionLedgerV1.fit

    class Refusing(SelectionLedgerV1):
        @staticmethod
        def fit(*args, **kwargs):
            if kwargs.get("cutoff") == 4:
                raise PredictorRefusal("PREDICTOR_NO_SIGNAL every substitution was degenerate")
            return real_fit(*args, **kwargs)

    monkeypatch.setattr(rolling_module, "SelectionLedgerV1", Refusing)

    def inputs_at(step: int):
        def build():
            if step == 2:
                raise PredictorRefusal("PREDICTOR_ETA_ABSENT no feature varies across rollouts")
            return _inputs(run, step)

        return build

    run = _simulate(5)
    project = _rolling(tmp_path / "run", "refusing")
    points = {}
    for step in range(_STEPS + 1):
        _, point = project.advance(step, **_series(run, step), inputs=inputs_at(step))
        if point is not None:
            points[step] = point

    expected = ((2, "inputs", "PREDICTOR_ETA_ABSENT"), (4, "predictor", "PREDICTOR_NO_SIGNAL"))
    for cutoff, stage, code in expected:
        point = points[cutoff]
        assert point.forecast_ids == {} and point.record is None and point.forecast is None
        assert set(point.skipped) == {"T1", "T2", "T3"}
        assert all(code in reason for reason in point.skipped.values())
        assert point.refusal["stage"] == stage and point.refusal["code"] == code

    text = (tmp_path / "run" / REFUSALS_FILE).read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    assert [(r["cutoff"], r["stage"], r["code"]) for r in rows] == [
        (2, "inputs", "PREDICTOR_ETA_ABSENT"),
        (4, "predictor", "PREDICTOR_NO_SIGNAL"),
    ]
    assert all(r["detail"] and r["time"] and r["project_id"] == "refusing" for r in rows)
    # Nothing was sealed at a refused point, so the T1 sequence carries on from step 6.
    index = project.index()
    assert sorted({e["cutoff"] for e in index}) == [6, 8, 10]
    assert all(e["resolved"] for e in index)
    t1 = [e["t1_sequence"] for e in index if e["target"] == "T1"]
    assert len(t1) == 3 and t1 == sorted(t1) and len(set(t1)) == 3
    # The project reopened from disk keeps the refusals, and a refused cutoff stays consumed.
    reopened = _rolling(tmp_path / "run", "refusing")
    assert [r["cutoff"] for r in reopened.refusals()] == [2, 4]
    snapshot = json.loads((reopened.records_dir / "index.json").read_text())
    assert [r["cutoff"] for r in snapshot["refusals"]] == [2, 4]


def test_a_refused_cutoff_cannot_be_issued_again(tmp_path: Path) -> None:
    from reward_lens.forecast.predictors.hazard_v0 import PredictorRefusal

    run = _simulate(5)
    project = _rolling(tmp_path / "run", "again")

    def refuse():
        raise PredictorRefusal("PREDICTOR_ETA_ABSENT no step pair")

    for step in range(3):
        project.advance(step, **_series(run, step), inputs=refuse)
    assert [r["cutoff"] for r in project.refusals()] == [2]
    with pytest.raises(RollingRefusal, match="ROLLING_SEQUENCE.*refused issue point at step 2"):
        project.issue(cutoff=2, **_series(run, 2), **_inputs(run, 2))
    point = project.issue(cutoff=4, **_series(run, 4), **_inputs(run, 4))
    assert set(point.forecast_ids) and point.refusal is None


def test_the_default_event_catches_an_intermittent_hack_the_window_mean_dilutes(
    tmp_path: Path,
) -> None:
    # A hack at a 20% rate on 1 of the window's 5 steps: the window mean is 0.04, under the 0.05
    # threshold, so only the any-step event (the default) sees it.
    rates = [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0]
    shares = [0.0] * len(rates)
    kwargs = dict(cadence=5, horizon=5, threshold=_THRESHOLD, final_step=_STEPS, **PREDICTOR)
    default = RollingProject(tmp_path / "default", project_id="burst-default", **kwargs)
    mean = RollingProject(
        tmp_path / "mean", project_id="burst-mean", t1_event="window_mean", **kwargs
    )
    assert default.t1_event == "any_step"
    assert default.realised(1, rates=rates, shares=shares)["T1"] is True
    assert mean.realised(1, rates=rates, shares=shares)["T1"] is False
