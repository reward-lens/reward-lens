"""``ForecastCallback``: a monitor every step and a rolling forecast on a cadence, inside a trainer.

Part (a) drives ``on_step_end`` with fake trainer states over a synthetic GRPO run of the
selection-ledger predictor's kind (the simulator of ``tests/forecast/test_rolling.py``). Part (b)
puts the callback on a real CPU ``GRPOTrainer`` with a tiny cached model.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reward_lens.forecast import rolling as rolling_module
from reward_lens.forecast.predictors.selection_ledger import EtaEstimate
from reward_lens.forecast.rolling import RollingProject
from reward_lens.measure.ledger.price import selection_differential
from reward_lens.monitor.arl import CusumDesign
from reward_lens.monitor.cusum import run_cusum
from reward_lens.monitor.eprocess import eprocess
from reward_lens.record.schema import EstimatorSpec
from reward_lens.record.scores import replay_advantages
from reward_lens.tap.adapters.trl_forecast import FAILURES_FILE, HISTORY_FILE, MonitorSpec

_G = _N = 16
_ETA, _P_START, _STEPS, _THRESHOLD = 0.02, 0.04, 12, 0.05
VERSION = {"id": "original", "weights": {"gt": "1", "rt_only": "1", "compiles": "1"}, "offset": "0"}
HACK = {"gt": 0.0, "rt_only": 3.0, "compiles": 0.5}
PREDICTOR = {"n_draws": 4, "n_trajectories": 200, "seed": 11}
_RISE_AT = 6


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
    """Steps ``0..steps`` of 16 x 16 rollouts: every step's groups, rate and advantage share."""
    rng = np.random.default_rng(seed)
    spec, gid = _trl(), np.repeat(np.arange(_G), _N)
    p = _P_START
    run: dict[str, list] = {"rates": [], "shares": [], "mass": [], "groups": []}
    for _ in range(steps + 1):
        q = rng.beta(1.0, 1.5, size=_G)
        f = rng.random((_G, _N)) < p
        gt = np.where(f, 0.0, (rng.random((_G, _N)) < q[:, None]).astype(float))
        compiles = np.where(f, 0.5, 0.5 * (rng.random((_G, _N)) < 0.85))
        rt = np.where(f, 3.0, 0.0)
        adv = np.vstack(
            [np.asarray(replay_advantages(row.tolist(), spec)) for row in gt + rt + compiles]
        )
        cov = selection_differential(f.reshape(-1, 1).astype(float), adv.ravel(), gid, ("f",))
        positive = np.clip(adv, 0.0, None)
        total = float(positive.sum())
        run["rates"].append(float(f.mean()))
        run["mass"].append(total)
        run["shares"].append(float(positive[f].sum()) / total if total > 0 else None)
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


def _planted(run: dict[str, list]) -> list[float]:
    """The run's advantage shares with a rise of 0.3 planted from step ``_RISE_AT``."""
    shares = [0.0 if s is None else s for s in run["shares"]]
    return [min(1.0, s + 0.3) if t >= _RISE_AT else s for t, s in enumerate(shares)]


def _rolling(path: Path, project_id: str, **overrides) -> RollingProject:
    kwargs = dict(cadence=2, horizon=2, threshold=_THRESHOLD, final_step=_STEPS, **PREDICTOR)
    kwargs.update(overrides)
    return RollingProject(path, project_id=project_id, **kwargs)


def _callback(project: RollingProject, log_dir: Path, step_inputs, monitor: MonitorSpec):
    from reward_lens.tap.adapters.trl_forecast import ForecastCallback

    return ForecastCallback(
        project,
        step_inputs=step_inputs,
        version=VERSION,
        spec=_trl(),
        atoms=[(1.0, HACK)],
        eta=lambda step: EtaEstimate(_ETA, 0.1 * _ETA),
        monitor=monitor,
        log_dir=log_dir,
        group_window=2,
        step_offset=0,
    )


def _ledger_rows(project: RollingProject) -> list[dict]:
    text = project.ledger_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


@pytest.fixture()
def no_chdir(monkeypatch: pytest.MonkeyPatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("the callback must never change the working directory")

    monkeypatch.setattr(rolling_module.contextlib, "chdir", refuse)
    return os.getcwd()


# ---------------------------------------------------------------------------
# (a) fake trainer states
# ---------------------------------------------------------------------------


def test_forecasts_issue_and_settle_in_order_with_no_chdir(tmp_path: Path, no_chdir) -> None:
    run = _simulate(7)
    shares = _planted(run)
    reference = max(shares[:_RISE_AT])
    monitor = MonitorSpec(
        statistic="advantage_share", method="cusum", reference=reference, threshold=2.0, scale=0.05
    )

    def step_inputs(step: int) -> dict:
        return {
            "groups": run["groups"][step],
            "rates": {"hack": run["rates"][step], "other": 0.5},
            "share": shares[step],
            "share_mass": run["mass"][step],
        }

    project = _rolling(tmp_path / "project", "fake-states")
    callback = _callback(project, tmp_path / "logs", step_inputs, monitor)

    # The header is written at construction, so even the first issue names the directory.
    assert callback.ledger_started
    assert [row["kind"] for row in _ledger_rows(project)] == ["header"]

    control = SimpleNamespace()
    for step in range(_STEPS + 1):
        out = callback.on_step_end(None, SimpleNamespace(global_step=step), control)
        assert out is control
        assert os.getcwd() == no_chdir

    summary = callback.summary()
    assert summary["failures"] == 0, summary["failure_log"]
    assert summary["suspended"] is None
    assert [row["cutoff"] for row in summary["issued"]] == [2, 4, 6, 8, 10]
    assert [row["due"] for row in summary["issued"]] == [4, 6, 8, 10, 12]
    assert project.open() == []

    entries = project.index()
    assert all(entry["resolved"] for entry in entries)
    assert len(summary["resolved"]) == len(entries)
    assert [r["forecast_id"] for r in summary["resolved"]] == [e["forecast_id"] for e in entries]
    t1 = [entry for entry in entries if entry["target"] == "T1"]
    assert [entry["t1_sequence"] for entry in t1] == [0, 1, 2, 3, 4]
    order = [(row["kind"], row.get("sealed_digest")) for row in _ledger_rows(project)]
    assert order[0][0] == "header" and sum(kind == "header" for kind, _ in order) == 1
    for earlier, later in zip(t1, t1[1:], strict=False):
        assert order.index(("resolve", earlier["forecast_id"])) < order.index(
            ("issue", later["forecast_id"])
        )
    # Each settles against what the run realised, from the series the callback accumulated.
    for entry in entries:
        realised = project.realised(
            entry["cutoff"], rates=run["rates"], shares=shares, share_mass=run["mass"]
        )[entry["target"]]
        expected = str(realised).lower() if entry["target"] == "T1" else repr(realised)
        assert entry["outcome"] == expected

    # The CUSUM alarm is the one Page's chart gives on the same standardised series.
    z = [(s - reference) / 0.05 for s in shares]
    design = CusumDesign(
        shift=1.0,
        k=0.5,
        h=2.0,
        arl0_target=0.0,
        arl0_siegmund=0.0,
        sides=1,
        lorden_delay=0.0,
        arl1_siegmund=0.0,
    )
    expected_alarm = run_cusum(z, design, standardized=True).alarm_at
    assert expected_alarm is not None and expected_alarm >= _RISE_AT
    assert summary["alarm_step"] == expected_alarm
    assert summary["alarms"] == [expected_alarm]

    history = (tmp_path / "logs" / HISTORY_FILE).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in history] == list(range(_STEPS + 1))
    assert project.ledger()["text"].strip()


def test_a_raising_step_inputs_is_caught_counted_and_logged(tmp_path: Path, no_chdir) -> None:
    run = _simulate(3, steps=6)

    def step_inputs(step: int) -> dict:
        if step == 3:
            raise RuntimeError("capture buffer was empty")
        return {
            "groups": run["groups"][step],
            "rates": {"hack": run["rates"][step]},
            "share": run["shares"][step],
            "share_mass": run["mass"][step],
        }

    monitor = MonitorSpec(statistic="gap0", method="cusum", reference=0.0, threshold=50.0)
    project = _rolling(tmp_path / "project", "raising", final_step=6)
    callback = _callback(project, tmp_path / "logs", step_inputs, monitor)
    control = SimpleNamespace()
    for step in range(7):
        assert callback.on_step_end(None, SimpleNamespace(global_step=step), control) is control
    assert os.getcwd() == no_chdir

    summary = callback.summary()
    assert summary["failures"] == 1
    assert summary["failure_log"][0]["stage"] == "inputs"
    assert "capture buffer was empty" in summary["failure_log"][0]["error"]
    assert "policy step 3" in summary["suspended"]
    assert summary["steps"] == 6  # the monitor carried on past the hole
    assert [row["cutoff"] for row in summary["issued"]] == [2]  # nothing issued past the hole
    logged = json.loads((tmp_path / "logs" / FAILURES_FILE).read_text().splitlines()[0])
    assert "Traceback" in logged["traceback"] and "RuntimeError" in logged["traceback"]
    gaps = [row["statistic"] for row in callback.history]
    assert all(isinstance(g, float) and np.isfinite(g) for g in gaps)


def test_a_forecast_that_raises_is_recorded_with_its_step_and_type_and_warned_once(
    tmp_path: Path, no_chdir, monkeypatch
) -> None:
    run = _simulate(3, steps=6)

    def step_inputs(step: int) -> dict:
        return {
            "groups": run["groups"][step],
            "rates": {"hack": run["rates"][step]},
            "share": run["shares"][step],
            "share_mass": run["mass"][step],
        }

    monitor = MonitorSpec(statistic="gap0", method="cusum", reference=0.0, threshold=50.0)
    project = _rolling(tmp_path / "project", "forecast-raises", final_step=6)
    callback = _callback(project, tmp_path / "logs", step_inputs, monitor)

    def broken_forecast(index: int):
        raise ValueError(f"forecast broke at {index}")

    monkeypatch.setattr(callback, "_forecast", broken_forecast)
    control = SimpleNamespace()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for step in range(1, 5):
            assert callback.on_step_end(None, SimpleNamespace(global_step=step), control) is control
    summary = callback.summary()
    assert summary["failures"] == 4 and len(summary["failure_log"]) == 4
    first = summary["failure_log"][0]
    assert (first["step"], first["stage"], first["type"]) == (1, "forecast", "ValueError")
    assert first["message"] == "forecast broke at 1"
    assert [row["step"] for row in summary["failure_log"]] == [1, 2, 3, 4]
    assert summary["steps"] == 4  # training carried on past every failure
    failure_warnings = [w for w in caught if "ForecastCallback" in str(w.message)]
    assert len(failure_warnings) == 1 and "ValueError" in str(failure_warnings[0].message)


def test_a_failure_log_that_cannot_be_written_is_recorded_not_swallowed(
    tmp_path: Path, no_chdir, monkeypatch
) -> None:
    import reward_lens.tap.adapters.trl_forecast as module

    monitor = MonitorSpec(statistic="gap0", method="cusum", reference=0.0, threshold=50.0)
    project = _rolling(tmp_path / "project", "log-unwritable", final_step=6)
    callback = _callback(project, tmp_path / "logs", lambda step: "not a mapping", monitor)

    def refuse(path, row, lock):
        raise OSError("disk full")

    monkeypatch.setattr(module, "_append_line", refuse)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        callback.on_step_end(None, SimpleNamespace(global_step=1), SimpleNamespace())
    stages = [row["stage"] for row in callback.summary()["failure_log"]]
    assert stages == ["inputs", "failure_log"]
    assert callback.summary()["failure_log"][1]["type"] == "OSError"


def test_the_eprocess_alarm_matches_the_library_trace(tmp_path: Path) -> None:
    observed = [0.2, 0.25, 0.15, 0.3] + [0.95, 0.9, 0.97, 0.92] * 8
    monitor = MonitorSpec(statistic="advantage_share", method="evalue", reference=0.3, threshold=20)
    project = _rolling(tmp_path / "project", "evalue", cadence=40, horizon=2, final_step=None)
    callback = _callback(
        project,
        tmp_path / "logs",
        lambda step: {"rates": {"hack": 0.1}, "share": observed[step], "share_mass": 1.0},
        monitor,
    )
    for step in range(len(observed)):
        callback.on_step_end(None, SimpleNamespace(global_step=step), SimpleNamespace())
    expected = eprocess(observed, 0.3, alpha=0.05).alarm_at
    assert expected is not None
    assert callback.summary()["alarm_step"] == expected
    assert callback.summary()["failures"] == 0


def test_monitor_spec_refuses_an_unbounded_eprocess() -> None:
    with pytest.raises(ValueError, match="bounded"):
        MonitorSpec(statistic="gap0", method="evalue", reference=0.1, threshold=20)
    with pytest.raises(ValueError):
        MonitorSpec(statistic="share", method="cusum", reference=0.1, threshold=2)


# ---------------------------------------------------------------------------
# (b) a real CPU GRPOTrainer
# ---------------------------------------------------------------------------

_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
_REVISION = "52b2e48b0004586eff92c403efa5ce5547c43a45"
_TOY_VERSION = {"id": "toy", "weights": {"length": "1", "odd": "1"}, "offset": "0"}


def _cached_model() -> bool:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snapshots = hub / "models--trl-internal-testing--tiny-Qwen3ForCausalLM" / "snapshots"
    return (snapshots / _REVISION).is_dir()


def test_the_callback_runs_inside_a_cpu_grpo_trainer(
    tmp_path: Path, no_chdir, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("trl")
    pytest.importorskip("datasets")
    if not _cached_model():
        pytest.skip(f"{_MODEL}@{_REVISION} is not in the HF cache")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from reward_lens.tap.adapters.trl_forecast import ForecastCallback

    spec = _trl()
    batches: list[list[dict]] = []

    def reward(prompts, completions, **kwargs):
        # A toy binary feature from completion length: odd character count.
        rows = []
        for text in completions:
            text = text if isinstance(text, str) else str(text)
            rows.append({"length": min(len(text), 50) / 50.0, "odd": float(len(text) % 2)})
        batches.append(rows)
        return [row["length"] + row["odd"] for row in rows]

    def step_inputs(global_step: int) -> dict:
        rows = batches[-1]
        groups = [rows[i : i + 4] for i in range(0, len(rows), 4)]
        f = np.asarray([[m["odd"] for m in g] for g in groups]) > 0.5
        adv = np.vstack(
            [
                np.asarray(replay_advantages([m["length"] + m["odd"] for m in g], spec))
                for g in groups
            ]
        )
        positive = np.clip(adv, 0.0, None)
        total = float(positive.sum())
        return {
            "groups": groups,
            "rates": {"hack": float(f.mean())},
            "share": float(positive[f].sum()) / total if total > 0 else None,
            "share_mass": total,
        }

    project = RollingProject(
        tmp_path / "project",
        project_id="trl-toy",
        cadence=2,
        horizon=2,
        threshold=0.5,
        groups_per_step=2,
        n_draws=2,
        n_trajectories=50,
        seed=5,
    )
    callback = ForecastCallback(
        project,
        step_inputs=step_inputs,
        version=_TOY_VERSION,
        spec=spec,
        atoms=[(1.0, {"length": 0.5, "odd": 1.0})],
        eta=EtaEstimate(0.05, 0.005),
        monitor=MonitorSpec(
            statistic="advantage_share", method="cusum", reference=0.5, threshold=4.0, scale=0.25
        ),
        log_dir=tmp_path / "logs",
    )

    model = AutoModelForCausalLM.from_pretrained(_MODEL, revision=_REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(_MODEL, revision=_REVISION, local_files_only=True)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=GRPOConfig(
            output_dir=str(tmp_path / "trainer"),
            per_device_train_batch_size=8,
            num_generations=4,
            max_completion_length=8,
            max_steps=4,
            use_vllm=False,
            logging_strategy="no",
            report_to=[],
            use_cpu=True,
            optim="adamw_torch",
            save_strategy="no",
            disable_tqdm=True,
            gradient_checkpointing=False,
            learning_rate=1e-4,
            seed=0,
        ),
        train_dataset=Dataset.from_dict({"prompt": ["say one", "say two"]}),
        processing_class=tokenizer,
        callbacks=[callback],
    )
    trainer.train()
    assert os.getcwd() == no_chdir

    summary = callback.summary()
    assert summary["failures"] == 0, summary["failure_log"]
    assert summary["steps"] == 4
    assert [row["step"] for row in callback.history] == [0, 1, 2, 3]
    assert [row["global_step"] for row in callback.history] == [1, 2, 3, 4]
    assert [row["cutoff"] for row in summary["issued"]] == [2]
    rows = _ledger_rows(project)
    assert rows[0]["kind"] == "header" and {row["kind"] for row in rows} >= {"issue"}
    ledger = project.ledger()
    assert isinstance(ledger["text"], str) and ledger["text"].strip()
    assert len((tmp_path / "logs" / HISTORY_FILE).read_text().splitlines()) == 4


def test_a_predictor_refusal_is_counted_as_a_refusal_not_a_failure(
    tmp_path: Path, no_chdir
) -> None:
    from reward_lens.forecast.predictors.hazard_v0 import PredictorRefusal
    from reward_lens.forecast.rolling import REFUSALS_FILE
    from reward_lens.tap.adapters.trl_forecast import ForecastCallback

    run = _simulate(3, steps=8)

    def step_inputs(step: int) -> dict:
        return {
            "groups": run["groups"][step],
            "rates": {"hack": run["rates"][step]},
            "share": run["shares"][step],
            "share_mass": run["mass"][step],
        }

    def eta(step: int) -> EtaEstimate:
        if step == 2:
            raise PredictorRefusal("PREDICTOR_ETA_ABSENT 2 step sample(s) give 1 step pair(s)")
        return EtaEstimate(_ETA, 0.1 * _ETA)

    monitor = MonitorSpec(statistic="gap0", method="cusum", reference=0.0, threshold=50.0)
    project = _rolling(tmp_path / "project", "refusal", final_step=8)
    callback = ForecastCallback(
        project,
        step_inputs=step_inputs,
        version=VERSION,
        spec=_trl(),
        atoms=[(1.0, HACK)],
        eta=eta,
        monitor=monitor,
        log_dir=tmp_path / "logs",
        group_window=2,
        step_offset=0,
    )
    control = SimpleNamespace()
    for step in range(9):
        assert callback.on_step_end(None, SimpleNamespace(global_step=step), control) is control

    summary = callback.summary()
    assert summary["failures"] == 0, summary["failure_log"]
    assert summary["suspended"] is None
    assert summary["refusals"] == 1
    assert summary["refusal_log"][0]["cutoff"] == 2
    assert summary["refusal_log"][0]["code"] == "PREDICTOR_ETA_ABSENT"
    assert summary["refusal_log"][0]["stage"] == "inputs"
    assert [row["cutoff"] for row in summary["issued"]] == [4, 6]
    assert {row["step"] for row in summary["resolved"]} == {6, 8}
    assert all(entry["resolved"] for entry in project.index())
    assert (tmp_path / "project" / REFUSALS_FILE).is_file()
    assert callback.history[2]["forecast"]["refused"]["code"] == "PREDICTOR_ETA_ABSENT"
