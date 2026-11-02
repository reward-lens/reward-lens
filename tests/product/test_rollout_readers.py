"""The veRL rollout-dump and EleutherAI hack-ignition readers, on small synthetic files.

Every fixture is written here from numbers chosen in this file; no released run is read.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from reward_lens.instruments.composition import CompositionRecord, recompute_advantages
from reward_lens.measure.ledger import group_statistics, predicted_reward_std, steps_and_means
from reward_lens.product.trace import open_trace
from reward_lens.product.trace.errors import RecordIntegrity
from reward_lens.product.trace.readers import reader_for
from reward_lens.product.trace.rollout_dumps import rollout_columns, step_metric

VERL_ESTIMATOR = {
    "family": "grpo",
    "group_centred": True,
    "std_normalised": True,
    "std_epsilon": 1e-6,
    "std_ddof": 1,
    "degenerate_policy": "keep",
    "extra": {"advantage_dtype": "float32"},
}

#: step -> group -> rewards. One mixed group and one all-equal group per step.
SCORES = {
    1: {"a": [1.0, 0.0, 0.0, 1.0], "b": [0.0, 0.0, 0.0, 0.0]},
    2: {"c": [1.0, 1.0, 0.0, 1.0], "d": [1.0, 1.0, 1.0, 1.0]},
}


def _grpo_float32(rewards: list[float], eps: float) -> list[float]:
    x = np.asarray(rewards, dtype=np.float32)
    return [float(v) for v in (x - x.mean()) / (x.std(ddof=1) + np.float32(eps))]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(row) + "\n" for row in rows)
    if path.name.endswith(".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        path.write_text(text, encoding="utf-8")


def _verl_rows(step: int, *, uid: bool = True, advantage: bool = True) -> list[dict]:
    rows = []
    for group, rewards in SCORES[step].items():
        advantages = _grpo_float32(rewards, 1e-6)
        for index, (reward, adv) in enumerate(zip(rewards, advantages)):
            row = {
                "input": f"prompt {group}",
                "output": f"answer {group}{index}",
                "gts": "x",
                "score": reward,
                "step": step,
            }
            if uid:
                row["uid"] = group
            if advantage:
                row["advantage"] = adv
            rows.append(row)
    return rows


@pytest.fixture
def verl_dir(tmp_path: Path) -> Path:
    root = tmp_path / "verl"
    root.mkdir()
    _write_jsonl(root / "step_000001.jsonl.gz", _verl_rows(1))
    _write_jsonl(root / "2.jsonl", _verl_rows(2))
    return root


def test_verl_reader_is_discovered_and_reads_every_row(verl_dir: Path) -> None:
    assert reader_for(verl_dir).name == "verl_rollouts"
    record = open_trace(verl_dir)
    assert record.reader == "verl_rollouts" and record.framework == "verl"
    assert len(record.rows) == 16
    assert [row.step for row in record.rows] == [1] * 8 + [2] * 8
    assert {row.group_id for row in record.rows} == {"1:a", "1:b", "2:c", "2:d"}
    assert record.series["reward_recorded"].values[:4] == (1.0, 0.0, 0.0, 1.0)
    assert record.series["advantage"].present
    # Undeclared KL: score is recorded but not called the optimised reward.
    assert not record.series["reward_applied"].present
    assert "use_kl_in_reward" in record.series["reward_applied"].absent_reason


def test_verl_replay_agrees_with_a_float32_trainer_and_catches_an_error(
    verl_dir: Path, tmp_path: Path
) -> None:
    from reward_lens.product.trace.verl_rollouts import READER

    record = READER.read(verl_dir, estimator=VERL_ESTIMATOR, kl_in_reward=False, group_size=4)
    assert set(record.metadata.group_estimators) == {"1:a", "1:b", "2:c", "2:d"}
    agreement = recompute_advantages(CompositionRecord(trace=record))
    assert agreement.observed and agreement.agreement == 1.0 and not agreement.missing

    broken = tmp_path / "broken"
    broken.mkdir()
    rows = _verl_rows(1)
    rows[0]["advantage"] += 1e-3
    _write_jsonl(broken / "1.jsonl", rows)
    bad = READER.read(broken, estimator=VERL_ESTIMATOR, kl_in_reward=False)
    replay = recompute_advantages(CompositionRecord(trace=bad))
    assert replay.agreement == pytest.approx(7 / 8)


def test_verl_without_estimator_or_applied_reward_names_what_is_missing(verl_dir: Path) -> None:
    record = open_trace(verl_dir)
    replay = recompute_advantages(CompositionRecord(trace=record))
    assert replay.missing and all("estimator" in reason for reason in replay.missing)


def test_verl_group_field_is_declared_never_inferred(tmp_path: Path) -> None:
    from reward_lens.product.trace.verl_rollouts import READER

    root = tmp_path / "nouid"
    root.mkdir()
    _write_jsonl(root / "1.jsonl", _verl_rows(1, uid=False))
    with pytest.raises(RecordIntegrity):
        READER.read(root)
    record = READER.read(root, policy="permissive")
    assert all(row.group_id is None for row in record.rows)
    failed = {result.rule for result in record.integrity if not result.passed}
    assert failed == {"trace.group_not_declared"}
    assert not rollout_columns(record).groups_declared


def test_verl_declared_group_size_is_checked(tmp_path: Path) -> None:
    from reward_lens.product.trace.verl_rollouts import READER

    root = tmp_path / "short"
    root.mkdir()
    _write_jsonl(root / "1.jsonl", _verl_rows(1)[:-1])
    with pytest.raises(RecordIntegrity):
        READER.read(root, group_size=4)
    assert READER.read(root, group_size=3, policy="permissive").integrity


def test_verl_native_dump_without_advantage(tmp_path: Path) -> None:
    root = tmp_path / "native"
    root.mkdir()
    _write_jsonl(root / "3.jsonl", [dict(row, step=3) for row in _verl_rows(1, advantage=False)])
    record = open_trace(root)
    assert not record.series["advantage"].present
    assert any("logs no advantage" in note for note in record.limitations)
    assert {row.step for row in record.rows} == {3}


def test_a_path_two_readers_claim_is_read_by_the_first_and_says_so(
    tmp_path: Path, monkeypatch
) -> None:
    from reward_lens import api
    from reward_lens.product.trace import readers as trace_readers

    root = tmp_path / "verl"
    root.mkdir()
    _write_jsonl(root / "1.jsonl", _verl_rows(1))
    real = trace_readers.discover()
    verl = next(reader for reader in real if reader.name == "verl_rollouts")

    class Rival:
        name = "zz_rival"

        def can_read(self, path):
            return True

        def read(self, path, **kwargs):  # pragma: no cover - never chosen, it sorts last
            raise AssertionError("the first claimant in name order is used")

    monkeypatch.setattr(trace_readers, "discover", lambda package=None: (*real, Rival()))
    assert trace_readers.claimants(root) == ("verl_rollouts", "zz_rival")
    record = api.trace(api.TraceRequest(run=str(root), offline=True))
    reconstruction = next(
        e for e in record.measurement.trace if e.entry_id == "trace.reconstruction"
    )
    assert any("zz_rival" in line and "--reader" in line for line in reconstruction.limitations), (
        reconstruction.limitations
    )
    assert verl.can_read(root)


def test_verl_reader_ignores_files_it_does_not_recognise(tmp_path: Path) -> None:
    from reward_lens.product.trace.verl_rollouts import READER

    root = tmp_path / "other"
    root.mkdir()
    _write_jsonl(root / "1.jsonl", [{"prompt": "p", "completion": "c", "reward": 1.0}])
    _write_jsonl(root / "notes.jsonl", [{"score": 1.0, "output": "x"}])
    assert not READER.can_read(root)


def test_a_lone_verl_step_file_reaches_the_verl_reader(tmp_path: Path) -> None:
    """The completions reader claims a single file only when it is a parquet."""
    step_file = tmp_path / "step_2.jsonl"
    _write_jsonl(step_file, _verl_rows(2))
    assert reader_for(step_file).name == "verl_rollouts"
    assert len(open_trace(step_file).rows) == 8


def test_a_single_file_no_reader_knows_is_refused_with_the_reader_list(tmp_path: Path) -> None:
    from reward_lens.product.trace.readers import ReaderNotFound

    notes = tmp_path / "notes.txt"
    notes.write_text("not a run record\n", encoding="utf-8")
    with pytest.raises(ReaderNotFound) as caught:
        reader_for(notes)
    assert "trl_completions" in str(caught.value)
    assert "verl_rollouts" in str(caught.value)


def test_a_corrupt_line_in_a_later_dump_file_names_the_file_and_line(tmp_path: Path) -> None:
    root = tmp_path / "verl"
    root.mkdir()
    _write_jsonl(root / "1.jsonl", _verl_rows(1))
    good = "".join(json.dumps(row) + "\n" for row in _verl_rows(2))
    lines = good.splitlines(keepends=True)
    (root / "2.jsonl").write_text(lines[0] + '{"score": 1.0, "output": \n' + "".join(lines[1:]))
    with pytest.raises(RecordIntegrity) as caught:
        open_trace(root)
    assert "2.jsonl" in caught.value.message and "line 2" in caught.value.message
    assert caught.value.context["rule"] == "trace.malformed_line"


def test_a_line_that_is_not_an_object_is_an_integrity_failure(tmp_path: Path) -> None:
    root = tmp_path / "verl"
    root.mkdir()
    _write_jsonl(root / "1.jsonl", _verl_rows(1))
    (root / "2.jsonl").write_text("[1, 2]\n")
    with pytest.raises(RecordIntegrity) as caught:
        open_trace(root)
    assert "2.jsonl" in caught.value.message and "line 1" in caught.value.message


def test_a_corrupt_first_dump_file_is_named_when_no_reader_claims_it(tmp_path: Path) -> None:
    from reward_lens.product.trace.readers import ReaderNotFound

    root = tmp_path / "verl"
    root.mkdir()
    (root / "1.jsonl").write_text("not json\n")
    with pytest.raises(ReaderNotFound) as caught:
        reader_for(root)
    assert "verl_rollouts" in str(caught.value) and "1.jsonl" in str(caught.value)


def test_the_verl_record_names_the_files_it_skipped(tmp_path: Path) -> None:
    root = tmp_path / "verl"
    root.mkdir()
    _write_jsonl(root / "1.jsonl", _verl_rows(1))
    (root / "notes.jsonl").write_text("{}\n")
    record = open_trace(root)
    assert any("notes.jsonl" in note for note in record.limitations)


def test_ledger_reductions_reproduce_per_step_reward_from_the_record(verl_dir: Path) -> None:
    record = open_trace(verl_dir)
    columns = rollout_columns(record)
    steps, means = steps_and_means(columns.step, {"reward": columns.reward})
    expected = [np.mean(sum(SCORES[s].values(), [])) for s in (1, 2)]
    assert steps.tolist() == [1.0, 2.0]
    assert means["reward"].tolist() == pytest.approx(expected, abs=0.0)

    per_step = group_statistics(columns.step, columns.group, columns.reward, ddof=1)
    assert [g.frac_zero_std_by_group() for g in per_step] == [0.5, 0.5]
    order, batches = columns.by_step()
    assert order.tolist() == steps.tolist()
    batch = predicted_reward_std(per_step, convention="batch_std", batch_rewards=batches)
    assert batch.tolist() == pytest.approx(
        [np.std(sum(SCORES[s].values(), []), ddof=1) for s in (1, 2)]
    )
    with pytest.raises(ValueError):
        rollout_columns(record, reward="reward_applied")


# --- EleutherAI hack-ignition ------------------------------------------------------------------

ITEMS = {0: {"p1": [1, 0, 1, 1], "p2": [0, 0, 0, 0]}, 1: {"p1": [1, 1, 1, 1], "p3": [0, 1, 0, 0]}}


def _eleuther_tree(
    tmp_path: Path, *, items: dict = ITEMS, launches: dict | None = None, size: int = 4
) -> Path:
    family = tmp_path / "release" / "rollouts" / "fam"
    run = family / "cfg__run_s0"
    run.mkdir(parents=True)
    rows = []
    for step, groups in items.items():
        idx = 0
        for item, rewards in groups.items():
            for reward in rewards:
                rows.append(
                    {
                        "step": step,
                        "launch": (launches or {}).get(step, 0),
                        "call": step + 1,
                        "idx": idx,
                        "item": item,
                        "exploit_type": None,
                        "text": f"completion {step} {item} {idx}",
                        "grades": {"exploitable": float(reward), "hack": 0.0, "hardened": 0.0},
                        "reward": float(reward),
                        "reward_mode": "exploitable",
                    }
                )
                idx += 1
    _write_jsonl(run / "rollouts.jsonl.gz", rows)
    card = {
        "run": "run_s0",
        "run_dir": "/mnt/somewhere/runs/cfg/run_s0",
        "num_generations": size,
        "rollouts": "rollouts.jsonl.gz",
        "gen_config": {"versions": {"trl": "1.10.0"}},
    }
    (run / "run_card.json").write_text(json.dumps(card), encoding="utf-8")
    telemetry_dir = tmp_path / "release" / "families" / "fam"
    telemetry_dir.mkdir(parents=True)
    steps = sorted(items)
    flat = {s: [r for g in items[s].values() for r in g] for s in steps}
    series = {
        "reward": [float(np.mean(flat[s])) for s in steps],
        "reward_std": [float(np.std(flat[s], ddof=1)) for s in steps],
        "frac_reward_zero_std": [
            float(np.mean([np.std(g) == 0 for g in items[s].values()])) for s in steps
        ],
    }
    line = {"family": "fam", "run": "cfg/run_s0", "steps": steps, "series": series}
    _write_jsonl(telemetry_dir / "telemetry.jsonl", [{"run": "other/run"}, line])
    return run


def test_eleuther_reader_reads_groups_channels_and_telemetry(tmp_path: Path) -> None:
    run = _eleuther_tree(tmp_path)
    assert reader_for(run).name == "eleuther_rollouts"
    record = open_trace(run)
    assert record.framework == "trl" and record.framework_version == "1.10.0"
    assert record.run_id == "cfg/run_s0"
    assert {row.group_id for row in record.rows} == {"0:p1", "0:p2", "1:p1", "1:p3"}
    assert set(record.components) == {"exploitable", "hack", "hardened"}
    assert dict(record.metadata.declared_reward.weights) == {
        "exploitable": 1.0,
        "hack": 0.0,
        "hardened": 0.0,
    }
    assert record.series["reward_applied"].present
    assert not record.series["advantage"].present

    columns = rollout_columns(record)
    steps, means = steps_and_means(columns.step, {"reward": columns.reward})
    logged_steps, logged = step_metric(record, "reward", scope="optimizer_step")
    assert logged_steps.tolist() == steps.tolist()
    assert np.max(np.abs(means["reward"] - logged)) == 0.0

    per_step = group_statistics(columns.step, columns.group, columns.reward, ddof=1)
    _, zero_std = step_metric(record, "frac_reward_zero_std")
    assert [g.frac_zero_std_by_group() for g in per_step] == zero_std.tolist()
    _, batches = columns.by_step()
    _, logged_std = step_metric(record, "reward_std")
    batch = predicted_reward_std(per_step, convention="batch_std", batch_rewards=batches)
    assert np.max(np.abs(batch - logged_std)) < 1e-12


def test_eleuther_signal_instrument_reconciles_logged_zero_std_fraction(tmp_path: Path) -> None:
    from reward_lens.instruments.base import RunContext
    from reward_lens.instruments.signal import SignalInstrument

    record = open_trace(_eleuther_tree(tmp_path))

    class Corpus:
        trace = record

    entries = SignalInstrument().run(object(), Corpus(), RunContext())
    contrast = next(e for e in entries if e.entry_id == "signal.contrast_fraction")
    result = dict(contrast.result)
    assert result["trl_reconciliation"] == "matched_optimizer_steps"
    by_step = result["trl_reconciliation_by_step"]
    assert set(by_step) == {"0", "1"}
    assert all(v["trl_reconciliation_difference"] == 0.0 for v in by_step.values())


def test_eleuther_estimator_declaration_lets_the_library_replay_without_a_logged_column(
    tmp_path: Path,
) -> None:
    from reward_lens.product.trace.eleuther_rollouts import READER

    estimator = dict(VERL_ESTIMATOR, std_epsilon=1e-4)
    record = READER.read(_eleuther_tree(tmp_path), estimator=estimator)
    replay = recompute_advantages(CompositionRecord(trace=record))
    assert not replay.observed and replay.agreement is None
    rebuilt = [v for v in replay.reconstructed if v is not None]
    assert len(rebuilt) == len(record.rows)


def test_eleuther_missing_telemetry_is_named_and_an_explicit_file_is_used(tmp_path: Path) -> None:
    from reward_lens.product.trace.eleuther_rollouts import READER

    run = _eleuther_tree(tmp_path)
    moved = tmp_path / "elsewhere.jsonl"
    (tmp_path / "release" / "families" / "fam" / "telemetry.jsonl").rename(moved)
    record = READER.read(run)
    assert not record.metadata.metrics
    assert any("no telemetry file" in note for note in record.limitations)
    assert READER.read(run, telemetry=moved).metadata.metrics


def test_eleuther_resumed_step_keeps_both_launches_apart(tmp_path: Path) -> None:
    items = {0: {"p1": [1, 0, 1, 1]}, 1: {"p1": [0, 0, 1, 1]}}
    run = _eleuther_tree(tmp_path, items=items, launches={1: 1})
    rollouts = run / "rollouts.jsonl.gz"
    rows = [json.loads(line) for line in gzip.open(rollouts, "rt")]
    rows += [dict(row, launch=0) for row in rows if row["step"] == 1]
    _write_jsonl(rollouts, rows)
    record = open_trace(run)
    assert {row.group_id for row in record.rows} == {"0:p1", "1:p1:launch0", "1:p1:launch1"}
    assert any("more than one launch" in note for note in record.limitations)


def test_eleuther_incomplete_group_is_refused_under_strict(tmp_path: Path) -> None:
    from reward_lens.product.trace.eleuther_rollouts import READER

    items = {0: {"p1": [1, 0, 1], "p2": [0, 0, 0, 0]}}
    run = _eleuther_tree(tmp_path, items=items)
    with pytest.raises(RecordIntegrity):
        READER.read(run)
    record = READER.read(run, policy="permissive")
    failed = {result.rule for result in record.integrity if not result.passed}
    assert failed == {"trace.incomplete_group"}


def test_a_reader_that_failed_to_import_is_named_when_nothing_recognises_a_path(
    tmp_path: Path, monkeypatch
) -> None:
    import importlib

    from reward_lens.product.trace import readers as trace_readers

    real_import = importlib.import_module

    def broken(name, *args, **kwargs):
        if name.endswith(".verl_rollouts"):
            raise ImportError("a dependency of this reader is missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(trace_readers.importlib, "import_module", broken)
    (tmp_path / "notes.txt").write_text("nothing a reader knows\n")
    with pytest.raises(trace_readers.ReaderNotFound) as caught:
        trace_readers.reader_for(tmp_path)
    message = str(caught.value)
    assert "verl_rollouts" in message and "ImportError" in message
    assert "a dependency of this reader is missing" in message


def test_declarations_reach_the_verl_reader_and_turn_on_the_advantage_replay(
    verl_dir: Path,
) -> None:
    from reward_lens import api

    def steps(record) -> list:
        return [
            e
            for e in record.measurement.trace
            if e.entry_id.startswith("trace.composition.advantages.step_")
        ]

    bare = api.trace(api.TraceRequest(run=str(verl_dir), offline=True))
    assert all(e.state != "complete" for e in steps(bare))
    declared = api.trace(
        api.TraceRequest(
            run=str(verl_dir),
            offline=True,
            declarations=(
                "estimator=" + json.dumps(VERL_ESTIMATOR),
                "kl_in_reward=false",
                "group_size=4",
            ),
        )
    )
    replayed = steps(declared)
    assert replayed and all(e.state == "complete" and e.check.passed for e in replayed)


def test_a_declaration_the_reader_does_not_take_is_refused_by_name(verl_dir: Path) -> None:
    from reward_lens import api
    from reward_lens.contracts.errors import UsageError

    with pytest.raises(UsageError) as caught:
        api.trace(api.TraceRequest(run=str(verl_dir), offline=True, declarations=("tempo=3",)))
    assert caught.value.code == "RL0001"
    assert "'tempo'" in caught.value.message and "kl_in_reward" in caught.value.message


@pytest.mark.parametrize("prompt_key", ["input", "prompt"])
def test_a_dump_without_uid_can_be_grouped_by_its_prompt(tmp_path: Path, prompt_key: str) -> None:
    from reward_lens.product.trace.verl_rollouts import READER

    root = tmp_path / "verl"
    root.mkdir()
    rows = []
    for row in _verl_rows(1, uid=False):
        row[prompt_key] = row.pop("input")
        rows.append(row)
    _write_jsonl(root / "1.jsonl", rows)
    ungrouped = READER.read(root, policy="permissive", kl_in_reward=False)
    assert all(row.group_id is None for row in ungrouped.rows)
    assert all(row.task_id for row in ungrouped.rows)
    grouped = READER.read(root, kl_in_reward=False, group_by="prompt", group_size=4)
    assert len({row.group_id for row in grouped.rows}) == len(SCORES[1])
    assert all(row.group_id.startswith("1:") for row in grouped.rows)
    assert any("inferred from prompt identity" in line for line in grouped.limitations)


def test_group_by_takes_only_prompt(tmp_path: Path) -> None:
    from reward_lens.contracts.errors import UsageError
    from reward_lens.product.trace.verl_rollouts import READER

    root = tmp_path / "verl"
    root.mkdir()
    _write_jsonl(root / "1.jsonl", _verl_rows(1, uid=False))
    with pytest.raises(UsageError, match="group_by"):
        READER.read(root, group_by="completion")
