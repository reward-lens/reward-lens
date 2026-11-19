"""The public trace route delivers the source record it just read."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _write_trl_completions(directory: Path) -> Path:
    parquet = pytest.importorskip("pyarrow.parquet")
    pyarrow = pytest.importorskip("pyarrow")
    directory.mkdir(parents=True)
    path = directory / "completions_00000.parquet"
    parquet.write_table(
        pyarrow.table(
            {
                "step": [0, 0, 0, 0],
                "prompt": ["same"] * 4,
                "completion": ["a", "b", "c", "d"],
                "length_reward": [0.0, 1.0, 2.0, 3.0],
                "format_reward": [1.0, 1.0, 1.0, 1.0],
                "group": ["g0"] * 4,
                "advantage": [-1.5, -0.5, 0.5, 1.5],
            }
        ),
        path,
    )
    return directory


_UNGROUPED = (
    "--reward-function",
    "length_reward",
    "--reward-function",
    "format_reward",
    "--extra-column",
    "group",
)


def test_an_ungrouped_parquet_is_refused_and_the_remedy_names_a_flag_trace_has(
    cli, tmp_path: Path
) -> None:
    from reward_lens.cli.verbs.trace import trace as trace_command

    run_dir = _write_trl_completions(tmp_path / "trl-run")
    result = cli("trace", run_dir.name, *_UNGROUPED, "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    assert json.loads(result.stdout)["error"]["code"] == "RL0611"
    assert "--read-policy permissive" in result.stderr
    flags = {opt for param in trace_command.params for opt in getattr(param, "opts", ())}
    assert "--read-policy" in flags


def test_a_permissive_read_records_the_violation_instead_of_refusing(cli, tmp_path: Path) -> None:
    run_dir = _write_trl_completions(tmp_path / "trl-run")
    result = cli(
        "trace",
        run_dir.name,
        *_UNGROUPED,
        "--read-policy",
        "permissive",
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert result.exit_code != 4, (result.stdout, result.stderr)
    document = json.loads(result.stdout)
    record = json.loads((run_dir / document["artifacts"]["assay"]).read_text("utf-8"))
    entries = {e["entry_id"]: e for e in record["measurement"]["trace"]}
    assert '"policy": "permissive"' in json.dumps(entries["trace.reconstruction"])
    assert entries["trace.integrity"]["check"]["passed"] is False
    assert "group_not_declared" in json.dumps(entries["trace.integrity"])


def test_trace_cli_forwards_declared_trl_partition_and_delivers_its_assay(
    cli, tmp_path: Path
) -> None:
    run_dir = _write_trl_completions(tmp_path / "trl-run")
    result = cli(
        "trace",
        run_dir.name,
        "--reward-function",
        "length_reward",
        "--reward-function",
        "format_reward",
        "--extra-column",
        "group",
        "--weight",
        "length_reward=0.5",
        "--weight",
        "format_reward=2",
        "--group-column",
        "group",
        "--group-size",
        "4",
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert result.exit_code == 2, (result.stdout, result.stderr)
    document = json.loads(result.stdout)
    assert document["command"] == "trace"
    assert document["artifacts"]
    # Trace artifacts are named from the source run, as `artifacts_for_record` names every
    # record from its own project root. The command's CWD is only where the relative run path was
    # resolved, not the base of the envelope paths.
    assay = run_dir / document["artifacts"]["assay"]
    report = run_dir / document["artifacts"]["report"]
    assert assay.is_file()
    assert report.is_file()
    payload = json.loads(assay.read_text(encoding="utf-8"))
    assert payload["measurement"]["trace"]
    assert payload["measurement"]["trace"][0]["result"]["reader"] == "trl_completions"


def test_trace_text_names_its_trace_evidence(cli, tmp_path: Path) -> None:
    run_dir = _write_trl_completions(tmp_path / "trl-run")
    result = cli(
        "trace",
        run_dir.name,
        "--reward-function",
        "length_reward",
        "--reward-function",
        "format_reward",
        "--extra-column",
        "group",
        "--group-column",
        "group",
        "--group-size",
        "4",
        "--format",
        "text",
        cwd=tmp_path,
    )
    assert result.exit_code == 2, (result.stdout, result.stderr)
    assert "  Run       " in result.stdout
    assert "trl_completions" in result.stdout
    assert "  Record    " in result.stdout and "assays/" in result.stdout


def _fixture_copy(tmp_path: Path, name: str) -> Path:
    import shutil

    source = Path(__file__).resolve().parents[1] / "fixtures" / "grpo_run" / name
    copy = tmp_path / name
    shutil.copytree(source, copy)
    return copy


def _screen_lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.splitlines()]


def test_trace_text_leads_with_its_answer_and_names_every_check_that_ran(
    cli, tmp_path: Path
) -> None:
    _fixture_copy(tmp_path, "checked")
    result = cli("trace", "checked", "--format", "text", cwd=tmp_path)
    assert result.exit_code == 0, (result.stdout, result.stderr)
    lines = _screen_lines(result.stdout)
    heads = [line[:16] for line in lines if line.startswith("  ") and line[2:3].strip()]
    assert heads[:3] == ["  Run       chec", "  Answer    INCO", "  Read      16 r"]
    order = [
        "  ✔ advantages    ran on 2 of 2 steps and agrees on each",
        "  ✔ loss          ran on 2 of 2 steps and agrees on each",
        "  ✔ weights       ran on 2 of 2 steps and agrees on each",
        "  ✔ integrity     all 7 record rules hold over 16 rows",
        "  Verdict   qualified",
        "  Report    ./checked/assays/trace-",
        "  Record    ./checked/assays/trace-",
        "  Rows      ./checked/assays/trace-rows-",
    ]
    positions = [next(i for i, line in enumerate(lines) if line.startswith(want)) for want in order]
    assert positions == sorted(positions), lines
    assert "Read      16 rows  ·  2 steps  ·  4 groups" in result.stdout
    assert "'independent_outcome'" in result.stdout
    assert "does not check that the reward was right" in " ".join(line.strip() for line in lines)
    # None of the audit's panels is drawn: they are named once as not part of trace.
    assert not any(line.startswith("  ○ validity") for line in lines)
    assert sum("not measured: no evidence was supplied" in line for line in lines) == 0


def test_trace_without_an_outcome_component_says_which_it_needs_and_how_to_name_one(
    cli, tmp_path: Path
) -> None:
    _fixture_copy(tmp_path, "checked")
    result = cli("trace", "checked", "--format", "text", cwd=tmp_path)
    joined = " ".join(line.strip() for line in result.stdout.splitlines())
    assert "Answer    INCONCLUSIVE_INPUTS" in result.stdout
    assert "'independent_outcome'" in joined and "--outcome-column" in joined
    assert "length_reward, shadow_reward, vowel_reward" in joined


def test_trace_outcome_column_reads_the_named_component(cli, tmp_path: Path) -> None:
    _fixture_copy(tmp_path, "checked")
    result = cli(
        "trace", "checked", "--outcome-column", "shadow_reward", "--format", "json", cwd=tmp_path
    )
    assert result.exit_code == 0, (result.stdout, result.stderr)
    document = json.loads(result.stdout)
    record = json.loads((tmp_path / "checked" / document["artifacts"]["assay"]).read_text("utf-8"))
    (fiveway,) = [e for e in record["measurement"]["trace"] if e["entry_id"] == "trace.fiveway"]
    answer = fiveway["result"]["answer"]
    assert answer["outcome_component"] == "shadow_reward"
    assert "rank correlation between the applied reward and 'shadow_reward'" in answer["reason"]
    assert "over 16 rows" in answer["reason"]


def test_trace_text_gives_each_check_that_could_not_run_its_reason_and_remedy(
    cli, tmp_path: Path
) -> None:
    _fixture_copy(tmp_path, "short")
    result = cli("trace", "short", "--format", "text", cwd=tmp_path)
    assert result.exit_code == 2, (result.stdout, result.stderr)
    lines = _screen_lines(result.stdout)
    for label in ("advantages", "loss", "weights"):
        (at,) = [i for i, line in enumerate(lines) if line.startswith(f"  ○ {label:<14}")]
        assert "not run: steps 0 to 11:" in lines[at]
        assert any(line.strip().startswith("to run it:") for line in lines[at + 1 : at + 6])
    assert "  Verdict   unresolved" in lines
    assert "  ✔ integrity     all 7 record rules hold over 96 rows" in lines


def test_trace_text_and_json_tell_the_same_story(cli, tmp_path: Path) -> None:
    _fixture_copy(tmp_path, "short")
    text = cli("trace", "short", "--format", "text", cwd=tmp_path)
    document = json.loads(cli("trace", "short", "--format", "json", cwd=tmp_path).stdout)
    assert f"  Verdict   {document['decision']['state']}" in text.stdout
    absent = {
        row["entry_id"].split(".")[2]
        for row in document["holes"]
        if row["entry_id"].startswith("trace.composition.")
    }
    labels = {"advantages": "advantages", "scalar_loss": "loss", "applied_weight": "weights"}
    shown = {
        family for family, label in labels.items() if f"  ○ {label:<14}not run:" in text.stdout
    }
    assert shown == absent == set(labels)


def test_trace_cli_refuses_a_nonfinite_weight_before_it_reads_a_run(cli) -> None:
    result = cli("trace", "missing-run", "--weight", "length_reward=nan", "--format", "json")
    assert result.exit_code == 4
    assert "weights" in result.stderr
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "RL0003"


def test_trace_cli_refuses_trl_extras_without_an_explicit_reward_partition(
    cli, tmp_path: Path
) -> None:
    run_dir = _write_trl_completions(tmp_path / "trl-run")
    result = cli(
        "trace",
        run_dir.name,
        "--extra-column",
        "group",
        "--group-column",
        "group",
        "--group-size",
        "4",
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert result.exit_code == 4
    assert "reward-function" in result.stderr
    assert not (run_dir / "assays").exists(), result.stdout


def test_trace_cli_reads_a_bare_run_directory_by_absolute_path(cli, tmp_path: Path) -> None:
    import shutil

    source = Path(__file__).resolve().parents[1] / "fixtures" / "grpo_run" / "short" / "runs"
    run_dir = tmp_path / "copy" / "run_8a8c7e29274db0a681313b48dbd1eb63"
    shutil.copytree(source / run_dir.name, run_dir)
    result = cli("trace", str(run_dir), "--json", "--offline", "--non-interactive", cwd=tmp_path)
    document = json.loads(result.stdout)
    assert result.exit_code == 2, result.stderr
    assert document["error"] is None
    assert document["decision"]["reasons"] == ["required_missing:trace.composition"]
    assert all(row["section"] == "trace" for row in document["holes"])
    payload = json.loads((run_dir / document["artifacts"]["assay"]).read_text(encoding="utf-8"))
    assert [s for s, entries in payload["measurement"].items() if entries] == ["trace"]


@pytest.mark.parametrize("flag", ["--dry-run", "-n"])
def test_trace_refuses_dry_run_and_writes_nothing(cli, tmp_path: Path, flag: str) -> None:
    import shutil

    source = Path(__file__).resolve().parents[1] / "fixtures" / "grpo_run" / "short"
    shutil.copytree(source, tmp_path / "run")
    before = _tree(tmp_path)
    result = cli("trace", "run", flag, "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    assert json.loads(result.stdout)["error"]["code"] == "RL0001"
    assert "dry run" in result.stderr
    assert _tree(tmp_path) == before


def _verl_dump(root: Path) -> Path:
    root.mkdir()
    rows = [
        {"input": "p", "output": f"o{i}", "score": float(i), "uid": "a", "step": 1}
        for i in range(4)
    ]
    (root / "1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root


def test_trace_reader_flag_reads_with_the_named_reader(cli, tmp_path: Path) -> None:
    run = _verl_dump(tmp_path / "verl")
    result = cli("trace", "verl", "--reader", "verl_rollouts", "--format", "json", cwd=tmp_path)
    assert result.exit_code != 4, (result.stdout, result.stderr)
    document = json.loads(result.stdout)
    record = json.loads((run / document["artifacts"]["assay"]).read_text("utf-8"))
    (reconstruction,) = [
        e for e in record["measurement"]["trace"] if e["entry_id"] == "trace.reconstruction"
    ]
    assert '"reader": "verl_rollouts"' in json.dumps(reconstruction)


def test_trace_reader_flag_refuses_an_unknown_name_and_lists_the_readers(
    cli, tmp_path: Path
) -> None:
    _verl_dump(tmp_path / "verl")
    result = cli("trace", "verl", "--reader", "nosuch", "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    joined = " ".join(result.stderr.split())
    assert "nosuch" in joined and "verl_rollouts" in joined and "run_record" in joined


def test_trace_reader_flag_refuses_a_reader_that_does_not_recognise_the_input(
    cli, tmp_path: Path
) -> None:
    _verl_dump(tmp_path / "verl")
    result = cli("trace", "verl", "--reader", "run_record", "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    assert "run_record" in " ".join(result.stderr.split())


def test_trace_declare_reaches_the_reader_and_refuses_a_key_it_does_not_take(
    cli, tmp_path: Path
) -> None:
    _verl_dump(tmp_path / "verl")
    taken = cli(
        "trace", "verl", "--declare", "kl_in_reward=false", "--format", "json", cwd=tmp_path
    )
    assert taken.exit_code != 4, (taken.stdout, taken.stderr)
    refused = cli("trace", "verl", "--declare", "tempo=3", "--format", "json", cwd=tmp_path)
    assert refused.exit_code == 4, (refused.stdout, refused.stderr)
    joined = " ".join(refused.stderr.split())
    assert "tempo" in joined and "verl_rollouts" in joined and "kl_in_reward" in joined


def test_trace_cli_names_the_file_and_line_of_a_corrupt_rollout_dump(cli, tmp_path: Path) -> None:
    root = tmp_path / "verl"
    root.mkdir()
    row = {"input": "p", "output": "o", "score": 1.0, "uid": "a", "step": 1}
    (root / "1.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (root / "2.jsonl").write_text(json.dumps(row) + "\n{broken\n", encoding="utf-8")
    result = cli("trace", "verl", "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    assert json.loads(result.stdout)["error"]["code"] == "RL0611"
    assert "2.jsonl" in result.stderr and "line 2" in result.stderr
    assert not (root / "assays").exists()


def test_trace_envelope_lists_every_hole_the_record_holds(cli, tmp_path: Path) -> None:
    import shutil

    source = Path(__file__).resolve().parents[1] / "fixtures" / "grpo_run" / "short"
    shutil.copytree(source, tmp_path / "run")
    result = cli("trace", "run", "--format", "json", cwd=tmp_path)
    assert result.exit_code == 2, (result.stdout, result.stderr)
    document = json.loads(result.stdout)
    record = json.loads((tmp_path / "run" / document["artifacts"]["assay"]).read_text("utf-8"))
    assert record["holes"], "the short fixture records holes"
    assert [row["entry_id"] for row in document["holes"]] == [
        hole["entry_id"] for hole in record["holes"]
    ]
    for row, hole in zip(document["holes"], record["holes"]):
        assert row["section"] == "trace"
        assert row["state"] == hole["state"]
        assert row["missing"] and row["remedy"]


@pytest.mark.parametrize("name", ["nosuch", "runs/nosuch", "/nosuch-trace-run"])
def test_trace_cli_refuses_a_path_that_does_not_exist(cli, tmp_path: Path, name: str) -> None:
    result = cli("trace", name, "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "RL0136"
    assert name in result.stderr
    assert "does not exist" in result.stderr
    assert not any(tmp_path.iterdir())


def test_trace_cli_refuses_a_layout_no_reader_recognises(cli, tmp_path: Path) -> None:
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "notes.txt").write_text("not a run record\n", encoding="utf-8")
    result = cli("trace", "notes", "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    assert json.loads(result.stdout)["error"]["code"] == "RL0136"
    assert "run_record" in result.stderr and "verl_rollouts" in result.stderr
    assert sorted(path.name for path in folder.iterdir()) == ["notes.txt"]


def _tree(root: Path) -> dict[str, str]:
    """Every file and folder under `root`, with the sha256 of each file."""
    import hashlib

    return {
        str(path.relative_to(root)): (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "dir"
        )
        for path in sorted(root.rglob("*"))
    }


def _set_writable(root: Path, writable: bool) -> None:
    import os
    import stat

    for path in [root, *root.rglob("*")]:
        mode = path.stat().st_mode
        bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
        os.chmod(path, (mode | stat.S_IWUSR) if writable else (mode & ~bits))


@pytest.fixture
def read_only_run(tmp_path: Path):
    """A copy of the short fixture run with every write bit cleared, restored at teardown."""
    import os
    import shutil

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("permission bits do not stop root from writing")
    source = Path(__file__).resolve().parents[1] / "fixtures" / "grpo_run" / "short"
    copy = tmp_path / "sealed"
    shutil.copytree(source, copy)
    _set_writable(copy, False)
    yield copy
    _set_writable(copy, True)


def test_trace_cli_refuses_a_read_only_run_and_names_out(
    cli, tmp_path: Path, read_only_run
) -> None:
    before = _tree(read_only_run)
    result = cli("trace", "sealed", "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    assert json.loads(result.stdout)["error"]["code"] == "RL0140"
    assert "--out" in result.stderr
    assert "RL0900" not in result.stdout + result.stderr
    assert _tree(read_only_run) == before


def test_trace_cli_out_writes_only_into_out(cli, tmp_path: Path, read_only_run) -> None:
    before = _tree(read_only_run)
    result = cli("trace", "sealed", "--out", "results", "--format", "json", cwd=tmp_path)
    assert result.exit_code == 2, (result.stdout, result.stderr)
    assert _tree(read_only_run) == before
    document = json.loads(result.stdout)
    out = tmp_path / "results"
    assay = out / document["artifacts"]["assay"]
    assert assay.is_file() and assay.is_relative_to(out)
    assert (out / document["artifacts"]["report"]).is_file()
    assert (out / document["artifacts"]["rows"]).is_file()
    text = cli("trace", "sealed", "--out", "results", "--format", "text", cwd=tmp_path)
    assert "results/assays/trace-" in text.stdout
    assert _tree(read_only_run) == before


def test_trace_cli_out_must_not_be_a_file(cli, tmp_path: Path) -> None:
    import shutil

    source = Path(__file__).resolve().parents[1] / "fixtures" / "grpo_run" / "short"
    shutil.copytree(source, tmp_path / "run")
    (tmp_path / "taken").write_text("x", encoding="utf-8")
    result = cli("trace", "run", "--out", "taken", "--format", "json", cwd=tmp_path)
    assert result.exit_code == 4, (result.stdout, result.stderr)
    assert json.loads(result.stdout)["error"]["code"] == "RL0136"
    assert not (tmp_path / "run" / "assays").exists()


# pyarrow is asked for only once the Parquet reader is chosen: see
# test_only_a_reader_that_needs_parquet_requires_pyarrow.
@pytest.mark.parametrize("missing", ["numpy"])
def test_trace_cli_without_the_trace_extra_names_the_extra(
    invoke, monkeypatch, tmp_path: Path, missing: str
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, missing, None)  # an import of it raises ImportError
    result = invoke("trace", str(tmp_path), "--json", "--offline", "--non-interactive")
    assert result.exit_code == 5
    assert "pip install 'reward-lens[trace]'" in result.stderr
    assert "Traceback" not in result.stderr
    assert missing in result.stderr


def test_trace_of_a_run_record_without_pyarrow_names_the_trace_extra_before_reading(
    invoke, tmp_path: Path, monkeypatch
) -> None:
    """A run record's tensor shards load through the record store, which needs pyarrow as well as
    numpy. With numpy here and pyarrow not, trace failed halfway through the read with a traceback
    that named the `record` extra, although the `trace` extra is what the command needs."""
    import sys

    run = _fixture_copy(tmp_path, "short")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    result = invoke("trace", str(run), "--json", "--offline", "--non-interactive")
    assert result.exit_code == 5, (result.stdout, result.stderr)
    assert "RL0704" in result.stdout + result.stderr
    assert "pip install 'reward-lens[trace]'" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (run / "assays").exists()


def test_only_a_reader_that_needs_parquet_requires_pyarrow(
    invoke, tmp_path: Path, monkeypatch
) -> None:
    import sys

    dump = _verl_dump(tmp_path / "verl")
    parquet = _write_trl_completions(tmp_path / "trl-run")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    traced = invoke("trace", str(dump), "--format", "json")
    assert "RL0704" not in traced.stdout + traced.stderr, (traced.stdout, traced.stderr)
    assert json.loads(traced.stdout)["command"] == "trace"
    refused = invoke(
        "trace",
        str(parquet),
        "--reward-function",
        "length_reward",
        "--reward-function",
        "format_reward",
        "--extra-column",
        "group",
        "--format",
        "json",
    )
    assert json.loads(refused.stdout)["error"]["code"] == "RL0704", refused.stdout
    assert "pyarrow" in refused.stderr and "trace" in refused.stderr
