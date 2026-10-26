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
    assert "Trace evidence" in result.stdout
    assert "trl_completions" in result.stdout
    assert "assays/" in result.stdout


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


@pytest.mark.parametrize("missing", ["numpy", "pyarrow"])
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
