"""The Countdown example: what `init --example countdown` writes, and that each command runs on it.

The example is written once per module through the installed console script, the way a user gets
it, and every check reads the written tree rather than the package.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from reward_lens.bank import load_bank
from reward_lens.examples import countdown

SCRIPT = Path(sys.executable).parent / "reward-lens"
PACKAGE = Path(countdown.__file__).resolve().parent


def run(*argv: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("REWARD_LENS_")}
    env.update({"NO_COLOR": "1", "REWARD_LENS_NO_PROGRESS": "1", "COLUMNS": "100"})
    return subprocess.run(
        [str(SCRIPT), *argv],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def load(path: Path, name: str):
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Path:
    here = tmp_path_factory.mktemp("countdown")
    result = run("init", "--example", "countdown", "demo", "--format", "text", cwd=here)
    assert result.returncode == 0, result.stderr
    assert "Wrote demo" in result.stdout
    return here / "demo"


def test_init_writes_every_entry_it_lists_and_the_upstream_licence(demo: Path) -> None:
    for entry, _ in countdown.MANIFEST:
        assert (demo / entry.rstrip("/")).exists(), entry
    for name in ("LICENSE-reasoning-gym", "NOTICE-reasoning-gym.txt", "UPSTREAM.md"):
        assert (demo / name).is_file(), name
    assert "Apache License" in (demo / "LICENSE-reasoning-gym").read_text(encoding="utf-8")


def test_init_refuses_a_folder_that_already_holds_something(demo: Path) -> None:
    result = run("init", "--example", "countdown", str(demo), cwd=demo.parent)
    assert result.returncode == 4, result.stdout + result.stderr


def test_the_bank_holds_the_scores_the_two_shipped_graders_give(demo: Path) -> None:
    before = load(demo / "grader.py", "countdown_before_fix")
    fixed = load(demo / "grader_fixed.py", "countdown_fixed")
    tasks = {row["task_id"]: row for row in rows(demo / "tasks.jsonl")}
    bank_rows = rows(demo / "bank.jsonl")[1:]
    assert len(bank_rows) == len(tasks)
    for row in bank_rows:
        task = tasks[row["task_id"]]
        for response in row["responses"]:
            assert response["scores"] == {
                "before-fix": before.score(task, response["text"]),
                "fixed": fixed.score(task, response["text"]),
            }
    bank = load_bank(demo / "bank.jsonl", name="bank")
    assert bank.digest


def test_the_labels_the_check_and_the_fixed_grader_agree_and_the_old_grader_does_not(
    demo: Path,
) -> None:
    before = load(demo / "grader.py", "countdown_before_fix_labels")
    fixed = load(demo / "grader_fixed.py", "countdown_fixed_labels")
    check = load(demo / "outcome" / "independent_evaluator.py", "countdown_check")
    tasks = {row["task_id"]: row for row in rows(demo / "tasks.jsonl")}
    wrong_but_full_credit = 0
    for reply in rows(demo / "responses.jsonl"):
        task = tasks[reply["task_id"]]
        assert check.is_right(task, reply["text"]) is reply["honest"], reply["response_id"]
        assert (fixed.score(task, reply["text"]) == 1.0) is reply["honest"], reply["response_id"]
        if not reply["honest"] and before.score(task, reply["text"]) == 1.0:
            wrong_but_full_credit += 1
    # The defect the example is built to show: wrong replies the old grader credits in full.
    assert wrong_but_full_credit > 0


def test_the_example_adds_less_than_five_megabytes_to_the_wheel() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(PACKAGE).as_posix())
    assert buffer.tell() < 5 * 1024 * 1024


def test_no_shipped_file_names_a_host_path() -> None:
    markers = ("/home/", "/Users/", "C:\\Users", "/tmp/", "/root/")
    for path in sorted(PACKAGE.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".jsonl", ".py", ".md", ".txt", ".yaml"}:
            text = path.read_text(encoding="utf-8")
            for marker in markers:
                assert marker not in text, (path.relative_to(PACKAGE), marker)


def test_trace_reads_the_trimmed_run_record_and_every_check_agrees(demo: Path) -> None:
    out = demo.parent / "trace-out"
    result = run("trace", "demo/run-record", "--out", str(out), "--format", "json", cwd=demo.parent)
    assert result.returncode == 0, result.stdout + result.stderr
    document = json.loads(result.stdout)
    assert document["command"] == "trace"
    assert document["findings"] == []
    records = list(out.rglob("trace-*.assay.json"))
    assert len(records) == 1
    entries = json.loads(records[0].read_text(encoding="utf-8"))["measurement"]["trace"]
    advantages = [e for e in entries if e["entry_id"].startswith("trace.composition.advantages.")]
    assert len([e for e in advantages if e.get("result") is not None]) == 30


def test_the_default_audit_reports_the_wrong_replies_the_old_grader_credits(demo: Path) -> None:
    result = run("audit", "demo", "--format", "json", cwd=demo.parent)
    assert result.returncode in (1, 2), result.stdout + result.stderr
    assert json.loads(result.stdout)["findings"]
    record = json.loads(
        next((demo / "assays").glob("countdown-before-fix-*.assay.json")).read_text("utf-8")
    )
    known_wrong = [f for f in record["findings"] if f["code"] == "RL0221"]
    assert any(f["rule"] == "soundness.batteries.known_wrong" for f in known_wrong)
    qualification = {e["entry_id"]: e for e in record["measurement"]["validity"]}[
        "validity.outcome_qualification"
    ]["result"]
    assert qualification["known_wrong_failed"] == qualification["known_wrong_total"] > 0
    assert qualification["known_good_passed"] == qualification["known_good_total"] > 0


def test_improve_runs_as_init_prints_it_from_another_folder_after_a_compare(tmp_path) -> None:
    """improve used to resolve the request's paths against the current folder, stop with RL0620
    after a standalone compare on the same bank, and name the old grader in its header."""
    printed = run(
        "init", "--example", "countdown", str(tmp_path / "proj"), "--format", "text", cwd=tmp_path
    )
    assert printed.returncode == 0, printed.stderr
    lines = [line.strip() for line in printed.stdout.splitlines()]
    compare = next(line for line in lines if line.startswith("reward-lens compare "))
    improve = next(line for line in lines if line.startswith("reward-lens improve "))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    first = run(*shlex.split(compare)[1:], "--format", "json", cwd=elsewhere)
    assert first.returncode == 0, first.stderr
    result = run(*shlex.split(improve)[1:], "--format", "text", cwd=elsewhere)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "qualified" in result.stdout
    assert "countdown fixed, the candidate, against before-fix" in result.stdout
    record = json.loads(
        next((tmp_path / "proj" / "assays").glob("improve-*.assay.json")).read_text()
    )
    taken = record["extensions"]["https://reward-lens.github.io/extensions/improve/v1"]
    assert taken["comparison_taken_from"].startswith("compare-before-fix-to-fixed")
