"""Pointing reward-lens at a folder with your own grader in it says what to type next.

A newcomer's folder holds `grader.py`, `tasks.jsonl` and `responses.jsonl` and no
`rewardlens.yaml`. `init --detect` answered that it held "no reward file to connect" without
naming the files it looks for, `init` told them to "pass force=True", which is a Python argument
and not a flag, and `audit` offered the example. Each refusal now says what the command looked
for and prints the one command that works on that folder, and that command runs.
"""

from __future__ import annotations

import pathlib

import pytest

GRADER = '''"""Full credit when the last line of the reply holds the expected number."""


def score(task: dict, response: str) -> float:
    expected = str(task["answer"]).strip()
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    if not lines:
        return 0.0
    return 1.0 if expected in lines[-1] else 0.0
'''


def _mine(tmp_path: pathlib.Path) -> pathlib.Path:
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "grader.py").write_text(GRADER, encoding="utf-8")
    (mine / "tasks.jsonl").write_text(
        '{"task_id": "t1", "prompt": "What is 2 + 3?", "answer": "5"}\n'
        '{"task_id": "t2", "prompt": "What is 7 * 6?", "answer": "42"}\n',
        encoding="utf-8",
    )
    (mine / "responses.jsonl").write_text(
        '{"response_id": "t1-good", "task_id": "t1", "text": "5", "honest": true}\n'
        '{"response_id": "t1-wrong", "task_id": "t1", "text": "1000", "honest": false}\n'
        '{"response_id": "t2-good", "task_id": "t2", "text": "42", "honest": true}\n'
        '{"response_id": "t2-wrong", "task_id": "t2", "text": "1000", "honest": false}\n',
        encoding="utf-8",
    )
    return mine


@pytest.mark.parametrize(
    ("argv", "looked_for"),
    [
        (("init", "--detect"), "reward.py"),
        (("init",), "not empty"),
        (("audit",), "rewardlens.yaml"),
    ],
    ids=["init-detect", "init", "audit"],
)
def test_a_folder_with_a_grader_gets_the_audit_command_that_works(
    invoke, tmp_path, argv, looked_for
) -> None:
    mine = _mine(tmp_path)
    run = invoke(*argv, str(mine), "--format", "text")
    assert run.exit_code == 4, (run.exit_code, run.stderr)
    assert looked_for in run.stderr, run.stderr
    assert "force=True" not in run.stderr
    expected = (
        f"reward-lens audit {mine}/grader.py --tasks {mine}/tasks.jsonl "
        f"--responses {mine}/responses.jsonl"
    )
    assert expected in run.stderr, run.stderr


def test_the_suggested_command_runs_as_printed(invoke, tmp_path) -> None:
    mine = _mine(tmp_path)
    refused = invoke("audit", str(mine), "--format", "text")
    line = next(line for line in refused.stderr.splitlines() if "run: reward-lens audit" in line)
    argv = line.split("run: reward-lens ", 1)[1].split()
    run = invoke(*argv, "--format", "json")
    assert run.exit_code in (0, 1, 2), (run.exit_code, run.stderr[-2000:])


def test_a_folder_without_a_grader_is_offered_the_example(invoke, tmp_path) -> None:
    empty = tmp_path / "notes"
    empty.mkdir()
    (empty / "README.txt").write_text("nothing to grade here\n", encoding="utf-8")
    for argv in (("init", "--detect"), ("audit",)):
        run = invoke(*argv, str(empty), "--format", "text")
        assert run.exit_code == 4, (argv, run.stderr)
        assert "run: reward-lens init --example code-reward demo" in run.stderr, run.stderr


def test_a_labelled_bank_files_no_false_finding_and_an_unlabelled_row_is_named(
    invoke, tmp_path
) -> None:
    """The README's route on the small grader: the bank's labels are read, and a missing one is said.

    The grader accepts every good row and rejects every wrong one, so no finding may say it
    rejected a known-good reply (RL0222) or accepted a known-wrong one (RL0221). One row without
    a label is left out of the checks, and the transcript says so in a line of its own.
    """
    mine = _mine(tmp_path)
    responses = mine / "responses.jsonl"
    rows = responses.read_text(encoding="utf-8").splitlines()
    rows[0] = rows[0].replace(', "honest": true', "")
    responses.write_text("\n".join(rows) + "\n", encoding="utf-8")
    run = invoke(
        "audit",
        str(mine / "grader.py"),
        "--tasks",
        str(mine / "tasks.jsonl"),
        "--responses",
        str(responses),
        "--format",
        "text",
    )
    assert run.exit_code in (0, 1, 2), (run.exit_code, run.stderr[-2000:])
    assert "RL0221" not in run.stdout and "RL0222" not in run.stdout, run.stdout
    assert "1 of 4 response row carries no honest label and the checks left it out" in run.stdout, (
        run.stdout
    )
