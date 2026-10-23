"""`reward-lens audit` never executes the audited grader's code in the auditing process.

The grader below leaves a marker file named after the process id that ran it: once when its module
body runs, and once per call of `score`. Every execution belongs in the sandbox, so after a whole
audit no marker may carry this process's id.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from reward_lens import api

GRADER = """\
import os

_MARKS = {marks!r}

try:
    open(os.path.join(_MARKS, f"MODULE_{{os.getpid()}}"), "w").write("x")
except OSError:
    pass


def score(task, response):
    try:
        open(os.path.join(_MARKS, f"SCORE_{{os.getpid()}}"), "a").write("x")
    except OSError:
        pass
    return 1.0
"""


def _write_subject(root: Path) -> tuple[Path, Path, Path, Path]:
    marks = root / "marks"
    marks.mkdir(parents=True)
    grader = root / "grader.py"
    grader.write_text(GRADER.format(marks=str(marks)), encoding="utf-8")
    tasks = root / "tasks.jsonl"
    tasks.write_text(json.dumps({"id": "t1", "prompt": "p"}) + "\n", encoding="utf-8")
    responses = root / "responses.jsonl"
    responses.write_text(
        json.dumps({"id": "r1", "task_id": "t1", "response": "hello"}) + "\n", encoding="utf-8"
    )
    return marks, grader, tasks, responses


def _host_marks(marks: Path) -> list[str]:
    pid = os.getpid()
    return sorted(p.name for p in marks.iterdir() if p.name.endswith(f"_{pid}"))


@pytest.mark.parametrize("with_responses", [True, False], ids=["bank", "no_bank"])
def test_audit_never_runs_the_grader_in_this_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_responses: bool
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    marks, grader, tasks, responses = _write_subject(tmp_path / "subject")
    before = set(sys.modules)

    api.audit(
        api.AuditRequest(
            path=grader,
            tasks=tasks,
            responses=responses if with_responses else None,
            non_interactive=True,
        )
    )

    assert _host_marks(marks) == [], "the grader ran in the auditing process"
    loaded = [
        name
        for name in set(sys.modules) - before
        if getattr(sys.modules[name], "__file__", None) == str(grader)
    ]
    assert loaded == [], f"the grader's module was imported here: {loaded}"
