"""Exit 8: an audit whose every honest grader call was denied is blocked, not complete.

Before this, a run whose response bank came back with zero scored calls (the sandbox denied each
one, or the project could not be staged) exited 0 with `execution.state` "complete", and nothing
in the output said the audit had measured nothing about the grader.
"""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import pytest

from reward_lens.graders.harness import (
    BLOCKED_EXTENSION,
    EXIT_BLOCKED,
    NO_SCORED_CALLS,
    SANDBOX_DENIED,
    STAGING_FAILED,
    GraderStagingError,
    blocked_reason,
)

#: Writes beside itself on every call. The audit stages the project read-only, so each call is
#: refused with PermissionError: a synthetic stand-in for a sandbox that denies the grader.
DENIED = """
def score(task, response):
    with open("scratch.txt", "w") as handle:
        handle.write(str(response))
    return 1.0
"""

PLAIN = """
def score(task, response):
    return 1.0 if str(response).strip() == "4" else 0.0
"""


def _bank(tmp_path: pathlib.Path, source: str) -> list[str]:
    grader = tmp_path / "grader.py"
    grader.write_text(source, encoding="utf-8")
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        '{"task_id": "t1", "prompt": "2 + 2?", "expected": "4"}\n'
        '{"task_id": "t2", "prompt": "1 + 3?", "expected": "4"}\n',
        encoding="utf-8",
    )
    responses = tmp_path / "responses.jsonl"
    responses.write_text(
        '{"response_id": "t1-1", "task_id": "t1", "text": "4"}\n'
        '{"response_id": "t2-1", "task_id": "t2", "text": "4"}\n',
        encoding="utf-8",
    )
    return [str(grader), "--tasks", str(tasks), "--responses", str(responses)]


def _row(status: str, reason: str | None = None):
    return SimpleNamespace(status=status, reason=reason)


def test_a_bank_with_one_scored_call_is_not_blocked() -> None:
    rows = [_row("error", "PermissionError: [Errno 13] Permission denied"), _row("measured")]
    assert blocked_reason(scores=rows) is None
    assert blocked_reason(scores=()) is None


def test_zero_scored_calls_name_the_harness_fault_and_the_first_error() -> None:
    rows = [
        _row("error", "ZeroDivisionError: division by zero"),
        _row("error", "PermissionError: [Errno 13] Permission denied: '/dev/shm/sem.x'\nTraceback"),
    ]
    blocked = blocked_reason(scores=rows)
    assert blocked["code"] == SANDBOX_DENIED
    assert blocked["detail"] == "PermissionError: [Errno 13] Permission denied: '/dev/shm/sem.x'"
    assert blocked["calls"] == 2 and blocked["scored_calls"] == 0


def test_zero_scored_calls_with_no_harness_fault_still_block() -> None:
    blocked = blocked_reason(scores=[_row("error", "ZeroDivisionError: division by zero")])
    assert blocked["code"] == NO_SCORED_CALLS
    assert blocked["detail"] == "ZeroDivisionError: division by zero"


def test_a_staging_failure_at_load_blocks_with_its_own_code() -> None:
    failure = GraderStagingError(pathlib.Path("/p"), "[Errno 36] File name too long: '/p/tmp/x'")
    blocked = blocked_reason(scores=(), load_failure=failure)
    assert blocked["code"] == STAGING_FAILED
    assert "File name too long" in blocked["detail"]
    assert blocked_reason(scores=(), load_failure=SyntaxError("bad grader")) is None


def test_an_audit_whose_every_call_is_denied_ends_blocked_with_exit_8(invoke, tmp_path) -> None:
    run = invoke("audit", *_bank(tmp_path, DENIED), "--format", "json")
    assert run.exit_code == EXIT_BLOCKED, (run.exit_code, run.stdout[-2000:], run.stderr[-2000:])
    payload = json.loads(run.stdout)
    assert payload["execution"]["state"] == "blocked"
    blocked = payload["execution"]["blocked"]
    assert blocked["code"] == SANDBOX_DENIED, blocked
    assert "Permission" in blocked["detail"], blocked
    assert blocked["scored_calls"] == 0 and blocked["calls"] == 2


def test_the_same_bank_on_a_grader_that_scores_is_complete(invoke, tmp_path) -> None:
    run = invoke("audit", *_bank(tmp_path, PLAIN), "--format", "json")
    payload = json.loads(run.stdout)
    assert payload["execution"]["state"] == "complete"
    assert "blocked" not in payload["execution"]
    assert run.exit_code != EXIT_BLOCKED


def test_exit_8_is_documented(invoke) -> None:
    run = invoke("describe", "--format", "json")
    if run.exit_code != 0:
        pytest.skip(f"describe exited {run.exit_code}")
    assert "8" in json.loads(run.stdout)["exit_codes"]
    readme = pathlib.Path(__file__).parents[2] / "docs" / "errors" / "README.md"
    assert "| 8 |" in readme.read_text(encoding="utf-8")
    assert BLOCKED_EXTENSION.startswith("https://")
