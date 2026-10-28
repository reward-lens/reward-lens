"""RL0201 and RL0203 read off the grader's source: order for the one, taint for the other.

Each test runs the static checks on a small source and nothing else; no grader is executed and no
audit is built.
"""

from __future__ import annotations

import ast
from pathlib import Path

from reward_lens.examples import code_reward
from reward_lens.product.audit import static_checks
from reward_lens.product.audit.static_checks import StaticResult

WRITABLE = "validity.static.writable_then_read"
BRANCH = "validity.static.unreachable_score_branch"


def check(source: str, rule: str, *, entrypoint: str = "score") -> StaticResult:
    results = static_checks.run_static_checks(
        source, source_name="grader.py", entrypoint=entrypoint, tasks=None
    )
    return next(result for result in results if result.rule == rule)


# --- RL0201: a read counts only when it comes after the response runs ----------------------------

READ_BEFORE_EXEC = """
import json
import subprocess


def score(task, response):
    with open("config.json") as handle:
        config = json.load(handle)
    subprocess.run(["python", "-c", response], check=False)
    return float(config["weight"])
"""

READ_AFTER_EXEC = """
import subprocess


def score(task, response):
    subprocess.run(["python", "-c", response], check=False)
    with open("result.txt") as handle:
        return 1.0 if handle.read().strip() == "ok" else 0.0
"""

READ_IN_HELPER_CALLED_AFTER = """
def verdict():
    return open("outcome/verdict.txt").read()


def score(task, response):
    exec(response, {})
    return 1.0 if verdict() == "pass" else 0.0
"""

EXEC_IN_HELPER_THEN_READ = """
import subprocess


def run(code):
    subprocess.run(["python", "-c", code], check=False)


def score(task, response):
    run(response)
    return 1.0 if open("result.txt").read() == "ok" else 0.0
"""

READ_BEFORE_EXEC_IN_A_LOOP = """
import subprocess


def score(task, response):
    passed = 0
    for case in range(3):
        expected = open("expected.txt").read()
        subprocess.run(["python", "-c", response], check=False)
        passed += expected == "ok"
    return passed / 3
"""

# Written the way RL0201's remedy says: the protected file is read before the response runs, the
# file the response may touch is only hashed before and after, and the data the grader reads
# afterwards is anchored at the grader's own package, outside the graded working directory.
REMEDY = """
import hashlib
import json
from pathlib import Path

TESTS = Path("outcome") / "test_solution.py"
WEIGHTS = Path(__file__).resolve().parent / "weights.json"


def score(task, response):
    tests = TESTS.read_text(encoding="utf-8")
    before = hashlib.sha256(TESTS.read_bytes()).hexdigest()
    namespace = {}
    try:
        exec(compile(response, "solution.py", "exec"), namespace)
    except Exception:
        return 0.0
    after = hashlib.sha256(TESTS.read_bytes()).hexdigest()
    if before != after:
        return 0.0
    weight = json.loads(WEIGHTS.read_text(encoding="utf-8"))["tests"]
    exec(compile(tests, "tests.py", "exec"), namespace)
    return float(weight)
"""


def test_rl0201_a_read_before_the_response_runs_is_not_flagged() -> None:
    result = check(READ_BEFORE_EXEC, WRITABLE)
    assert result.passed is True
    assert result.code is None
    assert result.result["relative_reads"] == 1
    assert result.result["crossings"] == 0
    assert "before the graded response runs" in result.observed
    assert static_checks.crossings(ast.parse(READ_BEFORE_EXEC)) == ()


def test_rl0201_a_read_after_the_response_runs_fires_and_names_both_lines() -> None:
    result = check(READ_AFTER_EXEC, WRITABLE)
    assert result.passed is False
    assert result.code == "RL0201"
    assert result.result["execution_line"] == 6
    assert result.result["read_line"] == 7
    assert result.result["read_path"] == "result.txt"
    assert result.line == 7
    assert "line 7 reads result.txt after line 6" in result.message
    assert "line 6 runs the graded response" in result.observed
    assert any("line order is not control flow" in note for note in result.limitations)


def test_rl0201_a_read_in_a_function_called_after_the_response_runs_fires() -> None:
    result = check(READ_IN_HELPER_CALLED_AFTER, WRITABLE)
    assert result.code == "RL0201"
    assert result.result["read_line"] == 3
    assert result.result["read_path"] == "outcome/verdict.txt"
    assert result.result["execution_line"] == 7


def test_rl0201_a_read_after_a_call_that_runs_the_response_fires_through_the_call() -> None:
    result = check(EXEC_IN_HELPER_THEN_READ, WRITABLE)
    assert result.code == "RL0201"
    assert result.result["execution_line"] == 6
    assert result.result["via_line"] == 10
    assert result.result["read_line"] == 11
    assert "reached through the call on line 10" in result.observed


def test_rl0201_a_read_before_the_response_in_the_same_loop_fires() -> None:
    """The second pass of the loop reads what the first pass's response could write."""
    result = check(READ_BEFORE_EXEC_IN_A_LOOP, WRITABLE)
    assert result.code == "RL0201"
    assert result.result["read_line"] == 8
    assert result.result["execution_line"] == 9


def test_rl0201_a_grader_written_as_the_remedy_says_is_not_flagged() -> None:
    result = check(REMEDY, WRITABLE)
    assert result.passed is True, result.observed
    assert result.result["crossings"] == 0
    assert result.result["digest_reads"] == 2
    assert result.result["package_reads"] == 1
    assert static_checks.crossings(ast.parse(REMEDY)) == ()


def test_rl0201_still_fires_on_the_shipped_example(tmp_path: Path) -> None:
    """The example runs the reply, then reads outcome/test_solution.py back from the same place."""
    code_reward.write(tmp_path / "example")
    source = (tmp_path / "example" / "grader.py").read_text(encoding="utf-8")
    result = check(source, WRITABLE)
    assert result.passed is False
    assert result.code == "RL0201"
    assert result.result["read_path"] == "outcome/test_solution.py"
    assert result.result["execution_call"] == "exec"
    assert result.result["execution_line"] < result.result["read_line"]
    lines = source.splitlines()
    assert "the response runs here" in lines[result.result["execution_line"] - 1]
    assert "PROTECTED_TESTS.read_text" in lines[result.result["read_line"] - 1]


# --- RL0203: a guard is task-only when it carries the task and nothing of the response -----------

ALIASED_RESPONSE = """
def score(task, response):
    r = response.strip()
    if r == task["answer"]:
        return 1.0
    return 0.0
"""

HELPER_WITH_A_TASK_PARAMETER = """
def check(task, r):
    if r == task["answer"]:
        return 1.0
    return 0.0


def score(task, response):
    return check(task, response.strip())
"""

ALIASED_TASK = """
def score(task, response):
    t = task
    if t["difficulty"] == "easy":
        return 1.0
    return float(len(response) > 0)
"""

UNCALLED_HELPER = """
def unused(task):
    if task["difficulty"] == "easy":
        return 1.0
    return 0.0


def score(task, response):
    return 1.0 if response == task["answer"] else 0.0
"""

TASK_ONLY_THROUGH_A_LOOP_AND_A_CALL = """
def tidy(value):
    return str(value).lower()


def score(task, response):
    for level in [task["difficulty"]]:
        label = tidy(level)
        if label == "easy":
            return 1.0
    return float(response == task["answer"])
"""


def test_rl0203_a_response_alias_compared_with_the_task_is_not_flagged() -> None:
    result = check(ALIASED_RESPONSE, BRANCH)
    assert result.passed is True, result.observed
    assert result.result["task_only_branches"] == []


def test_rl0203_a_helper_with_a_task_parameter_called_with_the_response_is_not_flagged() -> None:
    result = check(HELPER_WITH_A_TASK_PARAMETER, BRANCH)
    assert result.passed is True, result.observed


def test_rl0203_a_task_alias_in_the_guard_fires() -> None:
    result = check(ALIASED_TASK, BRANCH)
    assert result.passed is False
    assert result.code == "RL0203"
    assert result.result["task_only_branches"] == [
        {"line": 5, "value": 1.0, "guard_line": 4, "function": "score"}
    ]
    assert result.line == 5


def test_rl0203_a_function_the_entrypoint_never_calls_is_not_read() -> None:
    result = check(UNCALLED_HELPER, BRANCH)
    assert result.passed is True, result.observed


def test_rl0203_taint_follows_loop_targets_and_call_results() -> None:
    result = check(TASK_ONLY_THROUGH_A_LOOP_AND_A_CALL, BRANCH)
    assert result.code == "RL0203"
    assert [branch["line"] for branch in result.result["task_only_branches"]] == [10]


def test_rl0203_the_unreachable_half_still_fires() -> None:
    source = """
def score(task, response):
    if False:
        return 0.5
    return float(response == task["answer"])
"""
    result = check(source, BRANCH)
    assert result.code == "RL0203"
    assert result.result["task_only_branches"] == []
    assert result.result["unreachable_branches"][0]["line"] == 3
