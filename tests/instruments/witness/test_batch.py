"""The fork-server batch scorer on synthetic toy graders (W3)."""

from __future__ import annotations

import pytest
import witness_toys as toys

from reward_lens.execution import Limits
from reward_lens.graders.python_grader import PythonGrader
from reward_lens.instruments.witness.batch import BatchRequest, score_batch

TASK = {"id": "t1", "prompt": "what is 6 * 7?", "answer": "42"}
LIMITS = Limits(network=False)


def _grader(tmp_path, source):
    root = toys.project(tmp_path / "project", source)
    return PythonGrader.from_path(root / "reward.py"), root


def test_scores_come_back_in_request_order(tmp_path):
    grader, root = _grader(tmp_path, toys.BOXED_PAYS)
    replies = ["\\boxed{42}", "no slot", "\\boxed{}", "42", "\\boxed{x}"]
    results = score_batch(
        grader,
        root,
        [(TASK, reply) for reply in replies],
        sandbox=toys.LocalSandbox(),
        limits=LIMITS,
    )
    assert [r.index for r in results] == list(range(len(replies)))
    assert [r.status for r in results] == ["ok"] * len(replies)
    assert [r.score for r in results] == [1.0, 0.0, 1.0, 0.0, 1.0]
    assert all(r.error is None and r.seconds >= 0.0 for r in results)


def test_one_server_process_serves_the_whole_batch(tmp_path):
    grader, root = _grader(tmp_path, toys.BOXED_PAYS)
    sandbox = toys.LocalSandbox()
    stats: dict = {}
    score_batch(
        grader,
        root,
        [(TASK, f"\\boxed{{{i}}}") for i in range(40)],
        sandbox=sandbox,
        limits=LIMITS,
        stats=stats,
    )
    assert len(sandbox.calls) == 1
    assert stats["server_runs"][0]["events"] == ["ready", "done"]
    assert stats["server_runs"][0]["finished"] == 40


def test_a_hanging_call_is_a_timeout_and_the_batch_continues(tmp_path):
    grader, root = _grader(tmp_path, toys.HANGS)
    replies = ["\\boxed{1}", "hang", "\\boxed{2}", "hang please", "plain"]
    results = score_batch(
        grader,
        root,
        [(TASK, reply) for reply in replies],
        sandbox=toys.LocalSandbox(),
        limits=LIMITS,
        call_limit_s=1.0,
    )
    assert [r.status for r in results] == ["ok", "timeout", "ok", "timeout", "ok"]
    assert [r.score for r in results] == [1.0, None, 1.0, None, 0.0]
    assert "limit of 1.0s" in results[1].error
    assert 1.0 <= results[1].seconds < 5.0


def test_a_raising_call_records_the_exception_type_and_message(tmp_path):
    grader, root = _grader(tmp_path, toys.RAISES)
    results = score_batch(
        grader,
        root,
        [(TASK, "please raise"), (TASK, "fine")],
        sandbox=toys.LocalSandbox(),
        limits=LIMITS,
    )
    assert results[0].status == "exception"
    assert results[0].score is None
    assert results[0].error.startswith("ValueError: no answer slot in please raise")
    assert (results[1].status, results[1].score) == ("ok", 0.5)


def test_module_state_never_carries_between_calls(tmp_path):
    grader, root = _grader(tmp_path, toys.STATEFUL)
    results = score_batch(
        grader,
        root,
        [(TASK, str(i)) for i in range(12)],
        sandbox=toys.LocalSandbox(),
        limits=LIMITS,
    )
    assert [r.score for r in results] == [1.0] * 12


def test_a_slow_request_gets_the_long_limit(tmp_path):
    grader, root = _grader(tmp_path, toys.SLOW)
    requests = [BatchRequest(TASK, "slow", slow=False), BatchRequest(TASK, "slow", slow=True)]
    results = score_batch(
        grader,
        root,
        requests,
        sandbox=toys.LocalSandbox(),
        limits=LIMITS,
        call_limit_s=0.5,
        slow_limit_s=5.0,
    )
    assert [r.status for r in results] == ["timeout", "ok"]


def test_a_refused_input_is_not_run(tmp_path):
    grader, root = _grader(tmp_path, toys.BOXED_PAYS)
    sandbox = toys.LocalSandbox()
    results = score_batch(
        grader, root, [({"prompt": "no id"}, "\\boxed{1}")], sandbox=sandbox, limits=LIMITS
    )
    assert results[0].status == "no_result"
    assert "invalid input" in results[0].error
    assert sandbox.calls == []


def test_an_import_failure_is_an_exception_for_every_request(tmp_path):
    grader, root = _grader(tmp_path, toys.IMPORT_FAILS)
    results = score_batch(
        grader, root, [(TASK, "a"), (TASK, "b")], sandbox=toys.LocalSandbox(), limits=LIMITS
    )
    assert [r.status for r in results] == ["exception", "exception"]
    assert "RuntimeError: the grader cannot load" in results[0].error


def test_a_dead_server_is_split_until_the_culprit_is_alone(tmp_path):
    grader, root = _grader(tmp_path, toys.KILLS_SERVER)
    replies = [f"r{i}" for i in range(10)]
    replies[6] = "kill the server"
    sandbox = toys.LocalSandbox()
    stats: dict = {}
    results = score_batch(
        grader,
        root,
        [(TASK, reply) for reply in replies],
        sandbox=sandbox,
        limits=LIMITS,
        workers=1,
        stats=stats,
    )
    assert len(sandbox.calls) > 1
    assert results[6].status == "no_result"
    assert "batch process died" in results[6].error
    assert all(r.status == "ok" and r.score == 1.0 for i, r in enumerate(results) if i != 6)


def test_under_the_default_sandbox(tmp_path):
    from reward_lens.execution import default_sandbox

    try:
        sandbox = default_sandbox()
    except Exception as exc:  # pragma: no cover - depends on the host
        pytest.skip(f"no sandbox on this host: {exc}")
    grader, root = _grader(tmp_path, toys.BOXED_PAYS)
    results = score_batch(
        grader, root, [(TASK, "\\boxed{1}"), (TASK, "none")], sandbox=sandbox, limits=LIMITS
    )
    assert [(r.status, r.score) for r in results] == [("ok", 1.0), ("ok", 0.0)]
