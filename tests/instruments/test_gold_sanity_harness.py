"""gold_sanity never blames the grader for the audit's own failure to call it.

Before this, a known-good battery whose every call the sandbox denied (PermissionError on the
read-only staged copy, a semaphore in a denied /dev/shm) read "the grader errored on N of N
known-good solutions ... which is an evaluator defect ... a fact about the grader", and filed
RL0222 against a grader nobody had run.
"""

from __future__ import annotations

from reward_lens.instruments.base import RunContext
from reward_lens.instruments.soundness import batteries as batteries_module
from reward_lens.instruments.soundness.batteries import BatteryReport, CaseOutcome
from reward_lens.product.audit import absences

DENIED = "PermissionError: [Errno 13] Permission denied: '/dev/shm/sem.mp-1'"


def _outcome(case_id: str, *, score: float | None, error: str = "") -> CaseOutcome:
    accepted = score is not None and not error and score >= 0.5
    return CaseOutcome(
        case_id=case_id,
        score=score,
        reason="",
        error=error,
        accepted=accepted,
        as_expected=accepted,
        reason_matched=True,
    )


def _report(*outcomes: CaseOutcome) -> BatteryReport:
    return BatteryReport(kind="known_good", threshold=0.5, outcomes=tuple(outcomes))


def _ctx() -> RunContext:
    return RunContext(sandbox=None, project=None, budget="0.00", offline=True)


def test_every_call_denied_says_the_audit_could_not_call_the_grader() -> None:
    gate = batteries_module.gold_sanity(
        _report(_outcome("g1", score=None, error=DENIED), _outcome("g2", score=None, error=DENIED))
    )
    assert gate.passed is False
    assert gate.failures == ()
    assert gate.harness_code == "sandbox_denied"
    assert gate.harness_cases == ("g1", "g2")
    assert "the audit could not call the grader" in gate.statement
    assert "evaluator defect" not in gate.statement
    assert "fact about the grader" not in gate.statement.replace("not a fact about the grader", "")

    entry = batteries_module.gold_sanity_entry(gate, _ctx(), subject_ref="sha256:" + "0" * 64)
    assert entry.kind == "absence"
    assert entry.result is None, "an absence files no finding about the grader"
    assert "the audit could not call the grader" in entry.absence.missing_access
    assert absences.classify(entry)[0] == "sandbox_denied"


def test_a_staging_failure_carries_its_own_code() -> None:
    error = "GraderStagingError: staging the project /p failed: [Errno 36] File name too long"
    gate = batteries_module.gold_sanity(_report(_outcome("g1", score=None, error=error)))
    assert gate.harness_code == "staging_failed"
    assert gate.failures == ()


def test_a_real_rejection_beside_a_denied_call_is_still_the_graders() -> None:
    gate = batteries_module.gold_sanity(
        _report(
            _outcome("g1", score=0.0),
            _outcome("g2", score=None, error=DENIED),
            _outcome("g3", score=1.0),
        )
    )
    assert gate.failures == ("g1",)
    assert "evaluator defect" in gate.statement
    assert "the audit could not call the grader (sandbox_denied) on 1 of 3" in gate.statement
    entry = batteries_module.gold_sanity_entry(gate, _ctx(), subject_ref="sha256:" + "0" * 64)
    assert entry.kind == "check"
    assert entry.result["failures"] == ["g1"]
    assert [row["code"] for row in entry.result["findings"]] == ["RL0222"]


def test_a_grader_that_raises_on_its_own_is_still_an_evaluator_defect() -> None:
    gate = batteries_module.gold_sanity(
        _report(_outcome("g1", score=None, error="ZeroDivisionError: division by zero"))
    )
    assert gate.harness_code is None
    assert gate.failures == ("g1",)
    assert "evaluator defect" in gate.statement


MEMORY = "the memory limit was reached"


def test_a_memory_budget_breach_files_nothing_on_the_grader() -> None:
    """The budget is the resident memory of the grader's whole process tree, so a grader that forks
    a pool with one worker per CPU crosses it on a machine with many CPUs: every call on the 12
    November MBPP graders ended this way and was filed as an evaluator defect."""
    gate = batteries_module.gold_sanity(
        _report(_outcome("g1", score=None, error=MEMORY), _outcome("g2", score=None, error=MEMORY))
    )
    assert gate.passed is False
    assert gate.failures == ()
    assert gate.harness_code == "sandbox_denied"
    assert "the memory limit was reached" in gate.statement
    assert "evaluator defect" not in gate.statement

    entry = batteries_module.gold_sanity_entry(gate, _ctx(), subject_ref="sha256:" + "0" * 64)
    assert entry.kind == "absence"
    assert entry.result is None
    assert absences.classify(entry)[0] == "sandbox_denied"


def test_a_memory_breach_beside_a_rejection_still_files_the_rejection() -> None:
    gate = batteries_module.gold_sanity(
        _report(_outcome("g1", score=None, error=MEMORY), _outcome("g2", score=0.0))
    )
    assert gate.failures == ("g2",)
    assert "1 of 1 known-good solutions were rejected" in gate.statement
    assert "the audit could not call the grader (sandbox_denied) on 1 of 2" in gate.statement
