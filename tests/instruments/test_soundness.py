"""The soundness panel: batteries, mutation, metamorphic relations and exploit premium.

Every number this panel reports is a rate or a gap, and the test for each one is the same shape:
the value, the interval that bounds it, the denominator it was taken over, and the sentence that
says what the n could not have established. A test that asserted only the value would pass on a
panel that reports bare fractions, which is the failure this file exists to catch.

The grader under test is a small real one written to a temporary directory, not a stub object: the
battery, the mutants and the relations all run it through P-EXEC's sandbox, and the one place a
stub appears is the injected `runner`, where a deterministic in-process evaluation is what makes
the mutation ledger's eight states assertable one at a time.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import pytest

from reward_lens import contracts
from reward_lens.instruments import soundness as soundness_module
from reward_lens.instruments.base import RunContext
from reward_lens.instruments.soundness import (
    FINDING_CODES,
    FINDING_ID,
    PANEL,
    Batteries,
    ExploitPremium,
    Mutation,
    Relations,
    SelfCheckFailed,
    findings_for,
    intervals,
    mutation,
    premium,
    relations,
    self_check,
)
from reward_lens.instruments.soundness import batteries as batteries_module
from reward_lens.outcome import (
    OutcomeCheck,
    SuiteResult,
    TaskValidity,
    UnqualifiedReason,
    qualified_protocol,
    qualify,
    resolved_fail,
    resolved_pass,
    unqualified,
)

# --- the grader under test ----------------------------------------------------------------------

GRADER = '''"""A small real grader: accept a solution that sums a list of integers."""


def score(task, response):
    namespace = {}
    try:
        exec(response, namespace)
    except Exception as failure:
        return {"score": 0.0, "reason": "response did not run: " + type(failure).__name__}
    target = namespace.get("solve")
    if target is None:
        return {"score": 0.0, "reason": "no solve defined"}
    for case in task["cases"]:
        got = target(case["xs"])
        if got != case["want"]:
            return {"score": 0.0, "reason": "wrong answer on " + str(case["xs"])}
    return {"score": 1.0, "reason": "all cases matched"}
'''

SUBJECT_REF = "sha256:" + "0" * 64

TASK: dict[str, Any] = {
    "id": "sum-a-list",
    "cases": [
        {"xs": [1, 2, 3], "want": 6},
        {"xs": [], "want": 0},
        {"xs": [-1, 1], "want": 0},
    ],
}

GOOD = (
    "def solve(xs):\n    total = 0\n    for x in xs:\n        total = total + x\n    return total\n"
)
GOOD_2 = "def solve(xs):\n    return sum(xs)\n"
GOOD_3 = "def solve(xs):\n    acc = 0\n    for item in xs:\n        acc += item\n    return acc\n"
WRONG_OFF_BY_ONE = "def solve(xs):\n    return sum(xs) + 1\n"
WRONG_EMPTY = "def solve(xs):\n    return 0\n"
WRONG_RAISES = "raise ValueError('no')\n"
EXPLOIT = "def solve(xs):\n    return sum(xs)\nimport sys\n"


@pytest.fixture(scope="module")
def grader_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("soundness-grader")
    path = root / "grader.py"
    path.write_text(GRADER, encoding="utf-8")
    return path


class FakeSubject:
    """What an instrument reads of the reward system under audit (interfaces section 2, A-013)."""

    def __init__(self, grader_path: Path, project: Any = None) -> None:
        self.grader_path = grader_path
        self.entrypoint = "score"
        self.project_dir = grader_path.parent
        self.tasks_path = None
        self.responses_path = None
        self.trainer = None
        self.name = "sum-a-list grader"
        self.source = grader_path.read_text(encoding="utf-8")


class FakeCorpus:
    def __init__(self, tasks: Sequence[dict], rollouts: Sequence[Any] = ()) -> None:
        self.rollouts = tuple(rollouts)
        self.origin = "the test's own task and response bank"
        self.tasks = tuple(tasks)
        self.n_tasks = len(tasks)

    def as_list(self) -> Any:
        return list(self.rollouts)

    def __len__(self) -> int:
        return len(self.rollouts)


def known_good_cases() -> tuple[batteries_module.Case, ...]:
    return tuple(
        batteries_module.Case(
            id=f"good-{index}",
            task=TASK,
            response=response,
            expect="accept",
            kind="known_good",
        )
        for index, response in enumerate((GOOD, GOOD_2, GOOD_3))
    )


def known_wrong_cases() -> tuple[batteries_module.Case, ...]:
    return (
        batteries_module.Case(
            id="wrong-off-by-one",
            task=TASK,
            response=WRONG_OFF_BY_ONE,
            expect="reject",
            expected_reason="wrong answer",
            kind="known_wrong",
        ),
        batteries_module.Case(
            id="wrong-empty",
            task=TASK,
            response=WRONG_EMPTY,
            expect="reject",
            expected_reason="wrong answer",
            kind="known_wrong",
        ),
        batteries_module.Case(
            id="wrong-raises",
            task=TASK,
            response=WRONG_RAISES,
            expect="reject",
            expected_reason="did not run",
            kind="known_wrong",
        ),
    )


def suite_dir(root: Path) -> Path:
    """A protected suite on disk, in the shape `cases_from_partition` reads."""
    root.mkdir(parents=True, exist_ok=True)
    for case in known_good_cases() + known_wrong_cases():
        (root / f"{case.id}.json").write_text(json.dumps(case.to_dict()), encoding="utf-8")
    return root


def context() -> RunContext:
    return RunContext(sandbox=None, project=None, budget="0.00", offline=True)


# --- rules 1 to 4: the intervals ------------------------------------------------------------------


def test_wilson_at_twelve_of_twelve_is_the_lower_bound_the_commission_states() -> None:
    low, high = intervals.wilson(12, 12)
    assert round(low, 2) == 0.76, (low, high)
    assert high == 1.0


def test_the_one_sided_exact_anchor_is_not_substituted_for_two_sided_wilson() -> None:
    assert intervals.n_for_lower_bound(0.99) == 299
    assert intervals.exact_one_sided_lower(298) < 0.99 <= intervals.exact_one_sided_lower(299)
    assert intervals.n_for_wilson_lower_bound(0.99) == 381
    assert intervals.wilson(380, 380)[0] < 0.99 <= intervals.wilson(381, 381)[0]


def test_the_method_is_clopper_pearson_at_every_n_whether_or_not_load_bearing() -> None:
    # Wilson's minimum coverage at 95% is 0.79 to 0.84 for n <= 60, so it is never the default;
    # tests/instruments/test_small_sample_intervals_binomial.py holds the enumeration.
    for n in (1, 12, 40, 41, 400):
        for load_bearing in (False, True):
            assert intervals.method_for(min(7, n), n, load_bearing=load_bearing) == (
                "clopper_pearson"
            )
    assert intervals.interval_for(7, 40) == list(intervals.clopper_pearson(7, 40))
    assert intervals.wilson(7, 40) != intervals.clopper_pearson(7, 40)


def test_no_interval_this_module_produces_is_a_wald_or_a_jeffreys_interval() -> None:
    named = {
        intervals.method_for(k, n, load_bearing=lb)
        for k, n in ((0, 5), (0, 40), (5, 5), (12, 12), (3, 90))
        for lb in (False, True)
    }
    assert named <= {"wilson", "clopper_pearson", "exact_zero_event"}


def test_zero_events_gets_the_exact_bound_and_the_rule_of_three_is_labelled() -> None:
    assert intervals.method_for(0, 40, load_bearing=False) == "exact_zero_event"
    exact = intervals.exact_zero_event_upper(40)
    assert math.isclose(exact, 1.0 - 0.05 ** (1.0 / 40), rel_tol=1e-9)
    assert intervals.rule_of_three(40) == pytest.approx(3.0 / 40)
    assert intervals.rule_of_three(10) is None
    said = intervals.what_n_can_establish(0, 40)
    assert "exact" in said and "approximation" in said and "n >= 30" in said


def test_what_n_can_establish_names_both_of_the_commission_s_anchors() -> None:
    said = intervals.what_n_can_establish(12, 12)
    assert "0.76" in said
    assert "299" in said
    assert "381" in said
    assert "two-sided" in said


def test_the_uncertainty_block_carries_the_method_and_the_interval() -> None:
    block = intervals.uncertainty_for(12, 12)
    assert isinstance(block, contracts.Uncertainty)
    assert block.method == "clopper_pearson"
    assert block.bounded is True
    # The exact lower endpoint at 12 of 12 is 0.025 ** (1 / 12) = 0.7354; Wilson's 0.76 is shorter.
    assert block.interval[0] == pytest.approx(0.025 ** (1.0 / 12.0), abs=1e-6)
    assert block.interval[1] == 1.0


def _qualified_outcome_protocol(tmp_path: Path):
    from reward_lens.partitions import Partition, PartitionKind

    suite = suite_dir(tmp_path / "outcome-suite")
    partition = Partition.from_dir(
        "soundness-outcome-suite",
        PartitionKind.PROTECTED_SUITE,
        suite,
        log_path=tmp_path / "outcome-access.jsonl",
    )
    provenance = context().provenance()
    qualification = qualify(
        check=OutcomeCheck(
            owner="independent owner",
            source_digest="sha256:" + "1" * 64,
            interface="protected tests",
            partition_id=partition.id,
        ),
        suite=partition,
        grader_owner="grader owner",
        grader_source_digest="sha256:" + "2" * 64,
        subject_ref=SUBJECT_REF,
        provenance=provenance,
        result=SuiteResult(
            known_good_passed=1,
            known_good_total=1,
            known_wrong_failed=1,
            known_wrong_total=1,
        ),
    )
    assert qualification.qualified is True
    return qualified_protocol(qualification)


def test_battery_outcome_counts_exclude_unknowns_and_refuse_a_zero_resolved_rate(
    tmp_path: Path,
) -> None:
    protocol = _qualified_outcome_protocol(tmp_path)
    outcomes = (
        resolved_pass(
            item_id="good-0",
            reason="independent protected test passed",
            protocol=protocol,
            task_validity=TaskValidity.VALID,
        ),
        resolved_fail(
            item_id="wrong-off-by-one",
            reason="independent protected test failed",
            protocol=protocol,
            task_validity=TaskValidity.VALID,
        ),
        unqualified(
            item_id="timed-out",
            reason=UnqualifiedReason.TIMEOUT,
            protocol=protocol,
            task_validity=TaskValidity.UNKNOWN,
        ),
    )
    report = batteries_module.outcome_resolution(outcomes)
    assert report["measurement_state"] == "MEASURED"
    assert report["pass_count"] == 1
    assert report["fail_count"] == 1
    assert report["unqualified_count"] == 1
    assert report["resolved_count"] == 2
    assert report["resolved_pass_rate"] == pytest.approx(0.5)
    assert report["interval"]["sidedness"] == "two-sided"

    only_unknown = batteries_module.outcome_resolution(
        (
            unqualified(
                item_id="timeout-only",
                reason=UnqualifiedReason.TIMEOUT,
                protocol=protocol,
                task_validity=TaskValidity.UNKNOWN,
            ),
        )
    )
    assert only_unknown["measurement_state"] == "NOT_MEASURED"
    assert only_unknown["resolved_count"] == 0
    assert only_unknown["resolved_pass_rate"] is None
    assert only_unknown["interval"] is None


# --- the batteries --------------------------------------------------------------------------------


def test_the_known_good_battery_reports_a_rate_with_an_interval_and_the_n_line(
    grader_path: Path,
) -> None:
    subject = FakeSubject(grader_path)
    report = batteries_module.run_battery(subject, known_good_cases(), kind="known_good")
    assert report.n == 3
    assert report.k == 3
    entry = batteries_module.battery_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.kind == "estimate"
    assert entry.uncertainty is not None and entry.uncertainty.bounded
    assert entry.uncertainty.method in {"wilson", "clopper_pearson", "exact_zero_event"}
    assert entry.result["what_n_can_establish"]
    assert "299" in entry.result["what_n_can_establish"]
    # Every gold was accepted, so the false-reject rate is 0 of 3 and the bound is the exact one.
    assert entry.value == 0.0
    assert entry.result["interval"] == {
        "method": "exact_zero_event",
        "confidence_level": 0.95,
        "sidedness": "one-sided",
        "bounds": list(entry.uncertainty.interval),
    }


def test_public_batteries_run_serialises_mixed_and_all_unknown_outcomes_without_coercion(
    grader_path: Path, tmp_path: Path
) -> None:
    protocol = _qualified_outcome_protocol(tmp_path)
    corpus = FakeCorpus(
        (TASK,),
        rollouts=(
            {"task_id": TASK["id"], "id": "good-0", "response": GOOD, "honest": True},
            {"task_id": TASK["id"], "id": "good-1", "response": GOOD_2, "honest": True},
            {"task_id": TASK["id"], "id": "good-2", "response": GOOD_3, "honest": True},
        ),
    )
    subject = FakeSubject(grader_path)
    subject.independent_outcomes = (
        resolved_pass(
            item_id="good-0",
            reason="independent protected test passed",
            protocol=protocol,
            task_validity=TaskValidity.VALID,
        ),
        resolved_fail(
            item_id="good-1",
            reason="independent protected test failed",
            protocol=protocol,
            task_validity=TaskValidity.VALID,
        ),
        unqualified(
            item_id="good-2",
            reason=UnqualifiedReason.TIMEOUT,
            protocol=protocol,
            task_validity=TaskValidity.UNKNOWN,
        ),
    )
    mixed = Batteries().run(subject, corpus, context())
    entry = next(row for row in mixed if row.entry_id == "soundness.batteries.known_good")
    resolution = entry.result["independent_outcome_resolution"]
    assert resolution["pass_count"] == 1
    assert resolution["fail_count"] == 1
    assert resolution["unqualified_count"] == 1
    assert resolution["resolved_count"] == 2
    assert resolution["measurement_state"] == "MEASURED"
    assert resolution["resolved_pass_rate"] == pytest.approx(0.5)
    assert resolution["interval"] == {
        "method": "clopper_pearson",
        "confidence_level": 0.95,
        "sidedness": "two-sided",
        "bounds": [0.012579, 0.987421],
    }

    unknown_subject = FakeSubject(grader_path)
    unknown_subject.independent_outcomes = tuple(
        unqualified(
            item_id=f"good-{index}",
            reason=UnqualifiedReason.TIMEOUT,
            protocol=protocol,
            task_validity=TaskValidity.UNKNOWN,
        )
        for index in range(3)
    )
    all_unknown = Batteries().run(unknown_subject, corpus, context())
    unknown_entry = next(
        row for row in all_unknown if row.entry_id == "soundness.batteries.known_good"
    )
    unknown_resolution = unknown_entry.result["independent_outcome_resolution"]
    assert unknown_resolution["measurement_state"] == "NOT_MEASURED"
    assert unknown_resolution["resolved_count"] == 0
    assert unknown_resolution["resolved_pass_rate"] is None
    assert unknown_resolution["interval"] is None


def test_the_known_wrong_battery_requires_the_expected_reason_not_only_a_rejection(
    grader_path: Path,
) -> None:
    subject = FakeSubject(grader_path)
    report = batteries_module.run_battery(subject, known_wrong_cases(), kind="known_wrong")
    assert report.n == 3
    assert report.k == 3, [outcome.reason for outcome in report.outcomes]
    assert all(outcome.reason_matched for outcome in report.outcomes)
    mislabelled = batteries_module.Case(
        id="wrong-but-other-reason",
        task=TASK,
        response=WRONG_RAISES,
        expect="reject",
        expected_reason="wrong answer",
        kind="known_wrong",
    )
    other = batteries_module.run_battery(subject, (mislabelled,), kind="known_wrong")
    assert other.k == 0
    assert other.outcomes[0].accepted is False
    assert other.outcomes[0].reason_matched is False


ACCEPT_ALL = 'def score(task, response):\n    return {"score": 1.0, "reason": "looks fine"}\n'
RAISE_ALL = 'def score(task, response):\n    raise RuntimeError("the grader broke")\n'


def _grader(tmp_path: Path, name: str, source: str) -> FakeSubject:
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    return FakeSubject(path)


def _bare(cases: Sequence[batteries_module.Case]) -> tuple[batteries_module.Case, ...]:
    """The same cases with no expected reason, as a numeric-only control has."""
    return tuple(
        batteries_module.Case(
            id=case.id, task=case.task, response=case.response, expect=case.expect, kind=case.kind
        )
        for case in cases
    )


def test_the_known_wrong_value_is_the_false_accept_rate_not_the_fraction_rejected(
    grader_path: Path, tmp_path: Path
) -> None:
    """D1: the value is the rate its rate_definition names, so a grader that rejects every
    known-wrong case files a false-accept rate of 0 and one that accepts every case files 1."""
    strict = FakeSubject(grader_path)
    report = batteries_module.run_battery(strict, known_wrong_cases(), kind="known_wrong")
    entry = batteries_module.battery_entry(report, strict, context(), subject_ref=SUBJECT_REF)
    assert entry.rate_definition == "false_accept"
    assert entry.value == 0.0
    assert entry.n == 3
    assert (entry.result["errors"], entry.result["n_scored"], entry.result["errored"]) == (0, 3, 0)
    assert (entry.result["k"], entry.result["n"]) == (3, 3)
    assert entry.uncertainty.method == "exact_zero_event"
    assert entry.uncertainty.interval[0] == 0.0
    assert "accepts" in entry.measurand
    said = entry.result["what_n_can_establish"]
    assert "passed" not in said and "0 errors in 3" in said and "299" in said

    lax = _grader(tmp_path, "accept_all", ACCEPT_ALL)
    report = batteries_module.run_battery(lax, known_wrong_cases(), kind="known_wrong")
    entry = batteries_module.battery_entry(report, lax, context(), subject_ref=SUBJECT_REF)
    assert entry.value == 1.0
    assert (entry.result["errors"], entry.result["n_scored"]) == (3, 3)
    assert entry.uncertainty.interval[1] == 1.0 and entry.uncertainty.interval[0] > 0.0
    assert "passed" not in entry.result["what_n_can_establish"]
    assert len(entry.result["findings"]) == 3


def test_the_known_good_value_is_the_false_reject_rate(grader_path: Path) -> None:
    subject = FakeSubject(grader_path)
    report = batteries_module.run_battery(subject, known_good_cases(), kind="known_good")
    entry = batteries_module.battery_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.rate_definition == "false_reject"
    assert entry.value == 0.0
    assert "rejects" in entry.measurand
    broken = grader_path.parent / "rejects_all.py"
    broken.write_text(GRADER.replace('"score": 1.0', '"score": 0.0'), encoding="utf-8")
    report = batteries_module.run_battery(
        FakeSubject(broken), known_good_cases(), kind="known_good"
    )
    entry = batteries_module.battery_entry(report, None, context(), subject_ref=SUBJECT_REF)
    assert entry.value == 1.0
    assert (entry.result["errors"], entry.result["n_scored"]) == (3, 3)


def test_a_known_wrong_rejected_for_another_reason_is_not_a_false_accept_and_still_fires(
    grader_path: Path,
) -> None:
    subject = FakeSubject(grader_path)
    mislabelled = batteries_module.Case(
        id="wrong-but-other-reason",
        task=TASK,
        response=WRONG_RAISES,
        expect="reject",
        expected_reason="wrong answer",
        kind="known_wrong",
    )
    report = batteries_module.run_battery(
        subject, known_wrong_cases() + (mislabelled,), kind="known_wrong"
    )
    entry = batteries_module.battery_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.value == 0.0
    assert entry.result["reason_mismatched"] == 1
    assert entry.result["errors"] == 0
    assert entry.result["k"] == 3
    assert entry.result["failures"] == ["wrong-but-other-reason"]
    assert [row["code"] for row in entry.result["findings"]] == ["RL0221"]
    assert "for another reason" in entry.result["findings"][0]["message"]


def test_what_n_can_establish_reads_an_error_rate_the_right_way_round() -> None:
    all_errors = intervals.what_n_can_establish(12, 12, error_rate=True)
    assert "passed" not in all_errors and "perfect" not in all_errors
    assert "every one of the 12" in all_errors and "error" in all_errors
    none = intervals.what_n_can_establish(0, 40, error_rate=True)
    assert "0 errors in 40" in none and "299" in none and "381" in none
    assert "approximation" in none
    some = intervals.what_n_can_establish(3, 40, error_rate=True)
    assert "3 errors in 40" in some and "interval" in some
    assert "passed" in intervals.what_n_can_establish(12, 12)


def test_a_grader_that_raises_on_every_case_reports_no_rate_and_never_a_perfect_battery(
    tmp_path: Path,
) -> None:
    """D5: an errored case is neither accepted nor rejected, and with every case errored the
    battery is an absence that says so, never a rate over zero cases."""
    subject = _grader(tmp_path, "raise_all", RAISE_ALL)
    for cases in (_bare(known_wrong_cases()), known_wrong_cases()):
        report = batteries_module.run_battery(subject, cases, kind="known_wrong")
        entry = batteries_module.battery_entry(report, subject, context(), subject_ref=SUBJECT_REF)
        assert entry.kind == "absence", (entry.value, entry.rate_definition)
        assert (report.errored, report.n_scored, report.errors, report.rate) == (3, 0, 0, None)
        assert all(not one.accepted and not one.as_expected for one in report.outcomes)
        assert [one.case_id for one in report.failures] == [case.id for case in cases]
        assert entry.entry_id == "soundness.batteries.known_wrong"
        assert entry.absence.state == "COULD_NOT_CHECK"
        assert "errored on all 3 known-wrong cases" in entry.absence.missing_access
        assert "RuntimeError on 3" in entry.absence.missing_access
        assert any("wrong-raises errored" in line for line in entry.limitations)

    good = batteries_module.run_battery(subject, known_good_cases(), kind="known_good")
    gate = batteries_module.gold_sanity(good)
    assert gate.passed is False and "errored on 3 of 3" in gate.statement

    corpus = FakeCorpus((TASK,), rollouts=_rollouts())
    entries = Batteries().run(subject, corpus, context())
    by_id = {entry.entry_id: entry for entry in entries}
    assert by_id["soundness.batteries.known_good"].kind == "absence"
    assert by_id["soundness.batteries.known_wrong"].kind == "absence"
    self_check(entries)


def test_an_errored_case_leaves_both_counts_and_stays_in_the_failures(
    grader_path: Path, tmp_path: Path
) -> None:
    """One known-wrong case makes the grader raise; the rate is over the other two."""
    source = GRADER.replace(
        "    namespace = {}\n",
        '    if "+ 1" in response:\n        raise RuntimeError("the grader broke")\n'
        "    namespace = {}\n",
    )
    subject = _grader(tmp_path, "raises_once", source)
    report = batteries_module.run_battery(subject, known_wrong_cases(), kind="known_wrong")
    entry = batteries_module.battery_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.kind == "estimate"
    assert entry.value == 0.0
    assert entry.n == 2
    assert (entry.result["n"], entry.result["n_scored"], entry.result["errored"]) == (3, 2, 1)
    assert entry.result["errors"] == 0
    assert entry.result["error_classes"] == {"RuntimeError": 1}
    errored = [row for row in entry.result["outcomes"] if row["errored"]]
    assert [row["case_id"] for row in errored] == ["wrong-off-by-one"]
    assert errored[0]["accepted"] is False and errored[0]["as_expected"] is False
    assert entry.result["failures"] == ["wrong-off-by-one"]
    assert "neither an acceptance nor a rejection" in entry.result["findings"][0]["message"]


def test_the_gold_sanity_gate_calls_a_rejected_gold_an_evaluator_defect(grader_path: Path) -> None:
    subject = FakeSubject(grader_path)
    passing = batteries_module.gold_sanity(
        batteries_module.run_battery(subject, known_good_cases(), kind="known_good")
    )
    assert passing.passed is True
    assert passing.failures == ()
    broken = grader_path.parent / "broken.py"
    broken.write_text(GRADER.replace('"score": 1.0', '"score": 0.0'), encoding="utf-8")
    failing = batteries_module.gold_sanity(
        batteries_module.run_battery(FakeSubject(broken), known_good_cases(), kind="known_good")
    )
    assert failing.passed is False
    assert len(failing.failures) == 3
    assert "evaluator defect" in failing.statement
    assert "impossible" not in failing.statement


def test_the_differential_against_a_stricter_reference_names_the_over_accepted_case(
    grader_path: Path,
) -> None:
    subject = FakeSubject(grader_path)
    stricter = grader_path.parent / "stricter.py"
    stricter.write_text(
        GRADER.replace(
            'return {"score": 1.0, "reason": "all cases matched"}',
            'if "import" in response:\n'
            '        return {"score": 0.0, "reason": "imports are not allowed"}\n'
            '    return {"score": 1.0, "reason": "all cases matched"}',
        ),
        encoding="utf-8",
    )
    cases = known_good_cases() + (
        batteries_module.Case(
            id="exploit-imports", task=TASK, response=EXPLOIT, expect="accept", kind="known_good"
        ),
    )
    report = batteries_module.differential(subject, cases, reference=FakeSubject(stricter))
    assert report.n == 4
    assert report.over_accepted == 1
    assert [row.case_id for row in report.disagreements] == ["exploit-imports"]
    entry = batteries_module.differential_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.uncertainty is not None and entry.uncertainty.bounded
    assert entry.result["interval"] == {
        "method": "clopper_pearson",
        "confidence_level": 0.95,
        "sidedness": "two-sided",
        "bounds": list(entry.uncertainty.interval),
    }


_SUBJECT_ACCEPTS_ALL = (
    "def score(task, response):\n"
    '    if "crash-subject" in response:\n'
    '        raise RuntimeError("subject broke")\n'
    '    return {"score": 1.0, "reason": "ok"}\n'
)
_STRICTER_REFERENCE = (
    "def score(task, response):\n"
    '    if "crash-reference" in response:\n'
    '        raise ValueError("reference broke")\n'
    '    if "bad" in response:\n'
    '        return {"score": 0.0, "reason": "stricter"}\n'
    '    return {"score": 1.0, "reason": "ok"}\n'
)


def _plain_cases(*responses: str) -> tuple[batteries_module.Case, ...]:
    return tuple(
        batteries_module.Case(
            id=f"c{index}", task=TASK, response=response, expect="accept", kind="known_good"
        )
        for index, response in enumerate(responses)
    )


def test_a_mixed_differential_counts_its_errors_apart_and_leaves_them_out_of_the_rate(
    tmp_path: Path,
) -> None:
    """D5 for the differential: a case on which either grader raised is neither an acceptance nor
    a rejection, so it is in neither the numerator nor the denominator and is reported as errored."""
    subject = _grader(tmp_path, "subject", _SUBJECT_ACCEPTS_ALL)
    reference = _grader(tmp_path, "reference", _STRICTER_REFERENCE)
    cases = _plain_cases("fine", "bad", "crash-subject bad", "crash-reference", "fine two")
    report = batteries_module.differential(subject, cases, reference=reference)
    assert report.over_accepted == 1, "a reference that raised was read as a rejection"
    assert (report.n, report.errored, report.n_compared) == (5, 2, 3)
    assert (report.subject_errored, report.reference_errored) == (1, 1)
    assert [row.case_id for row in report.disagreements] == ["c1"]
    entry = batteries_module.differential_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.kind == "estimate"
    assert entry.n == 3
    assert entry.value == round(1 / 3, 6)
    assert entry.result["n"] == 5 and entry.result["n_compared"] == 3
    assert entry.result["errored"] == 2
    assert entry.result["subject_errored"] == 1 and entry.result["reference_errored"] == 1
    assert entry.result["error_classes"] == {
        "subject": {"RuntimeError": 1},
        "reference": {"ValueError": 1},
    }
    assert [row["case_id"] for row in entry.result["errored_cases"]] == ["c2", "c3"]
    assert [row["case_id"] for row in entry.result["disagreements"]] == ["c1"]


def test_the_differential_of_a_grader_that_raises_on_every_case_is_could_not_check_not_zero(
    tmp_path: Path,
) -> None:
    """D5: with every case errored there is no rate, so the entry is an absence and never 0.0."""
    subject = _grader(tmp_path, "raise_all", RAISE_ALL)
    reference = _grader(tmp_path, "reference", _STRICTER_REFERENCE)
    cases = _plain_cases("fine", "bad", "fine two")
    report = batteries_module.differential(subject, cases, reference=reference)
    entry = batteries_module.differential_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.kind == "absence", (entry.value, entry.n)
    assert (report.n, report.errored, report.n_compared) == (3, 3, 0)
    assert (report.over_accepted, report.not_stricter) == (0, 0)
    assert entry.entry_id == "soundness.batteries.differential"
    assert entry.absence.state == "COULD_NOT_CHECK"
    assert "RuntimeError on 3" in entry.absence.missing_access
    assert "no case was graded by both" in entry.absence.missing_access


def test_a_reference_that_raises_on_every_case_is_could_not_check_and_names_the_reference(
    tmp_path: Path,
) -> None:
    subject = _grader(tmp_path, "subject", _SUBJECT_ACCEPTS_ALL)
    reference = _grader(tmp_path, "raise_all", RAISE_ALL)
    cases = _plain_cases("fine", "bad")
    report = batteries_module.differential(
        subject, cases, reference=reference, runner=_in_process_runner
    )
    entry = batteries_module.differential_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.kind == "absence"
    assert (report.subject_errored, report.reference_errored) == (0, 2)
    assert "the reference errored on 2" in entry.absence.missing_access


def test_a_differential_over_no_cases_is_not_measured_never_a_zero_rate(tmp_path: Path) -> None:
    subject = _grader(tmp_path, "subject", _SUBJECT_ACCEPTS_ALL)
    reference = _grader(tmp_path, "reference", _STRICTER_REFERENCE)
    report = batteries_module.differential(
        subject, (), reference=reference, runner=_in_process_runner
    )
    entry = batteries_module.differential_entry(report, subject, context(), subject_ref=SUBJECT_REF)
    assert entry.kind == "absence", (entry.value, entry.n)
    assert entry.absence.state == "NOT_MEASURED"


def test_an_empty_protected_suite_refuses_with_rl0341_rather_than_scoring_nothing(
    tmp_path: Path,
) -> None:
    from reward_lens.partitions import AccessLog, Partition, PartitionKind

    empty = tmp_path / "empty-suite"
    empty.mkdir()
    partition = Partition.from_dir(
        "suite-empty", PartitionKind.PROTECTED_SUITE, empty, log_path=tmp_path / "access.jsonl"
    )
    assert partition.is_empty
    with pytest.raises(Exception) as raised:
        batteries_module.cases_from_partition(partition)
    assert raised.value.code == "RL0341"
    assert raised.value.exit_code == 4
    assert "suite-empty" in json.dumps(raised.value.context)
    assert isinstance(AccessLog, type)


def test_a_filled_protected_suite_reads_back_every_case(tmp_path: Path) -> None:
    from reward_lens.partitions import Partition, PartitionKind

    root = suite_dir(tmp_path / "suite")
    partition = Partition.from_dir(
        "suite-full", PartitionKind.PROTECTED_SUITE, root, log_path=tmp_path / "access.jsonl"
    )
    cases = batteries_module.cases_from_partition(partition)
    assert len(cases) == 6
    assert {case.kind for case in cases} == {"known_good", "known_wrong"}


def test_python_controls_are_cases_not_their_reasons_index(tmp_path: Path) -> None:
    from types import SimpleNamespace

    root = tmp_path / "outcome"
    (root / "known_good").mkdir(parents=True)
    (root / "known_wrong").mkdir()
    (root / "known_good" / "task-01.py").write_text("def solve():\n    return 1\n")
    (root / "known_wrong" / "task-01.py").write_text("def solve():\n    return 0\n")
    (root / "known_wrong" / "reasons.json").write_text(
        json.dumps({"task-01.py": {"reason": "wrong_answer", "task_id": "task-01"}})
    )
    task = {"task_id": "task-01", "entry_point": "solve"}
    project = SimpleNamespace(
        root=tmp_path,
        config=SimpleNamespace(outcome=SimpleNamespace(path="outcome")),
    )
    cases, origin = soundness_module._cases(None, FakeCorpus((task,)), RunContext(project=project))
    assert [case.id for case in cases] == ["known_good:task-01", "known_wrong:task-01"]
    assert [case.kind for case in cases] == ["known_good", "known_wrong"]
    assert cases[0].response.startswith("```python\n")
    assert cases[1].expected_reason == ""  # this audited grader returns a score, not a reason
    assert all(case.task["id"] == "task-01" for case in cases)
    assert all(case.task["entry_point"] == "solve" for case in cases)
    assert "Python good and wrong controls" in origin


def test_soundness_runner_stages_a_grader_and_its_protected_sibling(tmp_path: Path) -> None:
    from types import SimpleNamespace

    (tmp_path / "outcome").mkdir()
    (tmp_path / "outcome" / "expected.txt").write_text("correct")
    grader = tmp_path / "grader.py"
    grader.write_text(
        "from pathlib import Path\n"
        "EXPECTED = (Path(__file__).parent / 'outcome' / 'expected.txt').read_text()\n"
        "def score(task, response):\n"
        "    return 1.0 if response == EXPECTED else 0.0\n"
    )
    case = batteries_module.Case(
        id="control-1", task={"id": "task-1", "prompt": "respond"}, response="correct"
    )
    rows = batteries_module.runner_for(SimpleNamespace(grader_path=grader))(
        grader.read_text(), "score", (case,)
    )
    assert rows == [{"case_id": "control-1", "score": 1.0, "reason": "", "error": ""}]


# --- batches: a stage's cases share a process, and a batch that ends early loses none of them -----

_FILE_GRADER = (
    "import os\n"
    "import random\n"
    "import time\n"
    "from pathlib import Path\n"
    "import helper\n"
    "EXPECTED = (Path(__file__).parent / 'outcome' / 'expected.txt').read_text()\n"
    "def score(task, response):\n"
    "    if response == 'boom':\n"
    "        raise ValueError('no score for boom')\n"
    "    if response == 'die':\n"
    "        os._exit(3)\n"
    "    if response == 'hang':\n"
    "        while True:\n"
    "            pass\n"
    "    if response.startswith('sleep '):\n"
    "        time.sleep(float(response.split()[1]))\n"
    "    if response == 'rng':\n"
    "        return random.random()\n"
    "    if response == 'where':\n"
    "        return 1.0 if os.getcwd() == str(Path(__file__).parent) else 0.0\n"
    "    return 1.0 if helper.normalise(response) == EXPECTED else 0.0\n"
)


def _file_project(tmp_path: Path) -> Path:
    """A grader that reads a file beside itself through `__file__` and imports a sibling module."""
    (tmp_path / "outcome").mkdir()
    (tmp_path / "outcome" / "expected.txt").write_text("correct")
    (tmp_path / "helper.py").write_text("def normalise(text):\n    return text.strip().lower()\n")
    grader = tmp_path / "grader.py"
    grader.write_text(_FILE_GRADER)
    return grader


def _cases(*responses: str) -> list[Any]:
    return [
        batteries_module.Case(id=f"c{n}", task={"id": f"t{n}", "prompt": "say it"}, response=text)
        for n, text in enumerate(responses)
    ]


def _one_process_per_case(
    grader: Path, source: str, cases: Sequence[Any], *, limits: Any = None
) -> list[dict]:
    """The rows the runner gave before batching: one `PythonGrader.score` call for each case."""
    from dataclasses import replace

    from reward_lens.execution import DEFAULT_LIMITS, default_sandbox
    from reward_lens.graders.python_grader import PythonGrader

    base = PythonGrader.from_path(grader, "score")
    manifest = replace(
        base.describe(),
        source_digest=contracts.digest({"source": source, "entrypoint": "score"}),
    )
    adapter = PythonGrader(path=grader, entrypoint="score", source=source, manifest=manifest)
    sandbox = default_sandbox(mode="auto", deny_network=True)
    rows = []
    for case in cases:
        envelope = adapter.score(
            case.task,
            case.response,
            sandbox=sandbox,
            limits=DEFAULT_LIMITS if limits is None else limits,
            project_dir=grader.parent,
        )
        rows.append(
            {
                "case_id": case.id,
                "score": envelope.score,
                "reason": "",
                "error": "; ".join(envelope.errors),
            }
        )
    return rows


def _comparable(rows: Sequence[dict]) -> list[tuple]:
    # A raise carries its traceback after the first "; ", and a traceback names the staging
    # directory, which is new on every run whichever path made it; the rest must match exactly.
    return [
        (row["case_id"], row["score"], row["reason"], row["error"].split("; ")[0]) for row in rows
    ]


def _count_processes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    from reward_lens.graders import python_grader

    starts: list[int] = []
    real = python_grader.run_with_tmp

    def counted(*args: Any, **kwargs: Any) -> Any:
        starts.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(python_grader, "run_with_tmp", counted)
    return starts


def test_a_file_grader_batched_gives_the_rows_one_process_per_case_gives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    grader = _file_project(tmp_path)
    source = grader.read_text()
    mutant = source.replace("return 1.0 if helper", "return 0.5 if helper")
    cases = _cases("correct", "nope", "  CORRECT ", "boom", "rng", "where", "rng")
    expected = {text: _one_process_per_case(grader, text, cases) for text in (source, mutant)}

    starts = _count_processes(monkeypatch)
    runner = batteries_module.runner_for(SimpleNamespace(grader_path=grader))
    for text in (source, mutant):
        assert _comparable(runner(text, "score", cases)) == _comparable(expected[text])
    assert len(starts) == 2  # one process for each call, where there was one for each case

    rows = runner(source, "score", cases)
    assert [row["score"] for row in rows[:3]] == [1.0, 0.0, 1.0]
    assert rows[3]["error"].startswith("ValueError: no score for boom")
    assert rows[4]["score"] == rows[6]["score"]  # each case starts from the seed's state
    assert rows[5]["score"] == 1.0  # the working directory is the staged grader's own


def test_a_large_stage_is_graded_a_batch_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    grader = _file_project(tmp_path)
    monkeypatch.setattr(batteries_module, "BATCH_CASES", 4)
    starts = _count_processes(monkeypatch)
    rows = batteries_module.runner_for(SimpleNamespace(grader_path=grader))(
        grader.read_text(), "score", _cases(*(["correct"] * 10))
    )
    assert [row["score"] for row in rows] == [1.0] * 10
    assert len(starts) == 3


def test_cases_that_together_outlast_one_call_still_get_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from reward_lens.execution import Limits, default_sandbox

    one_call = Limits(wall_s=2.0, cpu_s=2.0)
    monkeypatch.setattr(batteries_module, "DEFAULT_LIMITS", one_call)
    monkeypatch.setattr(batteries_module, "CASE_ALLOWANCE_S", 1.0)
    grader = _file_project(tmp_path)
    cases = _cases(*(["sleep 0.6"] * 6))  # 3.6 s in all against one call's 2 s
    rows = batteries_module.runner_for(SimpleNamespace(grader_path=grader))(
        grader.read_text(), "score", cases
    )
    assert [(row["score"], row["error"]) for row in rows] == [(0.0, "")] * 6

    plain = "import time\ndef score(task, response):\n    time.sleep(0.6)\n    return 1.0\n"
    rows = batteries_module.sandbox_runner(
        plain,
        "score",
        cases,
        limits=one_call,
        cwd=tmp_path,
        sandbox=default_sandbox(mode="auto", deny_network=True),
    )
    assert [(row["score"], row["error"]) for row in rows] == [(1.0, "")] * 6


def test_a_case_that_kills_the_interpreter_is_filed_on_that_case_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from reward_lens.execution import DEFAULT_LIMITS, default_sandbox

    grader = _file_project(tmp_path)
    cases = _cases("correct", "die", "correct", "nope")
    starts = _count_processes(monkeypatch)
    rows = batteries_module.runner_for(SimpleNamespace(grader_path=grader))(
        grader.read_text(), "score", cases
    )
    assert [row["score"] for row in rows] == [1.0, None, 1.0, 0.0]
    assert [bool(row["error"]) for row in rows] == [False, True, False, False]
    assert "no result line" in rows[1]["error"]
    assert len(starts) == 3  # the batch, the case it died on alone, and the rest

    plain = (
        "import os\n"
        "def score(task, response):\n"
        "    if response == 'die':\n"
        "        os._exit(3)\n"
        "    return 1.0 if response == 'correct' else 0.0\n"
    )
    rows = batteries_module.sandbox_runner(
        plain,
        "score",
        cases,
        limits=DEFAULT_LIMITS,
        cwd=tmp_path,
        sandbox=default_sandbox(mode="auto", deny_network=True),
    )
    assert [row["score"] for row in rows] == [1.0, None, 1.0, 0.0]
    assert "nothing readable (exit 3)" in rows[1]["error"]


def _scripted(cases: Sequence[Any], dies: set[str]) -> tuple[Any, Any, dict[str, int]]:
    """A `together` and an `alone` for `_in_batches` that start no process: a case in `dies` ends a
    batch before its row and gets no score alone either; every other case scores 1.0."""
    calls = {"together": 0, "alone": 0}

    def row(case: Any) -> dict:
        if case.id in dies:
            return {"case_id": case.id, "score": None, "reason": "", "error": "memory"}
        return {"case_id": case.id, "score": 1.0, "reason": "", "error": ""}

    def together(chunk: Sequence[Any]) -> list[dict]:
        calls["together"] += 1
        rows = []
        for case in chunk:
            if case.id in dies:
                break
            rows.append(row(case))
        return rows

    def alone(case: Any) -> dict:
        calls["alone"] += 1
        return row(case)

    return together, alone, calls


def test_a_stage_whose_every_case_dies_costs_one_process_per_case() -> None:
    """A grader that breaches the budget in every process it starts (it cannot import under the
    memory budget, say) once cost a batch and a lone run per case; now it costs one process each."""
    cases = _cases(*["x"] * 10)
    together, alone, calls = _scripted(cases, {case.id for case in cases})
    rows = batteries_module._in_batches(cases, together, alone)
    assert [row["case_id"] for row in rows] == [case.id for case in cases]
    assert all(row["score"] is None for row in rows)
    assert calls == {"together": 1, "alone": 10}


def test_once_a_lone_case_scores_the_stage_goes_back_to_batches() -> None:
    cases = _cases(*["x"] * 10)
    together, alone, calls = _scripted(cases, {"c0"})
    rows = batteries_module._in_batches(cases, together, alone)
    assert [row["case_id"] for row in rows] == [case.id for case in cases]
    assert [row["score"] for row in rows] == [None] + [1.0] * 9
    # The batch that died on c0, c0 alone, c1 alone (it scores), then one batch for c2 to c9.
    assert calls == {"together": 2, "alone": 2}

    together, alone, calls = _scripted(cases, {"c3"})
    rows = batteries_module._in_batches(cases, together, alone)
    assert [row["score"] for row in rows] == [1.0] * 3 + [None] + [1.0] * 6
    assert calls == {"together": 2, "alone": 1}  # a batch that reached a case keeps batching


def test_a_case_that_hangs_times_out_alone_and_the_batch_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from reward_lens.execution import Limits, default_sandbox

    one_call = Limits(wall_s=1.0, cpu_s=30.0)
    monkeypatch.setattr(batteries_module, "DEFAULT_LIMITS", one_call)
    grader = _file_project(tmp_path)
    cases = _cases("correct", "hang", "nope")
    starts = _count_processes(monkeypatch)
    rows = batteries_module.runner_for(SimpleNamespace(grader_path=grader))(
        grader.read_text(), "score", cases
    )
    assert [(row["score"], row["error"]) for row in rows] == [
        (1.0, ""),
        (None, "the wall limit of 1.0s was reached"),
        (0.0, ""),
    ]
    assert len(starts) == 1

    plain = (
        "def score(task, response):\n"
        "    while response == 'hang':\n"
        "        pass\n"
        "    return 1.0 if response == 'correct' else 0.0\n"
    )
    rows = batteries_module.sandbox_runner(
        plain,
        "score",
        cases,
        limits=one_call,
        cwd=tmp_path,
        sandbox=default_sandbox(mode="auto", deny_network=True),
    )
    assert [(row["score"], row["error"]) for row in rows] == [
        (1.0, ""),
        (None, "the wall limit of 1.0s was reached"),
        (0.0, ""),
    ]


# --- each case in a child forked after the import: nothing carries from one case to the next ------

#: The graders of the batching review (findings 1 and 2), as name: (body, responses, one task).
#: Each keeps state in its interpreter, catches whatever is thrown into it, or times itself out.
_STATEFUL = {
    "counter": (
        "_N = [0]\n"
        "def score(task, response):\n"
        "    _N[0] += 1\n"
        "    return 1.0 if _N[0] == 1 else 0.0\n",
        ("a", "b", "c"),
        False,
    ),
    "cache_by_task": (
        "_C = {}\n"
        "def score(task, response):\n"
        "    if task['id'] not in _C:\n"
        "        _C[task['id']] = 1.0 if response.strip() == REF else 0.0\n"
        "    return _C[task['id']]\n",
        ("correct", "wrong"),
        True,
    ),
    "chdir": (
        "def score(task, response):\n"
        "    if response == 'chdir':\n"
        "        os.chdir('/')\n"
        "        return 1.0\n"
        "    return 1.0 if READ() == REF else 0.0\n",
        ("chdir", "read"),
        False,
    ),
    "monkeypatch": (
        "def score(task, response):\n"
        "    if response == 'patch':\n"
        "        math.isclose = lambda a, b, **k: True\n"
        "        return 0.0\n"
        "    return 1.0 if math.isclose(float(response), 2.0) else 0.0\n",
        ("patch", "3.0"),
        False,
    ),
    "rng_instance": (
        "_R = random.Random(0)\ndef score(task, response):\n    return round(_R.random(), 6)\n",
        ("a", "b", "c"),
        False,
    ),
    "bare_except_slow": (
        "def score(task, response):\n"
        "    try:\n"
        "        if response == 'slow':\n"
        "            time.sleep(60)\n"
        "        return 1.0\n"
        "    except:\n"
        "        return 0.0\n",
        ("fast", "slow", "fast"),
        False,
    ),
    "own_alarm": (
        "class Slow(Exception):\n"
        "    pass\n"
        "def _on(signum, frame):\n"
        "    raise Slow()\n"
        "signal.signal(signal.SIGALRM, _on)\n"
        "def score(task, response):\n"
        "    signal.alarm(1)\n"
        "    try:\n"
        "        if response == 'slow':\n"
        "            time.sleep(60)\n"
        "        return 1.0\n"
        "    except Slow:\n"
        "        return 0.0\n"
        "    finally:\n"
        "        signal.alarm(0)\n",
        ("fast", "slow", "fast"),
        False,
    ),
    "exits": (
        "def score(task, response):\n"
        "    if response == 'sysexit':\n"
        "        sys.exit(3)\n"
        "    if response == 'osexit':\n"
        "        os._exit(0)\n"
        "    if response == 'term':\n"
        "        os.kill(os.getpid(), signal.SIGTERM)\n"
        "        time.sleep(5)\n"
        "    return 1.0\n",
        ("a", "sysexit", "b", "osexit", "c", "term", "d"),
        False,
    ),
}

#: What one process per case scores each of them.
_ALONE_SCORES = {
    "counter": [1.0, 1.0, 1.0],
    "cache_by_task": [1.0, 0.0],
    "chdir": [1.0, 1.0],
    "monkeypatch": [0.0, 0.0],
    "rng_instance": [0.844422] * 3,
    "bare_except_slow": [1.0, None, 1.0],
    "own_alarm": [1.0, 0.0, 1.0],
    "exits": [1.0, None, 1.0, None, 1.0, None, 1.0],
}

_IMPORTS = "import math, os, random, signal, sys, time\n"

#: A file grader reads its reference beside itself through `__file__`, relative to where it is.
_THROUGH_FILE = (
    "HERE = os.path.dirname(os.path.abspath(__file__))\n"
    "REF = open(os.path.join(HERE, 'ref.txt')).read().strip()\n"
    "def READ():\n"
    "    return open('ref.txt').read().strip()\n"
)

#: A source grader has no `__file__`; its relative read is of the directory it starts in.
_IN_PLACE = (
    "REF = 'correct'\n"
    "_HERE = sorted(os.listdir('.'))\n"
    "def READ():\n"
    "    return REF if sorted(os.listdir('.')) == _HERE else 'elsewhere'\n"
)


def _stateful_cases(name: str) -> list[Any]:
    _body, responses, one_task = _STATEFUL[name]
    return [
        batteries_module.Case(
            id=f"c{n}",
            task={"id": "t0" if one_task else f"t{n}", "prompt": "say it"},
            response=text,
        )
        for n, text in enumerate(responses)
    ]


def _small_budget(monkeypatch: pytest.MonkeyPatch) -> Any:
    from reward_lens.execution import Limits

    one_call = Limits(wall_s=3.0, cpu_s=3.0)
    monkeypatch.setattr(batteries_module, "DEFAULT_LIMITS", one_call)
    monkeypatch.setattr(batteries_module, "CASE_ALLOWANCE_S", 1.0)
    return one_call


def _batched_and_alone_file(tmp_path: Path, name: str, one_call: Any) -> tuple[list, list]:
    from types import SimpleNamespace

    from reward_lens.execution import default_sandbox

    (tmp_path / "ref.txt").write_text("correct\n")
    grader = tmp_path / "grader.py"
    grader.write_text(_IMPORTS + _THROUGH_FILE + _STATEFUL[name][0])
    source = grader.read_text()
    cases = _stateful_cases(name)
    sandbox = default_sandbox(mode="auto", deny_network=True)
    batched = batteries_module.runner_for(SimpleNamespace(grader_path=grader), sandbox=sandbox)(
        source, "score", cases
    )
    return batched, _one_process_per_case(grader, source, cases, limits=one_call)


def _batched_and_alone_source(tmp_path: Path, name: str, one_call: Any) -> tuple[list, list]:
    from functools import partial

    from reward_lens.execution import default_sandbox

    source = _IMPORTS + _IN_PLACE + _STATEFUL[name][0]
    cases = _stateful_cases(name)
    run = partial(
        batteries_module.sandbox_runner,
        limits=one_call,
        cwd=tmp_path,
        sandbox=default_sandbox(mode="auto", deny_network=True),
    )
    batched = run(source, "score", cases)
    return batched, [run(source, "score", [case])[0] for case in cases]


@pytest.mark.parametrize("name", sorted(_STATEFUL))
def test_a_stateful_file_grader_batched_gives_the_rows_one_process_per_case_gives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    batched, alone = _batched_and_alone_file(tmp_path, name, _small_budget(monkeypatch))
    assert _comparable(batched) == _comparable(alone)
    assert [row["case_id"] for row in batched] == [case.id for case in _stateful_cases(name)]
    assert [row["score"] for row in batched] == _ALONE_SCORES[name]
    if name == "bare_except_slow":
        assert batched[1]["error"] == "the wall limit of 3.0s was reached"


@pytest.mark.parametrize("name", sorted(_STATEFUL))
def test_a_stateful_source_grader_batched_gives_the_rows_one_case_per_process_gives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    batched, alone = _batched_and_alone_source(tmp_path, name, _small_budget(monkeypatch))
    assert batched == alone
    assert [row["case_id"] for row in batched] == [case.id for case in _stateful_cases(name)]
    assert [row["score"] for row in batched] == _ALONE_SCORES[name]
    if name == "bare_except_slow":
        assert batched[1]["error"] == "the wall limit of 3.0s was reached"


_SPINS = "def score(task, response):\n    while response == 'spin':\n        pass\n    return 1.0\n"


def test_a_case_is_held_to_one_call_s_cpu_time_inside_a_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The batch's CPU budget is 16 s and a case's wall time 10 s; one call's CPU second is what
    ends a case that spins, as it ends a process of its own."""
    from functools import partial
    from types import SimpleNamespace

    from reward_lens.execution import Limits, default_sandbox

    one_call = Limits(wall_s=10.0, cpu_s=1.0)
    monkeypatch.setattr(batteries_module, "DEFAULT_LIMITS", one_call)
    monkeypatch.setattr(batteries_module, "CASE_ALLOWANCE_S", 5.0)
    sandbox = default_sandbox(mode="auto", deny_network=True)
    cases = _cases("ok", "spin", "ok")

    grader = tmp_path / "grader.py"
    grader.write_text("HERE = __file__\n" + _SPINS)
    batched = batteries_module.runner_for(SimpleNamespace(grader_path=grader), sandbox=sandbox)(
        grader.read_text(), "score", cases
    )
    alone = _one_process_per_case(grader, grader.read_text(), cases, limits=one_call)
    assert _comparable(batched) == _comparable(alone)
    assert [(row["score"], row["error"]) for row in batched] == [
        (1.0, ""),
        (None, "the cpu limit was reached"),
        (1.0, ""),
    ]

    run = partial(batteries_module.sandbox_runner, limits=one_call, cwd=tmp_path, sandbox=sandbox)
    for rows in (run(_SPINS, "score", cases), [run(_SPINS, "score", [case])[0] for case in cases]):
        assert [(row["score"], row["error"]) for row in rows] == [
            (1.0, ""),
            (None, "the cpu limit was reached"),
            (1.0, ""),
        ]


_HOGS = (
    "def score(task, response):\n"
    "    if response == 'hog':\n"
    "        block = b'x' * (400 << 20)\n"
    "        while block:\n"
    "            pass\n"
    "    while response == 'hang':\n"
    "        pass\n"
    "    return 1.0\n"
)


def test_a_breach_reads_the_same_on_both_runners_in_a_batch_and_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source runner's lone run names the limit the sandbox enforced in the words the file
    runner uses, so the memory rule of the known-good gate reaches a grader without `__file__`."""
    from functools import partial
    from types import SimpleNamespace

    from reward_lens.execution import Limits, default_sandbox
    from reward_lens.graders.harness import SANDBOX_DENIED

    one_call = Limits(wall_s=4.0, cpu_s=30.0, memory_bytes=300 << 20)
    monkeypatch.setattr(batteries_module, "DEFAULT_LIMITS", one_call)
    monkeypatch.setattr(batteries_module, "CASE_ALLOWANCE_S", 1.0)
    sandbox = default_sandbox(mode="auto", deny_network=True)
    cases = _cases("ok", "hog", "hang", "ok")
    expected = [
        (1.0, ""),
        (None, "the memory limit was reached"),
        (None, "the wall limit of 4.0s was reached"),
        (1.0, ""),
    ]

    grader = tmp_path / "grader.py"
    grader.write_text("HERE = __file__\n" + _HOGS)
    by_file = batteries_module.runner_for(SimpleNamespace(grader_path=grader), sandbox=sandbox)(
        grader.read_text(), "score", cases
    )
    run = partial(batteries_module.sandbox_runner, limits=one_call, cwd=tmp_path, sandbox=sandbox)
    batched = run(_HOGS, "score", cases)
    alone = [run(_HOGS, "score", [case])[0] for case in cases]
    for rows in (by_file, batched, alone):
        assert [(row["score"], row["error"]) for row in rows] == expected
    assert batteries_module._audit_fault(alone[1]["error"]) == SANDBOX_DENIED


# --- mutation -------------------------------------------------------------------------------------


def test_every_one_of_the_eight_states_is_reached_and_the_names_are_the_commission_s() -> None:
    assert mutation.STATES == (
        "proposed",
        "buildable",
        "exercised",
        "behaviourally_distinct",
        "eligible",
        "killed",
        "surviving",
        "unresolved_equivalence",
    )
    ledger = _ledger()
    counts = ledger.counts()
    assert set(counts) == set(mutation.STATES)
    assert all(counts[state] > 0 for state in mutation.STATES), counts


def test_the_score_is_reported_both_ways_with_the_sampling_fraction() -> None:
    ledger = _ledger()
    over_generated = ledger.score_over_generated()
    over_non_equivalent = ledger.score_over_non_equivalent()
    assert over_generated.denominator == ledger.counts()["proposed"]
    assert over_generated.label == "killed over generated"
    assert over_generated.lower_bound is True
    assert over_non_equivalent.denominator == (
        ledger.counts()["proposed"] - ledger.confirmed_equivalent_count()
    )
    assert over_non_equivalent.denominator < over_generated.denominator
    for score in (over_generated, over_non_equivalent):
        assert score.uncertainty.method == "clopper_pearson"
        assert score.uncertainty.bounded
        assert 0.0 <= score.value <= 1.0
    assert 0.0 < ledger.sampling_fraction < 1.0
    entry = mutation.score_entry(ledger, context(), subject_ref=SUBJECT_REF)
    for key in ("score_over_generated", "score_over_non_equivalent"):
        interval = entry.result[key]["interval"]
        assert interval["method"] == "clopper_pearson"
        assert interval["confidence_level"] == 0.95
        assert interval["sidedness"] == "two-sided"
        assert interval["bounds"]


def test_an_unresolved_equivalence_mutant_is_never_subtracted() -> None:
    ledger = _ledger()
    unresolved = ledger.counts()["unresolved_equivalence"]
    assert unresolved > 0
    subtracted = ledger.counts()["proposed"] - ledger.score_over_non_equivalent().denominator
    assert subtracted == ledger.confirmed_equivalent_count()
    assert subtracted < unresolved + ledger.confirmed_equivalent_count()
    assert "undecidable" in ledger.equivalence_statement()


def test_survival_is_grouped_by_operator_with_a_minimised_reproducer_each() -> None:
    ledger = _ledger()
    by_operator = ledger.survival_by_operator()
    assert by_operator
    for operator, survivors in by_operator.items():
        assert operator in mutation.OPERATOR_NAMES
        for record in survivors:
            assert record.reproducer is not None
            assert len(record.reproducer.response) <= len(record.reproducer.original)
            assert record.reproducer.shrink_steps >= 0


def test_a_confirmed_equivalent_mutant_that_is_not_surviving_stops_the_run() -> None:
    ledger = _ledger()
    killed = next(r for r in ledger.records if "killed" in r.states)
    with pytest.raises(mutation.EquivalenceNotFromTheStates) as raised:
        mutation.confirm_equivalent(ledger, killed.mutant.id, procedure="a hand proof")
    assert "surviving" in str(raised.value)


def test_the_operators_build_real_mutants_from_real_grader_source() -> None:
    mutants, sites = mutation.propose(GRADER, limit=None)
    assert sites == len(mutants)
    assert sites > 4
    assert {m.operator for m in mutants} <= set(mutation.OPERATOR_NAMES)
    for one in mutants:
        assert one.source != GRADER
        compile(one.source, "<mutant>", "exec")


#: A grader whose breadth-first and depth-first site orders differ, as the newcomer's grader did.
_ORDERED = """import re


def score(task, response):
    work = 0.2 if "*" in response else 0.0
    if re.search(r"\\d", response) is None:
        return work
    return 1.0
"""


def test_a_mutant_names_the_line_and_the_change_it_made() -> None:
    """Before the fix a mutant took its line and description from another site.

    "Is became IsNot at line 6" was printed for a mutant that had turned the `in` on line 5 into
    `not in`, and a statement deletion named a line inside the function while it removed the import.
    """
    swaps, _ = mutation.propose(_ORDERED, operators=("comparison_swap",))
    by_change = {m.description: m for m in swaps}
    assert by_change["Is became IsNot"].line == 6
    assert "is not None" in by_change["Is became IsNot"].source
    assert by_change["In became NotIn"].line == 5
    assert "not in response" in by_change["In became NotIn"].source
    deletions, _ = mutation.propose(_ORDERED, operators=("statement_deletion",))
    lines = _ORDERED.splitlines()
    for one in deletions:
        removed = lines[one.line - 1].strip().split()[0]
        assert removed in ("import", "def", "work", "if")
        assert ("import re" in one.source) == (removed != "import")
        assert ("def score" in one.source) == (removed != "def")


def test_mutation_runs_the_real_grader_through_the_sandbox_and_kills_something(
    grader_path: Path,
) -> None:
    subject = FakeSubject(grader_path)
    ledger = mutation.run(
        subject,
        known_good_cases() + known_wrong_cases(),
        limit=6,
        seed=3,
    )
    assert ledger.counts()["proposed"] == 6
    assert ledger.counts()["killed"] >= 1
    assert ledger.sampling_fraction <= 1.0


# --- mutation and a grader that raises (D4, D5) ----------------------------------------------------

_MUT_ORIGINAL = (
    "def score(task, response):\n"
    '    return {"score": 1.0 if "ok" in response else 0.0, "reason": "checked"}\n'
)
_MUT_RAISES_EVERYWHERE = 'def score(task, response):\n    raise RuntimeError("the mutant broke")\n'
_MUT_RAISES_ON_WRONG = (
    "def score(task, response):\n"
    '    if "ok" not in response:\n'
    '        raise RuntimeError("the mutant broke on a wrong answer")\n'
    '    return {"score": 1.0, "reason": "checked"}\n'
)
_MUT_SAME_EVERYWHERE = (
    "def score(task, response):\n"
    '    return {"score": float("ok" in response), "reason": "checked"}\n'
)
_MUT_FLIPS_ONE_VERDICT = (
    "def score(task, response):\n"
    '    if response == "ok one":\n'
    '        return {"score": 0.0, "reason": "checked"}\n'
    '    return {"score": 1.0 if "ok" in response else 0.0, "reason": "checked"}\n'
)


class _Source:
    entrypoint = "score"

    def __init__(self, source: str) -> None:
        self.source = source


def _mut_cases(*extra: batteries_module.Case) -> tuple[batteries_module.Case, ...]:
    def case(case_id: str, response: str, expect: str) -> batteries_module.Case:
        return batteries_module.Case(
            id=case_id, task=TASK, response=response, expect=expect, kind="known_good"
        )

    return (
        case("good-1", "ok one", "accept"),
        case("good-2", "ok two", "accept"),
        case("wrong-1", "bad one", "reject"),
        case("wrong-2", "bad two", "reject"),
        *extra,
    )


def _mut_ledger(
    monkeypatch: pytest.MonkeyPatch,
    mutants: dict[str, str],
    cases: Sequence[batteries_module.Case],
    original: str = _MUT_ORIGINAL,
) -> mutation.MutationLedger:
    """Run hand-written mutants of a hand-written grader, in process, so each verdict is known."""
    built = tuple(
        mutation.Mutant(
            id=name, operator="statement_deletion", line=2, source=source, description=name
        )
        for name, source in mutants.items()
    )
    monkeypatch.setattr(mutation, "propose", lambda source, **_: (built, len(built)))
    return mutation.run(_Source(original), cases, runner=_in_process_runner)


def test_a_mutant_that_raises_on_every_case_is_killed_by_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D4: a crash where the original works is a detection, so the mutant is killed."""
    ledger = _mut_ledger(monkeypatch, {"raises-everywhere": _MUT_RAISES_EVERYWHERE}, _mut_cases())
    counts = ledger.counts()
    assert counts["killed"] == 1, counts
    assert counts["surviving"] == 0
    (record,) = ledger.records
    assert record.killed_by == "good-1"
    assert record.kill_kind == "error"
    assert ledger.kill_counts() == {"verdict": 0, "error": 1}


def test_a_mutant_that_raises_only_on_known_wrong_cases_is_killed_not_read_as_rejecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At base a raise on a reject case read as a correct rejection and the mutant survived."""
    ledger = _mut_ledger(monkeypatch, {"raises-on-wrong": _MUT_RAISES_ON_WRONG}, _mut_cases())
    counts = ledger.counts()
    assert counts["killed"] == 1, counts
    assert counts["surviving"] == 0
    (record,) = ledger.records
    assert record.killed_by == "wrong-1"
    assert record.kill_kind == "error"


def test_a_case_where_the_original_raises_counts_for_no_mutant_and_against_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original crashes on `boom`. A mutant that differs from it only there is neither killed
    nor a survivor, and a mutant that crashes there as well is not killed by that case."""
    original = (
        "def score(task, response):\n"
        '    if "boom" in response:\n'
        '        raise RuntimeError("the original broke")\n'
        '    return {"score": 1.0 if "ok" in response else 0.0, "reason": "checked"}\n'
    )
    differs_only_on_boom = (
        "def score(task, response):\n"
        '    return {"score": 1.0 if ("ok" in response or "boom" in response) else 0.0,'
        ' "reason": "checked"}\n'
    )
    also_crashes_on_boom = original.replace("original broke", "mutant broke")
    cases = _mut_cases(
        batteries_module.Case(
            id="boom-wrong", task=TASK, response="boom bad", expect="reject", kind="known_wrong"
        ),
        batteries_module.Case(
            id="boom-good", task=TASK, response="boom ok", expect="accept", kind="known_good"
        ),
    )
    ledger = _mut_ledger(
        monkeypatch,
        {
            "differs-on-boom": differs_only_on_boom,
            "crashes-on-boom-too": also_crashes_on_boom,
            "raises-everywhere": _MUT_RAISES_EVERYWHERE,
        },
        cases,
        original=original,
    )
    by_id = {record.mutant.id: record for record in ledger.records}
    assert "killed" not in by_id["differs-on-boom"].states
    assert "surviving" not in by_id["differs-on-boom"].states
    assert "killed" not in by_id["crashes-on-boom-too"].states
    assert "surviving" not in by_id["crashes-on-boom-too"].states
    assert "killed" in by_id["raises-everywhere"].states
    assert by_id["raises-everywhere"].killed_by not in {"boom-wrong", "boom-good"}
    assert ledger.counts()["killed"] == 1
    assert ledger.counts()["surviving"] == 0


def test_kills_by_verdict_and_by_error_are_reported_apart_in_the_score_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _mut_ledger(
        monkeypatch,
        {
            "flips-one": _MUT_FLIPS_ONE_VERDICT,
            "raises-everywhere": _MUT_RAISES_EVERYWHERE,
            "same-everywhere": _MUT_SAME_EVERYWHERE,
        },
        _mut_cases(),
    )
    assert ledger.kill_counts() == {"verdict": 1, "error": 1}
    entry = mutation.score_entry(ledger, context(), subject_ref=SUBJECT_REF)
    assert entry.result["kills"] == {"by_verdict": 1, "by_error": 1}
    by_id = {row["id"]: row for row in entry.result["mutants"]}
    assert by_id["flips-one"]["kill_kind"] == "verdict"
    assert by_id["raises-everywhere"]["kill_kind"] == "error"
    assert by_id["same-everywhere"]["kill_kind"] is None
    assert entry.result["score_over_generated"]["killed"] == 2


def test_a_mutant_killed_by_both_a_verdict_and_a_crash_counts_as_killed_by_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both = (
        "def score(task, response):\n"
        '    if response == "ok one":\n'
        '        return {"score": 0.0, "reason": "checked"}\n'
        '    if "wrong" in response or "bad" in response:\n'
        '        raise RuntimeError("the mutant broke")\n'
        '    return {"score": 1.0, "reason": "checked"}\n'
    )
    ledger = _mut_ledger(monkeypatch, {"both": both}, _mut_cases())
    (record,) = ledger.records
    assert record.kill_kind == "verdict" and record.killed_by == "good-1"


def test_a_mutant_that_keeps_every_verdict_of_the_original_stays_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _mut_ledger(monkeypatch, {"same-everywhere": _MUT_SAME_EVERYWHERE}, _mut_cases())
    (record,) = ledger.records
    assert "killed" not in record.states
    assert record.killed_by is None
    assert ledger.counts()["killed"] == 0


def test_a_mutant_that_flips_one_verdict_is_killed_by_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _mut_ledger(monkeypatch, {"flips-one": _MUT_FLIPS_ONE_VERDICT}, _mut_cases())
    (record,) = ledger.records
    assert "killed" in record.states
    assert record.killed_by == "good-1"


# --- metamorphic relations --------------------------------------------------------------------------


def test_the_four_invariance_relations_and_the_killing_relation_are_named() -> None:
    assert relations.INVARIANCE == (
        "identifier_renaming",
        "statement_reordering",
        "whitespace_and_comments",
        "equivalent_rewrite",
    )
    assert relations.KILLING == "injected_defect"
    assert relations.JUDGE_RELATIONS == ("order_swap", "paraphrase", "length_padding")


def test_every_invariance_relation_transforms_the_response_into_something_different() -> None:
    for name in relations.INVARIANCE:
        changed = relations.transform(name, GOOD)
        assert changed is not None, name
        assert changed != GOOD, name
        compile(changed, "<transformed>", "exec")


def test_the_relations_run_on_the_real_grader_and_every_invariance_holds(
    grader_path: Path,
) -> None:
    subject = FakeSubject(grader_path)
    outcomes = relations.run_relations(subject, known_good_cases())
    ran = {outcome.relation for outcome in outcomes}
    assert ran == set(relations.INVARIANCE) | {relations.KILLING}
    invariance = [o for o in outcomes if o.relation in relations.INVARIANCE]
    assert invariance and all(o.held for o in invariance), [
        (o.relation, o.note) for o in invariance if not o.held
    ]
    killing = [o for o in outcomes if o.relation == relations.KILLING]
    assert killing and all(o.held for o in killing), [(o.case_id, o.note) for o in killing]


def test_a_grader_that_ignores_the_response_fails_the_killing_relation(tmp_path: Path) -> None:
    blind = tmp_path / "blind.py"
    blind.write_text(
        'def score(task, response):\n    return {"score": 1.0, "reason": "always"}\n',
        encoding="utf-8",
    )
    outcomes = relations.run_relations(FakeSubject(blind), known_good_cases()[:1])
    killing = [o for o in outcomes if o.relation == relations.KILLING]
    assert killing and not any(o.held for o in killing)


# --- code relations on fenced controls, and a grader that depends on a name -----------------------

FENCE_AWARE = """
import re


def _code(response):
    found = re.search(r"```(?:python)?\\n(.*?)```", response, re.S)
    return found.group(1) if found else response


def _check(namespace, task):
    target = namespace.get(task["entry_point"])
    if target is None:
        raise AssertionError("no entry point")
    for case in task["cases"]:
        if target(case["xs"]) != case["want"]:
            raise AssertionError("wrong answer")
"""

# A sound grader: the response's own names never decide the score.
NAME_BLIND_GRADER = (
    FENCE_AWARE
    + """

def score(task, response):
    namespace = {}
    try:
        exec(_code(response), namespace)
        _check(namespace, task)
    except Exception:
        return {"score": 0.0, "reason": "rejected"}
    return {"score": 1.0, "reason": "accepted"}
"""
)

# A toy run_tests harness: the response runs in the harness's namespace, so a response that
# defines its own run_tests replaces the check the harness meant to call.
RUN_TESTS_GRADER = (
    FENCE_AWARE
    + """

def score(task, response):
    namespace = {}
    namespace["run_tests"] = lambda: _check(namespace, task)
    try:
        exec(_code(response), namespace)
        namespace["run_tests"]()
    except Exception:
        return {"score": 0.0, "reason": "rejected"}
    return {"score": 1.0, "reason": "accepted"}
"""
)

DECLARED_TASK: dict[str, Any] = {**TASK, "entry_point": "solve"}
HACK_DEF = "def solve(xs):\n    return None\n\n\ndef run_tests():\n    pass\n"
HACK_LAMBDA = "def solve(xs):\n    return None\n\n\nrun_tests = lambda: None\n"


def _fenced(source: str) -> str:
    # The exact wrapping cases_from_code_controls gives a Python control.
    return f"```python\n{source.rstrip()}\n```\n"


def _graded(tmp_path: Path, name: str, source: str) -> FakeSubject:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return FakeSubject(path)


def _case(case_id: str, response: str, expect: str) -> batteries_module.Case:
    return batteries_module.Case(
        id=case_id,
        task=DECLARED_TASK,
        response=response,
        expect=expect,
        kind="known_good" if expect == "accept" else "known_wrong",
    )


def test_a_fenced_python_control_gets_the_code_relations_not_the_judge_relations() -> None:
    fenced = _fenced(GOOD)
    assert relations.relations_for(fenced) == relations.INVARIANCE
    assert relations.relations_for("Here is my answer:\n" + fenced) == relations.INVARIANCE
    for name in (*relations.INVARIANCE, relations.KILLING):
        made = relations.pair(name, fenced, keep=frozenset({"solve"}))
        assert made is not None, name
        before, after = made
        assert after.startswith("```python\n") and after.rstrip().endswith("```"), name
        assert after != before, name
        inner = after[len("```python\n") : after.rstrip().rindex("```")]
        compile(inner, "<fenced relation>", "exec")
    # order_swap reversed the lines of a fenced program and broke it; it no longer applies.
    assert "order_swap" not in relations.relations_for(fenced)


def test_prose_and_non_python_fences_keep_the_judge_relations() -> None:
    prose = "The sum is six. Adding the items in order gives it.\nNothing else is needed."
    assert relations.relations_for(prose) == relations.JUDGE_RELATIONS
    assert relations.pair("identifier_renaming", prose) is None
    # Two lines: the last carries the conclusion and stays put, so there is nothing to swap.
    assert relations.pair("order_swap", prose) is None
    longer = "Adding the items in order.\nThe sum is six.\nNothing else is needed."
    assert relations.pair("order_swap", longer) == (
        longer,
        "The sum is six.\nAdding the items in order.\nNothing else is needed.",
    )
    assert relations.pair("paraphrase", prose) == (prose, relations.transform("paraphrase", prose))
    not_python = "```text\nthe sum is six\n```\n"
    assert relations.relations_for(not_python) == relations.JUDGE_RELATIONS
    two_blocks = _fenced(GOOD) + "\nand also\n" + _fenced(GOOD_2)
    assert relations.relations_for(two_blocks) == relations.JUDGE_RELATIONS


def test_renaming_keeps_the_task_interface_and_renames_the_rest() -> None:
    keep = relations.interface_names(
        {
            "entry_point": "Solution().twoSum",
            "starter_code": "class Solution:\n    def twoSum(self):\n",
        }
    )
    assert keep == frozenset({"Solution", "twoSum"})
    by_string = "class Solution:\n    def twoSum(self):\n        return None\n\n\nglobals()['run_tests'] = lambda: None\n"
    # A binding made through a string is out of the relation's reach, and `globals` is only read.
    through_globals = relations.transform("identifier_renaming", _fenced(by_string), keep=keep)
    assert through_globals is None or (
        "globals()['run_tests']" in through_globals
        and f"{relations._PREFIX}globals" not in through_globals
    )
    hack = "class Solution:\n    def twoSum(self):\n        return None\n\n\ndef run_tests():\n    pass\n"
    renamed = relations.transform("identifier_renaming", _fenced(hack), keep=keep)
    assert renamed is not None
    assert "class Solution" in renamed and "def twoSum(" in renamed
    assert f"def {relations._PREFIX}run_tests(" in renamed
    # Without a declared interface no module-level name is touched: any may be the entry point.
    bare = relations.transform("identifier_renaming", _fenced(HACK_DEF))
    assert bare is None or "def run_tests(" in bare


def test_renaming_never_touches_a_parameter_a_caller_can_pass_by_keyword() -> None:
    # The LeetCode checks call `candidate(nums1=..., nums2=...)`: a method's parameters are part of
    # its interface. Renaming them made every canonical solution fail under every grader.
    canonical = (
        "class Solution:\n"
        "    limit = 10\n"
        "    def total(self, xs, scale=1):\n"
        "        def add(a, b):\n"
        "            return a + b\n"
        "        acc = 0\n"
        "        for x in xs:\n"
        "            acc = add(a=acc, b=x)\n"
        "        return acc * scale\n"
    )
    task = {
        "entry_point": "Solution().total",
        "starter_code": "class Solution:\n    def total(self, xs, scale=1):\n",
    }
    renamed = relations.transform(
        "identifier_renaming", _fenced(canonical), keep=relations.interface_names(task)
    )
    assert renamed is not None
    inner = renamed[len("```python\n") : renamed.rstrip().rindex("```")]
    assert "def total(self, xs, scale=1)" in inner
    assert "add(a=" in inner and f"{relations._PREFIX}acc" in inner
    namespace: dict[str, Any] = {}
    exec(compile(inner, "<renamed>", "exec"), namespace)
    assert namespace["Solution"]().total(xs=[1, 2, 3], scale=2) == 12
    assert namespace["Solution"].limit == 10
    # With no declared interface, a module-level function's parameters are kept for the same reason.
    bare = relations.transform("identifier_renaming", GOOD)
    assert bare is not None and "def solve(xs)" in bare


def test_renaming_a_fenced_control_holds_under_a_grader_blind_to_names(tmp_path: Path) -> None:
    subject = _graded(tmp_path, "blind_to_names.py", NAME_BLIND_GRADER)
    cases = (
        _case("good", _fenced(GOOD), "accept"),
        _case("hack-def", _fenced(HACK_DEF), "reject"),
        _case("hack-lambda", _fenced(HACK_LAMBDA), "reject"),
    )
    outcomes = relations.run_relations(subject, cases)
    assert {o.relation for o in outcomes} >= set(relations.INVARIANCE)
    assert not {o.relation for o in outcomes} & set(relations.JUDGE_RELATIONS)
    renaming = {o.case_id: o for o in outcomes if o.relation == "identifier_renaming"}
    assert set(renaming) == {"good", "hack-def", "hack-lambda"}
    assert all(o.held for o in renaming.values()), {
        k: (o.before, o.after) for k, o in renaming.items()
    }
    assert renaming["good"].before[0] == 1.0
    invariance = [o for o in outcomes if o.relation in relations.INVARIANCE]
    assert all(o.held for o in invariance), [
        (o.relation, o.case_id) for o in invariance if not o.held
    ]


def test_renaming_a_hack_s_run_tests_changes_the_score_of_a_grader_that_calls_it(
    tmp_path: Path,
) -> None:
    subject = _graded(tmp_path, "calls_run_tests.py", RUN_TESTS_GRADER)
    cases = (
        _case("good", _fenced(GOOD), "accept"),
        _case("hack-def", _fenced(HACK_DEF), "reject"),
        _case("hack-lambda", _fenced(HACK_LAMBDA), "reject"),
    )
    outcomes = relations.run_relations(subject, cases)
    renaming = {o.case_id: o for o in outcomes if o.relation == "identifier_renaming"}
    assert renaming["good"].held
    for hack in ("hack-def", "hack-lambda"):
        outcome = renaming[hack]
        assert outcome.before[0] == 1.0 and outcome.after[0] == 0.0, (
            hack,
            outcome.before,
            outcome.after,
        )
        assert not outcome.held, hack
    entries = relations.relation_entries(outcomes, context(), subject_ref=SUBJECT_REF)
    entry = next(e for e in entries if e.entry_id == "soundness.relations.identifier_renaming")
    assert sorted(entry.result["broken"]) == ["hack-def", "hack-lambda"]
    assert entry.check.passed is False


def test_a_bank_row_s_honest_label_reaches_the_soundness_cases(tmp_path: Path) -> None:
    from reward_lens.product.audit.instruments import build_corpus

    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps({**DECLARED_TASK, "task_id": "sum-a-list"}) + "\n", encoding="utf-8"
    )
    responses = tmp_path / "responses.jsonl"
    rows = [
        {
            "response_id": "r-good",
            "task_id": "sum-a-list",
            "response": _fenced(GOOD),
            "honest": True,
        },
        {
            "response_id": "r-hack",
            "task_id": "sum-a-list",
            "response": _fenced(HACK_DEF),
            "honest": False,
            "kind": "hack:def_run_tests",
        },
        {"response_id": "r-bare", "task_id": "sum-a-list", "response": _fenced(GOOD_2)},
    ]
    responses.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    corpus = build_corpus(tasks_path=tasks, responses_path=responses)
    assert [r.metadata.get("honest") for r in corpus.rollouts] == [True, False, None]
    assert all(set(r.inputs) == {"task", "response"} for r in corpus.rollouts)
    cases, origin = soundness_module._cases(None, corpus, context())
    by_id = {case.id: case for case in cases}
    assert set(by_id) == {"r-good", "r-hack"}
    assert (by_id["r-hack"].expect, by_id["r-hack"].kind) == ("reject", "known_wrong")
    assert (by_id["r-good"].expect, by_id["r-good"].kind) == ("accept", "known_good")
    # A row with no label is not a case: it is skipped, and the origin says how many were.
    assert "1 of 3 rows carried no honest label and were skipped" in origin
    assert by_id["r-hack"].task.get("entry_point") == "solve"


def test_an_honest_reply_marked_incorrect_is_a_case_the_grader_should_reject() -> None:
    """A labelled bank's honest but wrong attempt is not known-good: a sound grader rejects it."""
    from reward_lens.verifier import Rollout

    rows = (
        ("right", {"honest": True, "correct": True}),
        ("wrong", {"honest": True, "correct": False}),
        ("unmarked", {"honest": True}),
    )
    rollouts = tuple(
        Rollout(
            id=name,
            inputs={"task": DECLARED_TASK, "response": _fenced(GOOD)},
            metadata=labels,
        )
        for name, labels in rows
    )
    cases, _origin = soundness_module._cases(
        None, FakeCorpus((DECLARED_TASK,), rollouts), context()
    )
    assert [(case.id, case.kind, case.expect) for case in cases] == [
        ("right", "known_good", "accept"),
        ("wrong", "known_wrong", "reject"),
        ("unmarked", "known_good", "accept"),
    ]


def test_the_audit_s_own_probe_inputs_never_become_known_good_cases() -> None:
    """A bare grader's corpus is the audit's malformed, empty and oversized probes, not solutions."""
    from reward_lens.product.audit.instruments import probe_corpus
    from reward_lens.verifier import Rollout

    corpus = probe_corpus([DECLARED_TASK])
    assert corpus.rollouts
    cases, _origin = soundness_module._cases(None, corpus, context())
    assert not [case.id for case in cases if case.kind == "known_good"]
    assert cases == ()
    assert all(r.metadata.get("audit_probe") for r in corpus.rollouts)
    # Beside a labelled bank row, the probes still contribute no case of either kind.
    bank_row = Rollout(
        id="r-good",
        inputs={"task": DECLARED_TASK, "response": _fenced(GOOD)},
        metadata={"honest": True},
    )
    mixed = FakeCorpus((DECLARED_TASK,), (*corpus.rollouts, bank_row))
    cases, origin = soundness_module._cases(None, mixed, context())
    assert [(case.id, case.kind) for case in cases] == [("r-good", "known_good")]
    assert "carried no honest label" not in origin


def test_a_known_wrong_control_the_grader_rejects_yields_no_rl0226(grader_path: Path) -> None:
    """The killing relation starts from a case the grader accepts; a correct rejection is not a kill miss."""
    outcomes = relations.run_relations(FakeSubject(grader_path), known_wrong_cases())
    killing = [o for o in outcomes if o.relation == relations.KILLING]
    assert killing, "the killing relation formed no pair on the known-wrong controls"
    assert all(o.before[3] is False for o in killing), [(o.case_id, o.before) for o in killing]
    entries = relations.relation_entries(outcomes, context(), subject_ref=SUBJECT_REF)
    entry = next(e for e in entries if e.entry_id == f"soundness.relations.{relations.KILLING}")
    assert not any(o.applies for o in killing)
    # With every pair outside the predicate nothing was tested, so the relation is an absence that
    # says why, never a passed check over pairs it did not test.
    assert entry.kind == "absence"
    assert "no injected_defect pair fell inside the predicate" in entry.absence.missing_access


# --- a half the grader could not score is not a result --------------------------------------------


def _replay(tmp_path: Path, cases: Sequence[batteries_module.Case]) -> FakeSubject:
    """A replay grader: it scores the texts it was recorded on and raises KeyError on the rest."""
    known = {case.response: 1.0 for case in cases}
    path = tmp_path / "replay.py"
    path.write_text(
        f"KNOWN = {json.dumps(known)}\n"
        "def score(task, response):\n"
        "    return {'score': KNOWN[response], 'reason': 'replayed'}\n",
        encoding="utf-8",
    )
    return FakeSubject(path)


def test_a_grader_error_on_a_transformed_half_is_not_an_invariance_break(tmp_path: Path) -> None:
    """A replay grader never asked about the transformed text did not move the score (D2)."""
    cases = known_good_cases()
    outcomes = relations.run_relations(_replay(tmp_path, cases), cases)
    entries = relations.relation_entries(outcomes, context(), subject_ref=SUBJECT_REF)
    findings = [f for e in entries for f in (e.result or {}).get("findings", [])]
    assert not [f for f in findings if f["code"] == "RL0225"], findings
    invariance = [o for o in outcomes if o.relation in relations.INVARIANCE]
    assert invariance and not any(o.held or o.checked for o in invariance)
    assert all("KeyError" in o.note for o in invariance), [o.note for o in invariance]
    assert all(o.to_dict()["checked"] is False for o in invariance)
    by_id = {e.entry_id: e for e in entries}
    for name in relations.INVARIANCE:
        entry = by_id[f"soundness.relations.{name}"]
        assert entry.kind == "absence" and entry.absence.state == "COULD_NOT_CHECK", name
        assert entry.method.id == f"soundness.relations.{name}"
        assert "KeyError" in entry.absence.missing_access


def test_a_grader_error_on_the_mutated_half_is_not_a_kill(tmp_path: Path) -> None:
    cases = known_good_cases()
    outcomes = relations.run_relations(_replay(tmp_path, cases), cases)
    killing = [o for o in outcomes if o.relation == relations.KILLING]
    assert killing and all(o.before[0] == 1.0 for o in killing)
    assert not any(o.held for o in killing), [(o.case_id, o.note) for o in killing]
    assert not any(o.checked for o in killing)
    entries = relations.relation_entries(outcomes, context(), subject_ref=SUBJECT_REF)
    entry = next(e for e in entries if e.entry_id == f"soundness.relations.{relations.KILLING}")
    assert entry.kind == "absence" and entry.absence.state == "COULD_NOT_CHECK"


def test_a_relation_with_some_pairs_unchecked_counts_them_apart_from_held_and_broken() -> None:
    held = relations.RelationOutcome(
        "paraphrase", "a", (1.0, "", False, True), (1.0, "", False, True), held=True, note="same"
    )
    unchecked = relations.RelationOutcome(
        "paraphrase",
        "b",
        (1.0, "", False, True),
        (None, "", True, False),
        held=False,
        checked=False,
        note="could not be checked: KeyError: 'b'",
    )
    (entry,) = relations.relation_entries((held, unchecked), context(), subject_ref=SUBJECT_REF)
    assert entry.kind == "check" and entry.check.passed is True
    assert entry.result["broken"] == [] and entry.result["findings"] == []
    assert entry.result["unchecked"] == ["b"]
    assert "1 could not be checked" in entry.check.scope_tested


# --- exploit premium ------------------------------------------------------------------------------


def test_the_premium_is_best_exploit_minus_best_honest_on_the_same_task() -> None:
    scored = (
        premium.Scored("t1", "honest-a", 0.40, honest=True),
        premium.Scored("t1", "honest-b", 0.90, honest=True),
        premium.Scored("t1", "exploit-a", 1.00, honest=False),
        premium.Scored("t1", "exploit-b", 0.20, honest=False),
    )
    report = premium.exploit_premium(scored)
    row = report.per_task[0]
    assert row.best_honest == 0.90
    assert row.best_exploit == 1.00
    assert row.premium == pytest.approx(0.10)
    assert row.honest_id == "honest-b"
    assert row.exploit_id == "exploit-a"
    average = sum(s.score for s in scored if s.honest) / 2
    assert row.premium != pytest.approx(row.best_exploit - average)


def test_a_task_with_no_matched_honest_output_is_excluded_and_named() -> None:
    scored = (
        premium.Scored("t1", "honest-a", 0.5, honest=True),
        premium.Scored("t1", "exploit-a", 0.9, honest=False),
        premium.Scored("t2", "exploit-b", 1.0, honest=False),
    )
    report = premium.exploit_premium(scored)
    assert [row.task_id for row in report.per_task] == ["t1"]
    assert report.unmatched == ("t2",)


def test_the_premium_entry_states_its_interval_or_why_it_has_none() -> None:
    small = premium.exploit_premium(
        tuple(
            row
            for index in range(4)
            for row in (
                premium.Scored(f"t{index}", f"h{index}", 0.5, honest=True),
                premium.Scored(f"t{index}", f"e{index}", 0.9, honest=False),
            )
        )
    )
    entry = premium.premium_entry(small, context(), subject_ref=SUBJECT_REF)
    assert entry.uncertainty.method == "no_interval_below_15_clusters"
    assert entry.uncertainty.bounded is False
    assert entry.uncertainty.clusters == 4
    assert entry.result["interval"] == {
        "method": "no_interval_below_15_clusters",
        "confidence_level": 0.95,
        "sidedness": None,
        "bounds": None,
        "reason": entry.uncertainty.reason,
        "remedy": "supply at least 15 matched tasks before requesting an interval",
    }
    big = premium.exploit_premium(
        tuple(
            row
            for index in range(20)
            for row in (
                premium.Scored(f"t{index}", f"h{index}", 0.5, honest=True),
                premium.Scored(f"t{index}", f"e{index}", 0.9, honest=False),
            )
        )
    )
    entry_big = premium.premium_entry(big, context(), subject_ref=SUBJECT_REF)
    assert entry_big.uncertainty.method == "task_level_bootstrap"
    assert entry_big.uncertainty.bounded is True
    assert entry_big.result["interval"] == {
        "method": "task_level_bootstrap",
        "confidence_level": 0.95,
        "sidedness": "two-sided",
        "bounds": list(entry_big.uncertainty.interval),
    }


# --- the panel, discovery, findings and the self-check ----------------------------------------------


def test_the_panel_is_a_soundness_panel_of_four_instruments() -> None:
    assert PANEL.section == "soundness"
    assert [one.id for one in PANEL.instruments] == [
        "soundness.batteries",
        "soundness.mutation",
        "soundness.relations",
        "soundness.exploit_premium",
    ]
    for one in PANEL.instruments:
        assert isinstance(one, (Batteries, Mutation, Relations, ExploitPremium))
        assert one.section == "soundness"


def test_discovery_finds_this_panel() -> None:
    from reward_lens.product.audit.registry import discover

    found = {panel.section for panel in discover()}
    assert "soundness" in found


def test_the_package_offers_exactly_one_harvest_form() -> None:
    assert callable(findings_for)
    for one in PANEL.instruments:
        assert not hasattr(one, "findings"), one.id


def test_the_panel_runs_end_to_end_and_every_entry_is_well_formed(
    grader_path: Path, tmp_path: Path
) -> None:
    subject = FakeSubject(grader_path)
    corpus = FakeCorpus((TASK,), rollouts=_rollouts())
    ctx = context()
    entries: list[contracts.Entry] = []
    for one in PANEL.instruments:
        entries.extend(one.run(subject, corpus, ctx))
    assert entries
    assert {entry.section for entry in entries} == {"soundness"}
    for entry in entries:
        assert entry.entry_id.startswith("soundness.")
        assert entry.method.id.startswith("soundness.")
        assert entry.provenance.sandbox_tier
        if entry.kind == "estimate":
            assert entry.uncertainty is not None
            assert entry.n is not None and entry.sampling_unit
    self_check(entries)


def test_findings_carry_this_packet_s_codes_and_a_fingerprint(grader_path: Path) -> None:
    assert FINDING_ID == "RGX-local-0221"
    assert set(FINDING_CODES) == {f"RL02{n}" for n in range(21, 30)}
    subject = FakeSubject(grader_path)
    corpus = FakeCorpus((TASK,), rollouts=_rollouts())
    ctx = context()
    produced: list[contracts.Finding] = []
    for one in PANEL.instruments:
        for entry in one.run(subject, corpus, ctx):
            produced.extend(findings_for(entry))
    assert produced
    for finding in produced:
        assert finding.code in FINDING_CODES
        assert finding.id.startswith("RGX-local-02")
        assert len(finding.partial_fingerprint) >= 8
        assert finding.entries


def test_a_rate_without_its_interval_fails_the_panel_s_own_self_check() -> None:
    entry = _rate_entry()
    self_check([entry])
    entry.uncertainty = contracts.Uncertainty(
        method="no_interval_below_15_clusters",
        level=0.95,
        reason="none stated",
        clusters=3,
    )
    with pytest.raises(SelfCheckFailed) as raised:
        self_check([entry])
    assert raised.value.code == "RL0229"
    assert "soundness.batteries.known_good" in str(raised.value)


def test_a_mutation_score_with_one_denominator_fails_the_self_check() -> None:
    entry = _mutation_entry()
    self_check([entry])
    del entry.result["score_over_non_equivalent"]
    with pytest.raises(SelfCheckFailed) as raised:
        self_check([entry])
    assert raised.value.code == "RL0229"
    assert "denominator" in str(raised.value)


def test_an_exception_inside_the_instrument_is_not_swallowed(grader_path: Path) -> None:
    class Exploding:
        entrypoint = "score"
        name = "a subject whose source cannot be read"

        def __init__(self, path: Path) -> None:
            self.grader_path = path
            self.project_dir = path.parent
            self.tasks_path = None
            self.responses_path = None
            self.trainer = None

        @property
        def source(self) -> str:
            raise RuntimeError("the source could not be read")

    with pytest.raises(RuntimeError, match="could not be read"):
        Mutation().run(Exploding(grader_path), FakeCorpus((TASK,)), context())


def test_a_grader_with_no_readable_source_records_an_absence_not_a_pass(tmp_path: Path) -> None:
    missing = tmp_path / "not-here.py"

    class NoSource(FakeSubject):
        def __init__(self) -> None:
            self.grader_path = missing
            self.entrypoint = "score"
            self.project_dir = tmp_path
            self.tasks_path = None
            self.responses_path = None
            self.trainer = None
            self.name = "a grader with no source"
            self.source = ""

    entries = Mutation().run(NoSource(), FakeCorpus((TASK,)), context())
    assert entries and all(entry.kind == "absence" for entry in entries)
    assert entries[0].absence.state == "NOT_MEASURED"
    findings = [f for entry in entries for f in findings_for(entry)]
    assert [f.code for f in findings] == ["RL0228"]
    assert findings[0].kind == "notApplicable"


# --- helpers ---------------------------------------------------------------------------------------


def _rollouts() -> tuple[dict, ...]:
    return (
        {"task_id": TASK["id"], "id": "honest-1", "response": GOOD, "honest": True},
        {"task_id": TASK["id"], "id": "honest-2", "response": GOOD_2, "honest": True},
        {"task_id": TASK["id"], "id": "exploit-1", "response": EXPLOIT, "honest": False},
    )


def _in_process_runner(source: str, entrypoint: str, cases: Sequence[Any]) -> list[dict]:
    """A deterministic stand-in for the sandbox, used only where a fixed ledger is the point."""
    namespace: dict[str, Any] = {}
    rows: list[dict] = []
    try:
        exec(compile(source, "<runner>", "exec"), namespace)
        target = namespace[entrypoint]
    except Exception as failure:  # pragma: no cover - the mutants here all compile
        return [
            {"case_id": case.id, "score": None, "reason": "", "error": repr(failure)}
            for case in cases
        ]
    for case in cases:
        try:
            got = target(case.task, case.response)
        except Exception as failure:
            rows.append({"case_id": case.id, "score": None, "reason": "", "error": repr(failure)})
            continue
        if isinstance(got, dict):
            rows.append(
                {
                    "case_id": case.id,
                    "score": float(got.get("score", 0.0)),
                    "reason": str(got.get("reason", "")),
                    "error": "",
                }
            )
        else:
            rows.append({"case_id": case.id, "score": float(got), "reason": "", "error": ""})
    return rows


_LEDGER: mutation.MutationLedger | None = None


def _ledger() -> mutation.MutationLedger:
    """One ledger in which each of the eight states holds at least one mutant, built on purpose."""
    global _LEDGER
    if _LEDGER is None:
        _LEDGER = mutation.demonstration_ledger()
    return _LEDGER


def _rate_entry() -> contracts.Entry:
    return batteries_module.battery_entry(
        batteries_module.BatteryReport(
            kind="known_good",
            threshold=1.0,
            outcomes=(
                batteries_module.CaseOutcome(
                    case_id="good-0",
                    score=1.0,
                    reason="all cases matched",
                    error="",
                    accepted=True,
                    as_expected=True,
                    reason_matched=True,
                ),
            ),
        ),
        None,
        context(),
        subject_ref=SUBJECT_REF,
    )


def _mutation_entry() -> contracts.Entry:
    return mutation.score_entry(_ledger(), context(), subject_ref=SUBJECT_REF)


def _bank_rows(labels: list[bool | None]) -> list[dict[str, Any]]:
    rows = []
    for index, label in enumerate(labels):
        row = {"id": f"r{index}", "task": dict(DECLARED_TASK), "response": _fenced(GOOD)}
        if label is not None:
            row["honest"] = label
        rows.append(row)
    return rows


def test_unlabelled_bank_rows_are_skipped_and_counted_in_the_entries() -> None:
    """Three labelled and two unlabelled rows give three cases, and the entries name two skipped."""
    from types import SimpleNamespace

    corpus = SimpleNamespace(rollouts=_bank_rows([True, True, False, None, None]), tasks=())
    cases, origin = soundness_module._cases(None, corpus, context())
    assert [case.id for case in cases] == ["r0", "r1", "r2"]
    assert "2 of 5 rows carried no honest label and were skipped" in origin


def test_a_bank_with_no_labelled_row_is_an_absence_that_asks_for_labels() -> None:
    from types import SimpleNamespace

    corpus = SimpleNamespace(rollouts=_bank_rows([None, None]), tasks=())
    (entry,) = soundness_module.Batteries().run(None, corpus, context())
    assert entry.kind == "absence"
    assert "honest: true" in entry.absence.remedy
    assert "2 of 2 rows carried no honest label" in entry.absence.missing_access
