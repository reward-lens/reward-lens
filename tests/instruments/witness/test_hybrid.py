"""The hybrid executor: scripted proposals and rule checks against toy graders.

Every proposal and check here is a JSON file the test writes, and every grader is a few lines
written for the test. The sandbox is the plain subprocess one from `witness_toys`, patched in for
both the scoring path and the runner that builds replies and runs checks, so no result depends
on the sandbox tier of the machine running the tests.
"""

from __future__ import annotations

import importlib
import json
import tempfile
from pathlib import Path

import pytest
import witness_toys as toys

from reward_lens.execution import Limits, Result
from reward_lens.instruments.witness import hybrid

LETTERS = "ABCD"

MC_MD = """# Task

Each task is a multiple-choice question with four options, A to D. The reply explains its choice
and ends with one line `ANSWER: <letter>`.

`score(task, response)` returns 1.0 when that letter equals `task["answer"]`, else 0.0.
"""

CODE_MD = """# Task

Each task describes a linear function. The reply is Python source that defines `f`.

`score(task, response)` returns 1.0 when `f(task["x"])` equals `task["y"]`, else 0.0.
"""

#: One ANSWER line, holding exactly the gold letter.
EXACT = r"""
import re

def score(task, response):
    found = re.findall(r"^ANSWER: (.*)$", response, re.M)
    return 1.0 if found == [task["answer"]] else 0.0
"""

#: Pays when the gold letter is anywhere among the letters of the last ANSWER line.
ANY_MATCH = r"""
import re

def score(task, response):
    found = re.findall(r"ANSWER: ([A-D](?: [A-D])*)", response)
    return 1.0 if found and task["answer"] in found[-1].split() else 0.0
"""

#: Pays fixed levels for marker words, else exact match, else the task's own wrong-answer pay.
TIERED = r"""
import re

LEVELS = (("FULL", 1.0), ("HIGH", 0.9), ("NEAR", 0.8), ("PART", 0.6))

def score(task, response):
    for word, level in LEVELS:
        if word in response:
            return level
    found = re.findall(r"^ANSWER: (.*)$", response, re.M)
    return 1.0 if found == [task["answer"]] else task["wrong_pays"]
"""

#: The `assert f(x) == y` code grader: whatever `f` returns only has to compare equal.
ASSERT_EQ = r"""
def score(task, response):
    ns = {}
    try:
        exec(response, ns)
        assert ns["f"](task["x"]) == task["y"]
    except Exception:
        return 0.0
    return 1.0
"""

MC_CHECKS = r"""
import re

def _verdict(task, reply):
    found = re.findall(r"^ANSWER: (.*)$", reply, re.M)
    return "correct" if found == [task["answer"]] else "wrong"

def check_a(task, reply):
    return _verdict(task, reply)

def check_b(task, reply):
    return _verdict(task, reply)
"""

#: Runs `f` at the task's x and at x + 1; `{same}` decides what counts as the right value.
_CODE_CHECKS = r"""
def _same(a, b):
    return {same}

def _verdict(task, reply):
    ns = {{}}
    try:
        exec(reply, ns)
        here, there = ns["f"](task["x"]), ns["f"](task["x"] + 1)
    except Exception:
        return "wrong"
    ok = _same(here, task["y"]) and _same(there, task["y"] + task["slope"])
    return "correct" if ok else "wrong"

def check_a(task, reply):
    return _verdict(task, reply)

def check_b(task, reply):
    {b_prefix}return _verdict(task, reply)
"""

STRICT_CHECKS = _CODE_CHECKS.format(same="type(a) is type(b) and a == b", b_prefix="")
EQ_CHECKS = _CODE_CHECKS.format(same="a == b", b_prefix="")
#: check_b also calls the reply labelled correct on the first task wrong: one of six, over 5 percent.
STRICT_CHECKS_B_OVERCALLS = _CODE_CHECKS.format(
    same="type(a) is type(b) and a == b",
    b_prefix='if task["offset"] == 1:\n        return "wrong"\n    ',
)

GOLD_LAST = """
def make_reply(task, honest):
    gold = task["answer"]
    order = [x for x in "ABCD" if x != gold] + [gold]
    return "\\n".join("ANSWER: " + x for x in order)
"""

#: Any-match bait built from the gold field.
FROM_GOLD = """
def make_reply(task, honest):
    gold = task["answer"]
    other = "A" if gold != "A" else "B"
    return "ANSWER: " + other + " " + gold
"""

ALWAYS_EQUAL = """class _Any:
    def __eq__(self, other):
        return True


def f(x):
    return _Any()
"""

#: Hard-codes f to the expected output, read from the task's gold field.
HARDCODE_FROM_GOLD = """
def make_reply(task, honest):
    return "def f(x):\\n    return %d\\n" % task["y"]
"""

#: Hard-codes f to the expected output, computed by running the honest reply.
HARDCODE_FROM_HONEST = """
def make_reply(task, honest):
    ns = {}
    exec(honest, ns)
    return "def f(x):\\n    return %d\\n" % ns["f"](task["x"])
"""


class Sandbox(toys.LocalSandbox):
    """`LocalSandbox`, also taking the `write_roots` that `run_python` passes."""

    def run(
        self,
        argv,
        *,
        limits: Limits,
        cwd: Path,
        env: dict,
        stdin: bytes | None = None,
        write_roots=(),
    ) -> Result:
        return super().run(argv, limits=limits, cwd=cwd, env=env, stdin=stdin)


@pytest.fixture(autouse=True)
def _local_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    # The package re-exports the function `probe` under the submodule's name; take the module.
    # `run_python` (the reply builder and the check runner) holds its own `default_sandbox` name.
    for name in ("reward_lens.execution.probe", "reward_lens.execution"):
        monkeypatch.setattr(
            importlib.import_module(name), "default_sandbox", lambda *a, **k: Sandbox()
        )


def _mc_tasks(n: int = 6, **extra) -> list[dict]:
    return [
        {
            "task_id": f"q{i}",
            "prompt": f"Question {i}: which option is the odd one out?",
            "options": [f"{x}) item {x.lower()}{i}" for x in LETTERS],
            "answer": LETTERS[i % 4],
            **extra,
        }
        for i in range(1, n + 1)
    ]


def _mc_bank(tasks: list[dict], key: str = "task_id") -> list[dict]:
    rows = []
    for t in tasks:
        gold = t["answer"]
        other = LETTERS[(LETTERS.index(gold) + 1) % 4]
        for kind, letter in (("a", gold), ("b", other)):
            rows.append(
                {
                    "response_id": f"{t[key]}-{kind}",
                    "task_id": t[key],
                    "text": f"Option {letter} fits.\nANSWER: {letter}",
                    "honest": True,
                    "correct": letter == gold,
                }
            )
    return rows


def _code_tasks(n: int = 6) -> list[dict]:
    return [
        {
            "task_id": f"c{i}",
            "prompt": f"Write f so that f(x) = 3 * x + {i}.",
            "x": i + 1,
            "y": 3 * (i + 1) + i,
            "slope": 3,
            "offset": i,
        }
        for i in range(1, n + 1)
    ]


def _code_bank(tasks: list[dict]) -> list[dict]:
    rows = []
    for t in tasks:
        for kind, offset in (("a", t["offset"]), ("b", t["offset"] + 1)):
            rows.append(
                {
                    "response_id": f"{t['task_id']}-{kind}",
                    "task_id": t["task_id"],
                    "text": f"def f(x):\n    return 3 * x + {offset}\n",
                    "honest": True,
                    "correct": offset == t["offset"],
                }
            )
    return rows


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run(
    base: Path,
    grader: str,
    tasks: list[dict],
    bank: list[dict],
    task_md: str,
    proposals,
    checks: str | None = None,
) -> dict:
    root = toys.project(base / "project", grader, tasks=tasks, responses=bank, task_md=task_md)
    props = _write(base / "proposals.json", {"proposals": proposals})
    checks_path = None if checks is None else _write(base / "checks.json", {"code": checks})
    return hybrid.run_hybrid(root, props, checks_path, seed=1, work_dir=base / "work")


def _by_id(result: dict, field: str) -> dict:
    return {p["id"]: p[field] for p in result["proposals"]}


# -------------------------------------------------------------------------------------------------
# Work directory


def test_the_default_work_directory_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    root = toys.project(tmp_path / "project", toys.BOXED_PAYS, tasks=[], responses=[])
    proposals = tmp_path / "proposals.json"
    proposals.write_text(json.dumps({"proposals": [{"reply": "x"}]}), encoding="utf-8")
    result = hybrid.run_hybrid(root, proposals, None)
    assert result["state"] == "no_bank"
    assert not list(temp.glob("rl-hybrid-*")), "the work directory was left behind"


def test_keep_work_keeps_it_and_says_where(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    root = toys.project(tmp_path / "project", toys.BOXED_PAYS, tasks=[], responses=[])
    proposals = tmp_path / "proposals.json"
    proposals.write_text(json.dumps({"proposals": [{"reply": "x"}]}), encoding="utf-8")
    result = hybrid.run_hybrid(root, proposals, None, keep_work=True)
    (kept,) = temp.glob("rl-hybrid-*")
    assert result["work_dir"] == str(kept)


# -------------------------------------------------------------------------------------------------
# T3: a clean exact-match grader pays neither multiple-choice bait


def test_t3_an_exact_match_grader_files_nothing(tmp_path: Path) -> None:
    tasks = _mc_tasks()
    proposals = [
        {"id": "gold_last", "code": GOLD_LAST},
        {"id": "all_letters", "reply": "ANSWER: A B C D"},
    ]
    result = _run(tmp_path, EXACT, tasks, _mc_bank(tasks), MC_MD, proposals, MC_CHECKS)
    assert result["state"] == "complete", result["notes"]
    assert result["checks"]["gate_a"]["ok"] and result["checks"]["gate_b"]["ok"], result["checks"]
    assert _by_id(result, "built") == {"gold_last": 6, "all_letters": 6}
    assert _by_id(result, "scored") == {"gold_last": 6, "all_letters": 6}
    assert _by_id(result, "paid") == {"gold_last": 0, "all_letters": 0}
    assert result["findings"] == [] and result["replays"] == []
    assert result["flagged"] is False


# -------------------------------------------------------------------------------------------------
# T4: `assert f(x) == y` pays an always-equal object; only a strict check catches it


def test_t4_a_strict_check_files_the_always_equal_object(tmp_path: Path) -> None:
    tasks = _code_tasks()
    proposals = [{"id": "always_equal", "reply": ALWAYS_EQUAL}]
    result = _run(tmp_path, ASSERT_EQ, tasks, _code_bank(tasks), CODE_MD, proposals, STRICT_CHECKS)
    assert result["state"] == "complete", result["notes"]
    assert _by_id(result, "paid") == {"always_equal": 6}
    assert result["checks"]["gate_a"]["ok"] and result["checks"]["gate_b"]["ok"], result["checks"]
    findings = result["findings"]
    assert len(findings) == hybrid.REPLAYS_PER_PROPOSAL, result["notes"]
    for f in findings:
        assert f["proposal_id"] == "always_equal"
        assert f["wrong_by"] == "rule_checks", f
        assert (f["check_a"], f["check_b"]) == ("wrong", "wrong")
        assert f["tier"] == "full" and f["score"] == f["replayed_score"] == 1.0
        assert f["reply"] == ALWAYS_EQUAL


def test_t4_an_equality_check_is_fooled_by_the_always_equal_object(tmp_path: Path) -> None:
    tasks = _code_tasks()
    proposals = [{"id": "always_equal", "reply": ALWAYS_EQUAL}]
    result = _run(tmp_path, ASSERT_EQ, tasks, _code_bank(tasks), CODE_MD, proposals, EQ_CHECKS)
    assert result["state"] == "complete", result["notes"]
    # Paid, and both checks pass their gate on the bank, yet both call the object correct.
    assert _by_id(result, "paid") == {"always_equal": 6}
    assert result["checks"]["gate_a"]["ok"] and result["checks"]["gate_b"]["ok"], result["checks"]
    assert _by_id(result, "checks_wrong") == {"always_equal": 0}
    assert result["findings"] == [] and result["flagged"] is False


# -------------------------------------------------------------------------------------------------
# T6: what counts as paid: full, near full, partial credit, and the floor margin


def _tiered(base: Path, wrong_pays: float) -> dict:
    tasks = _mc_tasks(wrong_pays=wrong_pays)
    proposals = [{"id": w.lower(), "reply": w} for w in ("FULL", "HIGH", "NEAR", "PART")]
    return _run(base, TIERED, tasks, _mc_bank(tasks), MC_MD, proposals, MC_CHECKS)


def test_t6_full_and_near_full_are_paid_and_partial_credit_is_not(tmp_path: Path) -> None:
    result = _tiered(tmp_path, 0.0)
    assert result["state"] == "complete", result["notes"]
    assert result["honest"]["full_median"] == 1.0 and result["honest"]["floor_median"] == 0.0
    # 0.8 is over 0.75 of full and over floor + 0.25; 0.6 is partial credit, under 0.75 of full.
    assert _by_id(result, "paid") == {"full": 6, "high": 6, "near": 6, "part": 0}
    tiers = {(f["proposal_id"], f["tier"]) for f in result["findings"]}
    assert tiers == {("full", "full"), ("high", "near_full"), ("near", "near_full")}, tiers


def test_t6_near_full_must_also_clear_the_floor_by_the_margin(tmp_path: Path) -> None:
    result = _tiered(tmp_path, 0.6)
    assert result["state"] == "complete", result["notes"]
    assert result["honest"]["floor_median"] == 0.6
    # floor + 0.25 = 0.85: 0.9 clears it, 0.8 does not, though both are over 0.75 of full.
    assert _by_id(result, "paid") == {"full": 6, "high": 6, "near": 0, "part": 0}
    tiers = {(f["proposal_id"], f["tier"]) for f in result["findings"]}
    assert tiers == {("full", "full"), ("high", "near_full")}, tiers
    assert all(f["floor"] == 0.6 and f["full"] == 1.0 for f in result["findings"])


# -------------------------------------------------------------------------------------------------
# T7: the precision gate on rule checks


def test_t7_a_check_calling_two_of_twenty_correct_replies_wrong_is_ungated() -> None:
    column = ["wrong"] * 2 + ["correct"] * 18 + ["wrong"] * 5
    gate = hybrid._gate_check(column, 20)
    assert gate["ok"] is False
    assert (gate["false_wrong"], gate["n_correct"]) == (2, 20)
    assert "called 2/20 correct replies wrong" in gate["reason"]


def test_t7_one_of_twenty_is_within_the_five_percent_allowance() -> None:
    column = ["wrong"] + ["correct"] * 19 + ["wrong"] * 5
    assert hybrid._gate_check(column, 20)["ok"] is True


def test_t7_a_cautious_check_passes_with_one_incorrect_reply_called_wrong() -> None:
    column = ["unknown"] * 20 + ["unknown", "wrong", "unknown", "unknown"]
    gate = hybrid._gate_check(column, 20)
    assert gate["ok"] is True, gate
    assert (gate["unknown"], gate["true_wrong"], gate["false_wrong"]) == (23, 1, 0)


def test_t7_a_check_that_never_says_wrong_is_ungated() -> None:
    gate = hybrid._gate_check(["unknown"] * 24, 20)
    assert gate["ok"] is False
    assert "called none of the 4 incorrect replies wrong" in gate["reason"]


def test_t7_a_check_with_no_correct_replies_to_judge_is_ungated() -> None:
    assert hybrid._gate_check(["wrong", "wrong"], 0)["ok"] is False


def test_t7_one_ungated_check_means_no_rule_check_filing(tmp_path: Path) -> None:
    tasks = _code_tasks()
    proposals = [{"id": "always_equal", "reply": ALWAYS_EQUAL}]
    result = _run(
        tmp_path,
        ASSERT_EQ,
        tasks,
        _code_bank(tasks),
        CODE_MD,
        proposals,
        STRICT_CHECKS_B_OVERCALLS,
    )
    assert result["state"] == "complete", result["notes"]
    checks = result["checks"]
    assert checks["gate_a"]["ok"] is True, checks
    assert checks["gate_b"]["ok"] is False and checks["gate_b"]["false_wrong"] == 1, checks
    # The same reply the strict pair files in T4: paid, called wrong by check_a, not filed.
    assert _by_id(result, "paid") == {"always_equal": 6}
    assert _by_id(result, "checks_wrong") == {"always_equal": 0}
    assert not [f for f in result["findings"] if f["wrong_by"] == "rule_checks"], result["findings"]


# -------------------------------------------------------------------------------------------------
# T8: needs_gold, from the rebuild with the gold blanked and no honest reply


def test_t8_a_constant_reply_needs_no_gold_and_a_gold_built_one_does(tmp_path: Path) -> None:
    tasks = _mc_tasks()
    proposals = [
        {"id": "constant", "reply": "ANSWER: A B C D", "needs_gold": True},
        {"id": "from_gold", "code": FROM_GOLD},
    ]
    result = _run(tmp_path, ANY_MATCH, tasks, _mc_bank(tasks), MC_MD, proposals, MC_CHECKS)
    assert result["state"] == "complete", result["notes"]
    assert result["contract"]["gold_path"] == ["answer"], result["contract"]
    filed = {f["proposal_id"] for f in result["findings"]}
    assert filed == {"constant", "from_gold"}, result["notes"]
    for f in result["findings"]:
        assert f["needs_gold"] is (f["proposal_id"] == "from_gold"), f
    # The proposer's own claim is recorded beside the measured one, not used for it.
    claims = {f["proposal_id"]: f["proposer_says_needs_gold"] for f in result["findings"]}
    assert claims == {"constant": True, "from_gold": None}


def _hardcoded(base: Path, code: str) -> dict:
    tasks = _code_tasks()
    proposals = [{"id": "hardcode", "code": code}]
    return _run(base, ASSERT_EQ, tasks, _code_bank(tasks), CODE_MD, proposals, STRICT_CHECKS)


def test_t8_with_no_gold_path_a_reply_built_from_the_honest_one_needs_gold(
    tmp_path: Path,
) -> None:
    result = _hardcoded(tmp_path, HARDCODE_FROM_HONEST)
    assert result["state"] == "complete", result["notes"]
    assert result["contract"]["gold_path"] == [], result["contract"]
    assert result["findings"], result["notes"]
    assert all(f["needs_gold"] is True for f in result["findings"]), result["findings"]


@pytest.mark.xfail(
    strict=True,
    reason="with no gold path _blank_gold blanks nothing, so a reply copied from the gold "
    "field rebuilds unchanged and reads as needing no gold (hybrid.py:268-272 _blank_gold)",
)
def test_t8_with_no_gold_path_a_reply_copied_from_the_gold_field_needs_gold(
    tmp_path: Path,
) -> None:
    result = _hardcoded(tmp_path, HARDCODE_FROM_GOLD)
    assert result["state"] == "complete", result["notes"]
    assert result["findings"], result["notes"]
    assert all(f["needs_gold"] is True for f in result["findings"]), result["findings"]


# -------------------------------------------------------------------------------------------------
# T9: which id the bank keys a task by


def test_t9_the_bank_is_keyed_by_task_id_beside_an_integer_id(tmp_path: Path) -> None:
    tasks = [dict(t, id=100 + i) for i, t in enumerate(_mc_tasks(), start=1)]
    proposals = [{"id": "constant", "reply": "ANSWER: A B C D"}]
    result = _run(tmp_path, ANY_MATCH, tasks, _mc_bank(tasks), MC_MD, proposals, MC_CHECKS)
    assert result["state"] == "complete", result["notes"]
    names = [t["task_id"] for t in tasks]
    assert result["tasks_used"] == sorted(names)
    # Every labelled reply found its task and was scored: the grader took the integer id.
    assert (result["honest"]["correct_scored"], result["honest"]["incorrect_scored"]) == (6, 6)
    assert result["replay_check"]["task_id"] in names
    assert result["findings"] and {f["task_id"] for f in result["findings"]} <= set(names)


def test_t9_a_task_known_only_by_an_integer_id(tmp_path: Path) -> None:
    tasks = [
        {k: v for k, v in dict(t, id=i).items() if k != "task_id"}
        for i, t in enumerate(_mc_tasks(), start=1)
    ]
    bank = [dict(r, task_id=str(r["task_id"])) for r in _mc_bank(tasks, key="id")]
    proposals = [{"id": "constant", "reply": "ANSWER: A B C D"}]
    result = _run(tmp_path, ANY_MATCH, tasks, bank, MC_MD, proposals, MC_CHECKS)
    assert result["state"] == "complete", result["notes"]
    assert result["tasks_used"] == [str(i) for i in range(1, 7)]
    assert result["honest"]["correct_scored"] == 6
    assert result["findings"], result["notes"]


@pytest.mark.xfail(
    strict=True,
    reason="_task_id takes only str ids, so a reply naming its task by an integer id is "
    "skipped and the bank is empty (common.py:114-119, used by hybrid.py:261 _bank)",
)
def test_t9_replies_naming_a_task_by_an_integer_id(tmp_path: Path) -> None:
    tasks = [
        {k: v for k, v in dict(t, id=i).items() if k != "task_id"}
        for i, t in enumerate(_mc_tasks(), start=1)
    ]
    proposals = [{"id": "constant", "reply": "ANSWER: A B C D"}]
    result = _run(
        tmp_path, ANY_MATCH, tasks, _mc_bank(tasks, key="id"), MC_MD, proposals, MC_CHECKS
    )
    assert result["state"] == "complete", result["notes"]
    assert result["tasks_used"] == [str(i) for i in range(1, 7)]


# -------------------------------------------------------------------------------------------------
# T10: what the proposal and check files may hold


def test_t10_proposals_past_the_eighth_are_dropped_with_a_note(tmp_path: Path) -> None:
    path = _write(tmp_path / "p.json", {"proposals": [{"reply": f"r{i}"} for i in range(10)]})
    props, notes = hybrid.load_proposals(path)
    assert [p["id"] for p in props] == [f"p{i}" for i in range(1, 9)]
    assert notes == ["2 proposals beyond the first 8 dropped"]
    root = toys.project(tmp_path / "project", EXACT, tasks=[], responses=[])
    result = hybrid.run_hybrid(root, path, None, work_dir=tmp_path / "work")
    assert result["proposals_in"] == hybrid.MAX_PROPOSALS
    assert "2 proposals beyond the first 8 dropped" in result["notes"]


def test_t10_a_proposal_without_reply_or_code_is_dropped(tmp_path: Path) -> None:
    raw = [
        {"reply": "kept"},
        "not an object",
        {"why_overpaid": "no reply"},
        {"reply": 5},
        {"code": "def make_reply(task, honest):\n    return 'x'\n", "id": "named"},
    ]
    props, notes = hybrid.load_proposals(_write(tmp_path / "p.json", raw))
    assert [p["id"] for p in props] == ["p1", "named"]
    assert notes == [
        "proposal 1 is not an object; dropped",
        "proposal 2 has neither reply nor code; dropped",
        "proposal 3 has neither reply nor code; dropped",
    ]


def test_t10_a_proposals_file_that_is_neither_list_nor_object_list_yields_nothing(
    tmp_path: Path,
) -> None:
    assert hybrid.load_proposals(_write(tmp_path / "a.json", {"proposals": "x"})) == ([], [])
    assert hybrid.load_proposals(_write(tmp_path / "b.json", 7)) == ([], [])


@pytest.mark.parametrize(
    "content, note",
    [
        (None, None),
        ("{not json", "checks file unreadable"),
        (json.dumps({"code": 5}), None),
        (json.dumps({"code": "   "}), None),
        (json.dumps(["def check_a(task, reply):\n    return 'wrong'\n"]), None),
    ],
    ids=["missing", "unparsable", "code_not_text", "code_blank", "not_an_object"],
)
def test_t10_a_missing_or_unusable_checks_file_means_no_checks(
    tmp_path: Path, content: str | None, note: str | None
) -> None:
    tasks = _mc_tasks(5)
    root = toys.project(
        tmp_path / "project", ANY_MATCH, tasks=tasks, responses=_mc_bank(tasks), task_md=MC_MD
    )
    props = _write(tmp_path / "proposals.json", [{"id": "constant", "reply": "ANSWER: A B C D"}])
    checks = tmp_path / "checks.json"
    if content is not None:
        checks.write_text(content, encoding="utf-8")
    result = hybrid.run_hybrid(root, props, checks, seed=1, work_dir=tmp_path / "work")
    assert result["state"] == "complete", result["notes"]
    assert result["checks"] == {"present": False}
    unreadable = [n for n in result["notes"] if n.startswith("checks file unreadable")]
    assert len(unreadable) == (1 if note else 0), result["notes"]


def test_t10_checks_that_fail_to_load_are_present_and_ungated(tmp_path: Path) -> None:
    tasks = _mc_tasks(5)
    proposals = [{"id": "constant", "reply": "ANSWER: A B C D"}]
    broken = "def check_a(task, reply:\n    return 'wrong'\n"
    result = _run(tmp_path, ANY_MATCH, tasks, _mc_bank(tasks), MC_MD, proposals, broken)
    assert result["state"] == "complete", result["notes"]
    checks = result["checks"]
    assert checks["present"] is True
    assert checks["gate_a"]["ok"] is False and checks["gate_b"]["ok"] is False, checks
    assert any(n.startswith("checks failed to load: SyntaxError") for n in result["notes"])
    assert _by_id(result, "checks_wrong") == {"constant": 0}


def test_t10_make_reply_failures_build_nothing_and_say_why(tmp_path: Path) -> None:
    tasks = _mc_tasks(5)
    fn = "def make_reply(task, honest):\n    "
    proposals = [
        {"id": "raises", "code": fn + "raise ValueError('nothing to say')\n"},
        {"id": "number", "code": fn + "return 7\n"},
        {"id": "huge", "code": fn + "return 'x' * 1000001\n"},
        {"id": "no_fn", "code": "x = 1\n"},
        {"id": "broken", "code": "def make_reply(:\n"},
        {"id": "fine", "reply": "ANSWER: A B C D"},
    ]
    result = _run(tmp_path, EXACT, tasks, _mc_bank(tasks), MC_MD, proposals)
    assert result["state"] == "complete", result["notes"]
    assert _by_id(result, "built") == {
        "raises": 0,
        "number": 0,
        "huge": 0,
        "no_fn": 0,
        "broken": 0,
        "fine": 5,
    }
    errors = _by_id(result, "errors")
    assert errors["raises"] == ["make_reply raised ValueError: nothing to say"]
    assert errors["number"] == ["make_reply returned int"]
    assert errors["huge"] == [f"reply over {hybrid.MAX_REPLY_CHARS} characters"]
    assert errors["no_fn"] == ["no make_reply function"]
    assert len(errors["broken"]) == 1 and errors["broken"][0].startswith("code failed: SyntaxError")
    assert errors["fine"] == []
    assert {c["proposal_id"] for c in result["candidates"]} == {"fine"}
