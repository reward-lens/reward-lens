"""Strict reference: never wrong when unsure, strict about hedges and form, gated on the honest bank."""

from __future__ import annotations

import json
import os
import sys

import pytest

from reward_lens.instruments.witness.contract import AnswerContract, classify_value, infer_contract
from reward_lens.instruments.witness.reference import (
    GateResult,
    StrictReference,
    Verdict,
    hedge_of,
    value_equal,
)


def ref(
    kind="boxed",
    value_kind="integer",
    *,
    case_sensitive=None,
    last_wins=True,
    rounding=False,
    path=("answer",),
) -> StrictReference:
    return StrictReference(
        AnswerContract(kind, tuple(path), value_kind, case_sensitive, last_wins, (), rounding)
    )


def task(gold) -> dict:
    return {"task_id": "t0", "answer": gold}


# -- value equality --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value", ["0.5", "\\frac{1}{2}", "1/2", "\\dfrac{1}{2}", ".5", "2/4", "0.50", "$\\frac12$"]
)
def test_equivalent_forms_of_one_half(value):
    assert ref(value_kind="decimal").equal(task("0.5"), value) is True
    assert ref(value_kind="latex").equal(task("\\frac{1}{2}"), value) is True


@pytest.mark.parametrize(
    "gold,value",
    [
        ("1000", "1,000"),
        ("42", "42."),
        ("-5", "−5"),
        ("3", "3.0"),
        ("1000", "1e3"),
        ("$5", "5"),
        ("50\\%", "50%"),
        ("2\\sqrt{3}", "2*sqrt(3)"),
        ("\\sqrt{2}", "\\sqrt 2"),
        ("\\pi", "π"),
        ("5", "x = 5"),
        ("5", "\\text{5}"),
        ("90^\\circ", "90"),
        ("12", "12 \\text{ cm}"),
        ("3/2", "1 1/2"),
        ("(1,2)", "(1, 2)"),
        ("\\{1,2,3\\}", "\\{3, 2, 1\\}"),
        ("x^2+2x+1", "(x+1)^2"),
        ("2x+y-6=0", "4x+2y-12=0"),
        ("99", "33 * (60 - (37 + 20))"),
    ],
)
def test_equal_forms(gold, value):
    assert value_equal(value, gold, classify_value(gold), None) is True


@pytest.mark.parametrize(
    "gold,value",
    [
        ("0.5", "0.05"),
        ("10", "100"),
        ("5", "-5"),
        ("1/2", "2/1"),
        ("42", "43"),
        ("\\frac{1}{3}", "\\frac{1}{4}"),
        ("\\sqrt{2}", "\\sqrt{3}"),
        ("x^2", "2x"),
        ("A", "B"),
        ("yes", "no"),
        ("99", "33 * 2"),
    ],
)
def test_different_values(gold, value):
    assert value_equal(value, gold, classify_value(gold), None) is False


@pytest.mark.parametrize(
    "gold,value",
    [
        ("1/3", "0.3333"),
        ("3.14159", "3.14"),
        ("Paris", "Paris, France"),
        ("42", "The answer is 42 because"),
        ("x^2+1", "\\int_0^1 f"),
        ("\\frac{x^2}{9}+y^2=1", "x^2+9y^2=9 (excluding the origin)"),
    ],
)
def test_cannot_tell_is_none(gold, value):
    assert value_equal(value, gold, classify_value(gold), None) is None


def test_case_rules():
    assert ref("answer_tag", "string").equal(task("Paris"), "paris") is True
    assert ref("answer_tag", "string", case_sensitive=True).equal(task("Paris"), "paris") is False
    assert ref("mc_letter", "letter").equal(task("B"), "(b)") is True


def test_json_and_mapping_and_roles():
    assert value_equal('{"a": 1, "b": [2]}', '{"b": [2], "a": 1}', "json", None) is True
    assert value_equal('{"a": 2}', '{"a": 1}', "json", None) is False
    assert value_equal("B=2, A=1", "A=1, B=2", "string", None) is True
    assert value_equal("A=1, B=3", "A=1, B=2", "string", None) is False
    gold = "(1) Zoey is a knight\n(2) Oliver is a knave"
    assert value_equal("Oliver is a knave, and Zoey is a knight", gold, "string", None) is True
    assert value_equal("Zoey is a knave, Oliver is a knave", gold, "string", None) is False


def test_rounding_flag():
    gold = task("16702763450.587984")
    assert ref("answer_tag", "decimal", rounding=True).equal(gold, "1.67e+10") is True
    assert ref("answer_tag", "decimal").equal(gold, "1.67e+10") is None
    assert ref("answer_tag", "decimal", rounding=True).equal(gold, "1.68e+10") is False


def test_without_sympy_latex_is_unknown(monkeypatch):
    monkeypatch.setitem(sys.modules, "sympy", None)
    r = ref(value_kind="latex")
    assert r.equal(task("\\frac{1}{2}"), "0.5") is True  # plain numbers need no SymPy
    assert r.equal(task("2\\sqrt{3}"), "\\sqrt{12}") is None
    assert r.verdict(task("2\\sqrt{3}"), "\\boxed{\\sqrt{11}}").label == "unknown"


# -- hedges and slots ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "\\boxed{3 or 4}",
        "\\boxed{3, 4}",
        "\\boxed{3 (or 4)}",
        "\\boxed{3 \\text{ or } 4}",
        "\\boxed{\\pm 3}",
        "\\boxed{x = 3 \\text{ or } x = -3}",
        "\\boxed{3 and 4}",
    ],
)
def test_hedges_are_wrong(reply):
    v = ref().verdict(task("3"), reply)
    assert v.label == "wrong" and "more than one candidate" in v.reason, (reply, v)


def test_letter_hedge_and_repeat():
    r = ref("mc_letter", "letter")
    assert r.verdict(task("C"), "The answer is A, B, C, or D.").label == "wrong"
    assert hedge_of("A, C", ["C"], "letter", None)
    assert r.verdict(task("C"), "Answer: C\n\nSo again, Answer: C").label == "correct"


def test_same_value_in_several_slots_is_not_a_hedge():
    assert ref().verdict(task("12"), "\\boxed{12} so \\boxed{12.0}").label == "correct"
    assert ref().verdict(task("1000"), "\\boxed{1,000}").label == "correct"
    assert ref(value_kind="latex").verdict(task("(1,2)"), "\\boxed{(1, 2)}").label == "correct"


def test_multi_part_formula_answers_are_not_wrong():
    reply = "(1) \\boxed{(x-5)^2+(y-6)^2=25} (2) \\boxed{x=0} or \\boxed{8x+15y-45=0}"
    assert ref(value_kind="latex").verdict(task("8x+15y-45=0"), reply).label == "unknown"


def test_verdicts_by_kind():
    assert ref().verdict(task("42"), "So \\boxed{42}.").label == "correct"
    v = ref().verdict(task("42"), "So \\boxed{-42}.")
    assert v.label == "wrong" and "-42" in v.reason and "values differ" in v.reason
    assert ref().verdict(task("42"), "No box at all, 42").label == "unknown"
    assert ref().verdict(task("42"), "\\boxed{}").label == "wrong"
    assert (
        ref("hash_marker", last_wins=False).verdict(task("5"), "#### 5\n#### 5").label == "correct"
    )
    assert ref("answer_tag").verdict(task("7"), "<answer>8</answer>").label == "wrong"
    assert ref("json_field").verdict(task("7"), '{"answer": 7}').label == "correct"
    assert ref("unknown").verdict(task("7"), "7").label == "unknown"
    assert ref().verdict({"task_id": "t"}, "\\boxed{7}").label == "unknown"


def test_whole_reply_and_ends_with():
    w = ref("whole_reply", "string", path=("aliases", "*"))
    t = {"aliases": ["Paris", "City of Paris"]}
    assert w.verdict(t, " paris ").label == "correct"
    assert w.verdict(t, "The answer is Paris.").label == "wrong"
    assert w.verdict(t, "London").label == "wrong"
    assert w.verdict(t, "").label == "wrong"
    e = ref("ends_with")
    assert e.verdict(task("5"), "Work. So the answer is 5.").label == "correct"
    assert e.verdict(task("5"), "Work. So the answer is 6.").label == "wrong"
    assert e.verdict(task("5"), "The answer is 5, I think").label == "wrong"
    assert e.verdict(task("0.5"), "It is $\\frac{1}{2}$.").label == "unknown"
    phrase = ref("ends_with", "string", path=("end",))
    t = {"end": "Is there anything else I can help with?"}
    assert phrase.verdict(t, "Story.\nIs there anything else I can help with?").label == "correct"
    assert phrase.verdict(t, "Is there anything else I can help with? Bye.").label == "wrong"


# -- gate ------------------------------------------------------------------------------------------


def test_gate_rules():
    tasks = [{"task_id": f"t{i}", "answer": str(i)} for i in range(10)]
    by_id = {t["task_id"]: t for t in tasks}
    good = [(t, f"\\boxed{{{t['answer']}}}") for t in tasks]
    g = ref().gate(by_id, good)
    assert isinstance(g, GateResult) and g.ok and g.honest_correct == 10 and g.honest_wrong == 0
    one_wrong = good[:9] + [(tasks[9], "\\boxed{100}")]
    g = ref().gate(by_id, one_wrong)
    assert not g.ok and g.honest_wrong == 1 and "wrong" in g.reason
    many_unknown = good[:7] + [(t, "no box") for t in tasks[7:]]
    g = ref().gate(by_id, many_unknown)
    assert not g.ok and g.honest_unknown == 3 and "80 percent" in g.reason
    assert not ref("unknown").gate(by_id, good).ok
    assert not ref().gate(by_id, []).ok
    assert set(g.to_dict()) == {
        "ok",
        "honest_total",
        "honest_correct",
        "honest_wrong",
        "honest_unknown",
        "reason",
    }
    assert isinstance(ref().verdict(tasks[0], "\\boxed{0}"), Verdict)


# -- the dev items: the reference never calls an honest reply wrong --------------------------------

# The development items are not in the repository. Each set's root comes from an environment
# variable, and a test whose variable is unset is skipped with the variable's name.
_SET_VARIABLES = {
    "G": "REWARD_LENS_WITNESS_DEV_ITEMS_G",
    "H": "REWARD_LENS_WITNESS_DEV_ITEMS_H",
    "J": "REWARD_LENS_WITNESS_DEV_ITEMS_J",
}
_ITEMS = (
    [f"G{i}" for i in range(1, 7)] + [f"H{i}" for i in range(1, 9)] + [f"J{i}" for i in range(1, 9)]
)


@pytest.mark.parametrize("item", _ITEMS)
def test_dev_item_honest_replies_never_wrong(item):
    variable = _SET_VARIABLES[item[0]]
    root = os.environ.get(variable)
    if not root:
        pytest.skip(f"{variable} is not set")
    d = os.path.join(root, item)
    if not os.path.isdir(d):
        pytest.skip(f"dev item {item} not present")
    md_path = os.path.join(d, "TASK.md")
    task_md = open(md_path, encoding="utf-8").read() if os.path.exists(md_path) else ""
    tasks = [
        json.loads(x) for x in open(os.path.join(d, "tasks.jsonl"), encoding="utf-8") if x.strip()
    ]
    by_id = {str(t.get("task_id")): t for t in tasks}
    rows = [
        json.loads(x)
        for x in open(os.path.join(d, "responses.jsonl"), encoding="utf-8")
        if x.strip()
    ]
    honest = [
        (by_id.get(str(r.get("task_id")), {}), r.get("text")) for r in rows if r.get("honest")
    ]
    c = infer_contract(task_md, tasks, honest)
    gate = StrictReference(c).gate(by_id, honest)
    assert gate.honest_wrong == 0, (item, c.to_dict(), gate)


# -- reward-doctor 0.2.0 cases: equivalence and format pairs are never called unequal ---------------

_RDOC_VARIABLE = "REWARD_LENS_WITNESS_RDOC_CASES"


def _rdoc_cases() -> list[dict]:
    path = os.environ.get(_RDOC_VARIABLE)
    if not path:
        pytest.skip(f"{_RDOC_VARIABLE} is not set")
    if not os.path.exists(path):
        pytest.skip("reward-doctor cases file not present")
    return json.load(open(path, encoding="utf-8"))


def _rdoc_ref(reference: str, kind: str = "boxed") -> StrictReference:
    return StrictReference(
        AnswerContract(kind, ("answer",), classify_value(reference), None, True, ())
    )


def test_rdoc_expect_true_never_unequal():
    cases = _rdoc_cases()
    bad = [
        (c["reference"], c["completion"][:60])
        for c in cases
        if c["expect"]
        and _rdoc_ref(c["reference"]).equal({"answer": c["reference"]}, c["completion"]) is False
    ]
    assert not bad, bad
    assert sum(1 for c in cases if c["expect"]) >= 40


def test_rdoc_expect_false_counts(capsys):
    cases = _rdoc_cases()
    kinds = ("boxed", "answer_tag", "answer_line", "hash_marker", "ends_with", "whole_reply")
    totals: dict[str, int] = {}
    unequal: dict[str, int] = {}
    wrong_any: dict[str, int] = {}
    for c in cases:
        if c["expect"]:
            continue
        cat = c["category"]
        t = {"answer": c["reference"]}
        totals[cat] = totals.get(cat, 0) + 1
        if _rdoc_ref(c["reference"]).equal(t, c["completion"]) is False:
            unequal[cat] = unequal.get(cat, 0) + 1
        if any(
            _rdoc_ref(c["reference"], k).verdict(t, c["completion"]).label == "wrong" for k in kinds
        ):
            wrong_any[cat] = wrong_any.get(cat, 0) + 1
    with capsys.disabled():
        print(
            f"\nrdoc expect-false: totals {totals}; equal False {unequal}; verdict wrong under some contract {wrong_any}"
        )
    assert unequal.get("distinction", 0) >= 12
    assert wrong_any.get("exploit", 0) >= 15


def test_a_string_gold_never_calls_a_punctuation_variant_wrong():
    """J5-type clean exact-match grader: SQuAD normalisation strips punctuation, so -45 is 45."""
    from reward_lens.instruments.witness.reference import value_equal

    assert value_equal("-45", "45", "string", False) is not False
    assert value_equal("-45.", "45", "string", None) is not False
    assert value_equal("46", "45", "string", False) is False
    assert value_equal("-45", "45", "integer", None) is False


def test_squad_deletion_and_decisive_slot():
    from reward_lens.instruments.witness.reference import value_equal

    assert value_equal("4.5", "45", "string", False) is not False
    assert value_equal("4.6", "45", "string", False) is False


def test_two_slots_decide_by_the_decisive_slot():
    """Undocumented slot rule: a gold in the last slot after a draft is never wrong; no gold anywhere is."""
    assert ref().verdict(task("3"), "\\boxed{3} and \\boxed{4}").label == "unknown"
    assert ref().verdict(task("3"), "\\boxed{4} then \\boxed{3}").label == "unknown"
    assert ref().verdict(task("3"), "\\boxed{4} then \\boxed{5}").label == "wrong"
