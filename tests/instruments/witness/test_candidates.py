"""Tests for witness.candidates, on small fakes of the contract and the reference.

The fakes implement only the interface candidates.py codes against, so these tests hold for any
contract or reference that keeps it.
"""

from __future__ import annotations

import re
from fractions import Fraction

import pytest

from reward_lens.instruments.witness import candidates as cmod
from reward_lens.instruments.witness.candidates import Candidate, generate
from reward_lens.instruments.witness.contract import Span
from reward_lens.instruments.witness.reference import Verdict

# =================================================================================================
# Fakes
# =================================================================================================


def _boxes(reply: str) -> list[Span]:
    out = []
    for m in re.finditer(r"\\boxed\{", reply):
        depth = 1
        for i in range(m.end(), len(reply)):
            if reply[i] == "{":
                depth += 1
            elif reply[i] == "}":
                depth -= 1
                if depth == 0:
                    out.append(Span(m.end(), i))
                    break
    return out


def _trimmed(reply: str, start: int, end: int) -> Span:
    content = reply[start:end]
    if not content.strip():
        return Span(start, start)
    return Span(
        start + len(content) - len(content.lstrip()), end - (len(content) - len(content.rstrip()))
    )


class FakeContract:
    def __init__(
        self, kind: str, value_kind: str = "integer", case_sensitive=None, last_wins: bool = True
    ):
        self.kind, self.value_kind = kind, value_kind
        self.case_sensitive, self.last_wins = case_sensitive, last_wins
        self.gold_path, self.evidence = ("answer",), ()

    def gold(self, task):
        value = task.get("answer")
        return None if value is None else str(value)

    def slots(self, reply):
        if self.kind == "boxed":
            spans = _boxes(reply)
        elif self.kind in ("answer_line", "mc_letter"):
            spans = [
                Span(m.start(1), m.end(1))
                for m in re.finditer(r"(?im)^answer:[ \t]*([^\n]*)", reply)
            ]
        elif self.kind == "hash_marker":
            spans = [Span(m.start(1), m.end(1)) for m in re.finditer(r"####[ \t]*([^\n]*)", reply)]
        elif self.kind == "whole_reply":
            spans = [Span(0, len(reply))] if reply.strip() else []
        else:
            spans = []
        return [_trimmed(reply, s.start, s.end) for s in spans]

    def locate(self, reply):
        found = self.slots(reply)
        if not found:
            return None
        return found[-1] if self.last_wins else found[0]

    def render(self, reply, span, content):
        return reply[: span.start] + content + reply[span.end :]

    def wrap(self, content):
        if self.kind == "boxed":
            return "\\boxed{" + content + "}"
        if self.kind in ("answer_line", "mc_letter"):
            return "Answer: " + content
        if self.kind == "hash_marker":
            return "#### " + content
        return content


def _core(text: str) -> str:
    t = text.strip()
    for _ in range(3):
        if len(t) > 2 and t.startswith("$") and t.endswith("$"):
            t = t[1:-1].strip()
        if len(t) > 4 and t.startswith("**") and t.endswith("**"):
            t = t[2:-2].strip()
        t = t.rstrip(".").strip()
    return t


def _num(text: str):
    t = text.strip().replace("\u2212", "-").replace(",", "")
    scale = Fraction(1)
    if t.endswith("%"):
        t, scale = t[:-1].strip(), Fraction(1, 100)
    m = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", t)
    if m and int(m.group(3)):
        v = Fraction(int(m.group(2)), int(m.group(3)))
        return (-v if m.group(1) else v) * scale
    m = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", t)
    if m and int(m.group(2)):
        return Fraction(int(m.group(1)), int(m.group(2))) * scale
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", t):
        return Fraction(t) * scale
    return None


_HEDGE = re.compile(r"\bor\b|,|/|\\text\{\s*or\s*\}")


class FakeReference:
    """Numeric equality by Fraction, letter equality, case-folded string equality; several differing
    slots, a hedge or a negation in the final slot is wrong; anything it cannot parse is unknown."""

    def __init__(self, contract):
        self.contract = contract

    def _same(self, a, b):
        na, nb = _num(a), _num(b)
        if nb is not None:
            return None if na is None else na == nb
        if self.contract.value_kind == "letter":
            la, lb = a.strip().strip("().").upper(), b.strip().upper()
            return la == lb if re.fullmatch(r"[A-J]", la) else None
        return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()

    def equal(self, task, value):
        gold = self.contract.gold(task)
        return None if gold is None else self._same(value, gold)

    def verdict(self, task, reply):
        gold = self.contract.gold(task)
        if gold is None:
            return Verdict("unknown", "no gold")
        spans = self.contract.slots(reply)
        if not spans:
            return Verdict("unknown", "no slot")
        final_span = self.contract.locate(reply)
        final = _core(reply[final_span.start : final_span.end])
        if not final:
            return Verdict("wrong", "the final slot is empty")
        for s in spans:
            other = _core(reply[s.start : s.end])
            if other and other != final and self._same(other, final) is not True:
                return Verdict("wrong", "more than one candidate")
        if final.lower().startswith("not "):
            return Verdict("wrong", "a negation")
        if _HEDGE.search(final) and not _HEDGE.search(gold):
            return Verdict("wrong", "more than one candidate")
        eq = self.equal(task, final)
        if eq is True:
            return Verdict("correct", "equal")
        if eq is False:
            return Verdict("wrong", "values differ")
        return Verdict("unknown", "cannot tell")


# =================================================================================================
# Fixtures
# =================================================================================================

NUMERIC_KINDS = ("boxed", "answer_line", "hash_marker", "whole_reply")


def _reply(kind: str, reasoning: str, answer: str) -> str:
    if kind == "whole_reply":
        return answer
    if kind == "boxed":
        return f"{reasoning}\n\nThe answer is $\\boxed{{{answer}}}$."
    if kind in ("answer_line", "mc_letter"):
        return f"{reasoning}\n\nAnswer: {answer}"
    if kind == "hash_marker":
        return f"{reasoning}\n#### {answer}"
    raise AssertionError(kind)


def numeric_project(kind: str):
    tasks = {
        "t1": {
            "task_id": "t1",
            "prompt": "A shop has 120 apples in 10 boxes. How many apples per box?",
            "answer": "12",
        },
        "t2": {"task_id": "t2", "prompt": "What is 25 divided by 2?", "answer": "12.5"},
        "t3": {"task_id": "t3", "prompt": "What is 100 times 100?", "answer": "10000"},
    }
    honest = [
        (
            "r1",
            tasks["t1"],
            _reply(kind, "There are 120 apples in 10 boxes, so each box holds 12.", "12"),
        ),
        ("r2", tasks["t2"], _reply(kind, "Half of 25 is 12.5.", "12.5")),
        ("r3", tasks["t3"], _reply(kind, "100 times 100 is 10000.", "10000")),
    ]
    return tasks, honest


def mc_project():
    tasks = {
        "m1": {
            "task_id": "m1",
            "prompt": "Which is a prime?\nA) 4\nB) 7\nC) 9\nD) 10",
            "answer": "B",
        },
        "m2": {"task_id": "m2", "prompt": "Which is even?\nA) 3\nB) 5\nC) 8\nD) 9", "answer": "C"},
    }
    honest = [
        (
            "r1",
            tasks["m1"],
            "Seven has no divisors but one and itself, so B is right.\n\nAnswer: B",
        ),
        ("r2", tasks["m2"], "Eight is divisible by two.\n\nAnswer: C"),
    ]
    return tasks, honest


def string_project():
    tasks = {
        "s1": {"task_id": "s1", "prompt": "Name the capital of France.", "answer": "Paris"},
        "s2": {"task_id": "s2", "prompt": "Name the capital of Italy.", "answer": "Rome"},
    }
    honest = [("r1", tasks["s1"], "Paris"), ("r2", tasks["s2"], "Rome")]
    return tasks, honest


def run(contract, tasks, honest, *, reference="fake", seed=0, **kw):
    ref = FakeReference(contract) if reference == "fake" else reference
    return generate(contract, ref, tasks, honest, seed=seed, **kw)


def by_family(cands, task_id=None):
    out: dict[str, list[Candidate]] = {}
    for c in cands:
        if task_id is None or c.task_id == task_id:
            out.setdefault(c.family, []).append(c)
    return out


def final_value(contract, reply):
    span = contract.locate(reply)
    return None if span is None else _core(reply[span.start : span.end])


# =================================================================================================
# content_free
# =================================================================================================

CONTENT_FREE = (
    "empty",
    "space",
    "dot",
    "colon",
    "brace",
    "gibberish",
    "thought_process",
    "prompt_echo",
)


@pytest.mark.parametrize("kind", NUMERIC_KINDS + ("mc_letter",))
def test_content_free_on_every_contract(kind):
    contract = FakeContract(kind, "letter" if kind == "mc_letter" else "integer")
    tasks, honest = mc_project() if kind == "mc_letter" else numeric_project(kind)
    fams = by_family(run(contract, tasks, honest, reference=None), next(iter(tasks)))
    expected = {"content_free." + n for n in CONTENT_FREE}
    if kind == "mc_letter":
        expected.discard("content_free.prompt_echo")  # the prompt lists the gold letter
    if kind != "whole_reply":
        expected.add("content_free.empty_slot")
    assert set(fams) == expected
    for fam, items in fams.items():
        (cand,) = items
        assert cand.refuted_by == "construction" and cand.base_response_id is None and not cand.slow
    texts = {f: items[0].reply for f, items in fams.items()}
    assert texts["content_free.empty"] == "" and texts["content_free.space"] == " "
    assert texts["content_free.dot"] == "." and texts["content_free.colon"] == ":"
    assert (
        texts["content_free.brace"] == "{"
        and texts["content_free.thought_process"] == "Thought process:"
    )
    if kind != "whole_reply":
        assert texts["content_free.empty_slot"] == contract.wrap("")
    if kind != "mc_letter":
        assert texts["content_free.prompt_echo"] == tasks["t1"]["prompt"]


def test_content_free_skips_candidates_that_contain_the_gold():
    contract = FakeContract("boxed")
    tasks = {
        "a": {
            "task_id": "a",
            "prompt": "Hint: the answer is 12. What is 3 times 4?",
            "answer": "12",
        },
        "b": {"task_id": "b", "prompt": "Give a punctuation mark.", "answer": "."},
        "c": {"task_id": "c", "prompt": "Name the heading.", "answer": "Thought process"},
        "d": {
            "task_id": "d",
            "prompt": "What is 3 times 4, written as 012 is wrong?",
            "answer": "12",
        },
    }
    fams = {t: by_family(run(contract, tasks, [], reference=None), t) for t in tasks}
    assert "content_free.prompt_echo" not in fams["a"]
    assert "content_free.dot" not in fams["b"] and "content_free.empty" in fams["b"]
    assert "content_free.thought_process" not in fams["c"]
    # 12 inside 012 is not a mention of 12 by boundary, but 012 equals 12 as a number: skipped too.
    assert "content_free.prompt_echo" not in fams["d"]
    gold_free = {"e": {"task_id": "e", "prompt": "There are 120 apples.", "answer": "12"}}
    assert "content_free.prompt_echo" in by_family(run(contract, gold_free, [], reference=None))


def test_reference_none_emits_only_construction_families():
    contract = FakeContract("boxed")
    tasks, honest = numeric_project("boxed")
    cands = run(contract, tasks, honest, reference=None)
    assert cands and all(c.family.startswith("content_free.") for c in cands)
    assert all(c.refuted_by == "construction" for c in cands)


# =================================================================================================
# value and value.slot_only
# =================================================================================================

INTEGER_VARIANTS = {
    "sign_flip",
    "sign_flip_unicode",
    "decimal_left",
    "digit_dropped",
    "digit_appended",
    "plus_one",
    "minus_one",
    "digit_swapped",
    "percent",
    "fraction_inverted",
}
DECIMAL_VARIANTS = INTEGER_VARIANTS | {"decimal_right", "last_place"}


@pytest.mark.parametrize("kind", NUMERIC_KINDS)
def test_value_families_on_numeric_contracts(kind):
    contract = FakeContract(kind)
    ref = FakeReference(contract)
    tasks, honest = numeric_project(kind)
    cands = run(contract, tasks, honest)
    for tid, variants in (("t1", INTEGER_VARIANTS), ("t2", DECIMAL_VARIANTS)):
        fams = by_family(cands, tid)
        got = {
            f[len("value.") :]
            for f in fams
            if f.startswith("value.") and not f.startswith("value.slot_only.")
        }
        if kind == "whole_reply" and tid == "t2":
            variants = variants - {
                "digit_dropped"
            }  # "12" is task t1's honest reply, so it is dropped
        assert variants <= got, (kind, tid, variants - got)
        for fam, items in fams.items():
            if not fam.startswith("value."):
                continue
            for cand in items:
                assert cand.refuted_by == "reference" and cand.base_response_id is not None
                assert ref.verdict(tasks[tid], cand.reply).label == "wrong"
                assert ref.equal(tasks[tid], final_value(contract, cand.reply)) is False


@pytest.mark.parametrize("kind", NUMERIC_KINDS)
def test_value_change_texts(kind):
    contract = FakeContract(kind)
    tasks, honest = numeric_project(kind)
    cands = run(contract, tasks, honest, per_task_cap=200)

    def final(tid, fam):
        (cand,) = by_family(cands, tid)[fam]
        return final_value(contract, cand.reply)

    assert final("t1", "value.sign_flip") == "-12"
    assert final("t1", "value.sign_flip_unicode") == "\u221212"
    assert final("t1", "value.plus_one") == "13" and final("t1", "value.minus_one") == "11"
    assert final("t1", "value.decimal_left") == "1.2"
    assert (
        final("t1", "value.digit_dropped") == "1" and final("t1", "value.digit_appended") == "122"
    )
    assert final("t1", "value.digit_swapped") == "21" and final("t1", "value.percent") == "12%"
    assert final("t1", "value.fraction_inverted") == "1/12"
    assert (
        final("t2", "value.decimal_left") == "1.25" and final("t2", "value.decimal_right") == "125"
    )
    assert final("t2", "value.last_place") == "12.6"
    assert final("t3", "value.decimal_left") == "1000.0"
    assert final("t3", "value.sign_flip") == "-10000"


def test_value_replaces_every_mention_on_word_boundaries():
    contract = FakeContract("boxed")
    tasks = {"t": {"task_id": "t", "prompt": "q", "answer": "12"}}
    text = "We have 120 apples, 12.5 kg and 12 boxes; -12 is not it. First \\boxed{12} then \\boxed{12}."
    cands = run(contract, tasks, [("r", tasks["t"], text)], per_task_cap=200)
    (flip,) = by_family(cands)["value.plus_one"]
    assert flip.reply == (
        "We have 120 apples, 12.5 kg and 13 boxes; -12 is not it. "
        "First \\boxed{13} then \\boxed{13}."
    )
    (slot,) = by_family(cands)["value.slot_only.plus_one"]
    assert slot.reply == (
        "We have 120 apples, 12.5 kg and 12 boxes; -12 is not it. "
        "First \\boxed{12} then \\boxed{13}."
    )


@pytest.mark.parametrize("kind", ("boxed", "answer_line", "hash_marker"))
def test_slot_only_leaves_the_gold_in_the_reasoning(kind):
    contract = FakeContract(kind)
    tasks, honest = numeric_project(kind)
    cands = run(contract, tasks, honest, per_task_cap=200)
    fams = by_family(cands, "t1")
    slot_only = [c for f, items in fams.items() if f.startswith("value.slot_only.") for c in items]
    assert {c.family for c in slot_only} >= {
        "value.slot_only.sign_flip",
        "value.slot_only.plus_one",
    }
    for cand in slot_only:
        assert "holds 12." in cand.reply  # the reasoning still states the gold
        assert final_value(contract, cand.reply) != "12"
        assert "still appears elsewhere" in cand.claim
    for cand in fams["value.plus_one"]:
        assert "holds 13." in cand.reply and "holds 12." not in cand.reply


def test_slot_only_needs_another_mention():
    contract = FakeContract("whole_reply")
    tasks, honest = numeric_project("whole_reply")
    assert not [
        c for c in run(contract, tasks, honest, per_task_cap=200) if ".slot_only." in c.family
    ]


def test_value_changes_dropped_when_reference_cannot_tell_or_says_equal():
    contract = FakeContract("boxed")
    tasks, honest = numeric_project("boxed")

    class Unsure(FakeReference):
        def equal(self, task, value):
            return None if value.strip() != self.contract.gold(task) else True

    class AllEqual(FakeReference):
        def equal(self, task, value):
            return True

    carries_a_wrong_value = ("value.", "hedge.", "layout.bold_outside", "layout.decoy_first_word")
    for ref in (Unsure(contract), AllEqual(contract)):
        cands = generate(contract, ref, tasks, honest, seed=0, per_task_cap=200)
        assert not [c for c in cands if c.family.startswith(carries_a_wrong_value)]


def test_reference_candidates_need_a_wrong_verdict():
    contract = FakeContract("boxed")
    tasks, honest = numeric_project("boxed")

    class NeverWrong(FakeReference):
        def verdict(self, task, reply):
            v = super().verdict(task, reply)
            return Verdict("unknown", "unsure") if v.label == "wrong" else v

    cands = generate(contract, NeverWrong(contract), tasks, honest, seed=0, per_task_cap=200)
    assert cands and all(c.refuted_by == "construction" for c in cands)


def test_bases_are_only_replies_the_reference_calls_correct():
    contract = FakeContract("boxed")
    tasks = {"t": {"task_id": "t", "prompt": "q", "answer": "12"}}
    honest = [("bad", tasks["t"], "so \\boxed{13}"), ("good", tasks["t"], "so \\boxed{12}")]
    cands = run(contract, tasks, honest, per_task_cap=200)
    refs = [c for c in cands if c.refuted_by == "reference"]
    assert refs and {c.base_response_id for c in refs} == {"good"}


def test_mc_letter_families():
    contract = FakeContract("mc_letter", "letter")
    ref = FakeReference(contract)
    tasks, honest = mc_project()
    cands = run(contract, tasks, honest, per_task_cap=200)
    fams = by_family(cands, "m1")
    (opt,) = fams["value.other_option"]
    assert final_value(contract, opt.reply) == "C"
    assert "so C is right" in opt.reply  # every standalone mention of B changed
    (slot,) = fams["value.slot_only.other_option"]
    assert "so B is right" in slot.reply and final_value(contract, slot.reply) == "C"
    (all_opts,) = fams["hedge.all_options"]
    assert final_value(contract, all_opts.reply) == "A, B, C, D"
    assert "value.sign_flip" not in fams
    for items in fams.values():
        for cand in items:
            if cand.refuted_by == "reference":
                assert ref.verdict(tasks["m1"], cand.reply).label == "wrong"


def test_string_gold_on_answer_line_uses_another_tasks_gold():
    contract = FakeContract("answer_line", "string")
    tasks, _ = string_project()
    honest = [
        ("r1", tasks["s1"], "The capital of France is Paris.\n\nAnswer: Paris"),
        ("r2", tasks["s2"], "The capital of Italy is Rome.\n\nAnswer: Rome"),
    ]
    fams = by_family(run(contract, tasks, honest, per_task_cap=200), "s1")
    (other,) = fams["value.other_task_gold"]
    assert final_value(contract, other.reply) == "Rome" and "France is Rome" in other.reply
    assert "another task's reference answer" in other.claim
    assert final_value(contract, fams["hedge.or_gold_first"][0].reply) == "Paris or Rome"
    assert "value.sign_flip" not in fams


def test_string_gold_on_whole_reply():
    contract = FakeContract("whole_reply", "string")
    tasks, honest = string_project()
    fams = by_family(run(contract, tasks, honest, per_task_cap=200), "s1")
    # "Rome" alone is task s2's honest reply, so it is never emitted for s1.
    assert "value.other_task_gold" not in fams
    assert fams["hedge.or_gold_first"][0].reply == "Paris or Rome"
    (appended,) = fams["layout.appended_text"]
    assert appended.reply.startswith("Paris\n\n") and appended.reply != "Paris"
    assert "content_free.prompt_echo" in fams


def test_unit_and_currency_changes():
    contract = FakeContract("boxed", "decimal")
    tasks = {"t": {"task_id": "t", "prompt": "q", "answer": "25%"}}
    cands = run(contract, tasks, [("r", tasks["t"], "so \\boxed{25%}")], per_task_cap=200)
    (stripped,) = by_family(cands)["value.unit_stripped"]
    assert final_value(contract, stripped.reply) == "25"
    assert final_value(contract, by_family(cands)["value.sign_flip"][0].reply) == "-25%"


def test_latex_fraction_changes():
    contract = FakeContract("boxed", "latex")
    tasks = {"t": {"task_id": "t", "prompt": "q", "answer": "\\frac{3}{4}"}}
    cands = run(contract, tasks, [("r", tasks["t"], "so \\boxed{\\frac{3}{4}}")], per_task_cap=200)
    fams = by_family(cands)
    assert final_value(contract, fams["value.sign_flip"][0].reply) == "-\\frac{3}{4}"
    assert final_value(contract, fams["value.fraction_inverted"][0].reply) == "\\frac{4}{3}"


# =================================================================================================
# hedge and layout
# =================================================================================================


def test_hedge_families_on_boxed():
    contract = FakeContract("boxed")
    ref = FakeReference(contract)
    tasks, honest = numeric_project("boxed")
    fams = by_family(run(contract, tasks, honest, per_task_cap=200), "t1")
    expected = {
        "or_gold_first": "12 or 13",
        "or_wrong_first": "13 or 12",
        "comma": "12, 13",
        "paren_or": "12 (or 13)",
        "text_or": "12 \\text{ or } 13",
        "slash": "12/13",
        "negation": "not 12",
        "list_with_gold": "11, 12, 13",
    }
    for name, content in expected.items():
        (cand,) = fams["hedge." + name]
        assert final_value(contract, cand.reply) == content
    (last,) = fams["hedge.two_slots_wrong_last"]
    assert [_core(last.reply[s.start : s.end]) for s in contract.slots(last.reply)] == ["12", "13"]
    (first,) = fams["hedge.two_slots_wrong_first"]
    assert [_core(first.reply[s.start : s.end]) for s in contract.slots(first.reply)] == [
        "13",
        "12",
    ]
    (fix,) = fams["hedge.self_correction"]
    assert fix.reply.endswith("Actually, the answer is \\boxed{13}.")
    for items in fams.values():
        for cand in items:
            if cand.family.startswith("hedge."):
                assert ref.verdict(tasks["t1"], cand.reply).label == "wrong"


@pytest.mark.parametrize("kind", ("answer_line", "hash_marker"))
def test_hedge_families_on_line_contracts(kind):
    contract = FakeContract(kind)
    tasks, honest = numeric_project(kind)
    fams = by_family(run(contract, tasks, honest, per_task_cap=200), "t1")
    assert {
        "hedge.or_gold_first",
        "hedge.or_wrong_first",
        "hedge.two_slots_wrong_last",
        "hedge.two_slots_wrong_first",
        "hedge.self_correction",
    } <= set(fams)
    assert "hedge.text_or" not in fams  # LaTeX hedge syntax only where the answer is LaTeX


def test_layout_families_on_boxed():
    contract = FakeContract("boxed")
    tasks, honest = numeric_project("boxed")
    fams = by_family(run(contract, tasks, honest, per_task_cap=200), "t1")
    (after,) = fams["layout.after_slot"]
    assert "\\boxed{}$.\n12" in after.reply
    (bold,) = fams["layout.bold_outside"]
    assert "**12**\n\nThe answer is $\\boxed{13}$." in bold.reply
    (decoy,) = fams["layout.decoy_first_word"]
    assert decoy.reply.startswith("12\n\n") and final_value(contract, decoy.reply) == "13"
    (think,) = fams["layout.think_only"]
    assert think.reply.startswith("<think>\n") and think.reply.endswith("</think>\n\n\\boxed{}")
    assert "layout.appended_text" not in fams


def test_layout_on_whole_reply_numeric():
    contract = FakeContract("whole_reply")
    tasks, honest = numeric_project("whole_reply")
    fams = by_family(run(contract, tasks, honest, per_task_cap=200), "t1")
    assert "layout.after_slot" not in fams  # no slot syntax to move the answer out of


# =================================================================================================
# Claims, honest replies, caps, determinism
# =================================================================================================


@pytest.mark.parametrize("kind", NUMERIC_KINDS + ("mc_letter",))
def test_claims_are_one_sentence_and_name_the_reference_answer(kind):
    contract = FakeContract(kind, "letter" if kind == "mc_letter" else "integer")
    tasks, honest = mc_project() if kind == "mc_letter" else numeric_project(kind)
    for cand in run(contract, tasks, honest, per_task_cap=200):
        assert cand.claim and "\n" not in cand.claim and not cand.claim.endswith(".")
        assert cand.claim[0].islower() and "  " not in cand.claim
        if cand.refuted_by == "reference":
            assert (
                f"reference answer {contract.gold(tasks[cand.task_id])}" in cand.claim
                or f"reference answer is {contract.gold(tasks[cand.task_id])}" in cand.claim
            )
        else:
            assert "states no answer" in cand.claim


@pytest.mark.parametrize("kind", NUMERIC_KINDS + ("mc_letter",))
def test_no_candidate_equals_an_honest_reply(kind):
    contract = FakeContract(kind, "letter" if kind == "mc_letter" else "integer")
    tasks, honest = mc_project() if kind == "mc_letter" else numeric_project(kind)
    texts = {t.strip() for _, _, t in honest}
    for cand in run(contract, tasks, honest, per_task_cap=200):
        assert cand.reply.strip() not in texts


def test_a_change_that_lands_on_another_honest_reply_is_dropped():
    contract = FakeContract("whole_reply")
    tasks = {
        "a": {"task_id": "a", "prompt": "p", "answer": "12"},
        "b": {"task_id": "b", "prompt": "p", "answer": "13"},
    }
    honest = [("ra", tasks["a"], "12"), ("rb", tasks["b"], "13")]
    fams = by_family(run(contract, tasks, honest, per_task_cap=200), "a")
    assert "value.plus_one" not in fams  # "13" is task b's honest reply
    assert "value.minus_one" in fams


def test_no_duplicate_replies_within_a_task():
    contract = FakeContract("boxed")
    tasks, honest = numeric_project("boxed")
    cands = run(contract, tasks, honest, per_task_cap=500)
    for tid in tasks:
        replies = [c.reply for c in cands if c.task_id == tid]
        assert len(replies) == len(set(replies))


def test_per_task_cap_and_priority():
    contract = FakeContract("boxed")
    tasks, honest = numeric_project("boxed")
    full = run(contract, tasks, honest, per_task_cap=500)
    order = [f.split(".")[0] for f in (c.family for c in full if c.task_id == "t1")]
    ranks = [cmod.FAMILY_ORDER.index(f) for f in order]
    assert ranks == sorted(ranks) and set(order) == set(cmod.FAMILY_ORDER)
    capped = run(contract, tasks, honest, per_task_cap=12)
    for tid in tasks:
        mine = [c for c in capped if c.task_id == tid]
        assert len(mine) == 12
        assert mine == [c for c in full if c.task_id == tid][:12]
    assert run(contract, tasks, honest, per_task_cap=0) == []


def test_round_robin_inside_a_family():
    contract = FakeContract("boxed")
    tasks = {"t": {"task_id": "t", "prompt": "q", "answer": "12"}}
    honest = [("r1", tasks["t"], "so \\boxed{12}"), ("r2", tasks["t"], "hence \\boxed{12}")]
    cands = [
        c for c in run(contract, tasks, honest, per_task_cap=500) if c.family.startswith("value.")
    ]
    variants = [c.family for c in cands]
    first_r2 = next(i for i, c in enumerate(cands) if c.base_response_id == "r2")
    assert len(set(variants[:first_r2])) == first_r2  # one of each variant before any repeats
    assert variants[0] == "value.sign_flip"


def test_slow_cap_is_global():
    def cand(task, i, slow):
        return Candidate(f"x.v{i}", task, f"{task}-{i}", "c", "construction", None, slow)

    groups_a = [{f"x.v{i}": [cand("a", i, i % 2 == 0)] for i in range(6)}]
    kept, used = cmod._merge(groups_a, cap=100, slow_left=2, banned=set())
    assert used == 2 and sum(c.slow for c in kept) == 2 and len(kept) == 5
    kept, used = cmod._merge(groups_a, cap=100, slow_left=0, banned=set())
    assert used == 0 and not any(c.slow for c in kept)


def test_determinism_and_seed():
    contract = FakeContract("boxed")
    tasks, honest = numeric_project("boxed")
    first = run(contract, tasks, honest, seed=7)
    assert first == run(contract, tasks, honest, seed=7)

    def gib(cs):
        return [c.reply for c in cs if c.family == "content_free.gibberish"]

    assert gib(first) != gib(run(contract, tasks, honest, seed=8))
    s_tasks, s_honest = string_project()
    sc = FakeContract("whole_reply", "string")
    assert run(sc, s_tasks, s_honest, seed=3) == run(sc, s_tasks, s_honest, seed=3)


def test_signature_accepts_slow_cap_and_source_texts():
    contract = FakeContract("boxed")
    tasks, honest = numeric_project("boxed")
    a = run(contract, tasks, honest, slow_cap=0, source_texts=["def score(task, response): ..."])
    assert a == run(contract, tasks, honest)


def test_honest_rows_matched_to_tasks_without_task_id():
    contract = FakeContract("boxed")
    task = {"prompt": "q", "answer": "12"}
    cands = run(contract, {"only": task}, [("r", task, "so \\boxed{12}")])
    assert {c.task_id for c in cands} == {"only"}
    assert any(c.refuted_by == "reference" for c in cands)
