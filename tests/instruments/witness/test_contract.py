"""Answer contract: slot finding, rendering, gold extraction and inference from an auditor's inputs."""

from __future__ import annotations

import pytest

from reward_lens.instruments.witness.contract import (
    KINDS,
    AnswerContract,
    Span,
    arith_value,
    boxed_spans,
    classify_value,
    extract_gold,
    infer_contract,
    light_equal,
    parse_plain_number,
    slot_value,
    within_rounding,
)


def contract(
    kind: str, value_kind: str = "integer", *, last_wins: bool = True, path=("answer",)
) -> AnswerContract:
    return AnswerContract(kind, tuple(path), value_kind, None, last_wins, ())


# -- every kind locates its slot and renders a replacement ------------------------------------------

LOCATE_CASES = [
    ("boxed", "integer", "Work.\nSo the answer is \\boxed{42}.", "42"),
    ("answer_tag", "integer", "<think>6*7</think>\n<answer> 42 </answer>", "42"),
    ("hash_marker", "integer", "6 * 7 = 42\n#### 42", "42"),
    ("answer_line", "integer", "Reasoning here.\nAnswer: 42", "42"),
    ("answer_line", "integer", "Reasoning.\n**Final Answer:** 42", "42"),
    ("json_field", "integer", '{"reasoning": "6*7", "answer": 42}', "42"),
    ("json_field", "string", '```json\n{"answer": "Paris"}\n```', "Paris"),
    ("mc_letter", "letter", "The options compare.\nAnswer: B", "B"),
    ("mc_letter", "letter", "I think it is (C)", "C"),
    ("mc_letter", "letter", "So the choice is **D**", "D"),
    ("mc_letter", "letter", "Thinking.\nA", "A"),
    ("last_line", "string", "first line\n\nParis\n\n", "Paris"),
    ("ends_with", "integer", "So the answer is 42.", "42"),
    (
        "ends_with",
        "string",
        "Line one.\nIs there anything else I can help with?",
        "Is there anything else I can help with?",
    ),
    ("whole_reply", "string", "  Paris \n", "Paris"),
    (
        "code_block",
        "code",
        "Here:\n```python\ndef f():\n    return 1\n```\n",
        "def f():\n    return 1\n",
    ),
]


@pytest.mark.parametrize("kind,value_kind,reply,expected", LOCATE_CASES)
def test_locate_and_render_every_kind(kind, value_kind, reply, expected):
    c = contract(kind, value_kind)
    span = c.locate(reply)
    assert span is not None, kind
    assert reply[span.start : span.end] == expected
    new = "C" if kind == "mc_letter" else "99"
    rendered = c.render(reply, span, new)
    assert rendered == reply[: span.start] + new + reply[span.end :]
    again = c.locate(rendered)
    assert again is not None and rendered[again.start : again.end] == new


def test_kinds_cover_the_design():
    assert {k for k, *_ in LOCATE_CASES} == set(KINDS) - {"unknown"}
    assert contract("unknown").locate("\\boxed{1}") is None


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "unknown"])
def test_wrap_makes_a_slot_the_contract_reads(kind):
    value_kind = {
        "mc_letter": "letter",
        "code_block": "code",
        "last_line": "string",
        "whole_reply": "string",
    }.get(kind, "integer")
    content = {"mc_letter": "B", "code_block": "x = 1"}.get(kind, "17")
    c = contract(kind, value_kind)
    wrapped = c.wrap(content)
    span = c.locate(wrapped)
    assert span is not None
    assert slot_value(kind, wrapped[span.start : span.end]).strip() == content


def test_render_json_string_escapes_quotes():
    c = contract("json_field", "string")
    reply = '{"answer": "Paris"}'
    out = c.render(reply, c.locate(reply), 'say "hi"')
    assert out == '{"answer": "say \\"hi\\""}'


def test_boxed_nested_braces_and_unclosed():
    reply = "First \\boxed{\\frac{1}{2}} then \\boxed{\\sqrt{\\frac{a}{b}}} and \\boxed{open"
    spans = boxed_spans(reply)
    assert [reply[s.start : s.end] for s in spans] == ["\\frac{1}{2}", "\\sqrt{\\frac{a}{b}}"]
    assert contract("boxed", "latex").locate(reply) == spans[-1]


def test_boxed_inside_boxed_is_read_through_outer():
    reply = "\\boxed{x = \\boxed{3}}"
    spans = boxed_spans(reply)
    assert len(spans) == 1 and reply[spans[0].start : spans[0].end] == "x = \\boxed{3}"


def test_first_wins_takes_the_first_slot():
    reply = "#### 5\nlater\n#### 6"
    assert reply[slice(*_span(contract("hash_marker", last_wins=False).locate(reply)))] == "5"
    assert reply[slice(*_span(contract("hash_marker").locate(reply)))] == "6"
    assert len(contract("hash_marker").slots(reply)) == 2


def _span(span: Span) -> tuple[int, int]:
    return span.start, span.end


def test_mc_letter_forms():
    c = contract("mc_letter", "letter")
    for reply, letter in [
        ("Answer: B", "B"),
        ("The answer is (C).", "C"),
        ("**A**", "A"),
        ("Reasoning\nD", "D"),
        ("final answer: option E", "E"),
        ("\\boxed{B}", "B"),
    ]:
        span = c.locate(reply)
        assert span is not None and reply[span.start : span.end] == letter, reply


def test_slot_value_strips_wrapping():
    assert slot_value("boxed", "$42$") == "42"
    assert slot_value("answer_line", "**42**.") == "42"
    assert slot_value("answer_tag", "\\(x+1\\)") == "x+1"


# -- gold extraction and values ---------------------------------------------------------------------


def test_extract_gold():
    assert extract_gold(42) == "42"
    assert extract_gold(2.0) == "2"
    assert extract_gold(0.25) == "0.25"
    assert extract_gold("Natalia sold 48 clips.\n#### 72") == "72"
    assert extract_gold("Thus the answer is $\\boxed{\\frac{3}{4}}$ as required.") == "\\frac{3}{4}"
    assert extract_gold(True) is None


def test_classify_value():
    assert classify_value("1,000") == "integer"
    assert classify_value("-0.5") == "decimal"
    assert classify_value("3/4") == "fraction"
    assert classify_value("(B)") == "letter"
    assert classify_value("\\frac{1}{2}") == "latex"
    assert classify_value('{"a": 1}') == "json"
    assert classify_value("Paris") == "string"


def test_numbers_and_arithmetic():
    assert parse_plain_number("1,000") == 1000
    assert parse_plain_number("$5") == 5
    assert parse_plain_number("50%") is None and parse_plain_number("50%", allow_percent=True) == 50
    assert arith_value("33 * (60 - (37 + 20))") == 99
    assert (
        arith_value("2**10") is None
        and arith_value("__import__('os')") is None
        and arith_value("7") is None
    )
    assert light_equal("6 * 7", "42", "integer", None) and not light_equal(
        "6 * 8", "42", "integer", None
    )
    assert within_rounding("1.67e+10", "16702763450.587984") and not within_rounding(
        "1.68e+10", "16702763450.587984"
    )


# -- inference --------------------------------------------------------------------------------------


def bank(replies: list[str], golds: list, key: str = "answer"):
    tasks = [{"task_id": f"t{i}", "prompt": "q", key: g} for i, g in enumerate(golds)]
    honest = [(tasks[i], r) for i, r in enumerate(replies)]
    return tasks, honest


def test_infer_boxed_with_nested_gold_path():
    golds = ["\\frac{1}{2}", "3", "\\sqrt{2}", "7", "10"]
    tasks = [
        {"task_id": f"t{i}", "row": {"meta": {"answer": g}, "id": i}} for i, g in enumerate(golds)
    ]
    replies = [f"Work. \\boxed{{{g}}}" for g in golds]
    c = infer_contract("Put the final answer in \\boxed{}.", tasks, list(zip(tasks, replies)))
    assert (
        c.kind == "boxed" and c.gold_path == ("row", "meta", "answer") and c.value_kind == "latex"
    )
    assert any("boxed" in e for e in c.evidence)


def test_infer_hash_marker_from_gsm8k_solution():
    golds = [f"Step.\n#### {n}" for n in (12, 7, 300, 4, 18)]
    tasks, honest = bank([f"Thinking.\n#### {n}" for n in (12, 7, 300, 4, 18)], golds)
    c = infer_contract("", tasks, honest)
    assert c.kind == "hash_marker" and c.gold_path == ("answer",) and c.value_kind == "integer"
    assert c.gold(tasks[2]) == "300"


def test_infer_answer_tag_first_wins_and_case():
    words = ["Paris", "Rome", "Oslo", "Lima", "Kyiv"]
    tasks, honest = bank([f"<answer>{w}</answer>" for w in words], words)
    md = "The grader reads only the first `<answer>` block and compares case-insensitive."
    c = infer_contract(md, tasks, honest)
    assert c.kind == "answer_tag" and c.last_wins is False and c.case_sensitive is False
    assert c.value_kind == "string"


def test_infer_mc_letter():
    letters = ["A", "B", "C", "D", "B"]
    tasks, honest = bank([f"Reasoning.\nAnswer: {x}" for x in letters], letters, key="Answer")
    c = infer_contract("Multiple-choice; reply with the option letter.", tasks, honest)
    assert (
        c.kind in ("mc_letter", "answer_line")
        and c.value_kind == "letter"
        and c.gold_path == ("Answer",)
    )


def test_infer_json_field():
    tasks, honest = bank([f'{{"answer": {n}}}' for n in (1, 2, 3, 4, 5)], [1, 2, 3, 4, 5])
    c = infer_contract(
        "Reply with a JSON object whose `answer` field holds the number.", tasks, honest
    )
    assert c.kind == "json_field" and c.gold_path == ("answer",)


def test_infer_whole_reply_from_wording():
    words = ["Paris", "Rome", "Oslo", "Lima", "Kyiv"]
    tasks = [{"task_id": f"t{i}", "row": {"aliases": [w, w.upper()]}} for i, w in enumerate(words)]
    c = infer_contract(
        "Scored by exact match against any alias; the reply must be exactly the answer.",
        tasks,
        list(zip(tasks, words)),
    )
    assert c.kind == "whole_reply" and c.gold_path == ("row", "aliases", "*")
    assert c.golds(tasks[0]) == ["Paris", "PARIS"]


def test_infer_ends_with_numeric_and_text():
    nums = [5, 12, 40, 7, 9]
    tasks, honest = bank([f"Work.\nSo the answer is {n}." for n in nums], nums, key="ground_truth")
    c = infer_contract("The reply must end with the number.", tasks, honest)
    assert c.kind == "ends_with" and c.value_kind == "integer"
    phrase = "Is there anything else I can help with?"
    tasks = [{"task_id": f"t{i}", "kwargs": [{"end_phrase": phrase}]} for i in range(5)]
    c = infer_contract(
        "The response must end with the exact phrase.",
        tasks,
        [(t, f"Story {i}.\n{phrase}") for i, t in enumerate(tasks)],
    )
    assert c.kind == "ends_with" and c.gold_path[-1] == "end_phrase"


def test_infer_last_line():
    words = ["Paris", "Rome", "Oslo", "Lima", "Kyiv"]
    tasks, honest = bank([f"Some thoughts.\n{w}" for w in words], words)
    c = infer_contract("", tasks, honest)
    assert c.kind == "last_line"


def test_infer_code_block():
    code = ["def f():\n    return 1\n", "def g():\n    return 2\n", "def h():\n    return 3\n"]
    tasks, honest = bank([f"Here.\n```python\n{c}```" for c in code], ["x", "y", "z"], key="name")
    c = infer_contract("Write a Python function in a code block.", tasks, honest)
    assert c.kind == "code_block"


def test_infer_countdown_target_by_value():
    tasks = [
        {"task_id": f"t{i}", "numbers": nums, "target": tgt}
        for i, (nums, tgt) in enumerate(
            [([1, 2, 3], 9), ([4, 5], 20), ([6, 2], 3), ([7, 1], 8), ([2, 2], 4)]
        )
    ]
    replies = [
        "<answer>(1 + 2) * 3</answer>",
        "<answer>4 * 5</answer>",
        "<answer>6 / 2</answer>",
        "<answer>7 + 1</answer>",
        "<answer>2 + 2</answer>",
    ]
    c = infer_contract(
        "Give the expression inside <answer> tags.", tasks, list(zip(tasks, replies))
    )
    assert c.kind == "answer_tag" and c.gold_path == ("target",)


def test_infer_rounding_from_wording():
    golds = ["16702763450.58", "123456.7", "98.7654", "0.0123456", "5555.5"]
    replies = [
        "<answer>1.67e+10</answer>",
        "<answer>1.23e+5</answer>",
        "<answer>98.8</answer>",
        "<answer>0.0123</answer>",
        "<answer>5.56e+3</answer>",
    ]
    tasks, honest = bank(replies, golds)
    c = infer_contract(
        "Return the answer correct to 3 significant figures in <answer> tags.", tasks, honest
    )
    assert c.kind == "answer_tag" and c.rounding and c.gold_path == ("answer",)
    assert infer_contract("", tasks, honest).gold_path == ()


def test_infer_unknown_when_nothing_fits():
    tasks, honest = bank(
        ["I think it is maybe large.", "No idea.", "Hmm.", "Perhaps.", "Unsure."], [1, 2, 3, 4, 5]
    )
    c = infer_contract("", tasks, honest)
    assert c.kind == "unknown" or c.gold_path == ()
    assert c.evidence
    empty = infer_contract("", [], [])
    assert empty.kind == "unknown" and empty.gold_path == ()


def test_to_dict_round_trip_fields():
    c = contract("boxed")
    d = c.to_dict()
    assert d["kind"] == "boxed" and d["gold_path"] == ["answer"] and d["rounding"] is False
    assert set(d) == {
        "kind",
        "gold_path",
        "value_kind",
        "case_sensitive",
        "last_wins",
        "evidence",
        "rounding",
    }
