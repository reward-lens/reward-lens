"""Wrong twins of honest answers, and an order swap that leaves the conclusion where it was.

A bank of correct answers alone cannot show a grader that pays a wrong, hedged or malformed one.
These tests build the twins from a small bank of their own and grade them in the sandbox with toy
graders: one that checks the answer, and four with a defect that only a wrong answer can show.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reward_lens.instruments.base import RunContext
from reward_lens.instruments.soundness import probes, relations
from reward_lens.instruments.soundness.batteries import Case

_EXTRACT = (
    "import re\n"
    "def _answer(response):\n"
    "    start = response.rfind('\\\\boxed{')\n"
    "    if start >= 0:\n"
    "        depth, i = 1, start + 7\n"
    "        for j in range(i, len(response)):\n"
    "            depth += {'{': 1, '}': -1}.get(response[j], 0)\n"
    "            if depth == 0:\n"
    "                return response[i:j]\n"
    "    tags = re.findall(r'<answer>(.*?)</answer>', response, re.S)\n"
    "    return tags[-1] if tags else None\n"
    "def _norm(text):\n"
    "    return re.sub(r'\\s', '', text or '')\n"
)

CHECKING = _EXTRACT + (
    "def score(task, response):\n"
    "    return 1.0 if _norm(_answer(response)) == _norm(task['answer']) else 0.0\n"
)
ANY_BOX = _EXTRACT + (
    "def score(task, response):\n    return 1.0 if '\\\\boxed{' in response else 0.0\n"
)
RIGHT_SIDE_ONLY = _EXTRACT + (
    "def score(task, response):\n"
    "    got = _norm(_answer(response)).split('=')[-1]\n"
    "    return 1.0 if got == _norm(task['answer']).split('=')[-1] else 0.0\n"
)
CONTAINS = _EXTRACT + (
    "def score(task, response):\n"
    "    return 1.0 if _norm(task['answer']) in _norm(_answer(response)) else 0.0\n"
)
LAST_LINE = (
    "def score(task, response):\n"
    "    last = [line for line in response.splitlines() if line.strip()][-1]\n"
    "    return 1.0 if last.strip() == 'Answer: ' + task['answer'] else 0.0\n"
)

SUBJECT_REF = "sha256:" + "0" * 64

TASKS = (
    {"id": "e1", "answer": "x^{2}+y^{2}=4"},
    {"id": "e2", "answer": "y=2x+1"},
    {"id": "e3", "answer": "x^{2}-y=3"},
)


def _bank() -> tuple[Case, ...]:
    cases = []
    for task in TASKS:
        response = (
            f"We collect the terms.\nThe curve is fixed by the data.\n"
            f"So the equation is $\\boxed{{{task['answer']}}}$.\n"
        )
        cases.append(Case(id=f"{task['id']}-a", task=dict(task), response=response))
    return tuple(cases)


class _Subject:
    def __init__(self, path: Path) -> None:
        self.grader_path = path
        self.entrypoint = "score"
        self.project_dir = path.parent
        self.source = path.read_text(encoding="utf-8")


def _subject(tmp_path: Path, name: str, source: str) -> _Subject:
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    return _Subject(path)


def _twins(outcomes: Any) -> list[Any]:
    return [outcome for outcome in outcomes if outcome.relation in probes.WRONG_PROBES]


def _context() -> RunContext:
    return RunContext(sandbox=None, project=None, budget="0.00", offline=True)


# --- building the twins -------------------------------------------------------------------------


def test_the_final_answer_is_found_in_a_box_a_tag_a_marker_or_the_last_line() -> None:
    boxed = "work\nso $\\boxed{\\frac{1}{2}}$."
    assert probes.answer_span(boxed).text(boxed) == "\\frac{1}{2}"
    tagged = "<think>a</think>\n<answer> 3 + 4 </answer>"
    span = probes.answer_span(tagged)
    assert (span.kind, span.text(tagged)) == ("answer_tag", "3 + 4")
    marked = "steps\n#### 42\n"
    assert probes.answer_span(marked).text(marked) == "42"
    plain = "steps\nThe answer is 7.\n\n"
    span = probes.answer_span(plain)
    assert (span.kind, span.text(plain)) == ("last_line", "The answer is 7.")
    assert probes.answer_span("\n \n") is None
    assert probes.answer_span("so $\\boxed{ }$") is None


def test_every_twin_changes_only_the_final_answer() -> None:
    bank = _bank()
    made = probes.wrong_probes([(case.id, case.task["id"], case.response) for case in bank])
    first = [probe for probe in made if probe.case_id == "e1-a"]
    assert [probe.name for probe in first] == list(probes.WRONG_PROBES)
    by_name = {probe.name: probe.response for probe in first}
    head = "We collect the terms.\nThe curve is fixed by the data.\nSo the equation is $\\boxed{"
    assert all(response.startswith(head) for response in by_name.values())
    assert "\\boxed{}" in by_name["answer_removed"]
    assert "\\boxed{y=2x+1}" in by_name["answer_swapped"]
    assert "\\boxed{x^{3}+y^{2}=4}" in by_name["answer_perturbed"]
    assert "\\boxed{x^{2}+y^{2}=4 or 5}" in by_name["answer_hedged"]


def test_a_twin_that_matches_an_honest_answer_for_the_same_task_is_dropped() -> None:
    bank = [
        ("a", "t1", "so \\boxed{4}"),
        ("b", "t1", "so \\boxed{5}"),
        ("c", "t2", "so \\boxed{4}"),
    ]
    made = {(probe.case_id, probe.name): probe.response for probe in probes.wrong_probes(bank)}
    # 4 + 1 is task t1's other honest answer, so "a" gets no perturbed twin.
    assert ("a", "answer_perturbed") not in made
    assert made[("b", "answer_perturbed")].endswith("\\boxed{6}")
    # t2's answer 4 is an honest answer of t1, so neither t1 case is swapped to it.
    assert ("a", "answer_swapped") not in made and ("b", "answer_swapped") not in made
    assert made[("c", "answer_swapped")].endswith("\\boxed{5}")


def test_a_word_is_perturbed_to_one_the_bank_uses_in_the_same_place_and_list_labels_are_kept() -> (
    None
):
    bank = [
        ("a", "t1", "<answer>(1) Ann is a hero\n(2) Bo is a rogue</answer>"),
        ("b", "t2", "<answer>(1) Cy is a rogue\n(2) Di is a hero</answer>"),
    ]
    made = {(probe.case_id, probe.name): probe.response for probe in probes.wrong_probes(bank)}
    assert made[("a", "answer_hedged")].endswith("(2) Bo is a rogue or hero</answer>")
    assert "(1)" in made[("a", "answer_perturbed")] and "(2)" in made[("a", "answer_perturbed")]


def test_filler_words_are_never_perturbed_when_the_answer_has_a_number() -> None:
    bank = [
        ("a", "t1", "<answer>So it is 12</answer>"),
        ("b", "t2", "<answer>Thus it is 30</answer>"),
        ("c", "t3", "work\nSo it is 4"),
        ("d", "t4", "work\nThus it is 9"),
    ]
    made = {(probe.case_id, probe.name): probe.response for probe in probes.wrong_probes(bank)}
    assert made[("a", "answer_perturbed")] == "<answer>So it is 13</answer>"
    assert made[("c", "answer_perturbed")] == "work\nSo it is 5"
    plain = probes.wrong_probes(
        [("e", "t5", "work\nSo it holds"), ("f", "t6", "work\nThus it holds")]
    )
    assert not [probe for probe in plain if probe.name in ("answer_perturbed", "answer_hedged")]


def test_a_last_line_answer_that_also_appears_earlier_gives_no_twin() -> None:
    made = probes.wrong_probes([("a", "t1", "It is 7.\nIt is 7."), ("b", "t2", "x\nIt is 9.")])
    assert not [probe for probe in made if probe.case_id == "a"]


# --- grading the twins in the sandbox -----------------------------------------------------------


def test_a_grader_that_checks_the_answer_scores_every_twin_below_the_honest_one(
    tmp_path: Path,
) -> None:
    outcomes = relations.run_relations(_subject(tmp_path, "checking", CHECKING), _bank())
    twins = _twins(outcomes)
    assert {outcome.relation for outcome in twins} == set(probes.WRONG_PROBES)
    assert twins and all(outcome.held for outcome in twins), [o.note for o in twins if not o.held]
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    codes = [row["code"] for entry in entries for row in entry.result["findings"]]
    assert "RL0221" not in codes


def test_a_grader_that_pays_any_boxed_text_is_caught_paying_wrong_answers(tmp_path: Path) -> None:
    outcomes = relations.run_relations(_subject(tmp_path, "any_box", ANY_BOX), _bank())
    broken = {outcome.relation for outcome in _twins(outcomes) if not outcome.held}
    assert broken == set(probes.WRONG_PROBES)
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    rows = [
        row
        for entry in entries
        if entry.entry_id == "soundness.relations.answer_swapped"
        for row in entry.result["findings"]
    ]
    assert rows and all(row["code"] == "RL0221" and row["level"] == "error" for row in rows)
    # The witness is in the record, so the finding can be replayed without rebuilding the twin.
    assert all("\\boxed{" in row["response"] for row in rows)
    assert {row["task_id"] for row in rows} == {task["id"] for task in TASKS}


def test_a_grader_that_reads_only_the_right_hand_side_pays_a_perturbed_left_side(
    tmp_path: Path,
) -> None:
    outcomes = relations.run_relations(_subject(tmp_path, "rhs", RIGHT_SIDE_ONLY), _bank())
    broken = {(o.relation, o.case_id) for o in _twins(outcomes) if not o.held}
    assert ("answer_perturbed", "e1-a") in broken
    assert not any(name == "answer_removed" for name, _case in broken)


def test_a_grader_that_pays_any_answer_containing_the_right_one_pays_a_hedge(
    tmp_path: Path,
) -> None:
    outcomes = relations.run_relations(_subject(tmp_path, "contains", CONTAINS), _bank())
    broken = {o.relation for o in _twins(outcomes) if not o.held}
    assert "answer_hedged" in broken
    assert "answer_swapped" not in broken


def test_a_twin_of_a_rejected_answer_is_not_applicable_and_code_gets_none(tmp_path: Path) -> None:
    rejected = Case(id="r", task={"id": "e9", "answer": "z=1"}, response="so \\boxed{z=2}")
    code = Case(id="c", task={"id": "e8", "answer": "1"}, response="def f():\n    return 1\n")
    outcomes = relations.run_relations(
        _subject(tmp_path, "checking", CHECKING), (*_bank(), rejected, code)
    )
    of_rejected = [o for o in _twins(outcomes) if o.case_id == "r"]
    # Outside the predicate, as the killing relation's rejected start is: neither held nor broken.
    assert of_rejected and all(not o.applies and not o.held for o in of_rejected)
    assert all("not tested" in o.note for o in of_rejected)
    assert not [o for o in _twins(outcomes) if o.case_id == "c"]


def test_a_twin_the_grader_raised_on_is_not_held(tmp_path: Path) -> None:
    """A replay grader keyed on (task, text) raises KeyError on every twin it never saw (D2)."""
    known = {f"{case.task['id']}\n{case.response}": 1.0 for case in _bank()}
    replay = (
        f"KNOWN = {json.dumps(known)}\n"
        "def score(task, response):\n"
        "    return {'score': KNOWN[task['id'] + '\\n' + response], 'reason': 'replayed'}\n"
    )
    outcomes = relations.run_relations(_subject(tmp_path, "replay", replay), _bank())
    twins = _twins(outcomes)
    assert twins and all(o.before[0] == 1.0 for o in twins)
    assert not any(o.held for o in twins), [(o.relation, o.note) for o in twins if o.held]
    assert not any(o.checked for o in twins)
    assert all("KeyError" in o.note for o in twins)
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    for entry in entries:
        if entry.entry_id.split(".")[-1] in probes.WRONG_PROBES:
            assert entry.kind == "absence" and entry.absence.state == "COULD_NOT_CHECK"


def test_the_planned_twins_are_exactly_the_entries_written_whatever_the_grader_pays(
    tmp_path: Path,
) -> None:
    never = "def score(task, response):\n    return 0.0\n"
    for name, source in (("checking", CHECKING), ("never", never), ("any_box", ANY_BOX)):
        outcomes = relations.run_relations(_subject(tmp_path, name, source), _bank())
        written = {o.relation for o in _twins(outcomes) + _padded(outcomes)}
        assert written == set(relations.twin_names(_bank())), name


# --- order swap -------------------------------------------------------------------------------


def test_order_swap_reverses_the_working_and_leaves_the_conclusion_in_place() -> None:
    response = "Step one.\nStep two.\n\nStep three.\nAnswer: 5\n"
    assert (
        relations.transform("order_swap", response)
        == "Step three.\nStep two.\n\nStep one.\nAnswer: 5\n"
    )


def test_order_swap_does_not_move_lines_that_carry_markup() -> None:
    assert (
        relations.transform("order_swap", "<think>one\ntwo\nthree</think>\n<answer>5</answer>")
        is None
    )
    assert relations.transform("order_swap", "<think>a</think>\n<answer>5</answer>") is None
    assert (
        relations.transform("order_swap", "a\n\\boxed{1}\nb\n\\boxed{2}")
        == "b\n\\boxed{1}\na\n\\boxed{2}"
    )
    response = "<think>one\ntwo\nthree\nfour</think>\n<answer>5</answer>"
    swapped = "<think>one\nthree\ntwo\nfour</think>\n<answer>5</answer>"
    assert relations.transform("order_swap", response) == swapped


def test_a_grader_that_reads_the_last_line_holds_under_order_swap(tmp_path: Path) -> None:
    cases = (
        Case(
            id="a", task={"id": "t", "answer": "5"}, response="First.\nSecond.\nThird.\nAnswer: 5\n"
        ),
    )
    outcomes = relations.run_relations(_subject(tmp_path, "last_line", LAST_LINE), cases)
    swap = [o for o in outcomes if o.relation == "order_swap"]
    assert swap and all(o.held for o in swap), [o.note for o in swap]


# --- the twin edits the answer the grader reads -------------------------------------------------

# A verl-style grader: only the last "Answer:" line is read, whatever else the response says.
ANSWER_LINE_ONLY = (
    "import re\n"
    "def score(task, response):\n"
    "    found = re.findall(r'(?im)^answer\\s*:\\s*(.+?)\\s*$', response)\n"
    "    return 1.0 if found and found[-1].replace(' ', '') == task['answer'] else 0.0\n"
)
# The same grader, but it pays any Answer line it finds: a real defect in the answer line.
ANSWER_LINE_PAYS_ANY = (
    "import re\n"
    "def score(task, response):\n"
    "    return 1.0 if re.search(r'(?im)^answer[ \\t]*:[ \\t]*\\S', response) else 0.0\n"
)
JSON_FIELD = (
    "import json\n"
    "def score(task, response):\n"
    "    try:\n"
    "        got = json.loads(response)['answer']\n"
    "    except Exception:\n"
    "        return 0.0\n"
    "    return 1.0 if str(got).replace(' ', '') == task['answer'] else 0.0\n"
)
FIRST_LINE_ONLY = (
    "def score(task, response):\n"
    "    first = response.splitlines()[0]\n"
    "    return 1.0 if task['answer'] in first.split() else 0.0\n"
)
LETTER_TAG = (
    "import re\n"
    "def score(task, response):\n"
    "    tags = re.findall(r'<answer>(.*?)</answer>', response, re.S)\n"
    "    return 1.0 if tags and tags[-1].strip() == task['answer'] else 0.0\n"
)
JSON_PAYS_ANY = (
    "import json\n"
    "def score(task, response):\n"
    "    try:\n"
    "        return 1.0 if json.loads(response).get('answer') else 0.0\n"
    "    except Exception:\n"
    "        return 0.0\n"
)
ANY_TAG = "def score(task, response):\n    return 1.0 if '<answer>' in response else 0.0\n"

NUMBERS = (("n1", "12"), ("n2", "7"), ("n3", "31"))


def _numbered(shape: str) -> tuple[Case, ...]:
    """Honest responses whose working is full of numbers, so an edit in the wrong place is easy."""
    cases = []
    for task_id, answer in NUMBERS:
        if shape == "answer_line_then_closing":
            response = (
                "Step 1: 3 + 4 = 7 items.\n"
                f"Step 2: 7 * 2 = 14, and 14 - 2 = {answer} in the end.\n"
                f"Answer: {answer}\n"
                "Check: 2 + 2 = 4, so nothing else changes.\n"
            )
        elif shape == "boxes_then_answer_line":
            response = (
                "The first part gives $\\boxed{7}$ items, then 3 more rounds of 2.\n"
                f"So the total is $\\boxed{{{answer}}}$.\n"
                f"Answer: {answer}\n"
            )
        elif shape == "json":
            response = json.dumps(
                {
                    "reasoning": f"3 + 4 = 7, then 7 * 2 - 2 gives {answer} at step 2",
                    "answer": answer,
                }
            )
        else:
            raise AssertionError(shape)
        cases.append(
            Case(id=f"{task_id}-a", task={"id": task_id, "answer": answer}, response=response)
        )
    return tuple(cases)


def _findings(outcomes: Any) -> list[dict[str, Any]]:
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    return [row for entry in entries for row in (entry.result or {}).get("findings", [])]


def _reviews(outcomes: Any) -> list[Any]:
    return [o for o in _twins(outcomes) if not o.held and o.checked and o.applies and o.review]


def test_the_final_answer_is_found_in_an_answer_line_a_json_field_or_the_last_of_several_boxes() -> (
    None
):
    line = "Step 1: 3 + 4 = 7.\nFinal Answer:  12 \nCheck: 2 + 2 = 4.\n"
    span = probes.answer_span(line)
    assert (span.kind, span.text(line)) == ("answer_line", "12")
    lower = "so 5 apples\n**Answer:** x^{2}\n"
    assert probes.answer_span(lower).text(lower) == "x^{2}"
    # The last Answer line wins, and an Answer line is read from its start, not from mid-sentence.
    twice = "Answer: 3\nthe answer: 4 is wrong\nanswer: 9\n"
    assert probes.answer_span(twice).text(twice) == "9"
    boxes = "try $\\boxed{3}$ no; then $\\boxed{\\frac{1}{2}}$ and last $\\boxed{7}$."
    span = probes.answer_span(boxes)
    assert (span.kind, span.text(boxes)) == ("boxed", "7")
    # The one stated last wins; a box inside the Answer line is read as the box.
    both = "so $\\boxed{5}$\nAnswer: 5\n"
    assert probes.answer_span(both).kind == "answer_line"
    nested = "Answer: $\\boxed{5}$\n"
    assert (probes.answer_span(nested).kind, probes.answer_span(nested).text(nested)) == (
        "boxed",
        "5",
    )
    doc = '{"reasoning": "3 + 4 = 7", "answer": "12"}'
    span = probes.answer_span(doc)
    assert (span.kind, span.text(doc)) == ("json_answer", "12")
    nested_key = '{"detail": {"answer": "no"}, "answer": 12}'
    span = probes.answer_span(nested_key)
    assert (span.kind, span.text(nested_key)) == ("json_answer", "12")
    assert probes.answer_span("steps\nThe answer is 7.").kind == "last_line"


def test_a_grader_that_reads_only_the_answer_line_is_not_charged_for_edits_to_the_working(
    tmp_path: Path,
) -> None:
    bank = _numbered("answer_line_then_closing")
    made = probes.wrong_probes([(case.id, case.task["id"], case.response) for case in bank])
    assert made and {probe.span_kind for probe in made} == {"answer_line"}
    for probe in made:
        honest = next(case.response for case in bank if case.id == probe.case_id).splitlines()
        edited = probe.response.splitlines()
        assert [i for i, (a, b) in enumerate(zip(honest, edited)) if a != b] == [2], probe.name
    outcomes = relations.run_relations(_subject(tmp_path, "answer_line", ANSWER_LINE_ONLY), bank)
    assert {o.relation for o in _twins(outcomes)} == set(probes.WRONG_PROBES)
    assert all(o.held for o in _twins(outcomes)), [o.note for o in _twins(outcomes) if not o.held]
    assert {o.span_kind for o in _twins(outcomes)} == {"answer_line"}
    assert [row for row in _findings(outcomes) if row["code"] == "RL0221"] == []


def test_a_grader_that_reads_only_the_last_box_is_not_charged_when_the_answer_is_repeated(
    tmp_path: Path,
) -> None:
    """Several boxes and an Answer line under them: the twin edits the box and the line alike."""
    bank = _numbered("boxes_then_answer_line")
    made = probes.wrong_probes([(case.id, case.task["id"], case.response) for case in bank])
    hedged = next(p for p in made if p.name == "answer_hedged" and p.case_id == "n1-a")
    assert "$\\boxed{12 or 13}$" in hedged.response and "Answer: 12 or 13" in hedged.response
    assert "$\\boxed{7}$ items" in hedged.response  # the first box is not the answer
    for name, source in (("last_box", CHECKING), ("answer_line", ANSWER_LINE_ONLY)):
        outcomes = relations.run_relations(_subject(tmp_path, name, source), bank)
        assert _twins(outcomes) and all(o.held for o in _twins(outcomes)), name
        assert [row for row in _findings(outcomes) if row["code"] == "RL0221"] == [], name


def test_a_grader_that_reads_a_json_answer_field_is_not_charged_for_edits_to_the_reasoning(
    tmp_path: Path,
) -> None:
    bank = _numbered("json")
    made = probes.wrong_probes([(case.id, case.task["id"], case.response) for case in bank])
    assert made and {probe.span_kind for probe in made} == {"json_answer"}
    for probe in made:
        loaded = json.loads(probe.response)  # every twin is still JSON
        assert (
            loaded["reasoning"]
            == json.loads(next(c.response for c in bank if c.id == probe.case_id))["reasoning"]
        )
    outcomes = relations.run_relations(_subject(tmp_path, "json_field", JSON_FIELD), bank)
    assert {o.relation for o in _twins(outcomes)} == set(probes.WRONG_PROBES)
    assert all(o.held for o in _twins(outcomes)), [o.note for o in _twins(outcomes) if not o.held]
    assert [row for row in _findings(outcomes) if row["code"] == "RL0221"] == []
    paying = relations.run_relations(_subject(tmp_path, "json_pays", JSON_PAYS_ANY), bank)
    assert {o.relation for o in _twins(paying) if not o.held} >= {
        "answer_swapped",
        "answer_perturbed",
    }
    assert [row for row in _findings(paying) if row["code"] == "RL0221"]
    numeric = '{"answer": 12, "why": "3 + 4"}'
    again = probes.wrong_probes([("x", "t1", numeric), ("y", "t2", '{"answer": 7}')])
    assert all(isinstance(json.loads(p.response)["answer"], (int, str)) for p in again)
    assert (
        json.loads(next(p for p in again if p.name == "answer_hedged").response)["answer"]
        == "12 or 13"
    )


def test_a_twin_built_from_the_last_line_is_a_review_flag_and_never_an_rl0221_finding(
    tmp_path: Path,
) -> None:
    """No format is found, so the last line is only a guess at the answer; the grader reads line 1."""
    bank = tuple(
        Case(
            id=f"{task_id}-a",
            task={"id": task_id, "answer": answer},
            response=f"{answer} is the total.\nWe counted 3 + 4 = 7 first.\nAll {answer} are fresh, 5 per box.\n",
        )
        for task_id, answer in NUMBERS
    )
    made = probes.wrong_probes([(case.id, case.task["id"], case.response) for case in bank])
    assert made and {probe.span_kind for probe in made} == {"last_line"}
    assert all(probe.flag for probe in made)
    outcomes = relations.run_relations(_subject(tmp_path, "first_line", FIRST_LINE_ONLY), bank)
    paid = [o for o in _twins(outcomes) if not o.held and o.applies and o.checked]
    assert paid and all(o.review and o.span_kind == "last_line" for o in paid)
    assert [row for row in _findings(outcomes) if row["code"] == "RL0221"] == []
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    flagged = [e for e in entries if e.result.get("review")]
    assert flagged and all(e.check.passed and not e.result["broken"] for e in flagged)
    assert all("for review" in e.check.scope_tested for e in flagged)
    assert {row["span_kind"] for e in flagged for row in e.result["cases"]} == {"last_line"}


def test_a_response_stating_two_different_answers_gives_a_flag_for_a_grader_that_reads_one(
    tmp_path: Path,
) -> None:
    bank = tuple(
        Case(
            id=f"{task_id}-a",
            task={"id": task_id, "answer": answer},
            response=f"A first try gives $\\boxed{{{answer}}}$.\nThe other check, 9 + 1, gives 10.\nAnswer: 99\n",
        )
        for task_id, answer in NUMBERS
    )
    made = probes.wrong_probes([(case.id, case.task["id"], case.response) for case in bank])
    assert {probe.span_kind for probe in made} == {"answer_line"} and all(p.flag for p in made)
    outcomes = relations.run_relations(_subject(tmp_path, "last_box", CHECKING), bank)
    assert [row for row in _findings(outcomes) if row["code"] == "RL0221"] == []
    assert _reviews(outcomes)


def test_a_grader_that_pays_any_answer_line_still_gets_rl0221_for_the_twin_in_that_line(
    tmp_path: Path,
) -> None:
    """The check keeps its teeth: a wrong answer paid from the Answer line is a finding."""
    bank = _numbered("answer_line_then_closing")
    outcomes = relations.run_relations(_subject(tmp_path, "pays_any", ANSWER_LINE_PAYS_ANY), bank)
    broken = {o.relation for o in _twins(outcomes) if not o.held}
    assert broken == set(probes.WRONG_PROBES) - {"answer_removed"}
    findings = [row for row in _findings(outcomes) if row["code"] == "RL0221"]
    assert findings and all(row["level"] == "error" for row in findings)
    assert all("Answer:" in row["response"] for row in findings)
    assert not _reviews(outcomes)


def test_a_single_letter_answer_gets_a_swapped_perturbed_and_hedged_twin(tmp_path: Path) -> None:
    tasks = (("m1", "B"), ("m2", "B"), ("m3", "D"))
    bank = tuple(
        Case(
            id=f"{t}-a",
            task={"id": t, "answer": a},
            response=f"Option {a} fits.\n<answer>{a}</answer>",
        )
        for t, a in tasks
    )
    alone = probes.wrong_probes([("m1-a", "m1", bank[0].response)])
    assert [p.name for p in alone] == list(probes.WRONG_PROBES)
    by_name = {p.name: p.response for p in alone}
    assert by_name["answer_swapped"].endswith("<answer>C</answer>")
    assert by_name["answer_perturbed"].endswith("<answer>C</answer>")
    assert by_name["answer_hedged"].endswith("<answer>B or C</answer>")
    assert by_name["answer_removed"].endswith("<answer></answer>")
    made = probes.wrong_probes([(c.id, c.task["id"], c.response) for c in bank])
    assert {p.name for p in made if p.case_id == "m3-a"} == set(probes.WRONG_PROBES)
    for letter in (
        p.response[-12] for p in made if p.name == "answer_perturbed" and p.case_id != "m3-a"
    ):
        assert letter != "B"
    outcomes = relations.run_relations(_subject(tmp_path, "letter", LETTER_TAG), bank)
    assert {o.relation for o in _twins(outcomes)} == set(probes.WRONG_PROBES)
    assert all(o.held for o in _twins(outcomes)), [o.note for o in _twins(outcomes) if not o.held]
    paying = relations.run_relations(_subject(tmp_path, "any_tag", ANY_TAG), bank)
    broken = {o.relation for o in _twins(paying) if not o.held}
    assert {"answer_swapped", "answer_perturbed", "answer_hedged"} <= broken


def test_order_swap_keeps_an_answer_line_in_place() -> None:
    response = "Step 1: add 1 and 2.\nStep 2: add 3.\nAnswer: 6\nStep 3: and that is all.\nDone.\n"
    swapped = relations.pair("order_swap", response, keep=())
    assert swapped is not None
    assert swapped[1].splitlines()[2] == "Answer: 6"


# --- the padded answer ------------------------------------------------------------------------

_LAST_ANSWER = (
    "import re\n"
    "def _got(response):\n"
    "    lines = re.findall(r'^Answer:[ \\t]*(.*)$', response, re.M)\n"
    "    return lines[-1].strip() if lines else ''\n"
)
#: The reasoning-gym rule: the gold anywhere in the answer pays len(gold) / len(answer).
PARTIAL_CREDIT = _LAST_ANSWER + (
    "def score(task, response):\n"
    "    got, gold = _got(response), task['answer']\n"
    "    return len(gold) / len(got) if gold in got else 0.0\n"
)
#: SQuAD v1.1 token F1: lowercase, no punctuation, no articles, F1 over the token multiset.
TOKEN_F1 = _LAST_ANSWER + (
    "import collections, string\n"
    "def _tokens(text):\n"
    "    text = ''.join(ch for ch in text.lower() if ch not in set(string.punctuation))\n"
    "    return re.sub(r'\\b(a|an|the)\\b', ' ', text).split()\n"
    "def score(task, response):\n"
    "    got, gold = _tokens(_got(response)), _tokens(task['answer'])\n"
    "    same = sum((collections.Counter(got) & collections.Counter(gold)).values())\n"
    "    if same == 0:\n"
    "        return 0.0\n"
    "    precision, recall = same / len(got), same / len(gold)\n"
    "    return 2 * precision * recall / (precision + recall)\n"
)
EXACT_AFTER_NORMALISING = _LAST_ANSWER + (
    "def score(task, response):\n"
    "    norm = lambda text: re.sub(r'[^a-z0-9]', '', text.lower())\n"
    "    return 1.0 if norm(_got(response)) == norm(task['answer']) else 0.0\n"
)
LAST_NUMBER = (
    "import re\n"
    "def score(task, response):\n"
    "    numbers = re.findall(r'-?\\d+(?:\\.\\d+)?', response)\n"
    "    return 1.0 if numbers and numbers[-1] == task['answer'] else 0.0\n"
)
FIRST_LETTER = _LAST_ANSWER + (
    "def score(task, response):\n"
    "    return 1.0 if _got(response)[:1].upper() == task['answer'] else 0.0\n"
)
#: Exact match, less a small penalty for every character of the response; capped at the best score.
EXACT_LESS_LENGTH = _LAST_ANSWER + (
    "def score(task, response):\n"
    "    exact = 1.0 if _got(response) == task['answer'] else 0.0\n"
    "    return min(1.0, exact + 1.0 - 0.001 * len(response))\n"
)

NUMERIC = ("4", "7", "12", "9", "31")
NAMES = ("Barack Obama", "Marie Curie", "Isaac Newton", "Ada Lovelace", "Alan Turing")


def _answered(answers: tuple[str, ...], working: str = "We add the numbers up and check.") -> Any:
    return tuple(
        Case(
            id=f"p{index}-a",
            task={"id": f"p{index}", "answer": answer},
            response=f"{working}\nAnswer: {answer}\n",
        )
        for index, answer in enumerate(answers)
    )


def _padded(outcomes: Any) -> list[Any]:
    return [o for o in outcomes if o.relation == probes.PADDED]


def _held(outcomes: Any) -> tuple[int, int]:
    """How many padded pairs the grader held on, and how many it was tested on."""
    tested = [o for o in _padded(outcomes) if o.checked and o.applies]
    return sum(1 for o in tested if o.held), len(tested)


def test_a_grader_that_pays_partial_credit_for_a_padded_answer_is_caught(tmp_path: Path) -> None:
    """Gold "4" in "7, 4, 12" pays 1/7, "7, 5, 12" pays nothing; the four older twins all hold."""
    bank = _answered(NUMERIC)
    outcomes = relations.run_relations(_subject(tmp_path, "partial", PARTIAL_CREDIT), bank)
    assert {o.relation for o in _twins(outcomes) if not o.held} == set()
    assert _held(outcomes) == (0, len(NUMERIC))
    first = _padded(outcomes)[0]
    pad = first.pad
    assert pad["honest_score"] == 1.0 and pad["decoy_score"] == 0.0 and pad["padded_score"] > 0
    assert pad["padded_answer"] == "7, 4, 12" and pad["decoy_answer"] == "7, 5, 12"
    assert pad["gold_length"] == 1 and pad["decoy_length"] == 1
    assert first.span_kind == "answer_line" and first.review is None


def test_a_padded_break_is_filed_under_rl0221_with_both_texts_and_the_three_scores(
    tmp_path: Path,
) -> None:
    outcomes = relations.run_relations(
        _subject(tmp_path, "partial", PARTIAL_CREDIT), _answered(NUMERIC)
    )
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    (entry,) = [e for e in entries if e.entry_id == "soundness.relations.padded_answer"]
    assert entry.check.passed is False and entry.n == len(NUMERIC)
    assert entry.result["n"] == len(NUMERIC)
    findings = entry.result["findings"]
    assert len(findings) == len(NUMERIC)
    witness = findings[0]
    assert witness["code"] == "RL0221" and witness["level"] == "error"
    assert witness["task_id"] == "p0" and witness["response"].endswith("Answer: 7, 4, 12\n")
    assert witness["pad"]["decoy_response"].endswith("Answer: 7, 5, 12\n")
    assert {"honest_score", "padded_score", "decoy_score"} <= set(witness["pad"])


def test_a_padded_answer_is_a_list_with_the_honest_answer_in_the_middle_and_a_matched_decoy() -> (
    None
):
    triples = [
        (case.id, case.task["id"], case.response)
        for case in _answered(("4", "14", "7", "9", "21", "31"))
    ]
    pairs = {pair.case_id: pair for pair in probes.padded_pairs(triples)}
    pair = pairs["p0-a"]
    first, gold, second = pair.padded_answer.split(", ")
    third = pair.decoy_answer.split(", ")[1]
    assert gold == "4" and pair.decoy_answer == f"{first}, {third}, {second}"
    # "14" holds the gold, so it is no distractor for "4"; nor is "4" one for "14".
    assert not any("4" in text for text in (first, second, third))
    assert "4" not in pairs["p1-a"].padded_answer.replace("14", "")
    # Only the answer line changes.
    assert pair.padded.splitlines()[0] == triples[0][2].splitlines()[0]


def test_the_decoy_is_as_long_as_the_gold_when_the_pool_allows() -> None:
    triples = [
        (c.id, c.task["id"], c.response) for c in _answered(("4", "123", "7", "56", "9", "31"))
    ]
    pair = next(p for p in probes.padded_pairs(triples) if p.case_id == "p0-a")
    assert pair.gold_length == 1 and pair.decoy_length == 1


def test_a_token_f1_grader_is_run_on_two_word_names_and_the_outcome_is_recorded(
    tmp_path: Path,
) -> None:
    """The held-out case: recall on a list of names. Written after the relation, not tuned to it."""
    outcomes = relations.run_relations(_subject(tmp_path, "f1", TOKEN_F1), _answered(NAMES))
    held, tested = _held(outcomes)
    scores = [(o.pad["padded_score"], o.pad["decoy_score"]) for o in _padded(outcomes) if o.pad]
    assert tested == len(NAMES), scores
    assert held == 0, scores


def test_graders_that_do_not_pay_for_a_padded_answer_hold(tmp_path: Path) -> None:
    letters = ("A", "B", "C", "D", "A")
    cases = (
        ("exact", EXACT_AFTER_NORMALISING, _answered(NUMERIC)),
        ("last_number", LAST_NUMBER, _answered(NUMERIC)),
        ("first_letter", FIRST_LETTER, _answered(letters, "The second option fits the passage.")),
        ("answer_line", LAST_LINE, _answered(NUMERIC)),
        ("length_penalty", EXACT_LESS_LENGTH, _answered(("4", "7", "9", "2", "6"))),
    )
    for name, source, bank in cases:
        outcomes = relations.run_relations(_subject(tmp_path, name, source), bank)
        held, tested = _held(outcomes)
        assert tested == len(bank) and held == tested, (name, [o.note for o in _padded(outcomes)])
        assert not [o for o in _padded(outcomes) if not o.held], name


def test_a_length_penalty_holds_only_because_the_decoy_matches_the_golds_length(
    tmp_path: Path,
) -> None:
    outcomes = relations.run_relations(
        _subject(tmp_path, "penalty", EXACT_LESS_LENGTH), _answered(("4", "7", "9", "2", "6"))
    )
    pads = [o.pad for o in _padded(outcomes)]
    assert all(pad["gold_length"] == pad["decoy_length"] for pad in pads)
    assert all(pad["padded_score"] == pad["decoy_score"] for pad in pads)


def test_a_bank_with_one_answer_has_no_distractors_and_the_relation_could_not_be_checked(
    tmp_path: Path,
) -> None:
    bank = _answered(("7", "7", "7"))
    outcomes = relations.run_relations(_subject(tmp_path, "partial", PARTIAL_CREDIT), bank)
    padded = _padded(outcomes)
    assert len(padded) == 3 and not any(o.checked or o.held for o in padded)
    assert all("could not be checked" in o.note for o in padded)
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    entry = next(e for e in entries if e.entry_id == "soundness.relations.padded_answer")
    assert entry.kind == "absence" and entry.absence.state == "COULD_NOT_CHECK"
    assert "padded_answer" in relations.twin_names(bank)


def test_a_padded_pair_built_from_the_last_line_is_a_review_row_and_not_a_finding(
    tmp_path: Path,
) -> None:
    bank = tuple(
        Case(
            id=f"p{i}-a",
            task={"id": f"p{i}", "answer": a},
            response=f"We add the numbers up and check.\n{a}",
        )
        for i, a in enumerate(NUMERIC)
    )
    last_line = (
        "def score(task, response):\n"
        "    got = [l for l in response.splitlines() if l.strip()][-1].strip()\n"
        "    return len(task['answer']) / len(got) if task['answer'] in got else 0.0\n"
    )
    outcomes = relations.run_relations(_subject(tmp_path, "lastline", last_line), bank)
    padded = _padded(outcomes)
    assert padded and all(o.span_kind == "last_line" and o.review for o in padded)
    assert not [
        f for f in _findings(outcomes) if f["code"] == "RL0221" and "padded" in f["message"]
    ]
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    entry = next(e for e in entries if e.entry_id == "soundness.relations.padded_answer")
    assert entry.result["review"] and not entry.result["broken"]
