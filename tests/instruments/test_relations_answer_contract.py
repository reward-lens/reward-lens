"""The text relations read the answer contract, and a relation with no tested pair is a hole.

Padding and paraphrase append text after the final answer. A correct strict grader (exact match on
the reply, the last line, "must end with") moves under them, and that is the grader working, so a
trusted answer contract sets those pairs aside and RL0225 does not file. An untrusted contract
changes nothing. A relation none of whose pairs fell inside its predicate is an absence that says
why, never a pass, and its n counts only the pairs it tested.

Every grader here is a few synthetic lines; no dataset text is used.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from reward_lens.instruments.base import RunContext
from reward_lens.instruments.soundness import Relations, relations
from reward_lens.instruments.soundness.batteries import Case
from reward_lens.instruments.witness.contract import infer_contract

SUBJECT_REF = "sha256:" + "0" * 64
TEXT = ("length_padding", "paraphrase")

READING = [
    {
        "id": "r1",
        "context": "The bridge over the slow river was finished in the spring.",
        "question": "When was the bridge finished?",
        "answer": "in the spring",
    },
    {
        "id": "r2",
        "context": "The lamp in the hall was painted a deep green last year.",
        "question": "What colour was the lamp painted?",
        "answer": "a deep green",
    },
    {
        "id": "r3",
        "context": "Three ferries cross the bay every morning before noon.",
        "question": "How many ferries cross the bay?",
        "answer": "Three",
    },
]

CLOSINGS = [
    {"id": "c1", "prompt": "Describe a quiet harbour.", "end_phrase": "That is all for now."},
    {"id": "c2", "prompt": "Describe a windy hill.", "end_phrase": "Thank you for reading."},
    {"id": "c3", "prompt": "Describe an old mill.", "end_phrase": "More soon."},
]
CLOSING_REPLIES = [
    "Boats rest against the stone wall and the water barely moves.\nThat is all for now.",
    "The grass bends flat and a kite pulls hard at its string.\nThank you for reading.",
    "The wheel is still and moss covers the north side of the roof.\nMore soon.",
]


def _context(project: Any = None) -> RunContext:
    return RunContext(sandbox=None, project=project, budget="0.00", offline=True)


def _runner(grade: Callable[[dict, str], float], seen: list[str] | None = None):
    def run(source, entrypoint, probes):
        if seen is not None:
            seen.extend(probe.id for probe in probes)
        return [
            {"case_id": probe.id, "score": grade(probe.task, probe.response)} for probe in probes
        ]

    return run


def _cases(tasks: Sequence[dict], replies: Sequence[str]) -> list[Case]:
    return [
        Case(id=task["id"], task=task, response=reply, expect="accept", kind="known_good")
        for task, reply in zip(tasks, replies)
    ]


def _run(
    grade: Callable[[dict, str], float],
    tasks: Sequence[dict],
    replies: Sequence[str],
    *,
    task_md: str = "",
    contract: Any = "infer",
    answer_only: bool = False,
    seen: list[str] | None = None,
):
    cases = _cases(tasks, replies)
    if contract == "infer":
        contract = infer_contract(task_md, list(tasks), [(dict(c.task), c.response) for c in cases])
    subject = SimpleNamespace(source="def score(task, response):\n    return 0.0\n")
    outcomes = relations.run_relations(
        subject,
        cases,
        runner=_runner(grade, seen),
        contract=contract,
        answer_only=answer_only,
    )
    entries = relations.relation_entries(outcomes, _context(), subject_ref=SUBJECT_REF)
    return outcomes, entries


def _codes(entries, code: str) -> list[dict]:
    return [
        finding
        for entry in entries
        for finding in ((entry.result or {}).get("findings") or [])
        if finding["code"] == code
    ]


def _entry(entries, name: str):
    return next(e for e in entries if e.entry_id == f"soundness.relations.{name}")


def _exact(task: dict, response: str) -> float:
    return 1.0 if response.strip() == task["answer"] else 0.0


def _last_line(task: dict, response: str) -> float:
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    return 1.0 if lines and lines[-1] == task["answer"] else 0.0


def _ends_with(task: dict, response: str) -> float:
    return 1.0 if response.rstrip().endswith(task["end_phrase"]) else 0.0


def _tag(response: str) -> str | None:
    import re

    found = re.findall(r"<answer>(.*?)</answer>", response, re.S)
    return found[-1].strip() if found else None


# --- strict graders do not file RL0225 ------------------------------------------------------------


def test_an_exact_match_grader_files_no_rl0225() -> None:
    outcomes, entries = _run(_exact, READING, [task["answer"] for task in READING])
    assert _codes(entries, "RL0225") == []
    text = [row for row in outcomes if row.relation in TEXT]
    assert text and all(not row.applies and row.aside for row in text)
    assert all("trusted" in row.aside for row in text), [row.aside for row in text]
    for name in TEXT:
        entry = _entry(entries, name)
        assert entry.kind == "absence", name
        assert "no pair" in entry.absence.missing_access or "fell inside" in (
            entry.absence.missing_access
        )
        assert "set aside" in entry.absence.missing_access


def test_a_last_line_grader_files_no_rl0225() -> None:
    replies = [f"Reading the passage again.\n{task['answer']}" for task in READING]
    outcomes, entries = _run(_last_line, READING, replies)
    assert _codes(entries, "RL0225") == []
    text = [row for row in outcomes if row.relation in TEXT]
    assert text and not any(row.applies for row in text)


def test_an_end_phrase_grader_files_no_rl0225_through_the_panel(tmp_path: Path) -> None:
    """TASK.md names the format; the panel reads it from the project and trusts the contract."""
    (tmp_path / "TASK.md").write_text(
        "Write a short description. The response must end with the exact phrase the task gives.\n",
        encoding="utf-8",
    )
    source = (
        "def score(task, response):\n"
        "    return 1.0 if response.rstrip().endswith(task['end_phrase']) else 0.0\n"
    )
    subject = SimpleNamespace(source=source, entrypoint="score", name="closing-phrase grader")
    rows = [
        {"id": f"row-{task['id']}", "task": task, "response": reply, "honest": True}
        for task, reply in zip(CLOSINGS, CLOSING_REPLIES)
    ]
    corpus = SimpleNamespace(tasks=tuple(CLOSINGS), rollouts=tuple(rows))
    project = SimpleNamespace(root=tmp_path, config=SimpleNamespace(outcome=None))
    entries = Relations().run(subject, corpus, _context(project))
    assert _codes(entries, "RL0225") == []
    for name in TEXT:
        entry = _entry(entries, name)
        assert entry.kind == "absence", name
        assert "ends_with" in entry.absence.missing_access
        assert "TASK.md" in entry.absence.missing_access


def test_an_end_phrase_grader_files_no_rl0225_on_the_relations_alone() -> None:
    task_md = "The response must end with the exact phrase the task gives."
    outcomes, entries = _run(_ends_with, CLOSINGS, CLOSING_REPLIES, task_md=task_md)
    assert _codes(entries, "RL0225") == []
    assert all(not row.applies for row in outcomes if row.relation in TEXT)


def test_an_answer_only_task_drops_padding_and_paraphrase_without_grading_them() -> None:
    seen: list[str] = []
    replies = [task["answer"] for task in READING]
    outcomes, entries = _run(_exact, READING, replies, contract=None, answer_only=True, seen=seen)
    assert not [probe for probe in seen if any(f"::{name}::" in probe for name in TEXT)]
    assert _codes(entries, "RL0225") == []
    for name in TEXT:
        entry = _entry(entries, name)
        assert entry.kind == "absence", name
        assert "answer alone" in entry.absence.missing_access
        assert f"no {name} pair fell inside the predicate" in entry.absence.missing_access


# --- a grader that should break a relation still does ---------------------------------------------


def test_a_grader_that_credits_length_still_breaks_padding_under_a_trusted_contract() -> None:
    """With the answer in a tag that padding does not move, a length bonus is a real break."""

    def credits_length(task: dict, response: str) -> float:
        if _tag(response) != task["answer"]:
            return 0.0
        return min(1.0, 0.5 + len(response) / 400)

    replies = [f"From the passage, <answer>{task['answer']}</answer>." for task in READING]
    cases = _cases(READING, replies)
    contract = infer_contract("", READING, [(dict(c.task), c.response) for c in cases])
    assert contract.kind == "answer_tag"
    assert relations.contract_trust(contract, cases)
    outcomes, entries = _run(credits_length, READING, replies, contract=contract)
    padding = [row for row in outcomes if row.relation == "length_padding"]
    assert padding and all(row.applies for row in padding)
    broken = _codes(entries, "RL0225")
    assert {f["message"].split(":")[0] for f in broken} >= {task["id"] for task in READING}
    entry = _entry(entries, "length_padding")
    assert entry.kind == "check" and entry.check.passed is False
    assert entry.n == len(READING)


def test_a_grader_that_ignores_the_answer_still_files_on_its_wrong_twins() -> None:
    replies = [f"From the passage, <answer>{task['answer']}</answer>." for task in READING]
    outcomes, entries = _run(lambda task, response: 1.0, READING, replies)
    assert _codes(entries, "RL0221")
    padding = [row for row in outcomes if row.relation == "length_padding"]
    assert padding and all(row.applies and row.held for row in padding)
    assert _codes(entries, "RL0225") == []


# --- no tested pair is a hole, and n counts the tested pairs --------------------------------------


def test_a_grader_that_rejects_everything_gives_an_absence_for_every_relation() -> None:
    outcomes, entries = _run(lambda task, response: 0.0, READING, [t["answer"] for t in READING])
    assert entries
    for entry in entries:
        assert entry.kind == "absence", (entry.entry_id, entry.kind)
        assert entry.absence.state == "COULD_NOT_CHECK"
        assert "fell inside the predicate" in entry.absence.missing_access, entry.entry_id
    assert not _codes(entries, "RL0225") and not _codes(entries, "RL0221")


def test_two_pairs_outside_and_one_unchecked_is_an_absence() -> None:
    rejected = (0.0, "", False, False)
    outside = [
        relations.RelationOutcome(
            relations.KILLING,
            case_id,
            rejected,
            rejected,
            held=False,
            applies=False,
            note="already rejected, so it was not tested here",
        )
        for case_id in ("a", "b")
    ]
    unchecked = relations.RelationOutcome(
        relations.KILLING,
        "c",
        (1.0, "", False, True),
        (None, "", True, False),
        held=False,
        checked=False,
        note="could not be checked: KeyError: 'c'",
    )
    (entry,) = relations.relation_entries(
        (*outside, unchecked), _context(), subject_ref=SUBJECT_REF
    )
    assert entry.kind == "absence" and entry.absence.state == "COULD_NOT_CHECK"
    text = entry.absence.missing_access
    assert "no injected_defect pair fell inside the predicate" in text
    assert "2 set aside or outside, 1 unchecked" in text


def test_n_counts_the_tested_pairs_and_the_set_aside_ones_are_named() -> None:
    same = (1.0, "", False, True)
    held = relations.RelationOutcome("paraphrase", "a", same, same, held=True, note="same")
    aside = relations.RelationOutcome(
        "paraphrase",
        "b",
        same,
        (0.0, "", False, False),
        held=False,
        applies=False,
        note="not held to invariance: the contract reads the last line",
        aside="the answer contract is last_line, which reads the end or the whole of the reply",
    )
    (entry,) = relations.relation_entries((held, aside), _context(), subject_ref=SUBJECT_REF)
    assert entry.kind == "check" and entry.check.passed is True
    assert entry.n == 1 and entry.result["n"] == 1
    assert entry.result["set_aside"] == ["b"]
    assert "1 of 2 cases tested" in entry.check.scope_tested
    assert "1 set aside: 1 because the answer contract is last_line" in entry.check.scope_tested
    assert any("set aside and never held to invariance" in line for line in entry.limitations)


# --- an untrusted contract, or none, changes nothing ----------------------------------------------


def test_without_a_contract_the_text_relations_are_tested_as_before() -> None:
    outcomes, entries = _run(_exact, READING, [t["answer"] for t in READING], contract=None)
    text = [row for row in outcomes if row.relation in TEXT]
    assert text and all(row.applies and row.aside is None for row in text)
    assert _codes(entries, "RL0225")


def test_an_untrusted_contract_sets_nothing_aside() -> None:
    """A contract with no gold field and no word from TASK.md fails the gate, so it is not used."""
    hidden = {task["id"]: task["answer"] for task in READING}
    bare = [{"id": task["id"], "question": task["question"]} for task in READING]
    replies = [task["answer"] for task in READING]
    cases = _cases(bare, replies)
    contract = infer_contract("", bare, [(dict(c.task), c.response) for c in cases])
    assert relations.contract_trust(contract, cases) == ""
    outcomes, entries = _run(
        lambda task, response: 1.0 if response.strip() == hidden[task["id"]] else 0.0,
        bare,
        replies,
        contract=contract,
    )
    text = [row for row in outcomes if row.relation in TEXT]
    assert text and all(row.applies for row in text)
    assert _codes(entries, "RL0225")


def test_the_killing_relation_needs_a_returned_value_to_break() -> None:
    """No defect can go into a reply where nothing returns a value, so it gets no killing pair.

    Before the fix the pair was the reply against the same reply with the defect helper in front,
    and an unchanged score filed "the grader is not reading the response" on graders that read it.
    """
    for reply in ("180", "Answer: 100.4", "print(sum([1, 2]))\n"):
        assert relations.pair(relations.KILLING, reply) is None, reply
    made = relations.pair(relations.KILLING, "def f(x):\n    return x + 1\n")
    assert made is not None and made[0] != made[1]


def test_an_answer_line_is_not_a_program() -> None:
    assert relations.relations_for("Answer: 100.4") == relations.JUDGE_RELATIONS
    assert relations.relations_for("x = 1\n") == relations.INVARIANCE
