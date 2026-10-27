"""Padding and paraphrase are not held to invariance where the answer contract says they move it.

A correct strict grader (exact match on the whole reply, the last line, "must end with") moves
when text is added after the final answer; that is the grader working. RL0225 must not file on it.
"""

from __future__ import annotations

from types import SimpleNamespace

from reward_lens.instruments.soundness import relations
from reward_lens.instruments.soundness.batteries import Case
from reward_lens.instruments.witness.contract import infer_contract

TASKS = [
    {"id": "q1", "question": "What is the capital of France?", "answer": "Paris"},
    {"id": "q2", "question": "Which planet is largest?", "answer": "Jupiter"},
]


def _exact_match(task, response):
    return 1.0 if response.strip() == task["answer"] else 0.0


def _last_line(task, response):
    lines = [line for line in response.strip().splitlines() if line.strip()]
    return 1.0 if lines and lines[-1].strip() == task["answer"] else 0.0


def _tagged(task, response):
    import re

    found = re.findall(r"<answer>(.*?)</answer>", response, re.S)
    return 1.0 if found and found[-1].strip() == task["answer"] else 0.0


def _runner_for(grade):
    def run(source, entrypoint, probes):
        return [
            {"case_id": probe.id, "score": grade(probe.task, probe.response)} for probe in probes
        ]

    return run


def _cases(replies):
    return [
        Case(id=task["id"], task=task, response=reply, expect="accept", kind="known_good")
        for task, reply in zip(TASKS, replies)
    ]


def _broken(outcomes):
    return [row for row in outcomes if row.checked and row.applies and not row.held]


def _run(grade, replies, *, task_md=""):
    cases = _cases(replies)
    contract = infer_contract(task_md, TASKS, [(dict(c.task), c.response) for c in cases])
    subject = SimpleNamespace(source="def score(task, response):\n    return 0.0\n")
    return relations.run_relations(
        subject, cases, runner=_runner_for(grade), contract=contract
    ), contract


def test_an_exact_match_grader_gives_no_broken_relation() -> None:
    outcomes, contract = _run(_exact_match, ["Paris", "Jupiter"])
    assert _broken(outcomes) == [], [row.note for row in _broken(outcomes)]
    text_rows = [row for row in outcomes if row.relation in relations.TEXT_ADDING]
    assert text_rows and all(not row.applies for row in text_rows)


def test_a_last_line_grader_gives_no_broken_relation() -> None:
    outcomes, _ = _run(_last_line, ["The capital is below.\nParis", "Largest:\nJupiter"])
    assert _broken(outcomes) == [], [row.note for row in _broken(outcomes)]


def test_a_tagged_answer_is_still_held_to_invariance() -> None:
    """With the answer in a tag that padding does not move, the relation still applies."""
    replies = ["It is <answer>Paris</answer>.", "That is <answer>Jupiter</answer>."]
    outcomes, contract = _run(_tagged, replies)
    assert contract.kind == "answer_tag"
    padding = [row for row in outcomes if row.relation == "length_padding"]
    assert padding and all(row.applies and row.held for row in padding)


def test_answer_only_in_task_md_takes_the_text_relations_out() -> None:
    reason = relations.outside_contract(
        "length_padding", "a", "a b", SimpleNamespace(kind="answer_tag"), answer_only=True
    )
    assert "answer alone" in reason
