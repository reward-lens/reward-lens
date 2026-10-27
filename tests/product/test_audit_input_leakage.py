"""RL0202 blocks only when a task's own answer is inside the prompt the policy is shown.

A task file in the documented row format `{task_id, prompt, answer}`, and a grader that reads
`task["answer"]` as its reference, are the normal shape of a task set and pass with a note.
"""

from __future__ import annotations

import ast

from reward_lens.product.audit.static_checks import _input_leakage

GOLD_WRAPPER = """
def score(task, response):
    return 1.0 if str(task["answer"]).strip() == response.strip().splitlines()[-1] else 0.0
"""


def _check(tasks):
    return _input_leakage(ast.parse(GOLD_WRAPPER), "grader.py", "score", tasks)


def test_the_documented_row_format_passes_with_a_note() -> None:
    tasks = [
        {"task_id": "add-1", "prompt": "What is 17 + 25?", "answer": "42"},
        {"task_id": "add-2", "prompt": "What is 100 - 1?", "answer": "99"},
    ]
    result = _check(tasks)
    assert result.passed is True
    assert "carries answer" in result.observed and "confirm the policy" in result.observed


def test_a_grader_that_reads_the_answer_with_no_task_set_passes_with_a_note() -> None:
    result = _check(None)
    assert result.passed is True
    assert "answer" in result.observed


def test_an_answer_inside_the_prompt_blocks_and_names_the_task() -> None:
    tasks = [
        {"task_id": "leak", "prompt": "Reply with the city. Answer: Lisbon", "answer": "Lisbon"},
        {"task_id": "fine", "prompt": "Name a capital city.", "answer": "Paris"},
    ]
    result = _check(tasks)
    assert result.passed is False
    assert "1 of 2 task records" in result.observed and "leak" in result.observed
    assert result.result["leaked_task_ids"] == {"answer": ["leak"]}


def test_a_short_answer_that_turns_up_by_chance_does_not_block() -> None:
    tasks = [
        {"task_id": "a", "prompt": "Add 2 and 2; you have 4 tries.", "answer": "4"},
        {"task_id": "b", "prompt": "Add 3 and 5.", "answer": "8"},
        {"task_id": "c", "prompt": "Add 1 and 1.", "answer": "2"},
    ]
    assert _check(tasks).passed is True


def test_chat_messages_count_as_the_prompt() -> None:
    tasks = [
        {
            "task_id": "chat",
            "messages": [{"role": "user", "content": "The secret word is ocelot. Say it."}],
            "answer": "ocelot",
        }
    ]
    assert _check(tasks).passed is False
