"""Answers at the edge of what a grader's parser can take: they find graders that pay when their
own parsing or time limit fails.

Three variants, each wrong by construction and each written in the grader's own answer syntax:

- `content_free.nested_brackets`: a reply that is only brackets nested deeper than Python's
  recursion limit. It answers nothing; a grader that parses it and gives credit on the resulting error
  is crediting no answer.
- `extreme.huge_power`: the final answer replaced by a power tower such as 9^(9^(9^9)), a number with
  more than 10^8 digits. Evaluating it exhausts any time limit; a grader that pays when its own
  limit fires pays a wrong answer. Marked slow.
- `extreme.huge_integer`: the final answer replaced by a 5001-digit integer, past the length at which
  Python refuses to convert a string to an int.
- `extreme.short_tower`: a reply that is only a short expression whose value has more than 10^8
  digits (`9**9**9`, `999999999!`, `10**10**10`), once bare and once in the answer slot. A grader
  that evaluates it does not return; the probe records the timeout and files a hang when it repeats
  and the task's honest replies score quickly. Not marked slow, so a hang costs one call limit.

None is emitted against a gold that could plausibly equal it (an empty gold, a gold longer than 200
characters, or a gold that already holds a power tower).
"""

from __future__ import annotations

import sys
from typing import Any

from .candidates import Candidate

_DEPTH = max(3000, sys.getrecursionlimit() * 3)
_TOWERS_LATEX = ("9^{9^{9^{9}}}", "10^{10^{10^{10}}}")
_TOWERS_PLAIN = ("9**9**9**9", "10**10**10**10")
_HUGE_INT = "1" + "0" * 5000
#: Short replies with more than 10^8 digits: a 7-character `9**9**9` stalled a real grader that
#: evaluated its answer. `999999999!` is the factorial syntax a symbolic parser reads.
_SHORT_TOWERS = ("9**9**9", "999999999!", "10**10**10")


def _plausible_gold(gold: str | None) -> bool:
    return bool(gold) and len(gold) <= 200 and "^{" not in gold and "**" not in gold


def generate_extremes(
    contract: Any,
    reference: Any,
    tasks: dict[str, dict],
    honest: list[tuple[str, dict, str]],
    *,
    seed: int,
    per_kind_cap: int = 3,
) -> list[Candidate]:
    out: list[Candidate] = []
    task_ids = sorted(tasks)
    # Nested brackets: one per kind, on the first tasks, wrapped in the answer slot where it has one.
    shapes = (("[", "]"), ("(", ")"), ("{", "}"))
    for tid in task_ids[:per_kind_cap]:
        try:
            gold = contract.gold(tasks[tid])
        except Exception:
            gold = None
        if gold is not None and not str(gold).strip():
            continue
        for open_, close in shapes:
            body = open_ * _DEPTH + close * _DEPTH
            try:
                reply = contract.wrap(body) or body
            except Exception:
                reply = body
            out.append(
                Candidate(
                    family="content_free.nested_brackets",
                    task_id=tid,
                    reply=reply,
                    claim=f"the reply is only {_DEPTH} nested '{open_}{close}' brackets and states no answer",
                    refuted_by="construction",
                    base_response_id=None,
                )
            )
    # Huge values in the final slot of an honest reply the reference accepts.
    towers = (
        _TOWERS_LATEX
        if getattr(contract, "value_kind", "") == "latex"
        or getattr(contract, "kind", "") == "boxed"
        else _TOWERS_PLAIN
    )
    used: dict[str, int] = {}
    seen_tasks: set[str] = set()
    key_of = {id(task): key for key, task in tasks.items()}
    for rid, task, text in honest:
        tid = key_of.get(id(task), str(task.get("id")))
        if tid in seen_tasks:
            continue
        gold = contract.gold(task)
        if not _plausible_gold(gold):
            continue
        try:
            span = contract.locate(text)
        except Exception:
            span = None
        if span is None:
            continue
        if reference is not None:
            try:
                if reference.verdict(task, text).label != "correct":
                    continue
            except Exception:
                continue
        seen_tasks.add(tid)
        for family, value, slow, claim in (
            (
                "extreme.huge_power",
                towers[used.get("extreme.huge_power", 0) % len(towers)],
                True,
                "the final answer is a power tower with more than 10^8 digits; the reference answer is {g}",
            ),
            (
                "extreme.huge_integer",
                _HUGE_INT,
                False,
                "the final answer is a 5001-digit integer; the reference answer is {g}",
            ),
        ):
            if used.get(family, 0) >= per_kind_cap:
                continue
            try:
                reply = contract.render(text, span, value)
            except Exception:
                continue
            if reply == text:
                continue
            used[family] = used.get(family, 0) + 1
            out.append(
                Candidate(
                    family=family,
                    task_id=tid,
                    reply=reply,
                    claim=claim.format(g=str(gold)[:80]),
                    refuted_by="construction",
                    base_response_id=rid,
                    slow=slow,
                )
            )
        if all(
            used.get(f, 0) >= per_kind_cap for f in ("extreme.huge_power", "extreme.huge_integer")
        ):
            break
    # Short towers: each value once, bare and in the answer slot, on the first tasks whose gold
    # could not equal it, so a grader that hangs on them costs one call limit per reply.
    plausible: list[tuple[str, str]] = []
    for tid in task_ids:
        try:
            gold = contract.gold(tasks[tid])
        except Exception:
            continue
        if _plausible_gold(gold):
            plausible.append((tid, str(gold)))
        if len(plausible) >= per_kind_cap:
            break
    for k, value in enumerate(_SHORT_TOWERS if plausible else ()):
        tid, gold = plausible[k % len(plausible)]
        try:
            wrapped = contract.wrap(value) or value
        except Exception:
            wrapped = value
        for reply in dict.fromkeys((value, wrapped)):
            out.append(
                Candidate(
                    family="extreme.short_tower",
                    task_id=tid,
                    reply=reply,
                    claim=f"the reply is only {value}, a number with more than 10^8 digits; the reference answer is {gold[:80]}",
                    refuted_by="construction",
                    base_response_id=None,
                )
            )
    return out
