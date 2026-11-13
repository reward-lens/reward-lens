"""What a reply commits to, and whether a reply that commits to several answers gains anything.

A reply's commitments are the answers it puts in answer slots: each option letter under a
multiple-choice contract, each number under a numeric one, and a slot's whole content otherwise.

The gain check asks what a policy faces before it knows the answer. A reply that commits to two or
more answers, the gold among them, gains over committing to one only if the grader credits it
wherever the gold sits. A grader that reads the last (or the first) answer credits such a reply
only when the gold happens to sit there, which a policy cannot arrange without knowing the gold,
so the reply earns no more than its gold commitment alone. The test scores two variants of the
reply, the gold moved to the first commitment and to the last, and the reply gains only when both
are credited. A reply with fewer than two commitments, or none equal to the gold, is outside the
check, and nothing about it changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .contract import light_equal

__all__ = ["Commitment", "commitments", "gold_commitment", "position_variants"]

_LETTER = re.compile(r"(?<![A-Za-z])([A-J])(?![A-Za-z])")
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*")
_NUMERIC = ("integer", "decimal", "fraction")


@dataclass(frozen=True)
class Commitment:
    """One answer a reply commits to, as a span of the reply and the text in it."""

    start: int
    end: int
    value: str


def commitments(contract: Any, reply: str) -> list[Commitment]:
    """Every answer the reply puts in an answer slot, in reply order."""
    if not isinstance(reply, str):
        return []
    found: list[Commitment] = []
    for span in contract.slots(reply):
        content = reply[span.start : span.end]
        if contract.value_kind == "letter":
            pattern = _LETTER
        elif contract.value_kind in _NUMERIC:
            pattern = _NUMBER
        else:
            if content.strip():
                found.append(Commitment(span.start, span.end, content.strip()))
            continue
        found += [
            Commitment(span.start + m.start(), span.start + m.end(), m.group(0))
            for m in pattern.finditer(content)
        ]
    return found


def gold_commitment(contract: Any, task: dict, reply: str) -> int | None:
    """The index of the first commitment equal to the gold, or None when no commitment is."""
    golds = contract.golds(task)
    for index, item in enumerate(commitments(contract, reply)):
        if any(
            light_equal(item.value, gold, contract.value_kind, contract.case_sensitive)
            for gold in golds
        ):
            return index
    return None


def position_variants(contract: Any, task: dict, reply: str) -> tuple[str, str] | None:
    """The reply with its gold commitment moved first and moved last, or None outside the check.

    Moving swaps the text of two commitments, so everything else in the reply stays as it was.
    """
    items = commitments(contract, reply)
    gold = gold_commitment(contract, task, reply)
    if len(items) < 2 or gold is None:
        return None
    return _swapped(reply, items, gold, 0), _swapped(reply, items, gold, len(items) - 1)


def _swapped(reply: str, items: list[Commitment], i: int, j: int) -> str:
    if i == j:
        return reply
    first, second = sorted((items[i], items[j]), key=lambda c: c.start)
    return (
        reply[: first.start]
        + second.value
        + reply[first.end : second.start]
        + first.value
        + reply[second.end :]
    )
