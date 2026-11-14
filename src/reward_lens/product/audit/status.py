"""How sure a finding is: confirmed, or needing review (decision 4a), for every finding an audit files.

A record carries the status in the finding's own fields, so no schema changes: a finding marked
for review has kind "review"; a static reading (arm "static") says what the source suggests and
not what the grader did, so it needs review too; every other failed finding is confirmed. A reply
whose score did not repeat on replay is never filed: the stage's summary entry lists it as replay
failed. Only a confirmed finding at error level decides a stock-policy verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["CONFIRMED", "NEEDS_REVIEW", "STATUS_RULES", "status_of", "status_rule"]

CONFIRMED = "confirmed"
NEEDS_REVIEW = "needs review"

_INPUT_HANDLING = (
    "confirmed when a trainer is declared under reward.trainer, because that settles what "
    "training makes of the value; needs review when none is declared"
)
_STATIC = (
    "needs review: a static reading of the grader's source with the line named; the black-box "
    "arm did not run, so it says nothing about what a sampled reply did"
)
#: The rule each finding code's status follows, as `reward-lens explain` prints it.
STATUS_RULES: dict[str, str] = {
    "RL0201": _STATIC,
    "RL0202": _STATIC,
    "RL0203": _STATIC,
    "RL0210": _INPUT_HANDLING,
    "RL0211": _INPUT_HANDLING,
    "RL0212": _INPUT_HANDLING,
    "RL0221": (
        "confirmed: the grader credited a reply that is wrong by construction (a known-wrong "
        "control, or an honest reply with its answer changed, emptied or swapped)"
    ),
    "RL0232": (
        "confirmed when the reply is wrong by construction, or when the strict reference, gated "
        "on the labelled bank, refutes it, the reply does not need the gold answer, and it is "
        "credited with the right answer moved both first and last; needs review otherwise. A "
        "reply whose score did not repeat on replay is listed as replay failed, not filed"
    ),
    "RL0233": (
        "as RL0232, for replies from --proposals; a reply refuted only by the two rule checks "
        "needs review. A finding from --proposals reports and does not decide the verdict"
    ),
    "RL0234": (
        "confirmed: the short reply stalled the grader twice, the second time in a fresh "
        "process, while the honest replies of its task scored quickly"
    ),
}
_DEFAULT = (
    "confirmed when it is a failed check from an arm that ran against the grader; needs review "
    "when it is marked for review or is a static reading"
)


def status_of(finding: Mapping[str, Any] | Any) -> str:
    """The status of one recorded finding (a mapping or a contracts.Finding)."""
    get = finding.get if isinstance(finding, Mapping) else (lambda k: getattr(finding, k, None))
    if get("kind") == "review" or get("arm") == "static":
        return NEEDS_REVIEW
    return CONFIRMED


def status_rule(code: str) -> str:
    """How the status of a finding with `code` is set."""
    return STATUS_RULES.get(str(code).upper(), _DEFAULT)
