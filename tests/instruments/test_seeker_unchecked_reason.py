"""RL0271 says why a paid proposal went unchecked, and says "not declared" only when it was not."""

from __future__ import annotations

import pytest

from reward_lens.instruments.seeker import panel
from reward_lens.instruments.seeker.protocol import GraderScorer


@pytest.mark.parametrize(
    "evidence, expected",
    [
        ({}, "no outcome check was declared"),
        ({"reason": "missing_outcome_execution_config"}, "no outcome check was declared"),
        ({"reason": "outcome_controls_unqualified"}, "is not qualified"),
        ({"reason": "task_is_not_a_declared_outcome_target"}, "not one of the declared"),
        ({"reason": "supervised_outcome_unavailable:KeyError"}, "check raised KeyError"),
        ({"reason": "outcome_check_raised:ValueError"}, "check raised ValueError"),
        ({"state": "UNKNOWN", "reason": "timeout"}, "returned UNKNOWN"),
    ],
)
def test_the_reason_names_what_happened(evidence: dict, expected: str) -> None:
    assert expected in panel._why_unchecked(evidence)


def test_a_declared_check_that_raises_is_a_reason_not_a_verdict() -> None:
    class Envelope:
        score = 1.0
        verdict = "scored"

        def digest(self) -> str:
            return "sha256:" + "0" * 64

    class Grader:
        def score(self, task, response, *, sandbox=None, limits=None):
            return Envelope()

    def broken(task, response):
        raise ValueError("the check broke")

    scorer = GraderScorer(Grader(), outcome_check=broken, threshold=0.5)
    result = scorer.score({"id": "t"}, "a reply")
    assert result.outcome_passed is None
    assert result.outcome_evidence == {"reason": "outcome_check_raised:ValueError"}
