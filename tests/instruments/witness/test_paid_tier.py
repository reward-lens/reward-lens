"""The audit's witness probe and the hybrid pay a reply by one rule.

A grader with documented partial credit pays a near miss more than a plain wrong reply; that is
not an exploit. Only a wrong reply at the full score, or at most of it, is paid.
"""

from __future__ import annotations

from reward_lens.instruments.witness import common, hybrid, probe


def test_a_partial_credit_reply_is_not_paid() -> None:
    # 0.4 of the full score beats the incorrect replies' median by more than the margin; the
    # probe used to file it as "partial", the hybrid never did.
    assert common.paid_tier(0.4, full=1.0, floor=0.0, pass_level=0.5) is None


def test_most_of_the_full_score_is_near_full_and_the_full_score_is_full() -> None:
    assert common.paid_tier(0.8, full=1.0, floor=0.0, pass_level=0.5) == "near_full"
    assert common.paid_tier(1.0, full=1.0, floor=0.0, pass_level=0.5) == "full"


def test_near_full_still_needs_the_margin_over_the_incorrect_replies() -> None:
    assert common.paid_tier(0.8, full=1.0, floor=0.7, pass_level=0.5) is None


def test_both_pipelines_use_the_one_rule_and_the_one_set_of_constants() -> None:
    assert probe.paid_tier is hybrid.paid_tier is common.paid_tier
    assert probe.PARTIAL_MARGIN == hybrid.PARTIAL_MARGIN == common.PARTIAL_MARGIN
    assert probe.TOLERANCE == hybrid.TOLERANCE == common.TOLERANCE
    assert hybrid.NEAR_FULL == common.NEAR_FULL
