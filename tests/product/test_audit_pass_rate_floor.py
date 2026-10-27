"""A failed pass-rate floor is named by a warning finding, never left as an unnamed failure."""

from __future__ import annotations

from types import SimpleNamespace

from reward_lens.product.audit.run import _pass_rate_floor_findings


def _floor(passed: bool, zero: list[str], unsampled: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        entry_id="validity.pass_rate_floor",
        check=SimpleNamespace(passed=passed),
        result={"zero_pass_tasks": zero, "unsampled_tasks": unsampled},
    )


def test_a_failed_floor_raises_one_warning_that_names_the_tasks() -> None:
    (finding,) = _pass_rate_floor_findings([_floor(False, ["t1", "t2"], ["t9"])])
    assert finding.code == "RL0235"
    assert finding.level == "warning"
    assert finding.entries == ["validity.pass_rate_floor"]
    assert finding.message.startswith("3 tasks have no sampled reply")
    assert "t1, t2, t9" in finding.message


def test_a_passed_floor_or_another_entry_raises_nothing() -> None:
    other = SimpleNamespace(
        entry_id="validity.flakiness", check=SimpleNamespace(passed=False), result={}
    )
    assert _pass_rate_floor_findings([_floor(True, [], []), other]) == []
