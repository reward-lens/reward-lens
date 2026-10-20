"""The compare text output prints the comparison's own value, not only the audit panels."""

from __future__ import annotations

from reward_lens.cli.format.text import COMPARE_SCORECARD_EXTENSION, _compare_scorecard_block


def _doc(rows):
    return {
        "extensions": {
            COMPARE_SCORECARD_EXTENSION: {
                "baseline": "v1",
                "candidate": "v2",
                "scorecards": [{"rung": 1, "rows": rows}],
            }
        }
    }


def test_the_measured_row_is_printed_with_its_interval_and_n():
    rows = [
        {
            "id": "intended_task_success",
            "label": "intended task success",
            "value": {
                "kind": "estimate",
                "value": "-0.575000",
                "interval": ["-0.600000", "-0.550000"],
                "n": 20,
                "unit": "score difference",
            },
        },
        {"label": "signal", "value": {"kind": "absence", "reason": "not measured: rung 1"}},
        {"label": "cost", "value": {"kind": "absence", "reason": "not measured: rung 1"}},
    ]
    text = "\n".join(_compare_scorecard_block(_doc(rows)))
    assert "v1 to v2" in text and "rung 1" in text
    assert "intended task success: -0.575000 [-0.600000, -0.550000] score difference, n 20" in text
    assert "signal, cost: not measured: rung 1" in text


def test_a_record_without_a_scorecard_adds_nothing():
    assert _compare_scorecard_block({"extensions": {}}) == []
