"""The witness stage leaves one method, so an audit can name it before anything runs."""

from __future__ import annotations

from reward_lens.product.audit import witness_stage
from reward_lens.product.audit.run import _planned_project_method_ids


class _Corpus:
    def __init__(self, rollouts):
        self.rollouts = rollouts


def test_the_planner_names_the_probe_method_when_there_is_a_bank():
    planned = _planned_project_method_ids((), corpus=_Corpus((object(),)), witness=True)
    assert witness_stage.PLANNED_METHOD in planned


def test_the_planner_leaves_it_out_without_a_bank_or_with_the_probe_off():
    assert witness_stage.PLANNED_METHOD not in _planned_project_method_ids(
        (), corpus=_Corpus(()), witness=True
    )
    assert witness_stage.PLANNED_METHOD not in _planned_project_method_ids(
        (), corpus=_Corpus((object(),)), witness=False
    )


def test_the_planned_method_is_the_probe_id_at_the_stage_version():
    assert witness_stage.PLANNED_METHOD == f"{witness_stage.PROBE_ID}@{witness_stage.VERSION}"
    assert witness_stage.PROBE_ID == "soundness.witness.probe"


def test_a_changed_rule_constant_changes_the_method_identity(monkeypatch) -> None:
    """A stored record made under other witness rules is not reused as current (AUD-125)."""
    from types import SimpleNamespace

    from reward_lens.instruments.witness import common

    before = common.rules_digest()
    monkeypatch.setattr(common, "PARTIAL_MARGIN", common.PARTIAL_MARGIN + 0.01)
    after = common.rules_digest()
    assert before != after

    def method_digest() -> str:
        ctx = SimpleNamespace(absence=lambda *a, **k: k["method"])
        return witness_stage.not_run(
            ctx, subject_ref="sha256:" + "0" * 64, seed=1, reason="r", remedy="m"
        ).params_digest

    monkeypatch.setattr(common, "PARTIAL_MARGIN", common.PARTIAL_MARGIN - 0.01)
    first = method_digest()
    monkeypatch.setattr(common, "PARTIAL_MARGIN", common.PARTIAL_MARGIN + 0.02)
    assert method_digest() != first
