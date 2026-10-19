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
