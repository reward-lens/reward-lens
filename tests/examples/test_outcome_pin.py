"""The example's outcome pin is the subject the audit plans, and `repin` rewrites it to that.

The example writer, the audit and `reward-lens outcome repin` compute the pin through one helper
(`reward_lens.product.audit.outcome_pin`). These tests run no audit: they check that the pin the
writer stores is the one the audit plans, under either witness setting, and that `repin` restores
it after the grader changes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from reward_lens import contracts
from reward_lens.graders.python_grader import PythonGrader
from reward_lens.product.audit.outcome_pin import (
    _project_corpus,
    accepted_subject_refs,
    project_subject_ref,
    repin,
)
from reward_lens.store.project import Project


def _declaration(root: Path) -> dict:
    return json.loads((root / "outcome" / "execution.json").read_text(encoding="utf-8"))


def test_the_example_pin_is_the_subject_a_default_audit_plans(demo) -> None:
    project = Project.open(demo.root)
    assert _declaration(demo.root)["subject_ref"] == project_subject_ref(project, witness=True)


def test_the_audit_accepts_the_example_pin_with_the_witness_stage_off(demo) -> None:
    project = Project.open(demo.root)
    corpus, response_bank = _project_corpus(project)
    expected, others = accepted_subject_refs(
        project, corpus, response_bank=response_bank, witness=False
    )
    pinned = _declaration(demo.root)["subject_ref"]
    # The witness stage adds a method, so the two plans differ, and the pin is still accepted.
    assert expected != pinned
    assert pinned in others


@pytest.fixture
def copy(demo, tmp_path: Path) -> Path:
    root = tmp_path / "project"
    shutil.copytree(demo.root, root, ignore=shutil.ignore_patterns("assays", ".reward-lens"))
    return root


def test_repin_after_a_grader_edit_restores_the_planned_subject(copy: Path) -> None:
    before = _declaration(copy)
    grader = copy / "grader.py"
    grader.write_text(grader.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    assert before["subject_ref"] != project_subject_ref(Project.open(copy), witness=True)

    result = repin(copy)

    after = _declaration(copy)
    assert result.changed
    assert result.previous_subject_ref == before["subject_ref"]
    assert after["subject_ref"] == result.subject_ref
    assert after["subject_ref"] == project_subject_ref(Project.open(copy), witness=True)
    assert (
        after["audited_grader"]["source_digest"]
        == PythonGrader.from_path(grader).describe().source_digest
    )
    # Only the pin and the grader digest moved; the check and its controls are as declared.
    for key in ("check", "controls", "target", "evaluator", "candidate_owner"):
        assert after[key] == before[key]
    assert repin(copy).changed is False


def test_repin_without_witness_writes_the_other_accepted_pin(copy: Path) -> None:
    result = repin(copy, witness=False)
    assert result.changed
    assert _declaration(copy)["subject_ref"] == project_subject_ref(
        Project.open(copy), witness=False
    )


def test_repin_refuses_a_project_with_no_declared_outcome_execution(copy: Path) -> None:
    config = copy / "rewardlens.yaml"
    lines = config.read_text(encoding="utf-8").splitlines()
    config.write_text(
        "\n".join(line for line in lines if not line.strip().startswith("execution:")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(contracts.UsageError, match="declares no outcome execution"):
        repin(copy)
