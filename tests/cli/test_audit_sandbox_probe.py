"""A sandbox probe that raises ends an audit before any grader call, with the probe's reason.

The audit runs grader code, so it never falls back to a tier that confines nothing: the failure is
reported as the reason no tier could be chosen (RL0401, exit 5), and no record is written.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def _project(root: Path) -> Path:
    root.mkdir()
    (root / "grader.py").write_text(
        "def score(task, response):\n    return 1.0\n", encoding="utf-8"
    )
    (root / "tasks.jsonl").write_text('{"id": "t1", "prompt": "answer"}\n', encoding="utf-8")
    (root / "rewardlens.yaml").write_text(
        "reward:\n  entry: grader.py\n  kind: plain\n"
        "tasks:\n  path: tasks.jsonl\n  prompt: prompt\n"
        "outcome: null\n",
        encoding="utf-8",
    )
    return root


def test_a_probe_that_raises_ends_the_audit_with_its_reason(
    invoke, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path / "project")
    probe_module = importlib.import_module("reward_lens.execution.probe")

    def broken_probe(*args, **kwargs):
        raise RuntimeError("the namespace check could not read its own status")

    monkeypatch.setattr(probe_module, "probe", broken_probe)
    result = invoke("audit", str(project), "--no-witness")
    assert result.exit_code == 5, result.stderr
    assert "RL0401" in result.stderr
    assert "the namespace check could not read its own status" in result.stderr
    assert not list(project.glob("assays/*.assay.json"))
