"""The hybrid executor leaves nothing of the user's behind unless asked to keep its work."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import witness_toys as toys

from reward_lens.instruments.witness import hybrid


def test_the_default_work_directory_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    root = toys.project(tmp_path / "project", toys.BOXED_PAYS, tasks=[], responses=[])
    proposals = tmp_path / "proposals.json"
    proposals.write_text(json.dumps({"proposals": [{"reply": "x"}]}), encoding="utf-8")
    result = hybrid.run_hybrid(root, proposals, None)
    assert result["state"] == "no_bank"
    assert not list(temp.glob("rl-hybrid-*")), "the work directory was left behind"


def test_keep_work_keeps_it_and_says_where(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    root = toys.project(tmp_path / "project", toys.BOXED_PAYS, tasks=[], responses=[])
    proposals = tmp_path / "proposals.json"
    proposals.write_text(json.dumps({"proposals": [{"reply": "x"}]}), encoding="utf-8")
    result = hybrid.run_hybrid(root, proposals, None, keep_work=True)
    (kept,) = temp.glob("rl-hybrid-*")
    assert result["work_dir"] == str(kept)
