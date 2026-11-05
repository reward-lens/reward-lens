"""Shared helpers for the pack tests: the tiny fixture pack, copies of it, and the sandbox tier."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

TINY = Path(__file__).resolve().parents[1] / "fixtures" / "packs" / "tiny"


def rewrite_digests(directory: Path) -> None:
    """Record the current SHA-256 of every file `pack.json` lists, so only the edit under test
    differs from the fixture."""
    pack_file = directory / "pack.json"
    document = json.loads(pack_file.read_text(encoding="utf-8"))
    document["files_sha256"] = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in document["files_sha256"]
    }
    pack_file.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


@pytest.fixture
def tiny_copy(tmp_path: Path) -> Path:
    """A writable copy of the tiny pack."""
    destination = tmp_path / "tiny"
    shutil.copytree(TINY, destination, ignore=shutil.ignore_patterns("__pycache__"))
    return destination


@pytest.fixture(scope="session")
def confining_sandbox():
    """The sandbox the grader tests use on this machine, skipped where none confines the code."""
    from reward_lens.execution import default_sandbox, probe

    held = probe().tier_held
    if held == "T0":
        pytest.skip(
            "the only tier that held here is T0, which confines nothing, so no pack code is run"
        )
    return default_sandbox()


class UnconfinedSandbox:
    """A sandbox that reports T0. `validate_pack` must not run a pack's code in it."""

    tier = "T0"

    def run(self, *args, **kwargs):  # pragma: no cover - reaching this is the failure
        raise AssertionError("validate_pack ran pack code in a sandbox that confines nothing")
