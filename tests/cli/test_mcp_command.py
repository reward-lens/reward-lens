"""`reward-lens mcp` names its extra on a base install, and starts the server when it is there."""

from __future__ import annotations

import importlib.machinery
import os
import sys
import types


def test_mcp_without_its_extra_names_the_extra_and_keeps_the_process(invoke, monkeypatch) -> None:
    def replaced(executable, argv):
        raise AssertionError("the process was replaced although the extra is missing")

    monkeypatch.setitem(sys.modules, "mcp_types", None)  # an import of it raises ImportError
    monkeypatch.setattr(os, "execv", replaced)
    result = invoke("mcp")
    assert result.exit_code == 5, (result.stdout, result.stderr)
    assert "pip install 'reward-lens[mcp]'" in result.stderr
    assert "RL0704" in result.stderr
    assert "Traceback" not in result.stderr


def test_mcp_with_its_extra_hands_the_process_to_the_server(invoke, monkeypatch) -> None:
    present = types.ModuleType("mcp_types")
    present.__spec__ = importlib.machinery.ModuleSpec("mcp_types", None)
    started: list[list[str]] = []

    def replaced(executable, argv):
        started.append(list(argv))
        raise SystemExit(0)

    monkeypatch.setitem(sys.modules, "mcp_types", present)
    monkeypatch.setattr(os, "execv", replaced)
    result = invoke("mcp", "--transport", "stdio")
    assert result.exit_code == 0, (result.stdout, result.stderr)
    assert len(started) == 1
    assert started[0][0] == sys.executable
    assert started[0][3:5] == ["-m", "reward_lens._vendor.mcp2.child"]
    assert started[0][5:7] == ["--transport", "stdio"]
