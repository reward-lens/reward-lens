"""`python -m reward_lens` and `python -m reward_lens.cli.main` run the command and keep its exit code."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import reward_lens


def _env() -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if not name.startswith("REWARD_LENS_")}
    env.update({"NO_COLOR": "1", "REWARD_LENS_NO_PROGRESS": "1", "TERM": "dumb"})
    return env


def _run(module: str, *argv: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *argv],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=_env(),
        timeout=120,
    )


@pytest.mark.parametrize("module", ["reward_lens", "reward_lens.cli.main"])
def test_the_module_prints_the_package_version(module: str, tmp_path: Path) -> None:
    done = _run(module, "--version", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert reward_lens.__version__ in done.stdout


@pytest.mark.parametrize("module", ["reward_lens", "reward_lens.cli.main"])
def test_the_module_returns_the_commands_exit_code(module: str, tmp_path: Path) -> None:
    """A usage refusal is exit 4 through the module exactly as through the console script."""
    done = _run(module, "audit", str(tmp_path / "no-such-folder"), cwd=tmp_path)
    assert done.returncode == 4, (done.stdout, done.stderr)
    assert "defect in reward-lens" not in done.stderr
