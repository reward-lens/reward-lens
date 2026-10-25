"""The release matrix runner: stopping, keeping going, and where its temporary files go."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "run_release_matrix.py"

RED = "def test_red():\n    assert False\n"
GREEN = """import os
import pathlib


def test_green(tmp_path):
    seen = pathlib.Path(os.environ["RUNNER_TEST_SEEN"])
    seen.write_text(f"{tmp_path}\\n{os.environ['TMPDIR']}\\n", encoding="utf-8")
"""


def _tree(root: Path) -> None:
    """Two groups in run order: `tests/a` fails, `tests/b` passes and records what it saw."""
    (root / "tests" / "a").mkdir(parents=True)
    (root / "tests" / "b").mkdir()
    (root / "tests" / "a" / "test_red.py").write_text(RED, encoding="utf-8")
    (root / "tests" / "b" / "test_green.py").write_text(GREEN, encoding="utf-8")
    matrix = {"profiles": {"two": {"suites": ["tests/a", "tests/b"]}}}
    (root / "matrix.json").write_text(json.dumps(matrix), encoding="utf-8")


def _run(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ, RUNNER_TEST_SEEN=str(root / "seen.txt"))
    return subprocess.run(
        [sys.executable, str(RUNNER), "two", "--matrix", "matrix.json", *arguments],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_the_default_stops_at_the_first_failed_group(tmp_path: Path) -> None:
    _tree(tmp_path)
    result = _run(tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAILED (exit 1) tests/a" in result.stdout
    assert "1 of 2 groups failed; stopped at the first failure" in result.stdout
    assert not (tmp_path / "seen.txt").exists()


def test_keep_going_runs_every_group_and_still_fails(tmp_path: Path) -> None:
    _tree(tmp_path)
    result = _run(tmp_path, "--keep-going")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAILED (exit 1) tests/a" in result.stdout
    assert "1 of 2 groups failed; every group ran" in result.stdout
    assert (tmp_path / "seen.txt").exists()


def test_basetemp_holds_each_group_and_the_temp_directory(tmp_path: Path) -> None:
    _tree(tmp_path)
    base = tmp_path / "bt"
    result = _run(tmp_path, "--keep-going", "--basetemp", str(base))
    assert result.returncode == 1, result.stdout + result.stderr
    test_directory, temp_directory = (tmp_path / "seen.txt").read_text("utf-8").splitlines()
    assert Path(test_directory).is_relative_to(base / "g02")
    assert Path(temp_directory) == base / "tmp"


def test_list_prints_the_commands_and_runs_nothing(tmp_path: Path) -> None:
    _tree(tmp_path)
    base = tmp_path / "bt"
    result = _run(tmp_path, "--list", "--basetemp", str(base), "--timeout", "0")
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("RUN ")]
    assert len(lines) == 2
    assert f"--basetemp={base / 'g01'} tests/a" in lines[0]
    assert "--timeout" not in result.stdout
    assert not base.exists()
    assert not (tmp_path / "seen.txt").exists()
