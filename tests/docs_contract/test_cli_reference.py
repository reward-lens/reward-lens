"""The command reference page is generated, and the committed copy is the generated one.

`docs/content/cli.md` is written by `scripts/gen_cli_reference.py` from the command tree. A change
to a command or an option that is not followed by a run of the script fails here, with the command
that fixes it in the message.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "gen_cli_reference.py"


def generator():
    spec = importlib.util.spec_from_file_location("gen_cli_reference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def console_script() -> str:
    beside = Path(sys.executable).parent / "reward-lens"
    found = str(beside) if beside.exists() else shutil.which("reward-lens")
    if found is None:
        pytest.skip("the reward-lens console script is not installed beside this interpreter")
    return found


def test_the_tree_the_generator_reads_is_what_describe_prints():
    completed = subprocess.run(
        [console_script(), "describe", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout) == generator().load_tree()


def test_the_committed_command_reference_is_current():
    module = generator()
    expected = module.render(module.load_tree())
    current = module.PAGE.read_text(encoding="utf-8")
    assert current == expected, (
        "docs/content/cli.md is stale: run python scripts/gen_cli_reference.py and commit the page"
    )
