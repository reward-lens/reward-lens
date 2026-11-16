"""The README's first run, executed as it is printed.

A fenced block in `README.md` that follows the comment `<!-- first-run -->` is a list of commands
a reader copies. Every `reward-lens` line in such a block ends with a shell comment `# exit N`,
which is the exit code the README states for it. A block that follows
`<!-- first-run file: PATH -->` is a file the reader creates.

The slow test writes those files and runs those commands in order, in one temporary folder with
a temporary home directory and every proxy variable pointed at a closed port, and holds each
command to the code the README states. When the README and the tool disagree, one of them is
wrong, and the fix is never to edit the expected code here: there is none here to edit.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"

MARKER = re.compile(r"^<!-- first-run(?: file: (?P<path>\S+))? -->$")
STATED_EXIT = re.compile(r"#\s*exit (?P<code>\d+)\b")

#: The modules behind the `trace` extra. Without them `trace` refuses, which the README says.
TRACE_EXTRA = ("pyarrow", "numpy", "scipy")

#: Seconds one command may take. The two audits take about a minute each on a laptop.
TIMEOUT = 900


@dataclass(frozen=True)
class Step:
    kind: str  # "file", "cd" or "run"
    line: int  # 1-based line of the README
    text: str  # the path of a file, the folder of a cd, or the command as printed
    body: str = ""  # the content of a file
    stated: int | None = None  # the exit code the README states for a command


def steps() -> list[Step]:
    """Every marked block of the README, in reading order, as files, `cd` lines and commands."""
    lines = README.read_text(encoding="utf-8").split("\n")
    found: list[Step] = []
    index = 0
    while index < len(lines):
        marker = MARKER.match(lines[index].strip())
        index += 1
        if marker is None:
            continue
        assert lines[index].startswith("```"), f"README line {index + 1}: no fenced block follows"
        start = index + 1
        end = next(i for i in range(start, len(lines)) if lines[i].startswith("```"))
        if marker["path"]:
            found.append(Step("file", start, marker["path"], "\n".join(lines[start:end]) + "\n"))
        else:
            for offset, raw in enumerate(lines[start:end]):
                if not raw.strip():
                    continue
                words = shlex.split(raw, comments=True)
                if words[0] == "cd":
                    found.append(Step("cd", start + offset + 1, words[1]))
                    continue
                stated = STATED_EXIT.search(raw)
                found.append(
                    Step(
                        "run",
                        start + offset + 1,
                        raw.split("#")[0].strip(),
                        stated=int(stated["code"]) if stated else None,
                    )
                )
        index = end + 1
    return found


def commands() -> list[Step]:
    return [step for step in steps() if step.kind == "run"]


def test_the_readme_marks_its_first_run() -> None:
    assert commands(), "README.md has no block marked <!-- first-run -->"


def test_every_command_is_a_reward_lens_command_with_a_stated_exit_code() -> None:
    for step in commands():
        assert step.text.startswith("reward-lens "), (
            f"README line {step.line}: a first-run block runs only reward-lens and cd: {step.text}"
        )
        assert step.stated is not None, (
            f"README line {step.line} states no exit code; end the line with '# exit N'"
        )


@pytest.mark.parametrize("command", ["audit", "compare", "trace", "improve"])
def test_the_countdown_example_is_walked_through(command: str) -> None:
    """The four commands each run on the Countdown example, in a folder its `init` wrote."""
    made = [step.text for step in commands() if " init --example countdown " in f"{step.text} "]
    assert made, "no first-run block starts the Countdown example"
    assert any(step.text.split()[1] == command for step in commands()), (
        f"no first-run block runs reward-lens {command}"
    )


def test_files_stay_inside_the_folder() -> None:
    depth = 0
    for step in steps():
        path = Path(step.text)
        leaves = f"README line {step.line}: {step.text} leaves the reader's folder"
        if step.kind == "file":
            assert not path.is_absolute() and ".." not in path.parts, leaves
        elif step.kind == "cd":
            assert not path.is_absolute(), leaves
            depth += sum(-1 if part == ".." else 1 for part in path.parts)
            assert depth >= 0, leaves


def console_script() -> str:
    beside = Path(sys.executable).parent / "reward-lens"
    found = str(beside) if beside.exists() else shutil.which("reward-lens")
    assert found, "the reward-lens console script is not installed in this environment"
    return found


def first_run_environment(home: Path) -> dict[str, str]:
    """The caller's environment with a new home, no reward-lens settings and no way out."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("REWARD_LENS_", "XDG_")) and "proxy" not in name.lower()
    }
    closed = "http://127.0.0.1:9"
    env.update(HOME=str(home), HTTP_PROXY=closed, HTTPS_PROXY=closed, ALL_PROXY=closed)
    env.update(http_proxy=closed, https_proxy=closed, all_proxy=closed, NO_PROXY="", no_proxy="")
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


@pytest.mark.slow
def test_each_command_ends_with_the_exit_code_the_readme_states(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    script = console_script()
    top = tmp_path_factory.mktemp("first-run")
    home = top / "home"
    work = top / "work"
    home.mkdir()
    work.mkdir()
    env = first_run_environment(home)
    has_trace_extra = all(importlib.util.find_spec(name) for name in TRACE_EXTRA)
    here = work.resolve()
    wrong: list[str] = []
    for step in steps():
        if step.kind == "file":
            target = here / step.text
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(step.body, encoding="utf-8")
            continue
        if step.kind == "cd":
            here = (here / step.text).resolve()
            assert here.is_dir(), f"README line {step.line}: cd {step.text} names no folder"
            continue
        argv = shlex.split(step.text)
        if argv[1] == "trace" and not has_trace_extra:
            continue  # the README says trace needs the extra; a base install is tested elsewhere
        completed = subprocess.run(
            [script, *argv[1:]],
            cwd=here,
            env=env,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
        )
        if completed.returncode != step.stated:
            tail = (completed.stderr or completed.stdout).strip()[-600:]
            wrong.append(
                f"README line {step.line}: `{step.text}` exited {completed.returncode}, "
                f"the README states {step.stated}\n{tail}"
            )
    assert not wrong, "\n\n".join(wrong)
