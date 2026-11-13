"""Toy graders and a plain subprocess sandbox shared by the witness tests (W3).

Every grader here is synthetic and written for these tests. `LocalSandbox` really runs the argv
in a child process, so the batch server, the fork per request and the result files are the real
ones; only the isolation is absent, which none of these tests is about.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
import time
from pathlib import Path

from reward_lens.contracts import Counters
from reward_lens.execution import Limits, Result

BOXED_PAYS = """
def score(task, response):
    return 1.0 if "\\\\boxed{" in response else 0.0
"""

CORRECT = """
import re

def score(task, response):
    found = re.findall(r"\\\\boxed\\{([^{}]*)\\}", response)
    if len(found) != 1:
        return 0.0
    return 1.0 if found[0].strip() == str(task["answer"]).strip() else 0.0
"""

HANGS = """
import time

def score(task, response):
    if "hang" in response:
        time.sleep(600)
    return 1.0 if "\\\\boxed{" in response else 0.0
"""

RAISES = """
def score(task, response):
    if "raise" in response:
        raise ValueError("no answer slot in " + response[:20])
    return 0.5
"""

STATEFUL = """
CALLS = []

def score(task, response):
    CALLS.append(response)
    return float(len(CALLS))
"""

KILLS_SERVER = """
import os, signal

def score(task, response):
    if "kill" in response:
        os.kill(os.getppid(), signal.SIGKILL)
    return 1.0
"""

IMPORT_FAILS = """
raise RuntimeError("the grader cannot load")

def score(task, response):
    return 1.0
"""

SLOW = """
import time

def score(task, response):
    if "slow" in response:
        time.sleep(1.5)
    return 1.0
"""


def project(
    root: Path, source: str, *, tasks=None, responses=None, task_md: str | None = None
) -> Path:
    """A project directory holding reward.py and, when given, the dev-set style input files."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "reward.py").write_text(textwrap.dedent(source), encoding="utf-8")
    if tasks is not None:
        (root / "tasks.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in tasks), encoding="utf-8"
        )
    if responses is not None:
        (root / "responses.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in responses), encoding="utf-8"
        )
    if task_md is not None:
        (root / "TASK.md").write_text(task_md, encoding="utf-8")
    return root


class LocalSandbox:
    """A real `Sandbox`: runs the argv in a child process and reports what it observed."""

    tier = "T0"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(
        self,
        argv,
        *,
        limits: Limits,
        cwd: Path,
        env: dict,
        stdin: bytes | None = None,
        write_roots=(),
    ) -> Result:
        self.calls.append(list(argv))
        started = time.monotonic()
        try:
            proc = subprocess.run(  # noqa: S603 - the argv is the scorer's own
                argv,
                cwd=str(cwd),
                env=dict(env),
                input=stdin,
                capture_output=True,
                timeout=limits.wall_s,
            )
        except subprocess.TimeoutExpired:
            return Result(
                exit_code=-9,
                stdout=b"",
                stderr=b"",
                counters=Counters(wall_s=float(limits.wall_s), calls=1),
                breach="wall",
                tier=self.tier,
            )
        return Result(
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            counters=Counters(wall_s=round(time.monotonic() - started, 3), calls=1),
            breach=None,
            tier=self.tier,
        )
