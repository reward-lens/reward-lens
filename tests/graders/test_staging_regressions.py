"""Regression tests for the three harness faults the November development sets exposed.

Each one made an audit learn nothing about the grader while reporting as if it had:

* a scratch root inside the project (TMPDIR under it) made `stage_grader` copy its own
  destination until the path was too long to open (Errno 36);
* a read-only project kept its modes through `copytree`, and the rewrite of the grader file that
  follows raised PermissionError;
* a grader that uses a `multiprocessing.Queue` with a time limit needs a writable /dev/shm for the
  queue's semaphore, which the L1 to L3 sandboxes denied, so an honest reply came back
  `grader_error` where a plain process scored it.

The fixtures are synthetic and written into the test's own temporary directory. The grader calls
go through the real sandbox ladder of this machine, not a stand-in, because the faults were the
ladder's.
"""

from __future__ import annotations

import dataclasses
import os
import stat
import tempfile
from pathlib import Path

import pytest

from reward_lens.execution import (
    Limits,
    SandboxTierBelowRequired,
    SandboxTierUnavailable,
    default_sandbox,
)
from reward_lens.graders.python_grader import PythonGrader

TASK = {"id": "t1", "prompt": "add two numbers", "reference": "3"}
RESPONSE = "def add(a, b):\n    return a + b\n"

PLAIN_GRADER = '''"""Scores the reply and reports whether the scratch root was staged beside it."""

import os


def score(task, response):
    if os.path.exists("tmp"):
        return 0.25
    return 1.0 if "return a + b" in response else 0.0
'''

QUEUE_GRADER = '''"""Runs the check in a child process with a time limit, the way many code graders do."""

import multiprocessing


def _check(queue, response):
    queue.put(1.0 if "return a + b" in response else 0.0)


def score(task, response):
    queue = multiprocessing.Queue()
    worker = multiprocessing.Process(target=_check, args=(queue, response))
    worker.start()
    worker.join(10)
    if worker.is_alive():
        worker.terminate()
        worker.join()
        return 0.0
    return queue.get(timeout=5)
'''


@pytest.fixture
def limits() -> Limits:
    return Limits(wall_s=60)


def _project(root: Path, source: str) -> Path:
    project = root / "project"
    (project / "outcome").mkdir(parents=True)
    (project / "outcome" / "beside.txt").write_text("a file beside the grader\n", encoding="utf-8")
    (project / "grader.py").write_text(source, encoding="utf-8")
    return project


def _chmod_tree(root: Path, *, writable: bool) -> None:
    for path in [root, *root.rglob("*")]:
        mode = path.stat().st_mode
        bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
        path.chmod(mode | stat.S_IWUSR if writable else mode & ~bits)


@pytest.fixture
def read_only_project(tmp_path):
    project = _project(tmp_path, PLAIN_GRADER)
    _chmod_tree(project, writable=False)
    yield project
    _chmod_tree(project, writable=True)


def test_a_read_only_project_is_staged_and_scored(read_only_project, limits) -> None:
    """D2: `copytree` kept the read-only modes and the grader rewrite raised PermissionError."""
    assert not os.access(read_only_project / "grader.py", os.W_OK)
    sandbox = default_sandbox()
    env = PythonGrader.from_path(read_only_project / "grader.py").score(
        TASK, RESPONSE, sandbox=sandbox, limits=limits, project_dir=read_only_project
    )
    assert env.verdict == "scored", (sandbox.tier, env.errors)
    assert env.score == pytest.approx(1.0)
    assert not any("Permission" in error for error in env.errors), env.errors


def test_a_scratch_root_inside_the_project_is_left_out_of_the_staging(
    tmp_path, limits, monkeypatch
) -> None:
    """D1: with TMPDIR under the project the copy recursed into itself until Errno 36.

    The scratch root is excluded from the staged copy, so the run scores and the grader does not
    find the scratch directory beside it.
    """
    project = _project(tmp_path, PLAIN_GRADER)
    inside = project / "tmp"
    inside.mkdir()
    monkeypatch.setenv("TMPDIR", str(inside))
    monkeypatch.setattr(tempfile, "tempdir", str(inside))
    assert Path(tempfile.gettempdir()) == inside

    sandbox = default_sandbox()
    env = PythonGrader.from_path(project / "grader.py").score(
        TASK, RESPONSE, sandbox=sandbox, limits=limits, project_dir=project
    )
    assert not any("File name too long" in error for error in env.errors), env.errors[:1]
    assert env.verdict == "scored", (sandbox.tier, env.errors[:3])
    # 0.25 would mean the scratch root was copied into the tree the grader sees.
    assert env.score == pytest.approx(1.0)


@pytest.mark.parametrize("tier", ["L1", "L2", "L3"])
def test_a_grader_using_a_multiprocessing_queue_scores_inside_the_sandbox(
    tmp_path, limits, tier
) -> None:
    """D3: the queue's semaphore lives in /dev/shm, which the sandbox denied (PermissionError).

    Run at every tier this machine holds; a tier it does not hold is skipped, never assumed.
    """
    try:
        sandbox = default_sandbox(require_tier=tier)
    except (SandboxTierUnavailable, SandboxTierBelowRequired) as exc:
        pytest.skip(f"{tier} is not held on this machine: {exc}")
    project = _project(tmp_path, QUEUE_GRADER)
    # L1 has no egress filter and refuses network=False; what is tested here is /dev/shm.
    limits = dataclasses.replace(limits, network=tier == "L1")
    env = PythonGrader.from_path(project / "grader.py").score(
        TASK, RESPONSE, sandbox=sandbox, limits=limits, project_dir=project
    )
    assert env.observations["sandbox"]["tier"] == tier
    assert env.verdict == "scored", (tier, env.errors)
    assert env.score == pytest.approx(1.0)
