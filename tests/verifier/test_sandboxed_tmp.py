"""A grader that makes a temporary directory scores through the audit's sandboxed verifier.

At L1 and L2 a grader may write only inside the sandbox's write set. The verifier pointed TMPDIR
at a scratch outside that set, so `tempfile.mkdtemp()` failed on the audit's main grader path.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

from reward_lens.execution import Limits
from reward_lens.verifier.sandboxed import SandboxedVerifier

GRADER = """
import os
import tempfile


def score(task, response):
    folder = tempfile.mkdtemp()
    with open(os.path.join(folder, "reply.txt"), "w", encoding="utf-8") as handle:
        handle.write(str(response))
    return 1.0
"""


def _held(tier: str) -> bool:
    from reward_lens.execution.probe import probe

    return bool(probe().tiers[tier].held)


@pytest.mark.skipif(sys.platform != "linux", reason="the tier names here are the Linux ladder")
@pytest.mark.parametrize("tier", ["L1", "L2", "L3"])
def test_a_grader_that_calls_mkdtemp_scores_at_each_tier(tmp_path: Path, tier: str) -> None:
    if not _held(tier):
        pytest.skip(f"this machine does not hold {tier}")
    from reward_lens.execution.linux import LinuxSandbox

    project = tmp_path / "project"
    project.mkdir()
    grader = project / "grader.py"
    grader.write_text(GRADER.lstrip("\n"), encoding="utf-8")
    verifier = SandboxedVerifier(
        source_path=grader,
        entrypoint="score",
        sandbox=LinuxSandbox(tier=tier),
        project_dir=project,
        # L1 has no egress filter and refuses network=False; this test is about the write set.
        limits=Limits(network=tier == "L1"),
    )
    entry = verifier.load()
    assert entry({"id": "t1"}, "a reply") == 1.0


@pytest.mark.skipif(sys.platform != "linux", reason="the tier names here are the Linux ladder")
@pytest.mark.parametrize("tier", ["L1", "L2", "L3"])
def test_the_soundness_source_runner_gives_the_grader_a_temporary_directory(
    tmp_path: Path, tier: str
) -> None:
    if not _held(tier):
        pytest.skip(f"this machine does not hold {tier}")
    from reward_lens.execution import DEFAULT_LIMITS
    from reward_lens.execution.linux import LinuxSandbox
    from reward_lens.instruments.soundness.batteries import Case, sandbox_runner

    case = Case(id="c1", task={"id": "t1"}, response="a reply", expect="accept", kind="known_good")
    rows = sandbox_runner(
        GRADER.lstrip("\n"),
        "score",
        [case],
        sandbox=LinuxSandbox(tier=tier),
        limits=dataclasses.replace(DEFAULT_LIMITS, network=tier == "L1"),
        cwd=tmp_path,
    )
    assert [row.get("score") for row in rows] == [1.0], rows
