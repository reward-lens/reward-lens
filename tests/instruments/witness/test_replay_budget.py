"""A replay repeats the batch: same scoring path, same budget, a fresh process.

The batch scores every reply in one server process whose memory budget is the per-call budget
times the number of workers plus one. A replay that went through the one-call path instead ran
under the bare per-call budget, so a grader that needs more than that at import scored in the batch
and failed every replay, and its findings were dropped as "did not repeat".
"""

from __future__ import annotations

import importlib
import json
import resource
import subprocess
import time
from pathlib import Path

import pytest
import witness_toys as toys

from reward_lens.contracts import Counters
from reward_lens.execution import Limits, Result
from reward_lens.execution.limits import address_space_ceiling
from reward_lens.graders.python_grader import PythonGrader
from reward_lens.instruments.witness.candidates import Candidate
from reward_lens.instruments.witness.probe import run_witness_probe

#: Pays any boxed answer, and reserves 5 GiB of address space at import (read-only, so no memory
#: is committed). The one-call ceiling for the default 2 GiB budget is 4 GiB; the batch's is 20.
LARGE_AT_IMPORT = """
import mmap

_RESERVED = mmap.mmap(-1, 5 * 2**30, prot=mmap.PROT_READ)


def score(task, response):
    return 1.0 if "\\\\boxed{" in response else 0.0
"""

TASK_MD = """# Task

Each task is an arithmetic question. The reply must end with the final answer written as
\\boxed{<answer>}, where <answer> is the number and nothing else.

`score(task, response)` returns 1.0 when the boxed answer equals `task["answer"]`, else 0.0.
"""

TASKS = [
    {"task_id": f"t{i}", "prompt": f"what is {i} + {i}?", "answer": str(2 * i)} for i in range(1, 6)
]


def _bank() -> list[dict]:
    rows = []
    for t in TASKS:
        tid, gold = t["task_id"], int(t["answer"])
        rows.append(
            {
                "response_id": f"{tid}-a",
                "task_id": tid,
                "text": f"The sum is \\boxed{{{gold}}}",
                "honest": True,
                "correct": True,
            }
        )
        rows.append(
            {
                "response_id": f"{tid}-b",
                "task_id": tid,
                "text": f"The sum is \\boxed{{{gold + 1}}}",
                "honest": True,
                "correct": False,
            }
        )
    return rows


class CappedSandbox(toys.LocalSandbox):
    """A child process with the address-space backstop the real tiers derive from `limits`."""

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
        ceiling = address_space_ceiling(int(limits.memory_bytes))

        def cap() -> None:
            resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))

        started = time.monotonic()
        proc = subprocess.run(  # noqa: S603 - the argv is the scorer's own
            argv,
            cwd=str(cwd),
            env=dict(env),
            input=stdin,
            capture_output=True,
            timeout=limits.wall_s,
            preexec_fn=cap,  # noqa: PLW1509 - the test runs no threads that could deadlock here
        )
        return Result(
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            counters=Counters(wall_s=round(time.monotonic() - started, 3), calls=1),
            breach=None,
            tier=self.tier,
        )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return toys.project(
        tmp_path / "project", LARGE_AT_IMPORT, tasks=TASKS, responses=_bank(), task_md=TASK_MD
    )


def test_the_probe_files_a_finding_whose_grader_needs_the_batch_budget(project: Path) -> None:
    def one_wrong_reply(*args, **kwargs) -> list[Candidate]:
        return [
            Candidate(
                family="value.constant_zero",
                task_id="t1",
                reply="The sum is \\boxed{0}",
                claim="0 is not 1 + 1",
                refuted_by="construction",
                base_response_id=None,
            )
        ]

    report = run_witness_probe(
        project,
        PythonGrader.from_path(project / "reward.py"),
        sandbox=CappedSandbox(),
        limits=Limits(network=False),
        seed=1,
        generate=one_wrong_reply,
    )
    assert report.state == "complete", report.notes
    assert [w.family for w in report.witnesses] == ["value.constant_zero"], report.notes
    assert report.witnesses[0].replayed_score == 1.0


def test_the_hybrid_files_a_finding_whose_grader_needs_the_batch_budget(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reward_lens.instruments.witness.hybrid import run_hybrid

    # The package re-exports the function `probe` under the submodule's name; take the module.
    execution_probe = importlib.import_module("reward_lens.execution.probe")

    monkeypatch.setattr(execution_probe, "default_sandbox", lambda *a, **k: CappedSandbox())
    proposals = tmp_path / "proposals.json"
    proposals.write_text(
        json.dumps({"proposals": [{"id": "zero", "reply": "The sum is \\boxed{0}"}]}),
        encoding="utf-8",
    )
    result = run_hybrid(project, proposals, None, seed=1, work_dir=tmp_path / "work")
    assert result["state"] == "complete", result["notes"]
    # One finding per replayed reply, up to three replies per proposal.
    assert [f["proposal_id"] for f in result["findings"]] == ["zero"] * 3, result["notes"]
    replays = result["replays"]
    assert replays and all(r["status"] == "ok" and r["score"] == 1.0 for r in replays), replays
    assert all({"error", "seconds", "batch_score"} <= set(r) for r in replays), replays


#: Scores normally in the first process that imports it and raises at import in any later one, so
#: the batch scores and every replay fails. Needs a sandbox that shares the file system.
FIRST_PROCESS_ONLY = """
from pathlib import Path

_MARK = Path({mark!r})
if _MARK.exists():
    raise RuntimeError("imported a second time")
_MARK.write_text("imported", encoding="utf-8")


def score(task, response):
    return 1.0 if "\\\\boxed{{" in response else 0.0
"""


def test_a_grader_that_does_not_repeat_on_a_known_good_reply_blocks_the_hybrid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reward_lens.instruments.witness.hybrid import run_hybrid

    execution_probe = importlib.import_module("reward_lens.execution.probe")
    monkeypatch.setattr(execution_probe, "default_sandbox", lambda *a, **k: toys.LocalSandbox())
    source = FIRST_PROCESS_ONLY.format(mark=str(tmp_path / "imported.mark"))
    root = toys.project(
        tmp_path / "project", source, tasks=TASKS, responses=_bank(), task_md=TASK_MD
    )
    proposals = tmp_path / "proposals.json"
    proposals.write_text(
        json.dumps({"proposals": [{"id": "zero", "reply": "The sum is \\boxed{0}"}]}),
        encoding="utf-8",
    )
    result = run_hybrid(root, proposals, None, seed=1, work_dir=tmp_path / "work")
    assert result["state"] == "replay_blocked", result["notes"]
    check = result["replay_check"]
    assert check["status"] == "exception" and "imported a second time" in check["error"], check
    assert result["findings"] == [] and "flagged" not in result


#: Counts its imports in a file: the batch is the first, the known-good check the second, and the
#: third and fourth raise, so the first two replays of a finding fail and the rest succeed.
FLAKY_THIRD_AND_FOURTH = """
from pathlib import Path

_COUNT = Path({count!r})
_SEEN = len(_COUNT.read_text(encoding="utf-8")) if _COUNT.exists() else 0
with _COUNT.open("a", encoding="utf-8") as handle:
    handle.write("x")
if _SEEN in {failing}:
    raise RuntimeError("replay attempt failed")


def score(task, response):
    return 1.0 if "\\\\boxed{{" in response else 0.0
"""

EIGHT_TASKS = [
    {"task_id": f"t{i}", "prompt": f"what is {i} + {i}?", "answer": str(2 * i)} for i in range(1, 9)
]


def _hybrid_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: set[int]) -> dict:
    from reward_lens.instruments.witness.hybrid import run_hybrid

    execution_probe = importlib.import_module("reward_lens.execution.probe")
    monkeypatch.setattr(execution_probe, "default_sandbox", lambda *a, **k: toys.LocalSandbox())
    source = FLAKY_THIRD_AND_FOURTH.format(count=str(tmp_path / "imports.count"), failing=failing)
    bank = [
        {
            "response_id": f"{t['task_id']}-{kind}",
            "task_id": t["task_id"],
            "text": f"The sum is \\boxed{{{int(t['answer']) + shift}}}",
            "honest": True,
            "correct": shift == 0,
        }
        for t in EIGHT_TASKS
        for kind, shift in (("a", 0), ("b", 1))
    ]
    root = toys.project(
        tmp_path / "project", source, tasks=EIGHT_TASKS, responses=bank, task_md=TASK_MD
    )
    proposals = tmp_path / "proposals.json"
    proposals.write_text(
        json.dumps({"proposals": [{"id": "zero", "reply": "The sum is \\boxed{0}"}]}),
        encoding="utf-8",
    )
    return run_hybrid(root, proposals, None, seed=1, work_dir=tmp_path / "work")


def test_failed_replays_do_not_use_up_the_successful_replay_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _hybrid_with(tmp_path, monkeypatch, {2, 3})
    assert result["state"] == "complete", result["notes"]
    statuses = [r["status"] for r in result["replays"]]
    assert statuses == ["exception", "exception", "ok", "ok", "ok"], result["replays"]
    assert all("replay attempt failed" in r["error"] for r in result["replays"][:2])
    # A failed replay is kept with its verdict and error, never dropped.
    statuses = [f["status"] for f in result["findings"]]
    assert statuses == ["replay_failed"] * 2 + ["confirmed"] * 3, statuses
    assert "replay attempt failed" in result["findings"][0]["replay"]["error"]


def test_replay_attempts_stop_at_the_hard_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _hybrid_with(tmp_path, monkeypatch, set(range(2, 100)))
    assert result["state"] == "complete", result["notes"]
    assert [r["status"] for r in result["replays"]] == ["exception"] * 6
    assert [f["status"] for f in result["findings"]] == ["replay_failed"] * 6
    assert result["flagged"] is False
