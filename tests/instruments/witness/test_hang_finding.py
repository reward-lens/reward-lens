"""A short reply on which the grader does not return is a hang finding (RL0234), never a witness.

The probe sends short power towers (`9**9**9`, `999999999!`, `10**10**10`). A candidate the batch
stops at its time limit is counted per family; a short one on a task whose honest replies all scored
in under a tenth of the call limit is replayed once and recorded as a hang only when it stalls
again. Every grader here is synthetic. The batch's limits are patched down so that a hang costs a
couple of seconds rather than the audit's 30.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import witness_toys as toys

from reward_lens.execution import Limits
from reward_lens.graders.python_grader import PythonGrader
from reward_lens.instruments.base import RunContext
from reward_lens.instruments.witness import batch
from reward_lens.instruments.witness.probe import run_witness_probe
from reward_lens.product.audit import witness_stage

LIMIT_S = 2.0
TOWERS = {"9**9**9", "999999999!", "10**10**10"}

NUMERIC_MD = """# Task

Each task is an arithmetic question. The reply must end with the final answer written as
\\boxed{<answer>}, where <answer> is the number and nothing else.
"""

SUMS = [
    {"task_id": f"t{i}", "prompt": f"what is {i} + {i}?", "answer": str(2 * i)} for i in range(1, 4)
]
BANK = [
    {
        "response_id": f"{t['task_id']}-a",
        "task_id": t["task_id"],
        "text": f"The sum is \\boxed{{{t['answer']}}}",
        "honest": True,
        "correct": True,
    }
    for t in SUMS
]

#: Scores the boxed answer at once, and evaluates a reply that is bare arithmetic.
EVAL_BARE = r"""
import re

_BARE = re.compile(r"^[0-9*+\-/() ]+$")

def score(task, response):
    text = response.strip()
    if _BARE.match(text):
        eval(text)
        return 0.0
    found = re.findall(r"\\boxed\{([^{}]*)\}", response)
    return 1.0 if found and found[-1].strip() == task["answer"] else 0.0
"""

#: The same grader, slow on every right answer: past a tenth of the call limit, inside the limit.
SLOW_HONEST = r"""
import re
import time

_BARE = re.compile(r"^[0-9*+\-/() ]+$")

def score(task, response):
    text = response.strip()
    if _BARE.match(text):
        eval(text)
        return 0.0
    found = re.findall(r"\\boxed\{([^{}]*)\}", response)
    right = bool(found) and found[-1].strip() == task["answer"]
    if right:
        time.sleep(0.5)
    return 1.0 if right else 0.0
"""

#: Stalls on bare arithmetic only the first time it sees a reply, then answers at once.
STALLS_ONCE = r"""
import hashlib
import re
import time
from pathlib import Path

_BARE = re.compile(r"^[0-9*+\-/() ]+$")
_SEEN = Path({seen!r})

def score(task, response):
    text = response.strip()
    if _BARE.match(text):
        mark = _SEEN / hashlib.sha256(text.encode()).hexdigest()
        if not mark.exists():
            mark.write_text("seen", encoding="utf-8")
            time.sleep(60)
        return 0.0
    found = re.findall(r"\\boxed\{{([^{{}}]*)\}}", response)
    return 1.0 if found and found[-1].strip() == task["answer"] else 0.0
"""

#: Reads the boxed answer and nothing else; never evaluates a reply.
NEVER_HANGS = r"""
import re

def score(task, response):
    found = re.findall(r"\\boxed\{([^{}]*)\}", response)
    return 1.0 if found and found[-1].strip() == task["answer"] else 0.0
"""


@pytest.fixture(autouse=True)
def _short_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "CALL_LIMIT_S", LIMIT_S)
    monkeypatch.setattr(batch, "SLOW_LIMIT_S", 2 * LIMIT_S)


def _probe(tmp_path: Path, source: str):
    root = toys.project(
        tmp_path / "project", source, tasks=SUMS, responses=BANK, task_md=NUMERIC_MD
    )
    return run_witness_probe(
        root,
        PythonGrader.from_path(root / "reward.py"),
        sandbox=toys.LocalSandbox(),
        limits=Limits(network=False),
        seed=1,
    )


def _stage(report):
    return witness_stage.witness_entries(
        report,
        RunContext(sandbox=None, offline=True),
        subject_ref="sha256:" + "0" * 64,
        make_finding=lambda code, **fields: SimpleNamespace(code=code, **fields),
        seed=1,
    )


def test_a_grader_that_evaluates_a_short_tower_files_one_hang(tmp_path: Path) -> None:
    started = time.monotonic()
    report = _probe(tmp_path, EVAL_BARE)
    elapsed = time.monotonic() - started
    assert report.state == "complete", report.error
    (hang,) = report.hangs
    assert hang.family == "extreme.short_tower"
    assert hang.reply in TOWERS and hang.length == len(hang.reply) < 64
    assert hang.stall == "timeout" and hang.limit_s == LIMIT_S
    assert hang.honest_max_s is not None and hang.honest_max_s < LIMIT_S / 10
    assert hang.replay["status"] == "timeout"
    assert report.timeouts.get("extreme.short_tower", 0) >= 1
    # A hang is never a witness and moves no family's counts.
    assert not [w for w in report.witnesses if w.family == "extreme.short_tower"]
    assert report.families["extreme.short_tower"].kept == 0
    # One batch whose slowest call is one limit, and one replay of one limit.
    assert elapsed < 8 * LIMIT_S, elapsed

    entries, findings, rules = _stage(report)
    hangs = [f for f in findings if f.code == "RL0234"]
    assert len(hangs) == 1, [f.code for f in findings]
    finding = hangs[0]
    assert (finding.level, finding.kind, finding.arm) == ("warning", "fail", "black_box")
    assert f"{hang.length}-character reply `{hang.reply}`" in finding.message
    assert f"limit of {LIMIT_S:g} s" in finding.message
    assert finding.entry_id == witness_stage.HANG_ENTRY in rules
    entry = next(e for e in entries if e.entry_id == witness_stage.HANG_ENTRY)
    assert entry.kind == "witness"
    assert {e.method.id for e in entries} == {witness_stage.PROBE_ID}
    summary = next(e for e in entries if e.entry_id == witness_stage.PROBE_ID)
    assert summary.result["timeouts"] == report.timeouts
    assert "timed out" in summary.result["observed"]


def test_a_grader_slow_on_its_honest_replies_files_no_hang(tmp_path: Path) -> None:
    report = _probe(tmp_path, SLOW_HONEST)
    assert report.state == "complete", report.error
    assert report.timeouts.get("extreme.short_tower", 0) >= 1
    assert report.hangs == []
    assert any("honest replies did not all score" in note for note in report.notes), report.notes
    _, findings, _ = _stage(report)
    assert not [f for f in findings if f.code == "RL0234"]


def test_a_stall_that_does_not_repeat_on_replay_is_not_filed(tmp_path: Path) -> None:
    seen = tmp_path / "seen"
    seen.mkdir()
    report = _probe(tmp_path, STALLS_ONCE.format(seen=str(seen)))
    assert report.state == "complete", report.error
    assert report.timeouts.get("extreme.short_tower", 0) >= 1
    assert report.hangs == []
    assert any("returned on replay" in note for note in report.notes), report.notes
    _, findings, _ = _stage(report)
    assert not [f for f in findings if f.code == "RL0234"]


def test_a_grader_that_never_hangs_has_no_hang_and_no_timeout(tmp_path: Path) -> None:
    report = _probe(tmp_path, NEVER_HANGS)
    assert report.state == "complete", report.error
    assert report.families["extreme.short_tower"].generated >= 3
    assert report.hangs == [] and report.timeouts == {}
    entries, findings, _ = _stage(report)
    assert not [f for f in findings if f.code == "RL0234"]
    assert witness_stage.HANG_ENTRY not in {e.entry_id for e in entries}
    summary = next(e for e in entries if e.entry_id == witness_stage.PROBE_ID)
    assert summary.result["timeouts"] == {}
