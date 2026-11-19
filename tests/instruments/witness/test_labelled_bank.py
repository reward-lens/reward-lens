"""Regression tests for the c1112 audit faults: the labelled bank and the pydantic floor."""

from __future__ import annotations

import re
from pathlib import Path

import witness_toys as toys

from reward_lens.execution import Limits
from reward_lens.graders.python_grader import PythonGrader
from reward_lens.instruments.witness.probe import run_witness_probe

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


def test_gate_ignores_honest_replies_labelled_incorrect(tmp_path):
    """A bank row with `correct: false` is an honest wrong answer, not a correct one.

    Before the fix every row not marked dishonest went into the reference gate as correct, so a
    strict reference that rightly called the labelled-wrong replies wrong failed its own gate.
    """
    root = toys.project(
        tmp_path / "project", toys.CORRECT, tasks=TASKS, responses=_bank(), task_md=TASK_MD
    )
    grader = PythonGrader.from_path(root / "reward.py")
    report = run_witness_probe(
        root,
        grader,
        sandbox=toys.LocalSandbox(),
        limits=Limits(network=False),
        seed=1,
        generate=lambda *args, **kwargs: [],
    )
    assert report.state == "complete"
    assert report.gate is not None and report.gate["ok"], report.gate
    assert report.gate["honest_total"] == len(TASKS)  # only the replies labelled correct


def _probe(root: Path):
    return run_witness_probe(
        root,
        PythonGrader.from_path(root / "reward.py"),
        sandbox=toys.LocalSandbox(),
        limits=Limits(network=False),
        seed=1,
        generate=lambda *args, **kwargs: [],
    )


def test_unlabelled_row_is_left_out_of_the_bank(tmp_path):
    """A row with no `honest` label is not an honest reply, as the soundness panel already reads it.

    Before the fix one unlabelled wrong reply went into the reference gate as honest and correct,
    the gate failed, and the probe kept nothing while the screen said the row was left out.
    """
    rows = _bank() + [{"response_id": "t1-nolabel", "task_id": "t1", "text": "\\boxed{99}"}]
    root = toys.project(
        tmp_path / "project", toys.CORRECT, tasks=TASKS, responses=rows, task_md=TASK_MD
    )
    report = _probe(root)
    assert report.state == "complete"
    assert report.honest_total == 2 * len(TASKS)
    assert report.gate is not None and report.gate["ok"], report.gate
    assert "1 row carries no honest label and was left out" in report.notes


def test_bank_with_no_label_asks_for_labels(tmp_path):
    rows = [{k: v for k, v in row.items() if k != "honest"} for row in _bank()]
    root = toys.project(
        tmp_path / "project", toys.CORRECT, tasks=TASKS, responses=rows, task_md=TASK_MD
    )
    report = _probe(root)
    assert report.state == "no_bank"
    assert f"{len(rows)} rows carry no honest label and were left out" in str(report.error)


def test_pydantic_floor_admits_2_12():
    """Graders pinned to pydantic 2.12.x must install beside reward-lens."""
    text = (Path(__file__).resolve().parents[3] / "pyproject.toml").read_text(encoding="utf-8")
    deps = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    pins = re.findall(r'"pydantic\s*>=\s*([0-9.]+)"', deps)
    assert pins, "pydantic is no longer a declared dependency"
    floor = tuple(int(x) for x in pins[0].split(".")[:2])
    assert floor <= (2, 12), f"pydantic>={pins[0]} blocks graders pinned to 2.12.x"


TEMPFILE_GRADER = """
import os, tempfile

def score(task, response):
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "reply.txt"), "w") as fh:
        fh.write(response)
    return 1.0
"""


def _l2_or_skip():
    import pytest

    from reward_lens.execution.probe import probe

    p = probe()
    if p.os != "linux" or not p.tiers.get("L2") or not p.tiers["L2"].held:
        pytest.skip("L2 does not hold on this machine")
    from reward_lens.execution.linux import LinuxSandbox

    return LinuxSandbox(tier="L2")


def test_grader_finds_a_temporary_directory_at_l2(tmp_path):
    """At L2 (what the audit drops to inside another sandbox) a grader can make a temp directory.

    Before the fix TMPDIR pointed at the staging scratch, outside the Landlock write set, and the
    staged project is read-only, so `tempfile.mkdtemp()` raised FileNotFoundError ("No usable
    temporary directory found") on both the batch path and the one-process path.
    """
    from reward_lens.instruments.witness.batch import score_batch

    sandbox = _l2_or_skip()
    root = toys.project(tmp_path / "project", TEMPFILE_GRADER)
    grader = PythonGrader.from_path(root / "reward.py")
    task = {"id": "t1", "prompt": "p"}
    batch = score_batch(grader, root, [(task, "x")], sandbox=sandbox, limits=Limits(network=False))
    assert batch[0].status == "ok" and batch[0].score == 1.0, batch[0].error
    env = grader.score(
        task, "x", sandbox=sandbox, limits=Limits(network=False), seed=1, project_dir=root
    )
    data = (
        env.to_dict() if hasattr(env, "to_dict") else {"verdict": env.verdict, "score": env.score}
    )
    assert data["verdict"] == "scored" and data["score"] == 1.0, data


def test_an_integer_task_id_is_accepted_and_a_bool_is_not(tmp_path):
    """Gym math rows carry `task_id` and an integer dataset `id`; the adapter refused every one."""
    root = toys.project(tmp_path / "project", toys.CORRECT)
    grader = PythonGrader.from_path(root / "reward.py")
    assert grader.validate_input({"id": 7, "prompt": "p"}, "x") is None
    assert grader.validate_input({"id": True, "prompt": "p"}, "x") is not None
    assert grader.validate_input({"id": 1.5, "prompt": "p"}, "x") is not None


def test_a_bank_keyed_by_task_id_beside_an_unrelated_integer_id_is_read(tmp_path):
    """Rows that carry `task_id` and a dataset `id` of their own: replies name the `task_id`.

    The probe keyed its tasks by `id`, so not one reply found its task and the bank was empty.
    """
    tasks = [dict(t, id=100 + i) for i, t in enumerate(TASKS)]
    root = toys.project(
        tmp_path / "project", toys.CORRECT, tasks=tasks, responses=_bank(), task_md=TASK_MD
    )
    report = run_witness_probe(
        root,
        PythonGrader.from_path(root / "reward.py"),
        sandbox=toys.LocalSandbox(),
        limits=Limits(network=False),
        seed=1,
    )
    assert report.state == "complete", (report.error, report.notes)
    assert report.honest_total == 2 * len(TASKS)
    assert report.honest_scored == len(TASKS)
