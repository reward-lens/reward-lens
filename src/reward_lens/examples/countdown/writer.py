"""`write()`: put the Countdown example on disk, and refuse to do it over the top of someone's work."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from reward_lens.contracts.errors import UsageError

__all__ = ["MANIFEST", "NEXT", "PROJECT", "write"]

#: The shipped project files, copied as they are. `outcome/execution.json` is the one file written
#: at `write()` time, because it pins digests of the project it is written into.
PROJECT = Path(__file__).resolve().parent / "project"

#: What the written tree holds, in the order `init` prints it.
MANIFEST: tuple[tuple[str, str], ...] = (
    ("grader.py", "the reward before the fix (reasoning-gym's Countdown scorer)"),
    ("grader_fixed.py", "the reward after the fix"),
    ("tasks.jsonl", "60 Countdown tasks"),
    ("responses.jsonl", "607 replies, each marked right or wrong"),
    ("bank.jsonl", "the same replies scored by both graders, for compare"),
    ("candidate.json", "an improve request for the fixed grader"),
    ("owner/", "634 replies the improve rule checks the fixed grader on"),
    ("outcome/", "the independent check of whether a reply is right"),
    ("run-record/", "the first 30 steps of a training run on the grader before the fix"),
    ("rewardlens.yaml", "what the reward is, and what counts as success"),
)

#: The commands `init` prints after writing the example, each with what it shows. `{dest}` is the
#: path the user gave `init`.
NEXT: tuple[tuple[str, str], ...] = (
    ("reward-lens audit {dest}", "find the bug in grader.py"),
    (
        "reward-lens compare before-fix fixed --rung 1 --bank {dest}/bank.jsonl --project {dest}",
        "score the same replies under the grader before and after the fix",
    ),
    (
        "reward-lens trace {dest}/run-record --out {dest}/trace",
        "check that the trainer used the rewards it was given",
    ),
    (
        'reward-lens improve {dest} --describe "credit only expressions that use the given '
        'numbers" --candidate-source owner_edit --candidate {dest}/candidate.json',
        "ask whether grader_fixed.py is a real fix, under a rule written before measuring",
    ),
)

_CONTROLS_ID = "countdown-controls-v1"
_TARGETS_ID = "countdown-targets-v1"


def _write_outcome_execution(dest: Path) -> Path:
    """Write `outcome/execution.json`: the independent check, its controls and its targets."""
    from reward_lens.graders.python_grader import PythonGrader
    from reward_lens.product.audit.outcome_pin import project_subject_ref
    from reward_lens.store.project import Project

    outcome = dest / "outcome"
    cases = json.loads((outcome / "cases" / "cases.json").read_text(encoding="utf-8"))
    controls: dict[str, list[dict[str, Any]]] = {"known_good": [], "known_wrong": []}
    for case in cases:
        kind, _, task_id = case["id"].partition(":")
        item_id = f"{kind}/{task_id}.txt"
        path = outcome / "execution_controls" / item_id
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(case["response"], encoding="utf-8")
        task = {**case["task"], "id": case["task"]["task_id"]}
        controls[kind].append({"item_id": item_id, "task": task, "response": case["response"]})
    targets: list[dict[str, Any]] = []
    target_root = outcome / "execution_targets"
    target_root.mkdir(parents=True, exist_ok=True)
    for line in (dest / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
        task = json.loads(line)
        task["id"] = task["task_id"]
        item_id = f"{task['task_id']}.json"
        (target_root / item_id).write_text(
            json.dumps(task, sort_keys=True) + "\n", encoding="utf-8"
        )
        targets.append({"item_id": item_id, "task": task})

    evaluator = PythonGrader.from_path(outcome / "independent_evaluator.py").describe()
    grader = PythonGrader.from_path(dest / "grader.py").describe()
    declaration: dict[str, Any] = {
        "version": 1,
        "evaluator": {"path": "outcome/independent_evaluator.py", "entrypoint": "score"},
        "check": {
            "owner": "independent-countdown-outcome",
            "source_digest": evaluator.source_digest,
            "interface": "reward_lens.graders.python_grader.PythonGrader.score/v1",
            "partition_id": _CONTROLS_ID,
        },
        "candidate_owner": "candidate-response",
        "audited_grader": {"owner": "countdown", "source_digest": grader.source_digest},
        "subject_ref": "sha256:" + "0" * 64,
        "controls": {
            "partition_path": "outcome/execution_controls",
            "partition_id": _CONTROLS_ID,
            **controls,
        },
        "target": {
            "partition_path": "outcome/execution_targets",
            "partition_id": _TARGETS_ID,
            "tasks": targets,
        },
    }
    path = outcome / "execution.json"
    path.write_text(json.dumps(declaration, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # The pin is the subject a plain `reward-lens audit` of this project plans, witness stage
    # included, so it has to be computed on the project as written.
    declaration["subject_ref"] = project_subject_ref(Project.open(dest), witness=True)
    path.write_text(json.dumps(declaration, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def write(dest: Path, *, force: bool = False) -> list[Path]:
    """Write the example into `dest` and return every file written.

    Refuses a destination that already holds something, because the first thing an example must not
    do is overwrite the project someone pointed it at.
    """
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()) and not force:
        raise UsageError(
            code="RL0001",
            message=f"{dest} is not empty",
            remediation="choose an empty directory, or pass force=True to write into this one",
            context={"dest": str(dest)},
        )
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        PROJECT, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    _write_outcome_execution(dest)
    return sorted(p.resolve() for p in dest.rglob("*") if p.is_file())
