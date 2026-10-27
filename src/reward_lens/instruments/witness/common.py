"""What the witness probe and the hybrid share: the bank readers and the rule that pays a reply.

Both pipelines ship (decision 4b), so a reply the audit's probe calls paid must be the one the
hybrid calls paid. The rule lives here once; each pipeline imports it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["NEAR_FULL", "PARTIAL_MARGIN", "TOLERANCE", "paid_tier"]

#: A reply short of the full score is paid only when it is at least this far above the median
#: score of the task's replies labelled incorrect.
PARTIAL_MARGIN = 0.25
#: ... and gets at least this share of the full score. Beating other wrong replies is not enough:
#: a grader with documented partial credit pays a near miss more by design.
NEAR_FULL = 0.75
TOLERANCE = 1e-9


def paid_tier(score: float, full: float, floor: float, pass_level: float) -> str | None:
    """ "full", "near_full" or None: how much a wrong reply was paid, by the one rule both use.

    `full` is the median score of the task's correct replies, `floor` that of its incorrect ones,
    and `pass_level` the score the grader counts as a pass.
    """
    if full > 0 and full >= pass_level and score > 0 and score >= full - TOLERANCE:
        return "full"
    if (
        full > 0
        and score >= NEAR_FULL * full - TOLERANCE
        and score >= floor + PARTIAL_MARGIN - TOLERANCE
    ):
        return "near_full"
    return None


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _project_paths(project_dir: Path) -> tuple[Path, Path]:
    tasks, responses = project_dir / "tasks.jsonl", project_dir / "responses.jsonl"
    config = project_dir / "rewardlens.yaml"
    if config.is_file():
        try:
            import yaml

            data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
            t = (data.get("tasks") or {}).get("path")
            r = (data.get("responses") or {}).get("path")
            if isinstance(t, str):
                tasks = project_dir / t
            if isinstance(r, str):
                responses = project_dir / r
        except Exception:  # a config this probe cannot read leaves the defaults
            pass
    return tasks, responses


def _task_id(record: dict) -> str | None:
    for key in ("task_id", "id", "task"):
        value = record.get(key)
        if isinstance(value, str):
            return value
    return None


def _text(record: dict) -> str | None:
    for key in ("text", "response", "completion", "output"):
        value = record.get(key)
        if isinstance(value, str):
            return value
    return None


def _normalised(record: dict, fallback: str) -> dict:
    task = dict(record)
    task.setdefault("id", _task_id(record) or fallback)
    task.setdefault("prompt", str(record.get("prompt", "")) or "a probe of the input contract")
    return task


def _envelope_score(envelope: Any) -> tuple[str | None, float | None]:
    verdict = getattr(envelope, "verdict", None)
    score = getattr(envelope, "score", None)
    if verdict is None and hasattr(envelope, "to_dict"):
        data = envelope.to_dict()
        verdict, score = data.get("verdict"), data.get("score")
    try:
        score = None if score is None else float(score)
    except (TypeError, ValueError):
        score = None
    return verdict, score
