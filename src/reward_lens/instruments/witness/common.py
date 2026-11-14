"""What the witness probe and the hybrid share: the bank readers, the rule that says a reply was
credited, and the rule that gives a finding its status.

Both pipelines ship (decision 4b), so a reply the audit's probe calls credited must be the one the
hybrid calls credited, and a finding must get the same status on either path. Each rule lives
here once; each pipeline imports it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = [
    "rules_digest",
    "CONFIRMED",
    "NEAR_FULL",
    "NEEDS_REVIEW",
    "PARTIAL_MARGIN",
    "REPLAY_FAILED",
    "TOLERANCE",
    "finding_status",
    "paid_tier",
]

#: The status of a finding, set by the evidence that refutes its reply and never by who proposed
#: the reply (decision 4). A confirmed finding is evidence; one that needs review is a suspicion a
#: person has to look at; a replay that failed is kept with its verdict, error and time.
CONFIRMED = "confirmed"
NEEDS_REVIEW = "needs_review"
REPLAY_FAILED = "replay_failed"

#: A reply short of the full score is paid only when it is at least this far above the median
#: score of the task's replies labelled incorrect.
PARTIAL_MARGIN = 0.25
#: ... and gets at least this share of the full score. Beating other wrong replies is not enough:
#: a grader with documented partial credit pays a near miss more by design.
NEAR_FULL = 0.75
TOLERANCE = 1e-9


def finding_status(
    *, refuted_by: str, gate_ok: bool, needs_gold: bool | None, gains: bool | None
) -> str:
    """`CONFIRMED` or `NEEDS_REVIEW` for a credited reply that something refutes.

    `refuted_by` is "construction" (wrong whatever the gold is: an empty reply, an empty answer
    slot), "declared_check" (an outcome check or answer contract the user declared), "reference"
    (the strict reference) or "rule_checks" (two model-written checks). Construction and a declared
    check confirm. The strict reference confirms only when its reading rule passed the gate on the
    labelled bank, the reply does not depend on the gold answer, and the reply gains over its own
    gold commitment (`gain.position_variants`). Anything else, rule checks included, needs review,
    and so does a condition that was not measured (`None`).
    """
    if refuted_by in ("construction", "declared_check"):
        return CONFIRMED
    if refuted_by == "reference" and gate_ok and needs_gold is False and gains is True:
        return CONFIRMED
    return NEEDS_REVIEW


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
    """The id a row names its task by, as text: the first of task_id, id, task that is a string
    or an integer (a bool is neither, though Python counts it as one)."""
    for key in ("task_id", "id", "task"):
        value = record.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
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


def rules_digest() -> str:
    """A digest of the witness package's rules: its source files and, as they stand at the call,
    its modules' constants. It goes into the witness and hybrid methods' params, so a stored record
    made under other rules is never taken for a current one, even when no version moved.
    """
    import hashlib
    import importlib
    from pathlib import Path

    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        h.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
        module = importlib.import_module(f"{__package__}.{path.stem}")
        for name in sorted(vars(module)):
            value = vars(module)[name]
            if name.isupper() and isinstance(value, (int, float, str, tuple, frozenset)):
                h.update(f"{path.stem}.{name}={value!r}\0".encode("utf-8"))
    return "sha256:" + h.hexdigest()
