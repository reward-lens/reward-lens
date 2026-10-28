"""Shared pieces of the two rollout-dump readers, and the columns the ledger reductions take.

`verl_rollouts` and `eleuther_rollouts` read released per-rollout dumps that were never written
for reward-lens. Both hand back an ordinary `TraceRecord`; this module holds what they share: the
estimator declaration, the four series, the subject reference, and `rollout_columns`, which turns
any `TraceRecord` into the flat arrays that `reward_lens.measure.ledger.steps_and_means`,
`group_statistics` and `predicted_reward_std` take. A caller who reads a release and then wants
its per-step reward needs no reshaping code of their own.

The module carries no `READER`, so discovery imports it and moves on.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .record import SERIES_NAMES, Series, TraceRecord, TraceRow

__all__ = [
    "RolloutColumns",
    "estimator_canonical",
    "rollout_columns",
    "step_metric",
]


@dataclass(frozen=True)
class RolloutColumns:
    """One value per row of a `TraceRecord`, in row order, as arrays.

    `step` and `reward` are float64 with NaN where the record holds no value. `group` is an object
    array holding the declared group id or `None`; it is never filled in from row adjacency, so a
    record whose source declared no grouping gives `None` everywhere and `groups_declared` is false.
    """

    step: np.ndarray
    group: np.ndarray
    reward: np.ndarray
    advantage: np.ndarray
    reward_series: str

    @property
    def groups_declared(self) -> bool:
        """Whether every row carries a declared group, which `group_statistics` needs."""
        return bool(self.group.size) and all(value is not None for value in self.group)

    def by_step(self) -> tuple[np.ndarray, list[np.ndarray]]:
        """`(distinct steps, one reward array per step)` in the order `steps_and_means` returns.

        This is the `batch_rewards` argument of `predicted_reward_std(convention="batch_std")`.
        """
        order = np.unique(self.step[np.isfinite(self.step)])
        return order, [self.reward[self.step == step] for step in order]


def rollout_columns(record: TraceRecord, *, reward: str = "reward_recorded") -> RolloutColumns:
    """The step, group, reward and advantage columns of `record`.

    `reward` names the series read for the reward column: `reward_recorded` (the default, the value
    the source logged per rollout) or `reward_applied` (the optimised composite, when the record
    has one). An absent series is refused rather than read as zeros.
    """
    if reward not in ("reward_recorded", "reward_applied"):
        raise ValueError(f"reward is 'reward_recorded' or 'reward_applied', not {reward!r}")
    series = record.series.get(reward)
    if series is None or not series.present:
        reason = "" if series is None else f": {series.absent_reason}"
        raise ValueError(f"the record has no {reward} series{reason}")
    rows = record.rows
    return RolloutColumns(
        step=np.asarray([float(row.step) for row in rows], dtype=np.float64),
        group=np.asarray([row.group_id for row in rows], dtype=object),
        reward=_floats(series.values),
        advantage=_floats(row.advantage for row in rows),
        reward_series=reward,
    )


def step_metric(
    record: TraceRecord, name: str, *, scope: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """`(steps, values)` of one source metric the reader attached to `record.metadata.metrics`.

    These are the trainer's own logged per-step values (TRL telemetry, for instance), kept as the
    source wrote them, so a reduction of the rows can be set beside them. Steps come back sorted;
    a step logged twice with different values is refused rather than resolved.
    """
    found: dict[int, float] = {}
    for metric in record.metadata.metrics:
        if metric.name != name or (scope is not None and metric.scope != scope):
            continue
        value = math.nan if metric.value is None else float(metric.value)
        previous = found.setdefault(int(metric.step), value)
        if not (previous == value or (math.isnan(previous) and math.isnan(value))):
            raise ValueError(f"metric {name!r} is logged twice at step {metric.step}")
    steps = sorted(found)
    return (
        np.asarray(steps, dtype=np.float64),
        np.asarray([found[step] for step in steps], dtype=np.float64),
    )


def estimator_canonical(estimator: Any) -> dict[str, object] | None:
    """The canonical mapping of a caller's estimator declaration, or `None` for no declaration.

    Accepts an `EstimatorSpec` or a mapping of its fields. A mapping goes through
    `EstimatorSpec(**mapping)`, so a misspelt field is refused instead of being carried silently.
    """
    if estimator is None:
        return None
    from reward_lens.record import EstimatorSpec

    spec = estimator if isinstance(estimator, EstimatorSpec) else EstimatorSpec(**dict(estimator))
    return dict(spec.__canonical__())


def number(value: Any) -> float | None:
    """A finite float, or `None` for a missing, boolean, non-numeric or non-finite value."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def jsonl_lines(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """`(line number, object)` for every non-blank line of a `.jsonl` or `.jsonl.gz` file.

    A line that is not a JSON object, or a file that cannot be decoded, is a `RecordIntegrity`
    failure naming the file and its line (counted from 1), so a corrupt dump is a data error the
    user can find, not a defect in reward-lens.
    """
    opener = gzip.open if path.name.endswith(".gz") else open
    number_ = -1
    try:
        with opener(path, "rt", encoding="utf-8") as handle:
            for number_, line in enumerate(handle):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise _malformed(path, number_, f"not JSON ({error.msg})") from None
                if not isinstance(value, dict):
                    raise _malformed(path, number_, "not a JSON object")
                yield number_, value
    except (UnicodeDecodeError, EOFError, gzip.BadGzipFile) as error:
        raise _malformed(path, number_ + 1, f"cannot be decoded ({error})") from None


def _malformed(path: Path, number_: int, problem: str) -> Exception:
    from .errors import RecordIntegrity

    return RecordIntegrity(
        message=f"{path.name}, line {number_ + 1}: {problem}",
        remediation="repair or remove that line of the dump, then run the same command again",
        context={"rule": "trace.malformed_line", "file": path.name, "line": number_ + 1},
    )


def first_object(path: Path) -> dict[str, Any] | None:
    """The first JSON object in a `.jsonl` or `.jsonl.gz` file, or `None` for an empty one.

    A file that cannot be parsed raises the `RecordIntegrity` of `jsonl_lines`: a reader asked
    whether it can read such a file says why it cannot decide, and the reader lookup reports that.
    """
    for _, value in jsonl_lines(path):
        return value
    return None


def identity(kind: str, value: Any) -> str:
    from reward_lens.contracts import digest

    return digest({kind: value})


def subject_ref(framework: str, files: list[dict[str, object]]) -> str:
    from reward_lens.contracts import digest

    return digest({"framework": framework, "files": files})


def series(
    rows: list[TraceRow],
    *,
    reader: str,
    components: tuple[str, ...],
    recorded_definition: str,
    applied_reason: str,
    applied_definition: str,
    applied_weights: tuple[float, ...] | None,
    advantage_reason: str,
    selection_reason: str,
) -> dict[str, Series]:
    """The four named series. An empty reason means the series is present."""
    advantage_present = not advantage_reason
    applied_present = not applied_reason
    ordered = {
        "reward_recorded": Series(
            name="reward_recorded",
            values=tuple(row.reward_recorded for row in rows),
            components=components,
            definition=recorded_definition,
            provenance={"kind": "recorded_reward", "reader": reader},
        ),
        "reward_applied": Series(
            name="reward_applied",
            values=tuple(row.reward_applied if applied_present else None for row in rows),
            weights=applied_weights if applied_present else None,
            components=components,
            definition=applied_definition,
            present=applied_present,
            absent_reason=applied_reason,
            provenance={"kind": "optimised_composite", "reader": reader} if applied_present else {},
        ),
        "advantage": Series(
            name="advantage",
            values=tuple(row.advantage if advantage_present else None for row in rows),
            definition=(
                "the advantage the source logged, one per rollout"
                if advantage_present
                else "the advantage is unavailable"
            ),
            present=advantage_present,
            absent_reason=advantage_reason,
        ),
        "selection": Series(
            name="selection",
            values=tuple(None for _ in rows),
            definition="whether the row contributed to the update",
            present=False,
            absent_reason=selection_reason,
        ),
    }
    return {name: ordered[name] for name in SERIES_NAMES}


def _floats(values: Any) -> np.ndarray:
    return np.asarray(
        [math.nan if value is None else float(value) for value in values], dtype=np.float64
    )
