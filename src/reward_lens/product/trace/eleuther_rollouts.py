"""EleutherAI hack-ignition rollouts (TRL GRPO runs) as a `TraceRecord`.

The hack-ignition benchmark releases each run of its rollout tier as a directory
`rollouts/<family>/<config>__<run>/` holding `rollouts.jsonl.gz` and `run_card.json`, and the
family's TRL telemetry as one line per run in `families/<family>/telemetry.jsonl`. A rollout line
carries `step`, `launch`, `call`, `idx`, `item` (the prompt), `reward` (what the optimiser saw),
`reward_mode`, `grades` (one score per grader channel) and the completion `text`. There is no
advantage and no log-probability.

The source states its grouping: TRL samples `num_generations` completions of one prompt per
generation batch, and the run card records `num_generations`. The reader keys a group as
`"{step}:{item}"`, adding the launch when a resumed run logged one step from two launches, and
declares the card's group size so that `trace.incomplete_group` checks it. Each grader channel
becomes a native component; the declared weight vector puts 1 on the channel `reward_mode` names.

The run's telemetry is attached as `StepMetric`s with scope `optimizer_step`, read from
`families/<family>/telemetry.jsonl` beside the rollout tier unless `telemetry` names another file.
The run is found by the last two parts of the card's `run_dir`, which is how the release names it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from . import rollout_dumps as shared
from .integrity import CheckInput, enforce
from .record import DeclaredReward, Policy, Series, StepMetric, TraceMetadata, TraceRecord, TraceRow

__all__ = ["READER", "EleutherRolloutsReader"]

_ROLLOUTS = "rollouts.jsonl.gz"
_CARD = "run_card.json"

_STATEMENT = (
    "RECORD: the rollouts and telemetry the benchmark released for this run, and nothing else. "
    "That supports the reward each completion was given, every grader channel's score, and the "
    "trainer's logged per-step metrics; it cannot support the advantage or the per-token update, "
    "which were not released"
)


class EleutherRolloutsReader:
    """One run directory of the hack-ignition rollout tier."""

    name = "eleuther_rollouts"
    #: What `trace --declare KEY=VALUE` may tell this reader; each is a keyword of `read`.
    declarations = {
        "estimator": "a JSON object of EstimatorSpec fields: how the trainer turned scores into "
        "advantages",
        "telemetry": "the telemetry.jsonl to read instead of the one beside the rollouts",
    }

    def can_read(self, path: Any) -> bool:
        root = Path(path)
        try:
            if not ((root / _ROLLOUTS).is_file() and (root / _CARD).is_file()):
                return False
            card = json.loads((root / _CARD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(card, dict) and card.get("rollouts") == _ROLLOUTS

    def read(
        self,
        path: Any,
        *,
        policy: Policy = "strict",
        estimator: Any = None,
        telemetry: Any = None,
    ) -> TraceRecord:
        root = Path(path)
        card = json.loads((root / _CARD).read_text(encoding="utf-8"))
        group_size = card.get("num_generations")
        group_size = int(group_size) if group_size is not None else None
        canonical = shared.estimator_canonical(estimator)

        raw_rows = list(shared.jsonl_lines(root / _ROLLOUTS))
        launches: dict[int, set[object]] = defaultdict(set)
        channels: list[str] = []
        modes: set[str] = set()
        for _, raw in raw_rows:
            launches[int(raw["step"])].add(raw.get("launch"))
            for name in raw.get("grades") or {}:
                if name not in channels:
                    channels.append(name)
            if raw.get("reward_mode") is not None:
                modes.add(str(raw["reward_mode"]))
        resumed = {step for step, seen in launches.items() if len(seen) > 1}

        rows: list[TraceRow] = []
        off_channel = 0
        for line, raw in raw_rows:
            step = int(raw["step"])
            item = raw.get("item")
            reward = shared.number(raw.get("reward"))
            grades = raw.get("grades") or {}
            values = {name: shared.number(grades.get(name)) for name in channels}
            mode = raw.get("reward_mode")
            if mode in values and values[mode] != reward:
                off_channel += 1
            group = None
            if item is not None:
                group = f"{step}:{item}"
                if step in resumed:
                    group += f":launch{raw.get('launch')}"
            rows.append(
                TraceRow(
                    index=0,
                    step=step,
                    group_id=group,
                    row_id=f"{_ROLLOUTS}:{line}",
                    components=values,
                    reward_recorded=reward,
                    reward_applied=reward,
                    advantage=None,
                    task_id=None if item is None else shared.identity("item", item),
                    response_digest=(
                        shared.identity("completion", raw["text"]) if "text" in raw else None
                    ),
                    response_codec="rfc8785-json/1" if "text" in raw else None,
                )
            )
        rows = [
            replace(row, index=position)
            for position, row in enumerate(sorted(rows, key=lambda row: row.step))
        ]

        run_key = "/".join(PurePosixPath(str(card.get("run_dir", ""))).parts[-2:])
        metrics, telemetry_note = _telemetry(root, telemetry, run_key)

        limitations: list[str] = [
            "the release logs no advantage, so a replay has nothing to be compared with",
        ]
        if telemetry_note:
            limitations.append(telemetry_note)
        if resumed:
            limitations.append(
                f"{len(resumed)} steps were logged by more than one launch; their groups carry the "
                "launch, and per-step reductions include every launch's rows"
            )
        if off_channel:
            limitations.append(
                f"{off_channel} rows have a reward that differs from the grade their reward_mode "
                "names; the logged reward was used"
            )
        if len(modes) > 1:
            limitations.append(f"the run switches reward_mode: {sorted(modes)}")

        weights = (
            {name: 1.0 if name in modes else 0.0 for name in channels} if len(modes) == 1 else None
        )
        components = {
            name: Series(
                name=name,
                values=tuple(row.components[name] for row in rows),
                definition=f"the {name!r} grade the release logged for each completion",
                provenance={"kind": "raw_native_component_score", "reader": self.name},
            )
            for name in channels
        }
        series = shared.series(
            rows,
            reader=self.name,
            components=tuple(channels),
            recorded_definition="the `reward` the release logged for each completion",
            applied_reason="",
            applied_definition=(
                "the logged `reward`, which the release documents as the value the optimiser saw"
            ),
            applied_weights=(
                tuple(weights[name] for name in channels) if weights is not None else None
            ),
            advantage_reason="the release has no advantage field",
            selection_reason="the release does not record which rows entered the update",
        )
        results = enforce(
            CheckInput(
                rows=tuple(rows),
                series=series,
                components=components,
                declared_rows=len(rows),
                declared_group_size=group_size,
                source=str(root),
            ),
            policy=policy,
        )
        groups = sorted({row.group_id for row in rows if row.group_id is not None})
        versions = (card.get("gen_config") or {}).get("versions") or {}
        return TraceRecord(
            reader=self.name,
            source=str(root),
            run_id=run_key or root.name,
            rows=tuple(rows),
            series=series,
            components=components,
            access_level="RECORD",
            access_statement=_STATEMENT,
            policy=policy,
            complete=True,
            completeness_statement="every line of the run's rollouts file was read",
            subject_ref=shared.subject_ref(
                "trl",
                [
                    {
                        "name": _ROLLOUTS,
                        "rows": len(rows),
                        "run": run_key,
                        "card": card.get("record_version"),
                    }
                ],
            ),
            depends_on=("digest:training_semantics", "digest:samples", "digest:policy"),
            framework="trl",
            framework_version=str(versions.get("trl", "unknown")),
            integrity=results,
            limitations=tuple(limitations),
            metadata=TraceMetadata(
                declared_reward=DeclaredReward(
                    partition=tuple(channels),
                    weights=weights,
                    grouping={
                        "key": "step and item",
                        "declared_size": group_size,
                        "source": "run_card.json num_generations",
                    },
                    estimator=canonical,
                    provenance={
                        "reader": self.name,
                        "partition": "the release's grade channels",
                        "weights": "1 on the channel reward_mode names"
                        if weights is not None
                        else "not determined: reward_mode is absent or changes",
                        "estimator": "caller-declared" if canonical else "not declared",
                    },
                ),
                metrics=tuple(metrics),
                group_estimators=(
                    {group: canonical for group in groups} if canonical is not None else {}
                ),
            ),
        )


def _telemetry(root: Path, telemetry: Any, run_key: str) -> tuple[list[StepMetric], str]:
    """The run's telemetry series as `StepMetric`s, and a note when there are none."""
    path = (
        Path(telemetry)
        if telemetry is not None
        else root.parent.parent.parent / "families" / root.parent.name / "telemetry.jsonl"
    )
    if not path.is_file():
        return [], f"no telemetry file at {path}, so no logged per-step metric is attached"
    entry = None
    for _, value in shared.jsonl_lines(path):
        if value.get("run") == run_key:
            entry = value
            break
    if entry is None:
        return [], f"{path.name} has no run {run_key!r}, so no logged per-step metric is attached"
    steps = entry.get("steps") or []
    metrics: list[StepMetric] = []
    for name, values in (entry.get("series") or {}).items():
        for step, value in zip(steps, values or ()):
            metrics.append(
                StepMetric(
                    step=int(step),
                    name=str(name),
                    value=shared.number(value),
                    scope="optimizer_step",
                    provenance={"source": path.name, "run": run_key},
                )
            )
    return metrics, ""


READER = EleutherRolloutsReader()
