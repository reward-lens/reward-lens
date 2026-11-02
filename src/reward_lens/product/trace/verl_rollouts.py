"""veRL's rollout dump as a `TraceRecord`.

veRL writes one JSON line per rollout to `{rollout_data_dir}/{step}.jsonl` when
`trainer.rollout_data_dir` is set: `input`, `output`, `gts`, `score` and `step`, plus whatever the
reward function returned in `reward_extra_info`. Released copies of those dumps are often renamed
and compressed, as `step_000001.jsonl.gz`, and some carry extra per-rollout fields such as `uid`,
`rollout_index` and `advantage`. This reader reads a directory of either naming, or one such file.

What the dump does not say is supplied by the caller rather than guessed:

- `group_field` names the per-row field that holds the GRPO group (veRL's `uid`). A group is one
  step's generations of one prompt, so the reader keys it as `"{step}:{value}"`; a dump without
  the field reads with no groups, and nothing is reconstructed from row order.
- `kl_in_reward` says whether `algorithm.use_kl_in_reward` was on. `score` is the reward function's
  output; the optimiser saw `score` only when no KL penalty was folded into the reward, so the
  optimised composite (`reward_applied`) is present only when the caller declares `False`.
- `estimator` is the advantage estimator, an `EstimatorSpec` or its fields as a mapping, recorded
  for every group so `recompute_advantages` can replay a logged `advantage` column.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from . import rollout_dumps as shared
from .integrity import CheckInput, enforce
from .record import DeclaredReward, Policy, Series, TraceMetadata, TraceRecord, TraceRow

__all__ = ["READER", "VerlRolloutsReader", "dump_files"]

_STATEMENT = (
    "RECORD: the values veRL dumped per rollout, and nothing else. That supports the reward each "
    "rollout was scored and, where the dump logs one, the advantage it was given; it cannot "
    "support anything that needs the grader called again or the per-token update"
)

#: `3.jsonl` as veRL writes it, or `step_000003.jsonl.gz` as releases rename it.
_NAME = re.compile(r"^(?:step_)?(\d+)\.jsonl(?:\.gz)?$")


def skipped_files(path: Path) -> list[str]:
    """The files in a dump directory whose names are not a veRL dump file's, in name order."""
    if not path.is_dir():
        return []
    return sorted(
        child.name for child in path.iterdir() if child.is_file() and not _NAME.match(child.name)
    )


def dump_files(path: Path) -> list[tuple[int, Path]]:
    """`(step from the file name, path)` for every dump file at `path`, in step order."""
    if path.is_file():
        found = _NAME.match(path.name)
        return [(int(found.group(1)), path)] if found else []
    if not path.is_dir():
        return []
    files = []
    for child in path.iterdir():
        found = _NAME.match(child.name)
        if found and child.is_file():
            files.append((int(found.group(1)), child))
    return sorted(files)


class VerlRolloutsReader:
    """A directory of veRL rollout dump files, read without importing `verl`."""

    name = "verl_rollouts"
    #: What `trace --declare KEY=VALUE` may tell this reader; each is a keyword of `read`.
    declarations = {
        "estimator": "a JSON object of EstimatorSpec fields: how the trainer turned scores into "
        "advantages",
        "group_field": "the dump field that names each row's group (default uid; null for none)",
        "group_size": "the number of rows in every group",
        "group_by": "prompt: group each step's rows by their prompt, when the dump records no "
        "group field",
        "kl_in_reward": "whether a KL penalty was folded into the reward "
        "(algorithm.use_kl_in_reward)",
        "framework_version": "the veRL version that wrote the dump",
    }

    def can_read(self, path: Any) -> bool:
        try:
            files = dump_files(Path(path))
        except OSError:  # pragma: no cover - an unreadable directory has no opinion
            return False
        if not files:
            return False
        first = shared.first_object(files[0][1])
        return (
            first is not None
            and "score" in first
            and any(key in first for key in ("output", "input", "prompt"))
        )

    def read(
        self,
        path: Any,
        *,
        policy: Policy = "strict",
        group_field: str | None = "uid",
        group_size: int | None = None,
        estimator: Any = None,
        kl_in_reward: bool | None = None,
        framework_version: str = "unknown",
        group_by: str | None = None,
    ) -> TraceRecord:
        if group_by not in (None, "prompt"):
            from reward_lens.errors import make

            raise make(
                "RL0001",
                detail=f"group_by takes prompt, the only grouping a veRL dump can infer; got {group_by!r}",
            )
        if group_by == "prompt":
            group_field = None
        root = Path(path)
        files = dump_files(root)
        if not files:
            raise FileNotFoundError(
                f"no veRL rollout dump (N.jsonl or step_N.jsonl[.gz]) at {root}"
            )
        canonical = shared.estimator_canonical(estimator)
        applied = kl_in_reward is False

        rows: list[TraceRow] = []
        file_summary: list[dict[str, object]] = []
        step_disagreements = 0
        missing_group = 0
        has_advantage = False
        for file_step, file in files:
            count = 0
            for line, raw in shared.jsonl_lines(file):
                count += 1
                logged_step = raw.get("step")
                step = file_step if logged_step is None else int(logged_step)
                step_disagreements += logged_step is not None and step != file_step
                score = shared.number(raw.get("score"))
                # veRL dumps the prompt as `input`; some pipelines rename it `prompt`.
                prompt = raw["input"] if "input" in raw else raw.get("prompt")
                task_id = None if prompt is None else shared.identity("prompt", prompt)
                if group_by == "prompt":
                    group = task_id
                else:
                    group = raw.get(group_field) if group_field else None
                missing_group += group is None
                has_advantage = has_advantage or "advantage" in raw
                rows.append(
                    TraceRow(
                        index=0,
                        step=step,
                        group_id=None if group is None else f"{step}:{group}",
                        row_id=f"{file.name}:{line}",
                        components={"score": score},
                        reward_recorded=score,
                        reward_applied=score if applied else None,
                        advantage=shared.number(raw.get("advantage")),
                        task_id=task_id,
                        response_digest=(
                            shared.identity("completion", raw["output"])
                            if "output" in raw
                            else None
                        ),
                        response_codec="rfc8785-json/1" if "output" in raw else None,
                    )
                )
            file_summary.append({"name": file.name, "step": file_step, "rows": count})
        rows = _renumbered(sorted(rows, key=lambda row: row.step))

        limitations: list[str] = []
        if group_by == "prompt":
            limitations.append(
                "groups were inferred from prompt identity: the rows of one step that share a "
                "prompt form one group, which holds only if the trainer sampled each prompt once "
                "per step"
            )
        if missing_group:
            limitations.append(
                f"{missing_group} of {len(rows)} rows carry no {group_field!r} field, so they "
                "belong to no group; row order is not a grouping"
                if group_field
                else f"{missing_group} of {len(rows)} rows record no prompt, so they belong to no "
                "group"
                if group_by == "prompt"
                else "no group field was declared, so no group-level quantity is available"
            )
        if step_disagreements:
            limitations.append(
                f"{step_disagreements} rows log a step that differs from their file name; the "
                "row's own step was used"
            )
        skipped = skipped_files(root)
        if skipped:
            limitations.append(
                f"{len(skipped)} files were not read because their names are not N.jsonl or "
                f"step_N.jsonl[.gz]: {', '.join(skipped)}"
            )
        if not has_advantage:
            limitations.append(
                "the dump logs no advantage; veRL's default dump does not write one, so a replay "
                "has nothing to be compared with"
            )

        components = {
            "score": Series(
                name="score",
                values=tuple(row.components["score"] for row in rows),
                definition="the field veRL dumps as `score`: the reward function's scalar output",
                provenance={"kind": "raw_native_component_score", "reader": self.name},
            )
        }
        series = shared.series(
            rows,
            reader=self.name,
            components=("score",),
            recorded_definition="the `score` veRL dumped for each rollout",
            applied_reason=(
                ""
                if applied
                else (
                    "the caller declared that a KL penalty was folded into the reward, which the "
                    "dump does not record"
                    if kl_in_reward
                    else "the caller has not declared whether a KL penalty was folded into the "
                    "reward (algorithm.use_kl_in_reward), so `score` cannot be called the "
                    "optimised reward"
                )
            ),
            applied_definition=(
                "`score`, which is the reward the optimiser saw because no KL penalty entered it"
            ),
            applied_weights=(1.0,),
            advantage_reason="" if has_advantage else "the dump has no `advantage` field",
            selection_reason="the dump does not record which rows entered the update",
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
        return TraceRecord(
            reader=self.name,
            source=str(root),
            run_id=root.name if root.is_dir() else root.parent.name,
            rows=tuple(rows),
            series=series,
            components=components,
            access_level="RECORD",
            access_statement=_STATEMENT,
            policy=policy,
            complete=True,
            completeness_statement=(
                "every dump file present when the path was listed was read; a run still writing "
                "will have more"
            ),
            subject_ref=shared.subject_ref("verl", file_summary),
            depends_on=("digest:training_semantics", "digest:samples", "digest:policy"),
            framework="verl",
            framework_version=framework_version,
            integrity=results,
            limitations=tuple(limitations),
            metadata=TraceMetadata(
                declared_reward=DeclaredReward(
                    partition=("score",),
                    weights={"score": 1.0} if applied else None,
                    grouping=(
                        {"field": group_field, "declared_size": group_size, "scope": "one step"}
                        if group_field
                        else {
                            "field": "prompt identity (inferred)",
                            "declared_size": group_size,
                            "scope": "one step",
                        }
                        if group_by == "prompt"
                        else None
                    ),
                    estimator=canonical,
                    provenance={
                        "reader": self.name,
                        "partition": "veRL's single dumped score",
                        "weights": "caller-declared kl_in_reward=False"
                        if applied
                        else "not declared",
                        "grouping": f"caller-declared group_field={group_field!r}"
                        if group_field
                        else "caller-declared group_by='prompt'"
                        if group_by == "prompt"
                        else "not declared",
                        "estimator": "caller-declared" if canonical else "not declared",
                    },
                ),
                group_estimators=(
                    {group: canonical for group in groups} if canonical is not None else {}
                ),
            ),
        )


def _renumbered(rows: list[TraceRow]) -> list[TraceRow]:
    from dataclasses import replace

    return [replace(row, index=position) for position, row in enumerate(rows)]


READER = VerlRolloutsReader()
