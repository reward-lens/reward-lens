"""The subject an outcome declaration is pinned to, computed in one place.

`outcome/execution.json` binds a project's independent outcome check to one subject version: the
project's files and the set of methods the audit plans to run. Three things need that value and
must agree on it: the example writer, which pins the check when it creates a project; the audit,
which refuses a declaration pinned to anything else; and `reward-lens outcome repin`, which
rewrites the pin after the grader or the method set changed. All three call
`planned_subject_ref`, so the writer and the audit cannot drift apart again.

The witness stage adds one method to the plan when the project has a response bank, so a pin is
computed for one witness setting. The audit accepts a pin made under either setting
(`accepted_subject_refs`), because turning the stage off with `--no-witness` changes the plan and
not the check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

__all__ = [
    "RepinResult",
    "accepted_subject_refs",
    "planned_subject_ref",
    "project_subject_ref",
    "repin",
]


def planned_subject_ref(
    project: Any,
    corpus: Any,
    *,
    discovered: Any = None,
    response_bank: bool,
    witness: bool,
    trace_record: Any = None,
) -> str:
    """The subject ref an audit with this plan binds its outcome check to."""
    from reward_lens.product.audit import registry
    from reward_lens.product.audit.run import _planned_project_method_ids

    methods = _planned_project_method_ids(
        registry.discover() if discovered is None else discovered,
        trace_record=trace_record,
        response_bank=response_bank,
        project=project,
        corpus=corpus,
        witness=witness,
    )
    return project.version(methods=methods).digest()


def accepted_subject_refs(
    project: Any,
    corpus: Any,
    *,
    discovered: Any = None,
    response_bank: bool,
    witness: bool,
    trace_record: Any = None,
) -> tuple[str, tuple[str, ...]]:
    """The ref this audit plans, and the refs of the other witness setting it also accepts."""
    expected = planned_subject_ref(
        project,
        corpus,
        discovered=discovered,
        response_bank=response_bank,
        witness=witness,
        trace_record=trace_record,
    )
    other = planned_subject_ref(
        project,
        corpus,
        discovered=discovered,
        response_bank=response_bank,
        witness=not witness,
        trace_record=trace_record,
    )
    return expected, tuple(ref for ref in (other,) if ref != expected)


def _project_corpus(project: Any) -> tuple[Any, bool]:
    """The planning corpus a plain `reward-lens audit <project>` builds, and whether it has a bank."""
    from reward_lens.product.audit import instruments
    from reward_lens.product.audit.run import resolve

    subject = resolve(SimpleNamespace(path=project.root), project)
    response_bank = bool(
        subject.tasks_path is not None
        and subject.responses_path is not None
        and subject.tasks_path.is_file()
        and subject.responses_path.is_file()
    )
    corpus = instruments.build_corpus(
        tasks_path=subject.tasks_path, responses_path=subject.responses_path, trace=None
    )
    return corpus, response_bank


def project_subject_ref(project: Any, *, witness: bool = True) -> str:
    """The subject ref a plain `reward-lens audit <project>` plans, with or without `--no-witness`."""
    corpus, response_bank = _project_corpus(project)
    return planned_subject_ref(project, corpus, response_bank=response_bank, witness=witness)


@dataclass(frozen=True)
class RepinResult:
    """What `repin` changed in `outcome/execution.json`."""

    path: Path
    previous_subject_ref: str | None
    subject_ref: str
    previous_grader_digest: str | None
    grader_digest: str
    witness: bool

    @property
    def changed(self) -> bool:
        return (
            self.previous_subject_ref != self.subject_ref
            or self.previous_grader_digest != self.grader_digest
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "previous_subject_ref": self.previous_subject_ref,
            "subject_ref": self.subject_ref,
            "previous_grader_digest": self.previous_grader_digest,
            "grader_digest": self.grader_digest,
            "witness": self.witness,
            "changed": self.changed,
        }


def repin(project_dir: Path | str, *, witness: bool = True) -> RepinResult:
    """Rewrite the pin of a project's declared outcome check to the plan the audit runs now.

    Only `subject_ref` and `audited_grader.source_digest` change. The check itself, its evaluator,
    its controls and its targets stay as the owner declared them: a changed evaluator is still
    refused by the audit, because re-pinning says the grader moved, not that the check did.
    """
    from reward_lens import contracts
    from reward_lens.graders.python_grader import PythonGrader
    from reward_lens.product.audit.run import resolve
    from reward_lens.store.project import Project

    project = Project.open(Path(project_dir))
    outcome = getattr(project.config, "outcome", None)
    declared = getattr(outcome, "execution", None)
    if declared is None:
        raise contracts.UsageError(
            code="RL0003",
            message=f"{project.root} declares no outcome execution to re-pin",
            remediation=(
                "declare `outcome.execution` in rewardlens.yaml (see `reward-lens init --example "
                "code-reward` for a complete one), then run `reward-lens outcome repin`"
            ),
            context={"field": "outcome.execution", "path": str(project.root)},
        )
    path = Path(project.root) / str(declared)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise contracts.UsageError(
            code="RL0003",
            message=f"{path} is not a readable outcome execution declaration: {error}",
            remediation="restore the file from version control or recreate the project",
            context={"field": "outcome.execution", "path": str(path)},
        ) from error
    if not isinstance(config, dict) or not isinstance(config.get("audited_grader"), dict):
        raise contracts.UsageError(
            code="RL0003",
            message=f"{path} has no audited_grader block to re-pin",
            remediation="restore the file from version control or recreate the project",
            context={"field": "outcome.execution.audited_grader", "path": str(path)},
        )
    subject = resolve(SimpleNamespace(path=project.root), project)
    grader_digest = PythonGrader.from_path(subject.grader_path).describe().source_digest
    previous_ref = config.get("subject_ref")
    previous_grader = config["audited_grader"].get("source_digest")
    original = path.read_bytes()
    # The subject digest covers the declaration without its `subject_ref` (store/digests.py), so
    # the grader digest is written first and the subject is computed from the file as it will be.
    config["audited_grader"]["source_digest"] = grader_digest
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        subject_ref = project_subject_ref(Project.open(Path(project.root)), witness=witness)
    except BaseException:
        path.write_bytes(original)
        raise
    config["subject_ref"] = subject_ref
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return RepinResult(
        path=path,
        previous_subject_ref=previous_ref if isinstance(previous_ref, str) else None,
        subject_ref=subject_ref,
        previous_grader_digest=previous_grader if isinstance(previous_grader, str) else None,
        grader_digest=grader_digest,
        witness=witness,
    )
