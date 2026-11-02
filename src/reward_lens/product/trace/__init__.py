"""The trace verb (section 7.4, D-42): reconstruct what the optimiser saw, verify the composition, answer the five-way question, write the incident packet. Spine and primary readers owned by P-TRACE-1; answer.py owned by P-FIVEWAY.

The surface here is frozen for P-TRACE-2, which lands readers as modules under this package and
edits neither this file nor `readers.py`. Everything a reader has to satisfy is in `readers.Reader`;
everything it has to produce is in `record.TraceRecord`; everything it has to check before it
trusts a row is in `integrity.RULES`.

`run` is the engine `reward_lens.api._dispatch.ENGINES` points at. Defining it here is what makes
`reward-lens trace` stop refusing with RL0703 and stop being marked `(not in this build)` in the
root help, because `cli/availability.py` reads that pointer table and looks for this name.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

from . import _rows
from ._composition import composition_entries
from .answer import (
    ANSWER_ENTRY_ID,
    Answer,
    AnswerKind,
    EntryRef,
    RemediationKind,
    answer,
    answer_entry,
    answer_from_entry,
)
from .errors import RecordIncomplete, RecordIntegrity
from .follow import Chunk, chunk_path, follow, seal_chunk, seal_path
from .integrity import (
    RULES,
    CheckInput,
    IntegrityRule,
    RuleResult,
    Violation,
    check,
    enforce,
    require_series,
    rows_digest,
)
from .readers import (
    PACKAGE,
    Reader,
    ReaderNotFound,
    claimants,
    discover,
    import_failures,
    parse_declarations,
    reader_for,
)
from .record import (
    SERIES_NAMES,
    CompositionTelemetry,
    DeclaredReward,
    PlannedContrastDesign,
    Policy,
    PriceSource,
    ScalarLossStep,
    ScalarLossToken,
    Series,
    StepMetric,
    TornTail,
    TraceMetadata,
    TraceRecord,
    TraceRow,
)

__all__ = [
    "ANSWER_ENTRY_ID",
    "PACKAGE",
    "RULES",
    "SERIES_NAMES",
    "TRACE_POLICY",
    "Answer",
    "AnswerKind",
    "CheckInput",
    "Chunk",
    "CompositionTelemetry",
    "DeclaredReward",
    "EntryRef",
    "IntegrityRule",
    "Policy",
    "PlannedContrastDesign",
    "PriceSource",
    "Reader",
    "ReaderNotFound",
    "RemediationKind",
    "RecordIncomplete",
    "RecordIntegrity",
    "RuleResult",
    "Series",
    "ScalarLossStep",
    "ScalarLossToken",
    "StepMetric",
    "TornTail",
    "TraceRecord",
    "TraceMetadata",
    "TraceRow",
    "Violation",
    "answer",
    "answer_entry",
    "answer_from_entry",
    "check",
    "chunk_path",
    "discover",
    "enforce",
    "follow",
    "import_failures",
    "open_trace",
    "reader_for",
    "require_series",
    "rows_digest",
    "run",
    "seal_chunk",
    "seal_path",
]


def open_trace(path: Any, *, policy: Policy = "strict", reader: str | None = None) -> TraceRecord:
    """Read one artifact with whichever reader recognises it."""
    return reader_for(path, name=reader).read(Path(path), policy=policy)


def run(request: Any, *, project: Any = None, sandbox: Any = None) -> Any:
    """Read back what a training run actually optimised, and return the record (section 8.0).

    A request names a run. It may name it as a run id inside a project, or as the path of the
    artifact itself, and both are tried in that order. When nothing readable is there the honest
    all-absence record stands rather than a refusal: `trace` is in this build, and this particular
    input was not readable, which are two different facts.
    """
    from reward_lens import contracts
    from reward_lens.api import _record as api_record

    started = time.monotonic()
    record: TraceRecord | None = None
    root: Path | None = None
    unread: list[str] = []
    for candidate in (getattr(request, "project", None), getattr(request, "run", None)):
        if not candidate:
            continue
        here = Path(str(candidate))
        if not here.exists():
            unread.append(f"nothing exists at {here}")
            continue
        chosen = getattr(request, "reader", None)
        try:
            found = reader_for(here, name=chosen)
        except ReaderNotFound as why:
            unread.append(str(why))
            continue
        # A completions parquet is deliberately a flat table. Its caller must name the reward
        # functions, extras, optional complete weight vector and source group metadata; forwarding
        # them here is the only public route to the reader. Other readers do not receive these
        # TRL-specific declarations and therefore cannot accidentally reinterpret their records.
        declared = parse_declarations(found, getattr(request, "declarations", ()))
        trl_declarations: dict[str, Any] = dict(declared)
        if found.name == "trl_completions":
            if not (getattr(request, "reward_functions", ()) or declared.get("reward_functions")):
                raise RecordIncomplete(
                    message=(
                        "the TRL completions parquet has no declared reward-function column set, "
                        "so a flat table cannot establish which values are native reward components"
                    ),
                    remediation=(
                        "pass --reward-function once for every reward-function column and "
                        "--extra-column for every remaining non-reserved column"
                    ),
                    context={"series": ["reward_recorded"], "source": str(here)},
                )
            # The flags first; a --declare of the same key states it again and wins.
            trl_declarations = {
                "reward_functions": getattr(request, "reward_functions", ()),
                "extra_columns": getattr(request, "extra_columns", ()),
                "weights": getattr(request, "weight_map", {}),
                "group_column": getattr(request, "group_column", None),
                "group_size": getattr(request, "group_size", None),
                **declared,
            }
        record = found.read(
            here, policy=getattr(request, "read_policy", "strict"), **trl_declarations
        )
        others = () if chosen else tuple(n for n in claimants(here) if n != found.name)
        if others:
            record = dataclasses.replace(
                record,
                limitations=(
                    *record.limitations,
                    f"{1 + len(others)} readers recognise this input ({found.name}, "
                    f"{', '.join(others)}); {found.name} read it, being first in name order. "
                    "Pass --reader to choose another",
                ),
            )
        root = here
        break

    named = getattr(request, "run", None) or (str(root) if root else "<run>")
    assay = api_record.absent_record(
        command="trace",
        reproduce=[f"reward-lens trace {named}"],
        path=root if root is not None else (Path(str(named)) if named != "<run>" else None),
        offline=bool(getattr(request, "offline", True)),
        seed=int(getattr(request, "seed", 20260911)),
        started_monotonic=started,
    )
    # A trace result carries the trace section only. The other nine belong to other verbs, and an
    # empty section is the schema's way of saying this verb did not set out to measure it, where an
    # absence there would claim this build lacks an instrument it does hold.
    for section in type(assay.measurement).model_fields:
        if section != "trace":
            setattr(assay.measurement, section, [])
    if record is None:
        hole = assay.measurement.trace[0]
        assay.measurement.trace = [
            contracts.absence(
                section="trace",
                entry_id=hole.entry_id,
                measurand=hole.measurand,
                missing_access=(
                    "no trace record could be read from this input: "
                    + ("; ".join(unread) or "no run was named")
                ),
                remedy=(
                    "name a run record directory (a store root holding runs/run_<id>/, or the "
                    "run_<id> directory itself) or another artifact a trace reader in this build "
                    "recognises, then run the same command again"
                ),
                affected_claims=list(hole.absence.affected_claims),
                subject_ref=hole.subject_ref,
                provenance=hole.provenance,
                state="NOT_MEASURED",
            )
        ]
        return _seal(assay, reasons=["required_missing:trace"])
    trace_entries = list(record.entries())
    provenance = trace_entries[0].provenance
    checks = list(
        composition_entries(record, provenance=provenance, depends_on=trace_entries[0].depends_on)
    )
    assay.subject.version.digest = record.subject_ref
    # The record grows with the steps, not the rows: each row entry goes to the sidecar, and the
    # record keeps one summary per step and the sidecar's name, digest and row count.
    rows = [entry for entry in trace_entries if _rows.is_row(entry)]
    sidecar = _rows.sidecar_bytes(rows)
    assay.measurement.trace = [
        *(entry for entry in trace_entries if not _rows.is_row(entry)),
        *_rows.summary_entries(
            record,
            rows,
            sidecar,
            provenance=provenance,
            depends_on=list(trace_entries[0].depends_on),
            limitations=list(trace_entries[0].limitations),
        ),
        *checks,
        answer_entry(
            record,
            trace_entries=trace_entries,
            provenance=provenance,
            outcome_component=getattr(request, "outcome_column", None),
        ),
    ]
    for section in type(assay.measurement).model_fields:
        for entry in getattr(assay.measurement, section, []) or []:
            entry.subject_ref = record.subject_ref
    sealed = _seal(assay, decision=_decision(checks))
    _rows.remember(sealed.assay_id, sidecar)
    return sealed


#: The rule a trace decision applies: every composition check the record can run agrees.
TRACE_POLICY = {
    "id": "trace.composition_checks",
    "version": "1.0.0",
    "rule": (
        "qualified when every composition check the record supports (advantage replay, scalar-loss "
        "reconstruction, applied-weight identity) agrees within its tolerance; rejected when any "
        "disagrees; unresolved when the record supports none of them"
    ),
}


def _decision(checks: list[Any]) -> Any:
    """The decision the composition readings support, under `TRACE_POLICY`."""
    from reward_lens import contracts

    measured = [entry for entry in checks if entry.kind == "check"]
    if not measured:
        return contracts.Decision(
            state="unresolved",
            action=None,
            policy=None,
            reasons=["required_missing:trace.composition"],
            tradeoff=None,
            signature=None,
            regression_cases=[],
        )
    failed = [entry for entry in measured if not entry.check.passed]
    policy = contracts.models.PolicyRef(
        id=TRACE_POLICY["id"], digest=contracts.digest(TRACE_POLICY)
    )
    return contracts.Decision(
        state="rejected" if failed else "qualified",
        action="other",
        policy=policy,
        reasons=[f"blocking_finding:{entry.entry_id}" for entry in failed],
        tradeoff=None,
        signature=None,
        regression_cases=[],
    )


def _seal(assay: Any, *, decision: Any = None, reasons: list[str] | None = None) -> Any:
    """Install the decision, rebuild the holes and the method set, and take the record's id."""
    from reward_lens import contracts

    if decision is not None:
        assay.decision = decision
    else:
        assay.decision.reasons = list(reasons or [])
    assay.holes_from_entries()
    methods = sorted({entry.method.id for entry in assay.entries()})
    assay.producer.method_set = contracts.digest({"methods": methods})
    from reward_lens.core.provenance import stamp_build

    stamp_build(assay)
    assay.assay_id = contracts.digest(assay)
    return assay
