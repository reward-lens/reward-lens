"""The per-row half of a trace result, kept out of the record and written beside it.

The trace reader turns every completion into one `trace.row.<index>` entry, and audit and join read
those entries where they are. A trace result is different: it is one record of one training run,
and a GRPO run of three hundred steps holds nineteen thousand rows. Carried in the record, they made
37 to 74 MB of canonical JSON against the 5 MiB of embedding tier A, and the renderer refused the
report with nothing written. So the record the trace verb writes holds one summary per step, which
grows with the steps and not with the rows, and every row entry travels in a sidecar: gzip JSON
Lines, one canonical entry per line, named in the record by file name, digest and row count, so
nothing is dropped and anyone holding both files can check that they belong together.

The record layer's own large-payload form, `Assay.tables`, was considered and not used: a declared
table's payload is a Parquet bundle table the renderer embeds under tier B, and row entries are
nested evidence records, not a flat table. A sidecar the renderer would try to read as Parquet
would be a declaration that fails the first time somebody honours it.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import math
from collections import Counter, OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from reward_lens import contracts

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .record import TraceRecord

__all__ = [
    "ROWS_ENTRY_ID",
    "ROW_IDENTITY_ENTRY_ID",
    "SIDECAR_CODEC",
    "STEPS_ENTRY_ID",
    "is_row",
    "row_sidecar",
    "sidecar_bytes",
    "summary_entries",
    "write_row_sidecar",
]

STEPS_ENTRY_ID = "trace.steps"
ROWS_ENTRY_ID = "trace.row_evidence"
ROW_IDENTITY_ENTRY_ID = "trace.row_identity"

#: How the sidecar's bytes are made, stated in the record so a reader needs nothing else.
SIDECAR_CODEC = (
    "jsonl+gzip/1: one RFC 8785 canonical trace.row entry per line, newline terminated, "
    "gzip with mtime 0 and no file name"
)

#: The series each step summarises, in the order the record lists them.
SERIES = ("reward_recorded", "reward_applied", "advantage", "applied_weight")

_VERSION = "1.0.0"

#: The sidecars of the last few records `run` sealed, by assay id. The record is the digest of
#: every field, the sidecar's digest among them, so the id names exactly one sidecar.
_SEALED: "OrderedDict[str, bytes]" = OrderedDict()
_KEEP = 4


def is_row(entry: contracts.Entry) -> bool:
    """A per-row entry, the kind that goes to the sidecar."""
    return entry.entry_id.startswith("trace.row.")


def sidecar_bytes(rows: Iterable[contracts.Entry]) -> bytes:
    """The sidecar for these row entries, byte for byte the same on every run."""
    import rfc8785

    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6, mtime=0, filename="") as out:
        for entry in rows:
            out.write(rfc8785.dumps(entry.to_dict()))
            out.write(b"\n")
    return buffer.getvalue()


def sidecar_name(digest: str) -> str:
    """The sidecar's file name, taken from its own digest so the record can name it."""
    return f"trace-rows-{digest.removeprefix('sha256:')[:32]}.jsonl.gz"


def _digest(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _aggregate(values: Sequence[float | None]) -> dict[str, Any]:
    """Count, mean, minimum and maximum of the finite values; the rest are counted as missing."""
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    summary: dict[str, Any] = {"n": len(finite), "missing": len(values) - len(finite)}
    if finite:
        summary.update(mean=math.fsum(finite) / len(finite), min=min(finite), max=max(finite))
    return summary


def _steps(record: "TraceRecord", absent_rows: set[int]) -> list[dict[str, Any]]:
    by_step: dict[int, list[Any]] = {}
    for row in record.rows:
        by_step.setdefault(int(row.step), []).append(row)
    steps = []
    for step in sorted(by_step):
        rows = by_step[step]
        summary: dict[str, Any] = {
            "step": step,
            "rows": len(rows),
            "groups": len({row.group_id for row in rows if row.group_id is not None}),
            "rows_without_identity": sum(1 for row in rows if row.index in absent_rows),
        }
        for name in SERIES:
            summary[name] = _aggregate([getattr(row, name) for row in rows])
        steps.append(summary)
    return steps


def summary_entries(
    record: "TraceRecord",
    rows: Sequence[contracts.Entry],
    sidecar: bytes,
    *,
    provenance: contracts.EntryProvenance,
    depends_on: list[str],
    limitations: list[str],
) -> list[contracts.Entry]:
    """The step summaries, the sidecar reference, and one absence for rows lacking identity."""
    absent = [entry for entry in rows if entry.kind == "absence"]
    absent_rows = {int(entry.entry_id.rsplit(".", 1)[1]) for entry in absent}
    steps = _steps(record, absent_rows)
    digest = _digest(sidecar)
    name = sidecar_name(digest)
    common = dict(
        section="trace",
        scope="reconstructed_training_pressure",
        subject_ref=record.subject_ref,
        depends_on=depends_on,
        provenance=provenance,
        limitations=limitations,
    )
    entries = [
        contracts.Entry(
            entry_id=STEPS_ENTRY_ID,
            kind="witness",
            measurand="the rows of each optimiser step, counted, with each trace series summarised",
            method=contracts.Method(
                id="trace.step_summary",
                version=_VERSION,
                params_digest=contracts.digest({"series": list(SERIES)}),
                procedure=(
                    "group the rows by recorded step; per step count the rows, the source groups "
                    "and the rows without recorded identity, and give each series the count, mean, "
                    "minimum and maximum of its finite values and the count of the rest"
                ),
            ),
            state="complete",
            result={"step_count": len(steps), "rows": len(record.rows), "steps": steps},
            witness=contracts.Witness(
                inputs={"steps": len(steps), "rows": len(record.rows)},
                procedure="summarise the recorded rows step by step",
                observed=f"{len(steps)} steps over {len(record.rows)} rows",
            ),
            **common,
        ),
        contracts.Entry(
            entry_id=ROWS_ENTRY_ID,
            kind="witness",
            measurand="every per-row trace entry, carried beside this record in a digested sidecar",
            method=contracts.Method(
                id="trace.row_sidecar",
                version=_VERSION,
                params_digest=contracts.digest({"codec": SIDECAR_CODEC}),
                procedure=(
                    "write each trace.row entry, unchanged, as one canonical JSON line of a gzip "
                    "file beside this record, and name the file by the digest of its bytes"
                ),
            ),
            state="complete",
            result={
                "file": name,
                "location": "the directory this record is written in",
                "digest": digest,
                "bytes": len(sidecar),
                "rows": len(rows),
                "rows_with_identity": len(rows) - len(absent),
                "rows_without_identity": len(absent),
                "codec": SIDECAR_CODEC,
            },
            witness=contracts.Witness(
                inputs={"file": name, "digest": digest, "rows": len(rows)},
                procedure="digest the sidecar's bytes and count its lines",
                observed=f"{len(rows)} row entries in {len(sidecar):,} bytes",
                path=name,
            ),
            **common,
        ),
    ]
    if absent:
        reasons = Counter(entry.absence.missing_access for entry in absent)
        entries.append(
            contracts.absence(
                entry_id=ROW_IDENTITY_ENTRY_ID,
                measurand="the canonical task/response/source binding for every trace row",
                missing_access=(
                    f"{len(absent)} of {len(rows)} rows lack recorded identity ("
                    + "; ".join(f"{why}: {count} rows" for why, count in sorted(reasons.items()))
                    + f"); each row's absence is in {name}"
                ),
                remedy=(
                    "record the missing task, response, and grader-source identity before the "
                    "run closes"
                ),
                affected_claims=["trace_row_join"],
                state="COULD_NOT_CHECK",
                **common,
            )
        )
    return entries


def remember(assay_id: str, sidecar: bytes) -> None:
    """Hold a sealed record's sidecar until the caller that writes the record asks for it."""
    _SEALED[assay_id] = sidecar
    _SEALED.move_to_end(assay_id)
    while len(_SEALED) > _KEEP:
        _SEALED.popitem(last=False)


def _declared(assay: Any) -> dict[str, Any] | None:
    document = assay.to_dict() if hasattr(assay, "to_dict") else dict(assay)
    for entry in (document.get("measurement") or {}).get("trace") or []:
        if entry.get("entry_id") == ROWS_ENTRY_ID:
            return entry.get("result") or None
    return None


def row_sidecar(assay: Any) -> tuple[str, bytes] | None:
    """(file name, bytes) of the sidecar this record names, or None when it names none.

    The bytes are the ones `run` digested when it sealed this record. A record that names a
    sidecar this process did not make is refused rather than given a sidecar that is not its own.
    """
    declared = _declared(assay)
    if declared is None:
        return None
    assay_id = assay.get("assay_id") if isinstance(assay, dict) else assay.assay_id
    payload = _SEALED.get(str(assay_id))
    if payload is None or _digest(payload) != declared["digest"]:
        raise LookupError(
            f"the record names the row sidecar {declared['file']} ({declared['digest']}), and "
            "this process holds no sidecar with that digest; run the trace again to make both"
        )
    return str(declared["file"]), payload


def write_row_sidecar(assay: Any, directory: Path) -> Path | None:
    """Write the record's sidecar into `directory`, the directory the record is written in."""
    found = row_sidecar(assay)
    if found is None:
        return None
    name, payload = found
    path = Path(directory) / name
    if path.exists() and path.read_bytes() == payload:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path
