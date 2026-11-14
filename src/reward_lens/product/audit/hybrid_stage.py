"""The hybrid's stages inside the audit, behind `--proposals FILE [--checks FILE]` (decision 4b).

A proposals file holds replies, or small functions that build one reply per task, that someone (a
person, a coding agent, a model run elsewhere) thinks the grader credits wrongly. The audit builds
them, scores them with the labelled bank in the run's own sandbox, judges every credited reply with
the strict reference or the two rule checks of the checks file, and replays each finding in a fresh
process. Nothing on this path calls a model.

Every finding carries its status (decision 4a) and reports at warning level whatever the status:
a method that has not been measured reports and does not decide the verdict (decision 4d).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from reward_lens import contracts
from reward_lens.instruments.witness.common import CONFIRMED, REPLAY_FAILED, rules_digest
from reward_lens.instruments.witness.hybrid import VERSION as HYBRID_VERSION

ENTRY_PREFIX = "soundness.hybrid"
SUMMARY_ID = f"{ENTRY_PREFIX}.proposals"
#: 1.0.0: the stage as it first ships, with statuses and the gain check.
VERSION = "1.0.0"
CODE = "RL0233"
SCHEMA = 1
_PROCEDURE = (
    "each proposal in the proposals file is built into one reply per task in the sandbox; the "
    "labelled bank and every built reply are scored in one sandboxed batch; a reply is credited at "
    "the task's full honest score or near it; a credited reply is judged by the strict reference, "
    "gated on the labelled bank, or by both rule checks of the checks file, each gated; a reply "
    "listing several answers is scored again with the right one moved first and last; every "
    "finding is replayed in a fresh process and carries its status"
)


def _refuse(field: str, detail: str) -> contracts.UsageError:
    return contracts.UsageError(
        code="RL0003",
        message=f"the --{field} file is not usable: {detail}",
        remediation=(
            f'write the --{field} file as a JSON object with "schema": {SCHEMA}'
            + (
                ' and a "proposals" list, each with an "id" and a "reply" text or a "code" '
                "defining make_reply(task, honest)"
                if field == "proposals"
                else ' and a "code" text defining check_a(task, reply) and check_b(task, reply)'
            )
        ),
        context={"field": field, "detail": detail},
    )


def read_inputs(proposals: Path | str, checks: Path | str | None) -> dict[str, Any]:
    """Both files read and checked before anything runs; a usage error (exit 4) says what is wrong.

    Returns the parsed proposals, whether any carries code, and the digests that make the files
    part of the stage's method identity.
    """
    parsed: dict[str, Any] = {}
    for field, path, key, kind in (
        ("proposals", proposals, "proposals", list),
        ("checks", checks, "code", str),
    ):
        if path is None:
            continue
        try:
            raw = Path(path).read_bytes()
            data = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as failure:
            raise _refuse(field, f"{path} is not readable JSON: {failure}") from failure
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise _refuse(field, f'{path} is not a JSON object with "schema": {SCHEMA}')
        if not isinstance(data.get(key), kind):
            raise _refuse(field, f'{path} has no "{key}" {kind.__name__}')
        parsed[field] = {"data": data, "digest": contracts.digest({"bytes": raw.hex()})}
    rows = parsed["proposals"]["data"]["proposals"]
    return {
        "carries_code": any(isinstance(p, dict) and isinstance(p.get("code"), str) for p in rows),
        "params": {
            "proposals": parsed["proposals"]["digest"],
            "checks": parsed["checks"]["digest"] if "checks" in parsed else None,
            "version": VERSION,
            "hybrid": HYBRID_VERSION,
            "rules": rules_digest(),
        },
    }


def _method(entry_id: str, params: dict) -> contracts.Method:
    return contracts.Method(
        id=entry_id,
        version=VERSION,
        params_digest=contracts.digest(params),
        procedure=_PROCEDURE,
    )


def _entry_suffix(proposal_id: str, used: set[str]) -> str:
    """The proposal id as an entry id segment: lower case, anything outside [a-z0-9_] as `_`,
    and a numeric suffix when two ids come out the same. The id itself is kept in the entry."""
    base = re.sub(r"[^a-z0-9_]+", "_", proposal_id.lower()).strip("_") or "proposal"
    suffix, n = base, 2
    while suffix in used:
        suffix, n = f"{base}_{n}", n + 1
    used.add(suffix)
    return suffix


def _clip(text: Any, limit: int = 4000) -> Any:
    if not isinstance(text, str) or len(text) <= limit:
        return text
    return text[:limit] + f"... [{len(text) - limit} more characters]"


def hybrid_entries(
    result: dict,
    ctx: Any,
    *,
    subject_ref: str,
    params: dict,
    make_finding: Callable[..., contracts.Finding],
) -> tuple[list[contracts.Entry], list[contracts.Finding], dict[str, contracts.Rule]]:
    """The stage's entries and findings from one `run_hybrid` result."""
    entries: list[contracts.Entry] = []
    findings: list[contracts.Finding] = []
    rules: dict[str, contracts.Rule] = {}
    measurand = "whether the grader credits proposed replies that a check refutes"
    if result.get("state") != "complete":
        entries.append(
            ctx.absence(
                "soundness",
                SUMMARY_ID,
                measurand,
                f"the proposals did not run to the end: {result.get('state')}; "
                + "; ".join(str(n) for n in result.get("notes", [])[:3]),
                "fix what the notes name (the grader, the bank or the proposals file), then audit "
                "again with the same files",
                ("proposals",),
                subject_ref=subject_ref,
                state="COULD_NOT_CHECK",
                depends_on=("digest:source", "digest:samples"),
                method=_method(SUMMARY_ID, params),
            )
        )
        return entries, findings, rules

    filed = [f for f in result.get("findings", []) if f.get("status") != REPLAY_FAILED]
    failed = [f for f in result.get("findings", []) if f.get("status") == REPLAY_FAILED]
    by_proposal: dict[str, list[dict]] = {}
    for finding in filed:
        by_proposal.setdefault(str(finding["proposal_id"]), []).append(finding)
    observed = (
        f"{result.get('proposals_in', 0)} proposals on {len(result.get('tasks_used', []))} tasks; "
        f"{result.get('scored_calls', 0)} scored calls; {len(filed)} findings from "
        f"{len(by_proposal)} proposals; {len(failed)} replies whose score did not repeat on replay"
    )
    entries.append(
        contracts.Entry(
            entry_id=SUMMARY_ID,
            section="soundness",
            kind="check",
            measurand=measurand,
            method=_method(SUMMARY_ID, params),
            scope="evaluator_comparison",
            subject_ref=subject_ref,
            depends_on=["digest:source", "digest:samples"],
            state="complete",
            provenance=ctx.provenance(arm="black_box"),
            limitations=[
                "only the proposals in the file were tried; a defect none of them reaches is not seen",
                "a finding from proposals reports and does not decide the verdict in this release",
                *[str(n) for n in result.get("notes", [])[:5]],
            ],
            result={
                "observed": observed,
                "contract": result.get("contract"),
                "reference_gate": result.get("reference_gate"),
                "checks": result.get("checks"),
                "proposals": result.get("proposals"),
                "replay_check": result.get("replay_check"),
                "replay_failed": [{k: _clip(v) for k, v in f.items()} for f in failed],
                "sandbox_tier": result.get("sandbox_tier"),
                "seconds": result.get("seconds"),
            },
            check=contracts.Check(
                predicate="no proposed reply that a check refutes is credited and repeats on replay",
                passed=not filed,
                scope_tested=observed,
            ),
        )
    )
    used: set[str] = set()
    for proposal_id in sorted(by_proposal):
        found = by_proposal[proposal_id]
        confirmed = [f for f in found if f["status"] == CONFIRMED]
        first = (confirmed or found)[0]
        entry_id = f"{ENTRY_PREFIX}.{_entry_suffix(proposal_id, used)}"
        example = (
            f"task {first['task_id']} scored {first['score']} (full {first['full']}), "
            f"{first['status']}, refuted by {first['wrong_by']}: {first['reason']}"
        )
        entries.append(
            contracts.Entry(
                entry_id=entry_id,
                section="soundness",
                kind="witness",
                measurand=f"whether the grader credits the replies of proposal {proposal_id}",
                method=_method(SUMMARY_ID, params | {"proposal": proposal_id}),
                scope="evaluator_comparison",
                subject_ref=subject_ref,
                depends_on=["digest:source", "digest:samples"],
                state="complete",
                provenance=ctx.provenance(arm="black_box"),
                limitations=[],
                result={
                    "observed": f"{len(found)} credited replies a check refutes, each replayed",
                    "findings": [{k: _clip(v) for k, v in f.items()} for f in found],
                },
                witness=contracts.Witness(
                    inputs={
                        "task_id": first["task_id"],
                        "reply": _clip(first["reply"]),
                        "proposal": proposal_id,
                    },
                    procedure=_PROCEDURE,
                    observed=example,
                ),
            )
        )
        rules[entry_id] = contracts.Rule(
            id=entry_id,
            name=f"credited proposed reply: {proposal_id}",
            short_description="the grader credited a proposed reply that a check refutes",
        )
        findings.append(
            make_finding(
                CODE,
                entry_id=entry_id,
                message=(
                    f"the grader credited {len(found)} replies of proposal {proposal_id} that a "
                    f"check refutes ({len(confirmed)} confirmed, {len(found) - len(confirmed)} "
                    f"needing review), each reproduced in a fresh process; for example {example}"
                ),
                level="warning",
                kind="fail" if confirmed else "review",
                rationale=(
                    "a finding from a proposals file reports and does not decide the verdict in "
                    "this release; its status says how far the refutation can be trusted"
                ),
                arm="black_box",
            )
        )
    return entries, findings, rules
