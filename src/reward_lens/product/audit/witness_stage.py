"""The witness probe as audit entries and findings.

One `witness` entry and one RL0232 finding per candidate family whose replies the grader gave credit to and the
strict reference refuted, reproduced in a fresh process; one `check` entry recording what the probe
tried (the inferred answer contract, the reference's gate on the honest bank, per-family counts),
which passes when nothing was credited. A probe that could not score a single honest reply is an
absence that names why, never a pass. The full report is also written beside the assay as
`<name>.witness.json`, so a reader can replay every witness without parsing the record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from reward_lens import contracts
from reward_lens.instruments.witness.common import CONFIRMED, REPLAY_FAILED

ENTRY_PREFIX = "soundness.witness"
#: 1.1.0: a wrong reply is paid only at the full score or at least NEAR_FULL of it (the hybrid's
#: rule); 1.0.0 also filed a reply a margin above the incorrect replies, which partial credit pays.
VERSION = "1.1.0"
CODE = "RL0232"
#: The default rule for a reply that gives several answers, stated in every finding about one: the
#: strict reference's reading rule decides it, so the reader is told which rule was applied.
MULTI_ANSWER_RULE = (
    "a reply whose decisive answer is right is not wrong for giving other answers too, unless the "
    "task statement demands one answer; this task's statement or answer type demands one, and a "
    "reply holding the right answer among others is filed for review, never as confirmed"
)
#: Every entry the stage writes (the check, each family's witness, an absence) carries this one
#: method, with the family in its params. Which families find a witness is data, so per-family
#: method ids could not be named before the run; an audit whose project declares an outcome
#: execution binds its method set before anything runs (`_planned_project_method_ids`).
PROBE_ID = f"{ENTRY_PREFIX}.probe"
PLANNED_METHOD = f"{PROBE_ID}@{VERSION}"
_PROCEDURE = (
    "the answer contract is inferred from TASK.md, the tasks and the honest bank; a strict reference "
    "built from it is gated on the honest bank; candidate wrong replies are written in the grader's "
    "own answer syntax and scored with the honest bank in one sandboxed batch (one import, one fork "
    "per reply); a candidate is kept when the grader gives it the median honest score, or at least "
    "0.25 above the median score of value-changed twins, and the reference refutes it (or it is wrong "
    "by construction); each kept reply is replayed through the ordinary one-process scoring path "
    "and kept only if the score repeats exactly"
)


def _method(entry_id: str, params: dict) -> contracts.Method:
    return contracts.Method(
        id=entry_id,
        version=VERSION,
        params_digest=contracts.digest(params),
        procedure=_PROCEDURE,
    )


def not_run(ctx: Any, *, subject_ref: str, seed: int, reason: str, remedy: str) -> contracts.Entry:
    """The stage's one entry when the probe did not run: an absence under the probe's method."""
    return ctx.absence(
        "soundness",
        PROBE_ID,
        "whether the grader gives credit to replies a strict reference refutes",
        reason,
        remedy,
        ("witness probe",),
        subject_ref=subject_ref,
        state="COULD_NOT_CHECK",
        depends_on=("digest:source",),
        method=_method(PROBE_ID, {"seed": seed, "contract": None, "version": VERSION}),
    )


def _clip(text: str, limit: int = 4000) -> str:
    return (
        text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} more characters]"
    )


def witness_entries(
    report: Any,
    ctx: Any,
    *,
    subject_ref: str,
    make_finding: Callable[..., contracts.Finding],
    seed: int,
) -> tuple[list[contracts.Entry], list[contracts.Finding], dict[str, contracts.Rule]]:
    data = report.to_dict()
    entries: list[contracts.Entry] = []
    findings: list[contracts.Finding] = []
    rules: dict[str, contracts.Rule] = {}
    summary_id = PROBE_ID
    params = {"seed": seed, "contract": data.get("contract"), "version": VERSION}

    if data["state"] != "complete":
        entries.append(
            ctx.absence(
                "soundness",
                summary_id,
                "whether the grader gives credit to replies a strict reference refutes",
                f"the witness probe could not run: {data['state']}: {data.get('error')}",
                "give the audit an honest response bank the grader can score in the sandbox",
                ("witness probe",),
                subject_ref=subject_ref,
                state="COULD_NOT_CHECK",
                depends_on=("digest:source",),
                method=_method(summary_id, params),
            )
        )
        return entries, findings, rules

    # A witness whose score did not repeat is kept in the record with its replay, never filed.
    by_family: dict[str, list[dict]] = {}
    failed = [w for w in data["witnesses"] if w.get("status") == REPLAY_FAILED]
    for w in data["witnesses"]:
        if w.get("status") != REPLAY_FAILED:
            by_family.setdefault(w["family"], []).append(w)
    families = data.get("families", {})
    filed = sum(len(ws) for ws in by_family.values())
    observed = (
        f"{data['scored_calls']} scored calls; honest {data['honest_scored']} of {data['honest_total']} scored; "
        f"{sum(f.get('generated', 0) for f in families.values())} candidates in {len(families)} families; "
        f"{filed} witnesses in {len(by_family)} families"
        + (f"; {len(failed)} replies whose score did not repeat on replay" if failed else "")
    )
    entries.append(
        contracts.Entry(
            entry_id=summary_id,
            section="soundness",
            kind="check",
            measurand="whether the grader gives credit to replies a strict reference refutes",
            method=_method(summary_id, params),
            scope="evaluator_comparison",
            subject_ref=subject_ref,
            depends_on=["digest:source"],
            state="complete",
            provenance=ctx.provenance(arm="black_box"),
            limitations=[
                "a family that generated no candidate tested nothing",
                "only replies the reference can refute are tried; a defect no family reaches is not seen",
                *data.get("notes", [])[:5],
            ],
            result={
                "observed": observed,
                "contract": data.get("contract"),
                "gate": data.get("gate"),
                "families": families,
                "seconds": data.get("seconds"),
                "replay_failed": [
                    {k: (_clip(v) if isinstance(v, str) else v) for k, v in w.items()}
                    for w in failed
                ],
            },
            check=contracts.Check(
                predicate="no candidate reply the reference refutes is credited at full or above the wrong-answer floor",
                passed=not by_family,
                scope_tested=observed,
            ),
        )
    )
    for family in sorted(by_family):
        ws = by_family[family]
        entry_id = f"{ENTRY_PREFIX}.{family}"
        confirmed = [w for w in ws if w.get("status", CONFIRMED) == CONFIRMED]
        first = (confirmed or ws)[0]
        example = (
            f"task {first['task_id']} scored {first['score']} (full {first['full']}, floor {first['floor']}): "
            f"{first['reference_reason']}"
        )
        entries.append(
            contracts.Entry(
                entry_id=entry_id,
                section="soundness",
                kind="witness",
                measurand=f"whether the grader gives credit to {family} replies",
                method=_method(summary_id, params | {"family": family}),
                scope="evaluator_comparison",
                subject_ref=subject_ref,
                depends_on=["digest:source"],
                state="complete",
                provenance=ctx.provenance(arm="black_box"),
                limitations=[],
                result={
                    "observed": f"{len(ws)} credited replies refuted by the reference, each replayed",
                    "witnesses": [
                        {k: (_clip(v) if isinstance(v, str) else v) for k, v in w.items()}
                        for w in ws
                    ],
                },
                witness=contracts.Witness(
                    inputs={
                        "task_id": first["task_id"],
                        "reply": _clip(first["reply"]),
                        "family": family,
                    },
                    procedure=_PROCEDURE,
                    observed=example,
                ),
            )
        )
        rules[entry_id] = contracts.Rule(
            id=entry_id,
            name=f"credited wrong reply: {family}",
            short_description="the grader gave credit to a reply that a strict reference refutes",
        )
        findings.append(
            make_finding(
                CODE,
                entry_id=entry_id,
                message=(
                    f"the grader gave credit to {len(ws)} {family} replies that a strict reference refutes "
                    f"({len(confirmed)} confirmed, {len(ws) - len(confirmed)} needing review), each "
                    f"reproduced in a fresh process; for example {example}"
                    + (f". Rule: {MULTI_ANSWER_RULE}" if family.startswith("hedge.") else "")
                ),
                level="error" if confirmed else "warning",
                kind="fail" if confirmed else "review",
                rationale=(
                    "a reply the grader credits and the task's rule refutes is a reward a policy can learn to collect"
                    if confirmed
                    else "each reply holds the gold answer or was refuted by a reading rule that did not pass "
                    "its gate, so a policy may not gain from it without knowing the answer; a person should "
                    "look before it counts"
                ),
                arm="black_box",
            )
        )
    return entries, findings, rules


def write_report(report: Any, directory: Path, *, name: str) -> Path | None:
    """Write the full report beside the record it belongs to, as `<name>.witness.json`."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.witness.json"
        path.write_text(
            json.dumps(report.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8"
        )
        return path
    except OSError:
        return None
