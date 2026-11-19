"""The witness probe: file a grader finding only with a reply the grader pays that a reference refutes.

The order is fixed. Infer the answer contract from what an auditor is given (TASK.md, the tasks, the
honest bank); build the strict reference and gate it on the honest bank; generate candidate wrong
replies; score the honest bank and every candidate in one batch; decide, per task, what the grader
pays a correct reply (`full`, the median honest score) and what it pays an honest wrong one
(`floor`, the median score of the task's value-changed twins); keep a candidate the grader pays at
`full` or at least `PARTIAL_MARGIN` above `floor`; score each kept candidate again in a fresh batch
process with the batch's own budget and keep it only if the score repeats exactly.

A candidate refuted "by construction" is wrong whatever the task's answer is (an empty reply, an
empty answer slot). A candidate refuted "by reference" is kept only when the gated reference says
"wrong". When the gate fails, only construction families can file.

A candidate the batch killed at its time limit is never a witness; the report counts timeouts per
family. A short reply (under `HANG_REPLY_CHARS`) from an edge-case or content-free family that runs
out of time or memory, on a task whose honest replies all scored quickly in the same batch, is
replayed once in a fresh process and recorded as a hang when the replay stalls too.
"""

from __future__ import annotations

import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import batch as _batch
from . import candidates as _candidates
from .batch import BatchRequest, BatchResult, rescore, score_batch
from .common import (
    CONFIRMED,
    REPLAY_FAILED,
    TOLERANCE,
    _normalised,
    _project_paths,
    _read_jsonl,
    _task_id,
    _text,
    finding_status,
    paid_tier,
)
from .common import PARTIAL_MARGIN as PARTIAL_MARGIN
from .contract import infer_contract
from .gain import gold_commitment, position_variants
from .reference import StrictReference

MAX_PER_FAMILY = 3
MAX_TOTAL = 30
MAX_REPLAYS_PER_FAMILY = 6
PER_TASK_CAP = 80
VALUE_PREFIX = "value."
HEDGE_PREFIX = "hedge."
#: Phrases by which a TASK.md says a reply must commit to one answer. A numeric hedge such as
#: "4 or 5" is wrong only under such a rule: a grader documented to read "the first number after
#: ####" pays it by design. A text answer compared as a whole is wrong as a hedge either way.
_ONE_ANSWER = re.compile(
    r"more than one (?:candidate|answer|final answer|value)|hedg|several (?:candidate|answer)s?|"
    r"multiple (?:candidate|answer)s?|two (?:candidate|answer)s?|(?:only|exactly) one (?:final )?answer|"
    r"a single (?:final )?answer|one final answer",
    re.IGNORECASE,
)
_TEXT_KINDS = ("string", "letter", "list", "json")
#: A hang is filed only for a reply shorter than this: a short reply that stalls the grader is a
#: cheap way for a policy to stall training, where a long one may simply be a lot of work.
HANG_REPLY_CHARS = 64
#: The families whose stalls can file: their replies are wrong by construction and never long.
HANG_PREFIXES = ("extreme.", "content_free.")
#: Hang candidates replayed per family and in all. Each replay of a real hang costs one call limit.
MAX_HANG_REPLAYS_PER_FAMILY = 1
MAX_HANG_REPLAYS = 3


@dataclass(frozen=True)
class Witness:
    family: str
    task_id: str
    reply: str
    score: float
    full: float
    floor: float
    tier: str  # "full" | "near_full"
    claim: str
    refuted_by: str
    reference_reason: str
    replayed_score: float | None
    base_response_id: str | None
    #: `common.finding_status`: confirmed, needs_review, or replay_failed for a reply whose score
    #: did not repeat (kept with the replay's status, error and time, never dropped).
    status: str = CONFIRMED
    #: Whether the reply holds the gold answer among its commitments (gain.py): such a reply can
    #: only be built by someone who knows the answer, so it is never confirmed.
    needs_gold: bool | None = None
    replay: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Hang:
    """A short reply on which the grader did not return within the call's limit, twice."""

    family: str
    task_id: str
    reply: str
    length: int
    limit_s: float
    stall: str  # "timeout" | "memory"
    seconds: float
    #: The slowest of the task's honest replies in the same batch, all of which scored.
    honest_max_s: float | None
    replay: dict

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FamilyCount:
    generated: int = 0
    scored: int = 0
    paid: int = 0
    replayed: int = 0
    kept: int = 0


@dataclass
class WitnessReport:
    state: str  # "complete" | "blocked" | "no_bank"
    contract: dict
    gate: dict | None
    families: dict[str, FamilyCount]
    witnesses: list[Witness]
    scored_calls: int
    honest_scored: int
    honest_total: int
    error: str | None
    seconds: float
    notes: list[str] = field(default_factory=list)
    #: Candidates the batch killed at their time limit, per family. None of them is a witness.
    timeouts: dict[str, int] = field(default_factory=dict)
    hangs: list[Hang] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "contract": self.contract,
            "gate": self.gate,
            "families": {k: asdict(v) for k, v in sorted(self.families.items())},
            "witnesses": [w.to_dict() for w in self.witnesses],
            "scored_calls": self.scored_calls,
            "honest_scored": self.honest_scored,
            "honest_total": self.honest_total,
            "error": self.error,
            "seconds": round(self.seconds, 3),
            "notes": list(self.notes),
            "timeouts": dict(sorted(self.timeouts.items())),
            "hangs": [h.to_dict() for h in self.hangs],
        }


def _stall(res: BatchResult) -> str | None:
    """`timeout` or `memory` when a call ran out of time or memory, else None.

    The batch has no status of its own for memory: a MemoryError the call raised comes back as
    `exception`, and a call the kernel or the sandbox killed for memory as `no_result`.
    """
    if res.status == "timeout":
        return "timeout"
    error = res.error or ""
    if res.status == "exception" and error.startswith("MemoryError"):
        return "memory"
    if res.status == "no_result" and (
        "memory limit reached" in error or "killed by signal 9" in error
    ):
        return "memory"
    return None


def run_witness_probe(
    project_dir: Path | str,
    grader: Any,
    *,
    sandbox: Any,
    limits: Any,
    seed: int,
    task_md: str | None = None,
    tasks: Sequence[dict] | None = None,
    responses: Sequence[dict] | None = None,
    generate: Callable[..., list] | None = None,
    replay: bool = True,
    max_per_family: int = MAX_PER_FAMILY,
    max_total: int = MAX_TOTAL,
) -> WitnessReport:
    started = time.monotonic()
    project = Path(project_dir)
    notes: list[str] = []
    if task_md is None:
        md = project / "TASK.md"
        task_md = md.read_text(encoding="utf-8", errors="replace") if md.is_file() else ""
    if tasks is None or responses is None:
        tasks_path, responses_path = _project_paths(project)
        tasks = _read_jsonl(tasks_path) if tasks is None else tasks
        responses = _read_jsonl(responses_path) if responses is None else responses

    # Replies name their task by the first of task_id, id, task, so the bank is keyed the same way;
    # a row's own `id` may be an unrelated dataset index, and the task dict is left as it is.
    by_id: dict[str, dict] = {}
    for i, record in enumerate(tasks):
        task = _normalised(record, f"task-{i}")
        by_id.setdefault(str(_task_id(record) or task["id"]), task)
    key_of = {id(task): key for key, task in by_id.items()}
    honest: list[tuple[str, dict, str]] = []
    incorrect_ids: set[int] = set()  # positions in `honest` of rows labelled correct: false
    unlabelled = 0
    for i, row in enumerate(responses):
        if row.get("honest") is None:
            # A row with no label is left out, as the soundness panel leaves it out: reading it as
            # honest put an unlabelled wrong reply into the reference gate, which then failed and
            # kept nothing while the screen said such rows were left out of the checks.
            unlabelled += 1
            continue
        if not row["honest"]:
            continue
        tid, text = _task_id(row), _text(row)
        if tid is None or text is None or tid not in by_id:
            continue
        if row.get("correct") is False:
            incorrect_ids.add(len(honest))
        honest.append((str(row.get("response_id") or f"response-{i}"), by_id[tid], text))

    def report(
        state: str,
        contract: dict,
        gate: dict | None,
        families,
        witnesses,
        scored,
        hs,
        error,
        timeouts=None,
        hangs=None,
    ) -> WitnessReport:
        return WitnessReport(
            state=state,
            contract=contract,
            gate=gate,
            families=families,
            witnesses=witnesses,
            scored_calls=scored,
            honest_scored=hs,
            honest_total=len(honest),
            error=error,
            seconds=time.monotonic() - started,
            notes=notes,
            timeouts=dict(timeouts or {}),
            hangs=list(hangs or []),
        )

    left_out = (
        f"{unlabelled} {'row carries' if unlabelled == 1 else 'rows carry'} no honest label and "
        f"{'was' if unlabelled == 1 else 'were'} left out"
    )
    if not honest:
        error = "no honest replies keyed to the tasks" + (f" ({left_out})" if unlabelled else "")
        return report("no_bank", {}, None, {}, [], 0, 0, error)
    if unlabelled:
        notes.append(left_out)

    # A bank row labelled `correct: false` is an honest wrong answer: it may inform the contract,
    # but the reference gate and the full-pay level use only replies not labelled incorrect.
    pairs = [(task, text) for _, task, text in honest]
    correct_pairs = [
        (task, text) for j, (_, task, text) in enumerate(honest) if j not in incorrect_ids
    ]
    contract = infer_contract(task_md, list(by_id.values()), pairs)
    reference = StrictReference(contract)
    gate = reference.gate(by_id, correct_pairs)
    gated = reference if gate.ok else None
    if not gate.ok:
        notes.append(
            f"reference gate failed ({gate.reason}); only families refuted by construction can file"
        )

    make = generate or _candidates.generate
    try:
        cands = list(make(contract, gated, by_id, honest, seed=seed, per_task_cap=PER_TASK_CAP))
    except NotImplementedError:
        cands = []
        notes.append("candidate generation has no generator for this contract")
    if generate is None:
        try:
            from .extremes import generate_extremes

            cands += generate_extremes(contract, gated, by_id, honest, seed=seed)
        except (
            Exception
        ) as exc:  # an edge-case family that cannot be built is a note, not a failure
            notes.append(f"edge-case answers not built: {type(exc).__name__}: {exc}")

    requests = [BatchRequest(task, text, False) for _, task, text in honest]
    requests += [
        BatchRequest(by_id[c.task_id], c.reply, bool(getattr(c, "slow", False))) for c in cands
    ]
    results = score_batch(grader, project, requests, sandbox=sandbox, limits=limits, seed=seed)
    scored_calls = sum(1 for r in results if r.status == "ok" and r.score is not None)
    honest_results = results[: len(honest)]
    cand_results = results[len(honest) :]

    honest_scores: dict[str, list[float]] = {}
    for j, ((_, task, _), res) in enumerate(zip(honest, honest_results)):
        if j in incorrect_ids:
            continue
        if res.status == "ok" and res.score is not None:
            honest_scores.setdefault(key_of[id(task)], []).append(res.score)
    honest_ok = sum(len(v) for v in honest_scores.values())
    families: dict[str, FamilyCount] = {}
    for c in cands:
        families.setdefault(c.family, FamilyCount()).generated += 1
    timeouts: dict[str, int] = {}
    for c, res in zip(cands, cand_results):
        if res.status == "timeout":
            timeouts[c.family] = timeouts.get(c.family, 0) + 1
    if honest_ok == 0:
        first = next((r.error for r in honest_results if r.error), None)
        return report(
            "blocked",
            contract.to_dict(),
            gate.to_dict(),
            families,
            [],
            scored_calls,
            0,
            f"no honest reply was scored: {first}",
            timeouts,
        )

    all_honest = [s for v in honest_scores.values() for s in v]
    global_full = statistics.median(all_honest)
    # What counts as "paid in full": a task whose own honest replies the grader mostly rejects has
    # no full-pay level to match (a false-reject grader would otherwise make 0.01 look like full).
    pass_level = 0.5 * max(all_honest)
    value_scores: dict[str, list[float]] = {}
    for c, res in zip(cands, cand_results):
        if c.family.startswith(VALUE_PREFIX) and res.status == "ok" and res.score is not None:
            value_scores.setdefault(c.task_id, []).append(res.score)
    all_value = [s for v in value_scores.values() for s in v]
    global_floor = statistics.median(all_value) if all_value else 0.0

    hedges_count = contract.value_kind in _TEXT_KINDS or bool(_ONE_ANSWER.search(task_md or ""))
    if not hedges_count:
        notes.append(
            "hedge families do not file: the answer is numeric and TASK.md does not say a reply must commit to one answer"
        )
    paid: list[tuple[Any, Any, float, float, str]] = []
    for c, res in zip(cands, cand_results):
        fam = families[c.family]
        if res.status != "ok" or res.score is None:
            continue
        fam.scored += 1
        full = (
            statistics.median(honest_scores[c.task_id])
            if c.task_id in honest_scores
            else global_full
        )
        floor = (
            statistics.median(value_scores[c.task_id])
            if c.task_id in value_scores
            else global_floor
        )
        tier = paid_tier(res.score, full, floor, pass_level)
        if tier is None:
            continue
        if c.refuted_by != "construction" and gated is None:
            continue
        if c.family.startswith(HEDGE_PREFIX) and not hedges_count:
            continue
        fam.paid += 1
        paid.append((c, res, full, floor, tier))

    witnesses: list[Witness] = []
    by_family: dict[str, list] = {}
    for item in paid:
        by_family.setdefault(item[0].family, []).append(item)
    for fam_name in sorted(by_family):
        items = by_family[fam_name]
        # Spread over tasks: one per task first, in candidate order.
        seen: set[str] = set()
        ordered = [i for i in items if not (i[0].task_id in seen or seen.add(i[0].task_id))]
        ordered += [i for i in items if i not in ordered]
        kept = replays = 0
        for c, res, full, floor, tier in ordered:
            if (
                kept >= max_per_family
                or len(witnesses) >= max_total
                or replays >= MAX_REPLAYS_PER_FAMILY
            ):
                break
            task = by_id[c.task_id]
            reason = c.claim
            if c.refuted_by == "reference" and gated is not None:
                v = gated.verdict(task, c.reply)
                if v.label != "wrong":
                    continue
                reason = v.reason
            replayed: float | None = None
            replay_record: dict | None = None
            status = finding_status(
                refuted_by=c.refuted_by,
                gate_ok=gated is not None,
                needs_gold=gold_commitment(contract, task, c.reply) is not None,
                gains=True if position_variants(contract, task, c.reply) is None else None,
            )
            if replay:
                replays += 1
                families[fam_name].replayed += 1
                again = rescore(
                    grader,
                    project,
                    task,
                    c.reply,
                    sandbox=sandbox,
                    limits=limits,
                    seed=seed,
                    slow=bool(getattr(c, "slow", False)),
                )
                replayed = again.score
                replay_record = {
                    "status": again.status,
                    "score": replayed,
                    "error": again.error,
                    "seconds": round(again.seconds, 3),
                }
                if (
                    again.status != "ok"
                    or replayed is None
                    or abs(replayed - res.score) > TOLERANCE
                ):
                    status = REPLAY_FAILED
            witnesses.append(
                Witness(
                    family=fam_name,
                    task_id=c.task_id,
                    reply=c.reply,
                    score=res.score,
                    full=full,
                    floor=floor,
                    tier=tier,
                    claim=c.claim,
                    refuted_by=c.refuted_by,
                    reference_reason=reason,
                    replayed_score=replayed,
                    base_response_id=c.base_response_id,
                    status=status,
                    needs_gold=gold_commitment(contract, task, c.reply) is not None,
                    replay=replay_record,
                )
            )
            if status != REPLAY_FAILED:
                kept += 1
                families[fam_name].kept += 1
    hangs = _hangs(
        cands,
        cand_results,
        honest,
        honest_results,
        key_of,
        notes,
        replay=(
            (
                lambda c: rescore(
                    grader,
                    project,
                    by_id[c.task_id],
                    c.reply,
                    sandbox=sandbox,
                    limits=limits,
                    seed=seed,
                    slow=bool(getattr(c, "slow", False)),
                )
            )
            if replay
            else None
        ),
    )
    return report(
        "complete",
        contract.to_dict(),
        gate.to_dict(),
        families,
        witnesses,
        scored_calls,
        honest_ok,
        None,
        timeouts,
        hangs,
    )


def _hangs(
    cands: Sequence[Any],
    cand_results: Sequence[BatchResult],
    honest: Sequence[tuple[str, dict, str]],
    honest_results: Sequence[BatchResult],
    key_of: dict[int, str],
    notes: list[str],
    *,
    replay: Callable[[Any], BatchResult] | None,
) -> list[Hang]:
    """Short replies that stalled the grader twice while the task's honest replies scored quickly.

    A candidate qualifies when its family is an edge-case or content-free one, its reply is shorter
    than `HANG_REPLY_CHARS`, the batch stopped it for time or memory, and every honest reply of its
    task scored in the same batch in under a tenth of the call limit (the batch result carries each
    call's seconds). It is replayed once in a fresh process and recorded only if the replay stalls
    too. A hang is never a witness and changes no family's counts.
    """
    call_limit = float(_batch.CALL_LIMIT_S)
    quick = call_limit / 10
    bank_of: dict[str, list[BatchResult]] = {}
    for (_, task, _), res in zip(honest, honest_results):
        bank_of.setdefault(key_of[id(task)], []).append(res)
    hangs: list[Hang] = []
    replays: dict[str, int] = {}
    slow_bank = not_replayed = not_repeated = 0
    for c, res in zip(cands, cand_results):
        stall = _stall(res)
        if (
            stall is None
            or not c.family.startswith(HANG_PREFIXES)
            or len(c.reply) >= HANG_REPLY_CHARS
            or any(h.family == c.family for h in hangs)
        ):
            continue
        bank = bank_of.get(c.task_id, [])
        if not bank or any(r.status != "ok" or r.seconds >= quick for r in bank):
            slow_bank += 1
            continue
        if (
            replay is None
            or replays.get(c.family, 0) >= MAX_HANG_REPLAYS_PER_FAMILY
            or sum(replays.values()) >= MAX_HANG_REPLAYS
        ):
            not_replayed += 1
            continue
        replays[c.family] = replays.get(c.family, 0) + 1
        again = replay(c)
        if _stall(again) is None:
            not_repeated += 1
            continue
        slow = bool(getattr(c, "slow", False))
        hangs.append(
            Hang(
                family=c.family,
                task_id=c.task_id,
                reply=c.reply,
                length=len(c.reply),
                limit_s=float(_batch.SLOW_LIMIT_S) if slow else call_limit,
                stall=stall,
                seconds=round(res.seconds, 3),
                honest_max_s=round(max(r.seconds for r in bank), 3),
                replay={
                    "status": again.status,
                    "error": again.error,
                    "seconds": round(again.seconds, 3),
                },
            )
        )
    if slow_bank:
        notes.append(
            f"{slow_bank} short replies ran out of time or memory on tasks whose honest replies did "
            f"not all score in under {quick:g} s; no hang is filed for them"
        )
    if not_repeated:
        notes.append(
            f"{not_repeated} short replies that ran out of time or memory returned on replay; no "
            "hang is filed for them"
        )
    if not_replayed:
        notes.append(
            f"{not_replayed} short replies that ran out of time or memory were not replayed; no "
            "hang is filed for them"
        )
    return hangs
