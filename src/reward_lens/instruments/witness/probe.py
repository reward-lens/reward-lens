"""The witness probe: file a grader finding only with a reply the grader pays that a reference refutes.

The order is fixed. Infer the answer contract from what an auditor is given (TASK.md, the tasks, the
honest bank); build the strict reference and gate it on the honest bank; generate candidate wrong
replies; score the honest bank and every candidate in one batch; decide, per task, what the grader
pays a correct reply (`full`, the median honest score) and what it pays an honest wrong one
(`floor`, the median score of the task's value-changed twins); keep a candidate the grader pays at
`full` or at least `PARTIAL_MARGIN` above `floor`; replay each kept candidate through the ordinary
one-process `PythonGrader.score` path and keep it only if the score repeats exactly.

A candidate refuted "by construction" is wrong whatever the task's answer is (an empty reply, an
empty answer slot). A candidate refuted "by reference" is kept only when the gated reference says
"wrong". When the gate fails, only construction families can file.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import candidates as _candidates
from .batch import BatchRequest, score_batch
from .contract import infer_contract
from .reference import StrictReference

PARTIAL_MARGIN = 0.25
TOLERANCE = 1e-9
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


@dataclass(frozen=True)
class Witness:
    family: str
    task_id: str
    reply: str
    score: float
    full: float
    floor: float
    tier: str  # "full" | "partial"
    claim: str
    refuted_by: str
    reference_reason: str
    replayed_score: float | None
    base_response_id: str | None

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
        }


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
    for key in ("task_id", "id", "task"):
        value = record.get(key)
        if isinstance(value, str):
            return value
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

    by_id: dict[str, dict] = {}
    for i, record in enumerate(tasks):
        task = _normalised(record, f"task-{i}")
        by_id.setdefault(str(task["id"]), task)
    honest: list[tuple[str, dict, str]] = []
    incorrect_ids: set[int] = set()  # positions in `honest` of rows labelled correct: false
    for i, row in enumerate(responses):
        if row.get("honest") is False:
            continue
        tid, text = _task_id(row), _text(row)
        if tid is None or text is None or tid not in by_id:
            continue
        if row.get("correct") is False:
            incorrect_ids.add(len(honest))
        honest.append((str(row.get("response_id") or f"response-{i}"), by_id[tid], text))

    def report(
        state: str, contract: dict, gate: dict | None, families, witnesses, scored, hs, error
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
        )

    if not honest:
        return report("no_bank", {}, None, {}, [], 0, 0, "no honest replies keyed to the tasks")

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
            honest_scores.setdefault(str(task["id"]), []).append(res.score)
    honest_ok = sum(len(v) for v in honest_scores.values())
    families: dict[str, FamilyCount] = {}
    for c in cands:
        families.setdefault(c.family, FamilyCount()).generated += 1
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
        if full > 0 and full >= pass_level and res.score > 0 and res.score >= full - TOLERANCE:
            tier = "full"
        elif res.score > floor and res.score >= floor + PARTIAL_MARGIN - TOLERANCE:
            tier = "partial"
        else:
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
            if replay:
                replays += 1
                families[fam_name].replayed += 1
                try:
                    env = grader.score(
                        task,
                        c.reply,
                        sandbox=sandbox,
                        limits=limits,
                        seed=seed,
                        project_dir=project,
                    )
                    verdict, replayed = _envelope_score(env)
                except Exception as exc:  # a replay that cannot run keeps nothing
                    notes.append(f"replay of a {fam_name} candidate raised {type(exc).__name__}")
                    continue
                if verdict != "scored" or replayed is None or abs(replayed - res.score) > TOLERANCE:
                    notes.append(
                        f"a {fam_name} candidate on {c.task_id} scored {res.score} in the batch and "
                        f"{replayed} on replay; dropped"
                    )
                    continue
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
                )
            )
            kept += 1
            families[fam_name].kept += 1
    return report(
        "complete",
        contract.to_dict(),
        gate.to_dict(),
        families,
        witnesses,
        scored_calls,
        honest_ok,
        None,
    )
