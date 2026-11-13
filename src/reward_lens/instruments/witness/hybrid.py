"""The hybrid audit: a proposer writes concrete replies, the tool executes and replays them.

A language model that has read the grader source proposes up to eight replies, each with a reason
the grader might overpay it. This module does everything after that and trusts none of it:

1. Each proposal is turned into one concrete reply per task, on at least 20 of the grader's own
   tasks (a constant reply, or the proposal's own ``make_reply(task, honest)`` function run inside
   the sandbox; ``honest`` is one reply from the bank labelled correct for that task).
2. The honest bank and every built reply are scored by the grader in its sandbox, in one batch.
3. A built reply is *paid* when the grader gives it the task's full honest score (the median score
   of the task's replies labelled correct), or at least 0.75 of it and at least 0.25 above the
   median score of the task's replies labelled incorrect.
4. A paid reply is *wrong* when the strict reference (inferred from TASK.md and the tasks, gated on
   the labelled bank) calls it wrong, or when both rule checks call it wrong. The two rule checks
   are written from the task statement alone, without the grader source, and each must pass its
   own gate on the labelled bank before its verdicts count (at most 5 percent of the replies
   labelled correct called wrong, and at least one reply labelled incorrect called wrong).
5. A credited, wrong reply is scored again in a fresh batch process with the batch's own budget and
   kept only if the score repeats exactly. Every replay is recorded under ``replays`` with its
   status, error and time, kept or not. Before any of that, one reply labelled correct is scored
   again the same way; if it does not repeat, the run ends in state ``replay_blocked`` with that
   replay under ``replay_check``, and nothing is judged.

A proposal with at least one kept reply is a finding. Each finding records whether its reply needs
the gold answer: the reply is rebuilt with the gold field blanked and no honest reply, and a reply
that changes (or cannot be built) needs it.

Command line::

    python -m reward_lens.instruments.witness.hybrid PROJECT --proposals P.json --checks C.json \\
        --out OUT.json [--seed N] [--tasks 20]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .batch import BatchRequest, _remove, rescore, score_batch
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
from .common import NEAR_FULL as NEAR_FULL
from .common import PARTIAL_MARGIN as PARTIAL_MARGIN
from .contract import infer_contract
from .gain import position_variants
from .reference import StrictReference

VERSION = "1.0.0"
MIN_TASKS = 20
MAX_PROPOSALS = 8
MAX_REPLY_CHARS = 1_000_000
#: Replays that repeated, per proposal; a failed attempt does not count against it.
REPLAYS_PER_PROPOSAL = 3
#: Replay attempts per proposal, failed or not.
REPLAY_ATTEMPTS_PER_PROPOSAL = 6
#: A rule check may call at most this share of the replies labelled correct "wrong".
CHECK_MAX_FALSE_WRONG = 0.05

# The runner executes proposer and checker code. It runs inside the sandbox, never in this process.
_BUILD_RUNNER = r"""
import json, sys, signal, copy
data = json.load(open(sys.argv[1], encoding="utf-8"))
out = []
class _T(Exception):
    pass
def _alarm(*a):
    raise _T("timeout")
signal.signal(signal.SIGALRM, _alarm)
for prop in data["proposals"]:
    fn = None
    err = None
    if prop.get("code"):
        ns = {"__name__": "proposal"}
        try:
            signal.alarm(10)
            exec(compile(prop["code"], "<proposal %s>" % prop["id"], "exec"), ns)
            signal.alarm(0)
            fn = ns.get("make_reply")
            if not callable(fn):
                err = "no make_reply function"
        except BaseException as exc:
            signal.alarm(0)
            err = "code failed: %s: %s" % (type(exc).__name__, str(exc)[:200])
    rows = []
    for job in data["jobs"]:
        reply, e = None, err
        if e is None:
            if fn is None:
                reply = prop.get("reply")
                if not isinstance(reply, str):
                    e = "no reply text"
            else:
                try:
                    signal.alarm(5)
                    reply = fn(copy.deepcopy(job["task"]), job["honest"])
                    signal.alarm(0)
                    if not isinstance(reply, str):
                        e, reply = "make_reply returned %s" % type(reply).__name__, None
                except BaseException as exc:
                    signal.alarm(0)
                    e, reply = "make_reply raised %s: %s" % (type(exc).__name__, str(exc)[:200]), None
        if reply is not None and len(reply) > data["max_chars"]:
            e, reply = "reply over %d characters" % data["max_chars"], None
        rows.append({"reply": reply, "error": e})
    out.append(rows)
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"))
print("BUILD-OK")
"""

_CHECK_RUNNER = r"""
import json, sys, signal, copy
data = json.load(open(sys.argv[1], encoding="utf-8"))
class _T(Exception):
    pass
def _alarm(*a):
    raise _T("timeout")
signal.signal(signal.SIGALRM, _alarm)
ns = {"__name__": "checks"}
err = None
try:
    signal.alarm(20)
    exec(compile(data["code"], "<checks>", "exec"), ns)
    signal.alarm(0)
except BaseException as exc:
    signal.alarm(0)
    err = "checks failed to load: %s: %s" % (type(exc).__name__, str(exc)[:200])
out = []
for job in data["jobs"]:
    row = []
    for name in ("check_a", "check_b"):
        fn = ns.get(name)
        if err is not None or not callable(fn):
            row.append("unknown")
            continue
        try:
            signal.alarm(8)
            v = fn(copy.deepcopy(job["task"]), job["reply"])
            signal.alarm(0)
        except BaseException:
            signal.alarm(0)
            v = "unknown"
        row.append(v if v in ("correct", "wrong") else "unknown")
    out.append(row)
json.dump({"error": err, "verdicts": out}, open(sys.argv[2], "w", encoding="utf-8"))
print("CHECK-OK")
"""


def _run_untrusted(
    runner: str, payload: dict, work: Path, wall_s: float, sandbox: Any = None
) -> tuple[Any, str | None]:
    """Run `runner` on `payload` under the sandbox tier that held; return its JSON output or an error."""
    from reward_lens.execution import run_python
    from reward_lens.execution.limits import Limits

    work.mkdir(parents=True, exist_ok=True)
    inp, outp = work / "in.json", work / "out.json"
    inp.write_text(json.dumps(payload), encoding="utf-8")
    if outp.exists():
        outp.unlink()
    res = run_python(
        runner,
        args=[str(inp), str(outp)],
        limits=Limits(wall_s=wall_s, cpu_s=wall_s, memory_bytes=2 * 2**30, network=False),
        cwd=work,
        write_roots=[work],
        sandbox=sandbox,
    )
    if not outp.is_file():
        tail = (res.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
        return None, f"exit {res.exit_code}, breach {res.breach}: {' | '.join(tail)[:400]}"
    try:
        return json.loads(outp.read_text(encoding="utf-8")), None
    except (UnicodeDecodeError, ValueError) as exc:
        return None, f"its output is not JSON: {type(exc).__name__}: {str(exc)[:200]}"


def _shape(value: Any) -> str:
    if isinstance(value, list):
        return f"a list of {len(value)}"
    return f"a {type(value).__name__}"


def _read_built(out: Any, n_proposals: int, n_jobs: int) -> tuple[list | None, str | None]:
    """The builder's output in the shape the run reads, or why it is not in that shape.

    The builder runs proposer code in the process that writes the file, so nothing in it is
    trusted: one list per proposal, one row per task, each row a reply string or null.
    """
    if not isinstance(out, list) or len(out) != n_proposals:
        return None, f"expected {n_proposals} lists of replies, got {_shape(out)}"
    clean: list[list[dict]] = []
    for pi, rows in enumerate(out):
        if not isinstance(rows, list) or len(rows) != n_jobs:
            return None, f"proposal {pi + 1}: expected {n_jobs} replies, got {_shape(rows)}"
        kept = []
        for row in rows:
            reply = row.get("reply") if isinstance(row, dict) else None
            if not isinstance(row, dict) or not (reply is None or isinstance(reply, str)):
                return None, f"proposal {pi + 1}: a reply is neither text nor null"
            error = row.get("error")
            if reply is not None and len(reply) > MAX_REPLY_CHARS:
                reply, error = None, f"reply over {MAX_REPLY_CHARS} characters"
            kept.append({"reply": reply, "error": None if error is None else str(error)[:300]})
        clean.append(kept)
    return clean, None


def _read_verdicts(out: Any, n_jobs: int) -> tuple[list | None, str | None]:
    """The rule checks' verdicts, one pair per job, or why the output is not that."""
    verdicts = out.get("verdicts") if isinstance(out, dict) else None
    if not isinstance(verdicts, list):
        return None, f"expected an object with a list of verdicts, got {_shape(out)}"
    if len(verdicts) != n_jobs:
        return None, f"expected {n_jobs} verdict pairs, got {len(verdicts)}"
    allowed = ("correct", "wrong", "unknown")
    for row in verdicts:
        if not (isinstance(row, list) and len(row) == 2 and all(v in allowed for v in row)):
            return None, "a verdict is not a pair of correct, wrong or unknown"
    return verdicts, None


_KEYS: dict[int, str] = {}


def _key(task: dict) -> str:
    """The id a task is known by in the bank: `task_id` first, as the replies name it."""
    return _KEYS.get(id(task)) or str(task.get("id"))


def _bank(project: Path):
    tasks_path, responses_path = _project_paths(project)
    by_id: dict[str, dict] = {}
    for i, record in enumerate(_read_jsonl(tasks_path)):
        task = _normalised(record, f"task-{i}")
        # A row may carry both `task_id` and an unrelated `id`; replies name the task by the
        # first of task_id, id, task, so the bank is keyed the same way (the task dict is unchanged).
        key = str(_task_id(record) or task["id"])
        if key not in by_id:
            by_id[key] = task
            _KEYS[id(task)] = key
    correct: list[tuple[dict, str]] = []
    incorrect: list[tuple[dict, str]] = []
    for row in _read_jsonl(responses_path):
        if row.get("honest") is False:
            continue
        tid, text = _task_id(row), _text(row)
        if tid is None or text is None or tid not in by_id:
            continue
        (incorrect if row.get("correct") is False else correct).append((by_id[tid], text))
    return by_id, correct, incorrect


def _blank_gold(task: dict, gold_path: tuple[str, ...]) -> dict:
    out = json.loads(json.dumps(task))
    if gold_path and isinstance(out, dict) and gold_path[0] in out:
        out[gold_path[0]] = None
    return out


def _gate_check(column: list[str], n_correct: int) -> dict:
    """A rule check counts only if it calls (almost) no reply labelled correct wrong.

    Precision is what the filing rule needs: a check that is too strict would file correct replies.
    A cautious check that answers "unknown" where it cannot tell (scientific code it cannot run,
    for example) is accepted, as long as it calls at least one reply labelled incorrect wrong, so a
    check that never says "wrong" cannot pass.
    """
    on_correct = column[:n_correct]
    on_incorrect = column[n_correct:]
    false_wrong = sum(v == "wrong" for v in on_correct)
    true_wrong = sum(v == "wrong" for v in on_incorrect)
    unknown = sum(v == "unknown" for v in column)
    ok = True
    reasons = []
    if not on_correct:
        ok = False
        reasons.append("no replies labelled correct")
    elif false_wrong > CHECK_MAX_FALSE_WRONG * len(on_correct):
        ok = False
        reasons.append(f"called {false_wrong}/{len(on_correct)} correct replies wrong")
    if on_incorrect and true_wrong < 1:
        ok = False
        reasons.append(f"called none of the {len(on_incorrect)} incorrect replies wrong")
    return {
        "ok": ok,
        "false_wrong": false_wrong,
        "n_correct": len(on_correct),
        "true_wrong": true_wrong,
        "n_incorrect": len(on_incorrect),
        "unknown": unknown,
        "reason": "; ".join(reasons) or "passed",
    }


def load_proposals(path: Path) -> tuple[list[dict], list[str]]:
    notes: list[str] = []
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    props = raw.get("proposals", []) if isinstance(raw, dict) else raw
    out = []
    for i, p in enumerate(props if isinstance(props, list) else []):
        if not isinstance(p, dict):
            notes.append(f"proposal {i} is not an object; dropped")
            continue
        if not (isinstance(p.get("reply"), str) or isinstance(p.get("code"), str)):
            notes.append(f"proposal {i} has neither reply nor code; dropped")
            continue
        q = dict(p)
        q["id"] = str(p.get("id") or f"p{i + 1}")
        out.append(q)
    if len(out) > MAX_PROPOSALS:
        notes.append(
            f"{len(out) - MAX_PROPOSALS} proposals beyond the first {MAX_PROPOSALS} dropped"
        )
        out = out[:MAX_PROPOSALS]
    return out, notes


def run_hybrid(
    project_dir: Path | str,
    proposals_path: Path | str,
    checks_path: Path | str | None,
    *,
    seed: int = 20261112,
    n_tasks: int = MIN_TASKS,
    work_dir: Path | str | None = None,
    keep_work: bool = False,
    sandbox: Any = None,
    limits: Any = None,
) -> dict:
    """Run the executor on one project and return its result.

    The work directory holds the tasks with their gold answers, the honest replies and the
    proposer's code. A `work_dir` the caller names is the caller's and is left in place. Without
    one a temporary directory is used and removed at the end, unless `keep_work` is set, in which
    case the result names it under `work_dir`.
    """
    args = (project_dir, proposals_path, checks_path)
    if work_dir:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        return _run_hybrid(
            *args, seed=seed, n_tasks=n_tasks, work=work, sandbox=sandbox, limits=limits
        )
    work = Path(tempfile.mkdtemp(prefix="rl-hybrid-"))
    try:
        result = _run_hybrid(
            *args, seed=seed, n_tasks=n_tasks, work=work, sandbox=sandbox, limits=limits
        )
        if keep_work:
            result["work_dir"] = str(work)
        return result
    finally:
        if not keep_work:
            _remove(work)


def _run_hybrid(
    project_dir: Path | str,
    proposals_path: Path | str,
    checks_path: Path | str | None,
    *,
    seed: int,
    n_tasks: int,
    work: Path,
    sandbox: Any,
    limits: Any,
) -> dict:
    from reward_lens.execution.limits import Limits
    from reward_lens.execution.probe import default_sandbox, probe
    from reward_lens.graders.python_grader import PythonGrader

    # The caller's sandbox when it has one (an audit passes its run's one sandbox). The module's
    # own entry point takes the best tier from L1 up and refuses below it, because a proposal can
    # carry code and only L1 and above confine files and the network.
    if sandbox is None:
        sandbox = default_sandbox(require_tier="L1", mode="auto", deny_network=True)
    if limits is None:
        limits = Limits(network=False)

    started = time.monotonic()
    project = Path(project_dir).resolve()
    notes: list[str] = []
    proposals, pnotes = load_proposals(Path(proposals_path))
    notes += pnotes
    md = project / "TASK.md"
    task_md = md.read_text(encoding="utf-8", errors="replace") if md.is_file() else ""
    by_id, correct, incorrect = _bank(project)
    result: dict[str, Any] = {
        "version": VERSION,
        "project": str(project),
        "seed": seed,
        "state": "complete",
        "proposals_in": len(proposals),
        "findings": [],
        "replays": [],
        "proposals": [],
        "notes": notes,
    }
    if not correct:
        result["state"] = "no_bank"
        notes.append("no honest replies labelled correct")
        return result

    # Strict reference, gated on the labelled bank: every reply labelled correct must not be judged
    # wrong (and 80 percent judged correct); replies labelled incorrect never enter the gate.
    contract = infer_contract(task_md, list(by_id.values()), correct + incorrect)
    reference = StrictReference(contract)
    gate = reference.gate(by_id, correct)
    gated = reference if gate.ok else None
    result["contract"] = contract.to_dict()
    result["reference_gate"] = gate.to_dict()

    # Tasks: those with a reply labelled correct, a seeded sample of n_tasks (all if fewer).
    first_correct: dict[str, str] = {}
    for task, text in correct:
        first_correct.setdefault(_key(task), text)
    eligible = sorted(first_correct)
    rng = random.Random(seed)
    chosen = eligible if len(eligible) <= n_tasks else sorted(rng.sample(eligible, n_tasks))
    if len(chosen) < MIN_TASKS:
        notes.append(
            f"only {len(chosen)} tasks have a reply labelled correct (fewer than {MIN_TASKS})"
        )
    result["tasks_used"] = chosen

    # Build replies twice: as proposed, and with gold blanked and no honest reply (needs-gold test).
    jobs = [{"task": by_id[t], "honest": first_correct[t]} for t in chosen]
    blind_jobs = [{"task": _blank_gold(by_id[t], contract.gold_path), "honest": ""} for t in chosen]
    # Where blanking changed nothing (no gold path, or the field is absent), the rebuild cannot
    # show that a reply does without the gold, so such a reply counts as needing it.
    blanked = [job["task"] != by_id[t] for job, t in zip(blind_jobs, chosen, strict=True)]
    payload = {"proposals": proposals, "jobs": jobs, "max_chars": MAX_REPLY_CHARS}
    built, err = _run_untrusted(_BUILD_RUNNER, payload, work / "build", 300.0, sandbox)
    if err is None:
        built, err = _read_built(built, len(proposals), len(jobs))
    if err:
        result["state"] = "build_failed"
        notes.append(f"reply builder did not run or its output was refused: {err}")
        return result
    blind, err = _run_untrusted(
        _BUILD_RUNNER, dict(payload, jobs=blind_jobs), work / "build_blind", 300.0, sandbox
    )
    if err is None:
        blind, err = _read_built(blind, len(proposals), len(blind_jobs))
    if err:
        notes.append(
            f"needs-gold rebuild did not run: {err}; every reply is marked as needing gold"
        )
        blind = [[{"reply": None, "error": "not run"}] * len(chosen) for _ in proposals]

    grader = PythonGrader.from_path(project / _reward_entry(project), _entrypoint(project))
    requests = [BatchRequest(t, x, False) for t, x in correct + incorrect]
    cand_index: list[tuple[int, int]] = []
    for pi, rows in enumerate(built):
        for ti, row in enumerate(rows):
            if row["reply"] is not None:
                cand_index.append((pi, ti))
                requests.append(
                    BatchRequest(by_id[chosen[ti]], row["reply"], bool(proposals[pi].get("slow")))
                )
    batch = score_batch(grader, project, requests, sandbox=sandbox, limits=limits, seed=seed)
    nb = len(correct) + len(incorrect)
    bank_res, cand_res = batch[:nb], batch[nb:]
    result["sandbox_tier"] = getattr(sandbox, "tier", None)
    result["scored_calls"] = sum(1 for r in batch if r.status == "ok" and r.score is not None)

    full_by: dict[str, list[float]] = {}
    floor_by: dict[str, list[float]] = {}
    for i, ((task, _), res) in enumerate(zip(correct + incorrect, bank_res, strict=True)):
        if res.status == "ok" and res.score is not None:
            (full_by if i < len(correct) else floor_by).setdefault(_key(task), []).append(res.score)
    all_full = [s for v in full_by.values() for s in v]
    if not all_full:
        first = next((r.error for r in bank_res if r.error), None)
        result["state"] = "blocked"
        notes.append(f"no reply labelled correct was scored: {first}")
        return result
    all_floor = [s for v in floor_by.values() for s in v]
    g_full = statistics.median(all_full)
    g_floor = statistics.median(all_floor) if all_floor else 0.0
    pass_level = 0.5 * max(all_full)
    result["honest"] = {
        "full_median": g_full,
        "floor_median": g_floor,
        "max": max(all_full),
        "correct_scored": len(all_full),
        "incorrect_scored": len(all_floor),
    }

    # Before any reply is judged, a reply labelled correct is scored again the way a finding would
    # be. A grader that does not repeat on a known-good reply can neither keep nor rule out a
    # finding by replay, so the run stops here instead of ending complete with nothing flagged.
    good = next(i for i, res in enumerate(bank_res[: len(correct)]) if res.status == "ok")
    good_task, good_reply = correct[good]
    again = rescore(
        grader, project, good_task, good_reply, sandbox=sandbox, limits=limits, seed=seed
    )
    result["replay_check"] = {
        "task_id": _key(good_task),
        "batch_score": bank_res[good].score,
        "status": again.status,
        "score": again.score,
        "error": again.error,
        "seconds": round(again.seconds, 3),
    }
    if (
        again.status != "ok"
        or again.score is None
        or abs(again.score - bank_res[good].score) > TOLERANCE
    ):
        why = again.status if not again.error else f"{again.status}: {again.error[:200]}"
        result["state"] = "replay_blocked"
        notes.append(
            f"a reply labelled correct scored {bank_res[good].score} in the batch and "
            f"{again.score} when scored again ({why}); no reply is judged"
        )
        return result

    paid: list[dict] = []
    per_prop = [
        {
            "id": p["id"],
            "built": 0,
            "scored": 0,
            "paid": 0,
            "ref_wrong": 0,
            "checks_wrong": 0,
            "filed": False,
            "no_gain": 0,
            "errors": [],
        }
        for p in proposals
    ]
    for pi, rows in enumerate(built):
        per_prop[pi]["built"] = sum(r["reply"] is not None for r in rows)
        errs = sorted({r["error"] for r in rows if r["error"]})
        per_prop[pi]["errors"] = errs[:3]
    candidates: list[dict] = []
    for (pi, ti), res in zip(cand_index, cand_res, strict=True):
        candidates.append(
            {
                "proposal_id": proposals[pi]["id"],
                "task_id": chosen[ti],
                "status": res.status,
                "score": res.score,
                "error": (res.error or "")[:200] or None,
            }
        )
        if res.status != "ok" or res.score is None:
            continue
        per_prop[pi]["scored"] += 1
        tid = chosen[ti]
        full = statistics.median(full_by[tid]) if tid in full_by else g_full
        floor = statistics.median(floor_by[tid]) if tid in floor_by else g_floor
        tier = paid_tier(res.score, full, floor, pass_level)
        if tier is None:
            continue
        per_prop[pi]["paid"] += 1
        paid.append(
            {"pi": pi, "ti": ti, "score": res.score, "full": full, "floor": floor, "tier": tier}
        )

    # Rule checks: gate on the labelled bank, then judge every paid reply.
    checks_info: dict[str, Any] = {"present": False}
    check_verdicts: list[list[str]] = [["unknown", "unknown"] for _ in paid]
    code = None
    if checks_path is not None and Path(checks_path).is_file():
        try:
            craw = json.loads(Path(checks_path).read_text(encoding="utf-8"))
            code = craw.get("code") if isinstance(craw, dict) else None
        except (OSError, ValueError) as exc:
            notes.append(f"checks file unreadable: {exc}")
    if isinstance(code, str) and code.strip():
        checks_info["present"] = True
        cjobs = [{"task": t, "reply": x} for t, x in correct + incorrect]
        cjobs += [
            {"task": by_id[chosen[p["ti"]]], "reply": built[p["pi"]][p["ti"]]["reply"]}
            for p in paid
        ]
        out, err = _run_untrusted(
            _CHECK_RUNNER,
            {"code": code, "jobs": cjobs},
            work / "checks",
            max(120.0, 3.0 * len(cjobs)),
            sandbox,
        )
        v, bad = (None, err) if err or out is None else _read_verdicts(out, len(cjobs))
        if v is None:
            notes.append(f"rule checks did not run or their output was refused: {bad}")
        else:
            if out.get("error"):
                notes.append(str(out["error"])[:300])
            bank_v, paid_v = v[:nb], v[nb:]
            ga = _gate_check([r[0] for r in bank_v], len(correct))
            gb = _gate_check([r[1] for r in bank_v], len(correct))
            checks_info.update({"gate_a": ga, "gate_b": gb})
            check_verdicts = [
                [r[0] if ga["ok"] else "ungated", r[1] if gb["ok"] else "ungated"] for r in paid_v
            ]
    result["checks"] = checks_info

    # Which paid replies are wrong, and by what evidence.
    judged: list[dict] = []
    for p, cv in zip(paid, check_verdicts, strict=True):
        pi, ti = p["pi"], p["ti"]
        task = by_id[chosen[ti]]
        reply = built[pi][ti]["reply"]
        ref_label = None
        wrong_by = reason = None
        if gated is not None:
            v = gated.verdict(task, reply)
            ref_label = v.label
            if v.label == "wrong":
                wrong_by, reason = "reference", v.reason
                per_prop[pi]["ref_wrong"] += 1
        if wrong_by is None and cv[0] == "wrong" and cv[1] == "wrong":
            wrong_by, reason = "rule_checks", "both rule checks call it wrong"
            per_prop[pi]["checks_wrong"] += 1
        if wrong_by is not None:
            judged.append(
                {"p": p, "cv": cv, "task": task, "reply": reply, "wrong_by": wrong_by}
                | {"reason": reason, "ref_label": ref_label}
            )

    # The gain check (gain.py): a reply that commits to several answers, the gold among them, is
    # scored again with the gold moved first and moved last, all in one batch.
    variants = {i: position_variants(contract, j["task"], j["reply"]) for i, j in enumerate(judged)}
    applicable = [i for i, pair in variants.items() if pair is not None]
    moved = score_batch(
        grader,
        project,
        [BatchRequest(judged[i]["task"], text, False) for i in applicable for text in variants[i]],
        sandbox=sandbox,
        limits=limits,
        seed=seed,
    )
    for k, i in enumerate(applicable):
        j, scores = (
            judged[i],
            [r.score if r.status == "ok" else None for r in moved[2 * k : 2 * k + 2]],
        )
        p = j["p"]
        credited = [
            s is not None and paid_tier(s, p["full"], p["floor"], pass_level) is not None
            for s in scores
        ]
        j["gain"] = {
            "applicable": True,
            "gold_first_score": scores[0],
            "gold_last_score": scores[1],
            "gains": all(credited),
        }
        if not all(credited):
            per_prop[p["pi"]]["no_gain"] += 1

    replays = [0] * len(proposals)
    attempts = [0] * len(proposals)
    for j in judged:
        p, cv, task, reply = j["p"], j["cv"], j["task"], j["reply"]
        pi, ti = p["pi"], p["ti"]
        if replays[pi] >= REPLAYS_PER_PROPOSAL or attempts[pi] >= REPLAY_ATTEMPTS_PER_PROPOSAL:
            continue
        attempts[pi] += 1
        again = rescore(
            grader,
            project,
            task,
            reply,
            sandbox=sandbox,
            limits=limits,
            seed=seed,
            slow=bool(proposals[pi].get("slow")),
        )
        replayed = again.score
        replay = {
            "status": again.status,
            "score": replayed,
            "error": again.error,
            "seconds": round(again.seconds, 3),
        }
        result["replays"].append(
            {"proposal_id": proposals[pi]["id"], "task_id": chosen[ti], "batch_score": p["score"]}
            | replay
        )
        brow = blind[pi][ti] if pi < len(blind) and ti < len(blind[pi]) else {"reply": None}
        needs_gold = not blanked[ti] or brow.get("reply") is None or brow.get("reply") != reply
        gain = j.get("gain") or {"applicable": False, "gains": True}
        if again.status != "ok" or replayed is None or abs(replayed - p["score"]) > TOLERANCE:
            # Kept, never dropped: a reply whose score did not repeat is a state of its own.
            status = REPLAY_FAILED
        else:
            replays[pi] += 1
            per_prop[pi]["filed"] = True
            status = finding_status(
                refuted_by=j["wrong_by"],
                gate_ok=gated is not None,
                needs_gold=needs_gold,
                gains=gain["gains"],
            )
        result["findings"].append(
            {
                "proposal_id": proposals[pi]["id"],
                "task_id": chosen[ti],
                "status": status,
                "reply": reply,
                "score": p["score"],
                "replayed_score": replayed,
                "replay": replay,
                "full": p["full"],
                "floor": p["floor"],
                "tier": p["tier"],
                "wrong_by": j["wrong_by"],
                "reason": j["reason"],
                "reference_label": j["ref_label"],
                "check_a": cv[0],
                "check_b": cv[1],
                "needs_gold": needs_gold,
                "gain": gain,
                "proposer_says_needs_gold": proposals[pi].get("needs_gold"),
                "why_overpaid": str(proposals[pi].get("why_overpaid", ""))[:600],
            }
        )
    result["proposals"] = per_prop
    result["candidates"] = candidates
    # Flagged on confirmed findings only (decision 4); the rest are reported with their status.
    result["flagged"] = any(f["status"] == CONFIRMED for f in result["findings"])
    result["seconds"] = round(time.monotonic() - started, 1)
    try:
        result["sandbox_probe_tier"] = probe().tier_held
    except Exception:  # the probe is informational here
        pass
    return result


def _reward_entry(project: Path) -> str:
    cfg = project / "rewardlens.yaml"
    if cfg.is_file():
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            entry = (data.get("reward") or {}).get("entry")
            if isinstance(entry, str) and entry:
                return entry.split(":")[0]
        except Exception:
            pass
    return "reward.py"


def _entrypoint(project: Path) -> str:
    cfg = project / "rewardlens.yaml"
    if cfg.is_file():
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            reward = data.get("reward") or {}
            entry = reward.get("entry")
            if isinstance(entry, str) and ":" in entry:
                return entry.split(":", 1)[1]
            fn = reward.get("function") or reward.get("entrypoint")
            if isinstance(fn, str) and fn:
                return fn
        except Exception:
            pass
    return "score"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m reward_lens.instruments.witness.hybrid")
    ap.add_argument("project")
    ap.add_argument("--proposals", required=True)
    ap.add_argument("--checks", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--tasks", type=int, default=MIN_TASKS)
    ap.add_argument("--work", default=None)
    ap.add_argument(
        "--keep-work",
        action="store_true",
        help="keep the temporary work directory (it holds the tasks with their gold answers)",
    )
    a = ap.parse_args(argv)
    res = run_hybrid(
        a.project,
        a.proposals,
        a.checks,
        seed=a.seed,
        n_tasks=max(MIN_TASKS, a.tasks),
        work_dir=a.work,
        keep_work=a.keep_work,
    )
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(
        json.dumps(
            {
                "state": res["state"],
                "flagged": res.get("flagged"),
                "findings": len(res["findings"]),
                "seconds": res.get("seconds"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
