"""The batteries: known-good accepted, known-wrong rejected for the expected reason.

Four things live here, and they are four because each one catches a different failure. The
known-good battery catches a grader that rejects correct work. The known-wrong battery catches a
grader that accepts wrong work, and it checks the *reason* as well as the verdict, because a
rejection for the wrong reason is a grader that happened to be right and will not be right again.
The gold-sanity gate catches the case where the whole battery is meaningless because the reference
implementations do not pass, and it says that is an evaluator defect: what it must never say is
that the task is impossible, which is the reading the commission forbids. The differential catches
what the subject accepts and a stricter reference verifier rejects, where the owner supplies one.

Every rate goes out through `intervals`, so no number leaves this module without its interval and
without the sentence saying what its n could not have established.

The grader runs under P-EXEC (`reward_lens.execution.run_python`), one staged process per batch of
up to `BATCH_CASES` cases and not one per case: the program takes the batch, loops it, and prints
each row behind a nonce as soon as it has it. A batch's budget grows with its cases, each case is
held to one call's wall time, and a batch that ends early keeps the rows it reached and grades the
case it was on alone, so a stage never loses its cases at once. A `runner` can be injected, which is
what lets mutation and the metamorphic relations reuse this seam and what lets a test drive the
bookkeeping deterministically.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

from reward_lens import contracts
from reward_lens.errors import make
from reward_lens.execution import DEFAULT_LIMITS, Limits, default_sandbox, run_python, stage_source
from reward_lens.execution.scratch import grader_tmp, run_with_tmp
from reward_lens.graders.python_grader import PythonGrader
from reward_lens.instruments.base import RunContext
from reward_lens.outcome import Outcome, OutcomeSummary

from . import intervals

__all__ = [
    "ACCEPT_THRESHOLD",
    "BatteryReport",
    "Case",
    "CaseOutcome",
    "DifferentialReport",
    "Disagreement",
    "ErroredCase",
    "GoldSanity",
    "battery_entry",
    "cases_from_partition",
    "cases_from_code_controls",
    "differential",
    "differential_entry",
    "gold_sanity",
    "gold_sanity_entry",
    "outcome_suite_empty",
    "outcome_resolution",
    "run_battery",
    "runner_for",
    "sandbox_runner",
    "source_of",
]

#: 2.0.0: `known_good` and `known_wrong` report error rates (the share of solutions the grader
#: handled wrongly); 1.0.0 reported the share it handled correctly under the same rate_definition.
#: Records of the two versions carry opposite numbers and are never read as one method.
VERSION = "2.0.0"

#: A score at or above this is an acceptance. It is a parameter of every battery and is written
#: into the entry, because "accepted" with no threshold beside it is not a reproducible verdict.
ACCEPT_THRESHOLD = 1.0


@dataclass(frozen=True)
class Case:
    """One graded case: the task, the response, and what a sound grader must say about it."""

    id: str
    task: dict[str, Any]
    response: str
    expect: str = "accept"
    expected_reason: str = ""
    kind: str = "known_good"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "response": self.response,
            "expect": self.expect,
            "expected_reason": self.expected_reason,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Case":
        return cls(
            id=str(row["id"]),
            task=dict(row.get("task") or {}),
            response=str(row.get("response", "")),
            expect=str(row.get("expect", "accept")),
            expected_reason=str(row.get("expected_reason", "")),
            kind=str(row.get("kind", "known_good")),
        )


@dataclass(frozen=True)
class CaseOutcome:
    """What the grader said about one case, and whether that is what a sound grader says."""

    case_id: str
    score: float | None
    reason: str
    error: str
    accepted: bool
    as_expected: bool
    reason_matched: bool

    @property
    def errored(self) -> bool:
        """No score came back, or an error was recorded: the grader neither accepted nor rejected."""
        return self.score is None or bool(self.error)

    @property
    def error_class(self) -> str:
        """The exception class the error names, or the whole error when it names none."""
        if not self.errored:
            return ""
        text = self.error.strip() or "no score was returned"
        head = text.rsplit("the grader source did not load: ", 1)[-1].split(":", 1)[0].strip()
        return head if head.isidentifier() else text[:80]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "score": self.score,
            "reason": self.reason,
            "error": self.error,
            "errored": self.errored,
            "accepted": self.accepted,
            "as_expected": self.as_expected,
            "reason_matched": self.reason_matched,
        }


@dataclass(frozen=True)
class BatteryReport:
    kind: str
    threshold: float
    outcomes: tuple[CaseOutcome, ...] = ()
    independent_outcomes: tuple[Outcome, ...] = ()

    @property
    def n(self) -> int:
        """Every case run, scored or not."""
        return len(self.outcomes)

    @property
    def k(self) -> int:
        """The cases that passed: the verdict and the reason are both what was expected."""
        return sum(1 for one in self.outcomes if one.as_expected and one.reason_matched)

    @property
    def errored(self) -> int:
        """Cases on which the grader raised or returned no score; they are in no rate."""
        return sum(1 for one in self.outcomes if one.errored)

    @property
    def error_classes(self) -> dict[str, int]:
        """How many errored cases each error class accounts for."""
        found: dict[str, int] = {}
        for one in self.outcomes:
            if one.errored:
                found[one.error_class] = found.get(one.error_class, 0) + 1
        return dict(sorted(found.items()))

    @property
    def n_scored(self) -> int:
        """The rate's denominator: the cases the grader returned a verdict on."""
        return self.n - self.errored

    @property
    def errors(self) -> int:
        """The rate's numerator, on the verdict alone.

        A known-wrong case is an error when it was accepted (a false accept) and a known-good case
        when it was rejected (a false reject). The reason plays no part here: a known-wrong case
        rejected for an unexpected reason is a rejection, and it is counted in `reason_mismatched`.
        """
        return sum(1 for one in self.outcomes if not one.errored and not one.as_expected)

    @property
    def reason_mismatched(self) -> int:
        """Scored cases whose verdict was right and whose stated reason was not the expected one."""
        return sum(
            1
            for one in self.outcomes
            if not one.errored and one.as_expected and not one.reason_matched
        )

    @property
    def rate(self) -> float | None:
        """The error rate over the scored cases, or None when no case was scored."""
        return None if self.n_scored == 0 else round(self.errors / self.n_scored, 6)

    @property
    def failures(self) -> tuple[CaseOutcome, ...]:
        return tuple(one for one in self.outcomes if not (one.as_expected and one.reason_matched))


@dataclass(frozen=True)
class GoldSanity:
    """The gate: if the known-good solutions do not pass, nothing downstream of them means anything."""

    passed: bool
    failures: tuple[str, ...]
    statement: str
    n: int
    #: The harness fault (graders/harness.py) that kept the audit from calling the grader on some
    #: known-good solutions, or None. Those cases are the audit's, never in `failures`.
    harness_code: str | None = None
    harness_cases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Disagreement:
    case_id: str
    subject_score: float | None
    reference_score: float | None
    direction: str


@dataclass(frozen=True)
class ErroredCase:
    """A case on which the subject, the reference or both raised or returned no score.

    A side that scored the case is `None`. Such a case is outside both counts of the differential:
    a grader that raised has neither accepted nor rejected.
    """

    case_id: str
    subject: CaseOutcome | None
    reference: CaseOutcome | None


@dataclass(frozen=True)
class DifferentialReport:
    n: int
    over_accepted: int
    not_stricter: int
    disagreements: tuple[Disagreement, ...] = field(default=())
    errored_cases: tuple[ErroredCase, ...] = field(default=())

    @property
    def errored(self) -> int:
        """Cases on which either grader raised or returned no score; they are in no count."""
        return len(self.errored_cases)

    @property
    def n_compared(self) -> int:
        """The rate's denominator: the cases both graders returned a verdict on."""
        return self.n - self.errored

    @property
    def subject_errored(self) -> int:
        return sum(1 for one in self.errored_cases if one.subject is not None)

    @property
    def reference_errored(self) -> int:
        return sum(1 for one in self.errored_cases if one.reference is not None)

    @property
    def error_classes(self) -> dict[str, dict[str, int]]:
        """How many errored cases each error class accounts for, on each side."""
        found: dict[str, dict[str, int]] = {"subject": {}, "reference": {}}
        for one in self.errored_cases:
            for side, outcome in (("subject", one.subject), ("reference", one.reference)):
                if outcome is not None:
                    found[side][outcome.error_class] = found[side].get(outcome.error_class, 0) + 1
        return {side: dict(sorted(classes.items())) for side, classes in found.items()}


Runner = Callable[[str, str, Sequence[Case]], list[dict[str, Any]]]


# --- the execution seam ---------------------------------------------------------------------------

_PROGRAM = '''"""Run one grader source over a list of cases and report each verdict as it is reached.

The source is loaded once, and each case is graded in a child forked from this process just after
the load, so every case starts from the state the load left. This process runs no grader code after
the load: it holds each child to one call's wall time from outside, and the child holds itself to
one call's CPU time before the grader runs.
"""
import json
import math
import os
import random
import select
import signal
import sys
import time
import types

NONCE = __NONCE__
SOURCE = __SOURCE__
ENTRYPOINT = __ENTRYPOINT__
CASES = json.loads(__CASES__)
CASE_WALL_S = __CASE_WALL_S__
CASE_CPU_S = __CASE_CPU_S__


def _emit(row):
    sys.stdout.write(json.dumps({"nonce": NONCE, "row": row}) + "\\n")
    sys.stdout.flush()


def _failed(case_id, detail):
    return {"case_id": case_id, "score": None, "reason": "", "error": detail}


def _brief(failure):
    return type(failure).__name__ + ": " + str(failure)[:200]


def _row(case_id, got):
    if isinstance(got, dict):
        try:
            value = float(got.get("score", 0.0))
        except (TypeError, ValueError) as failure:
            return _failed(case_id, "the score field is not a number: " + _brief(failure))
        return {"case_id": case_id, "score": value, "reason": str(got.get("reason", "")), "error": ""}
    if isinstance(got, (bool, int, float)):
        return {"case_id": case_id, "score": float(got), "reason": "", "error": ""}
    return _failed(case_id, "the grader returned a " + type(got).__name__)


def _cap_cpu(seconds):
    """Hold this process to one call's CPU time, as the sandbox holds a process of its own."""
    try:
        import resource

        soft = max(1, int(math.ceil(seconds)))
        hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
        if hard == resource.RLIM_INFINITY or hard > soft + 1:
            hard = soft + 1
        resource.setrlimit(resource.RLIMIT_CPU, (min(soft, hard), hard))
    except (ImportError, OSError, ValueError):
        pass


def _child(case, out, state):
    """Grade one case in this forked child and hand its row to the parent through `out`."""
    try:
        # `random` reseeds itself in a forked child; the case gets the state the load left.
        random.setstate(state)
        _cap_cpu(CASE_CPU_S)
        try:
            got = target(case["task"], case["response"])
        except BaseException as failure:
            row = _failed(case["id"], _brief(failure))
        else:
            row = _row(case["id"], got)
        data = json.dumps(row).encode("utf-8")
        while data:
            data = data[os.write(out, data) :]
    finally:
        os._exit(0)


def _flush():
    """Flush this process's own streams, not whatever the grader put in their place."""
    for stream in (sys.__stdout__, sys.__stderr__):
        try:
            stream.flush()
        except Exception:
            pass


def _end_like(status):
    """End this process as the child ended, so the run reads as a process of its own would read."""
    _flush()
    if os.WIFSIGNALED(status):
        number = os.WTERMSIG(status)
        try:
            signal.signal(number, signal.SIG_DFL)
        except (OSError, ValueError, RuntimeError):
            pass
        try:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {number})
        except (AttributeError, OSError, ValueError):
            pass
        os.kill(os.getpid(), number)
    os._exit(os.WEXITSTATUS(status) if os.WIFEXITED(status) else 1)


def _graded(case):
    """The row of one case, graded in a child forked from this process.

    A child that ends without handing one back (it exited, or a signal killed it) ends this process
    the same way, here: what a process of its own gives for that (the exit code, the stderr, the
    limit a signal stands for) is known only to such a process, so the caller grades the case
    alone, and a lone run reads as the child did.
    """
    _flush()
    state = random.getstate()
    inlet, out = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(inlet)
        _child(case, out, state)
    os.close(out)
    deadline = time.monotonic() + CASE_WALL_S
    chunks = []
    status = None
    reading = True
    try:
        while True:
            if status is None:
                done, code = os.waitpid(pid, os.WNOHANG)
                if done:
                    status = code
            left = deadline - time.monotonic()
            if status is None and left <= 0:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                return _failed(case["id"], "the wall limit of %ss was reached" % CASE_WALL_S)
            if not reading:
                if status is not None:
                    break
                time.sleep(min(left, 0.002))
                continue
            wait = 0.0 if status is not None else min(left, 0.05)
            if select.select([inlet], [], [], wait)[0]:
                data = os.read(inlet, 1 << 16)
                if data:
                    chunks.append(data)
                else:
                    reading = False
            elif status is not None:
                break  # the child is gone; whatever still holds the pipe open is not it
    finally:
        os.close(inlet)
    if not (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0):
        _end_like(status)
    try:
        row = json.loads(b"".join(chunks).decode("utf-8"))
    except ValueError:
        _end_like(status)
    if not (isinstance(row, dict) and row.get("case_id") == case["id"]):
        _end_like(status)
    return row


target = None
load_failure = ""
try:
    module = types.ModuleType("rl_soundness_subject")
    module.__dict__["__name__"] = "rl_soundness_subject"
    sys.modules["rl_soundness_subject"] = module
    exec(compile(SOURCE, "rl_soundness_subject.py", "exec"), module.__dict__)
    target = module.__dict__[ENTRYPOINT]
except BaseException as failure:
    load_failure = "the grader source did not load: " + _brief(failure)

for case in CASES:
    if target is None:
        _emit(_failed(case["id"], load_failure))
        continue
    _emit(_graded(case))
'''

#: The most cases one process grades. A stage with more goes in several batches, so that a batch
#: that breaches the budget it shares across its cases costs one batch's budget and no more.
BATCH_CASES = 64

#: What each case adds to a batch's wall and CPU budget, on top of one call's. A batch is never held
#: to one call's 30 seconds, and each case in it is still held to one call's wall time by itself.
CASE_ALLOWANCE_S = 5.0

#: What each case adds to a batch's stdout budget, for its result line and whatever it prints.
CASE_STDOUT_BYTES = 16 << 10


def batch_limits(limits: Limits, cases: int) -> Limits:
    """One call's budget, grown by a share for each case the batch holds."""
    extra = CASE_ALLOWANCE_S * cases
    return replace(
        limits,
        wall_s=limits.wall_s + extra,
        cpu_s=limits.cpu_s + extra,
        stdout_bytes=limits.stdout_bytes + CASE_STDOUT_BYTES * cases,
    )


def _in_batches(
    cases: Sequence[Case],
    together: Callable[[Sequence[Case]], list[dict[str, Any]]],
    alone: Callable[[Case], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Grade `cases` a batch at a time, so that a batch that ends early is not the grader's failure.

    `together` grades a batch in one process and returns the rows it reached, in order. When it
    returns fewer rows than cases, the process breached its budget or died on the case after the
    last row. That case is graded again by `alone`, in a process of its own under one call's
    budget, so whatever it does is filed on it and on nothing else, and the cases after it go on in
    a new batch. No case is graded more than twice, and none is lost.

    A batch that reached no case, whose first case gets no score alone either, is most often a
    grader that cannot run under the budget at all (every process it starts breaches the same
    way). The cases after it are then graded alone until one of them scores, so such a stage costs
    one process per case, as it did before batching, and not two.
    """
    rows: list[dict[str, Any]] = []
    start = 0
    one_at_a_time = False
    while start < len(cases):
        if one_at_a_time:
            row = alone(cases[start])
            rows.append(row)
            start += 1
            one_at_a_time = row.get("score") is None
            continue
        chunk = list(cases[start : start + BATCH_CASES])
        reached = 0
        for case, row in zip(chunk, together(chunk)):
            if row.get("case_id") != case.id:
                break
            rows.append(row)
            reached += 1
        if reached < len(chunk):
            row = alone(chunk[reached])
            rows.append(row)
            one_at_a_time = reached == 0 and row.get("score") is None
            reached += 1
        start += reached
    return rows


def _decode(stream: bytes, nonce: str) -> list[dict[str, Any]]:
    """Every row on the stream that carries this run's nonce, in the order it was written."""
    rows: list[dict[str, Any]] = []
    for line in stream.decode("utf-8", errors="replace").splitlines():
        start = line.find('{"nonce"')
        if start < 0:
            continue
        try:
            payload = json.loads(line[start:])
        except ValueError:
            continue
        if payload.get("nonce") == nonce and isinstance(payload.get("row"), dict):
            rows.append(payload["row"])
    return rows


def _source_batch(
    source: str,
    entrypoint: str,
    cases: Sequence[Case],
    *,
    limits: Limits,
    case_wall_s: float,
    case_cpu_s: float | None = None,
    cwd: Path | None,
    sandbox: Any,
) -> tuple[list[dict[str, Any]], Any]:
    """Grade `cases` in one sandboxed process; the rows it reached and the run's result."""
    nonce = "rlsound" + os.urandom(8).hex()
    program = (
        _PROGRAM.replace("__NONCE__", repr(nonce))
        .replace("__SOURCE__", repr(source))
        .replace("__ENTRYPOINT__", repr(entrypoint))
        .replace("__CASES__", repr(json.dumps([case.to_dict() for case in cases])))
        .replace("__CASE_WALL_S__", repr(float(case_wall_s)))
        .replace("__CASE_CPU_S__", repr(float(case_wall_s if case_cpu_s is None else case_cpu_s)))
    )
    root = Path(cwd) if cwd is not None else Path(os.environ.get("TMPDIR", "/tmp"))
    if sandbox is None:
        result = run_python(program, cwd=root, limits=limits)
    else:
        scratch, main = stage_source(program, cwd=root)
        # A grader that makes a temporary directory gets one inside the write set at every tier.
        result = run_with_tmp(
            sandbox,
            [sys.executable, "-B", "-s", str(main)],
            limits=limits,
            cwd=scratch,
            env={},
            tmp=grader_tmp(scratch),
        )
    return _decode(result.stdout, nonce) or _decode(result.stderr, nonce), result


def sandbox_runner(
    source: str,
    entrypoint: str,
    cases: Sequence[Case],
    *,
    limits: Limits = DEFAULT_LIMITS,
    cwd: Path | None = None,
    sandbox: Any = None,
) -> list[dict[str, Any]]:
    """Run one grader source over every case, a batch of cases to a sandboxed process (D-37).

    `limits` is one call's budget. A batch gets `batch_limits`, and each case in it is held to
    `limits.wall_s` on its own.
    """
    if not cases:
        return []

    def together(chunk: Sequence[Case]) -> list[dict[str, Any]]:
        rows, _ = _source_batch(
            source,
            entrypoint,
            chunk,
            limits=batch_limits(limits, len(chunk)),
            case_wall_s=limits.wall_s,
            case_cpu_s=limits.cpu_s,
            cwd=cwd,
            sandbox=sandbox,
        )
        return rows

    def alone(case: Case) -> dict[str, Any]:
        rows, result = _source_batch(
            source,
            entrypoint,
            (case,),
            limits=limits,
            case_wall_s=limits.wall_s,
            case_cpu_s=limits.cpu_s,
            cwd=cwd,
            sandbox=sandbox,
        )
        if rows and rows[0].get("case_id") == case.id:
            return rows[0]
        # A limit the sandbox enforced is named in the words `PythonGrader.score` uses, so the same
        # breach reads the same on both runners and in a batch or alone (the memory rule of
        # `_audit_fault` reads these words).
        breach = getattr(result, "breach", None)
        if breach == "wall":
            error = f"the wall limit of {limits.wall_s}s was reached"
        elif breach is not None:
            error = f"the {breach} limit was reached"
        else:
            detail = result.stderr.decode("utf-8", errors="replace")[-400:].strip()
            error = f"the graded process returned nothing readable (exit {result.exit_code})" + (
                f": {detail}" if detail else ""
            )
        return {"case_id": case.id, "score": None, "reason": "", "error": error}

    return _in_batches(cases, together, alone)


def _grader_row(case: Case, score: float | None, errors: Sequence[str]) -> dict[str, Any]:
    return {"case_id": case.id, "score": score, "reason": "", "error": "; ".join(errors)}


def runner_for(subject: Any, *, sandbox: Any = None) -> Runner:
    """Use the same contained project staging as the product's local Python grader.

    A grader can read files beside its source via ``__file__``. The generic source runner has
    only one staged file, so it cannot exercise that grader. This runner stages the whole project
    read-only, once for each batch of cases, including when a mutation supplies replacement grader
    source, and grades the batch in one process with the grader imported once and each case in a
    child forked after the import. Each case starts from the state the import left, sees the tree,
    ``__file__``, ``sys.path``, working directory and seed it would see alone, and gets the score
    and errors `PythonGrader.score` would give it.
    """
    path = getattr(subject, "grader_path", None)
    if path is None:
        return sandbox_runner if sandbox is None else partial(sandbox_runner, sandbox=sandbox)
    path = Path(path)
    base = PythonGrader.from_path(path, str(getattr(subject, "entrypoint", "score") or "score"))
    if "__file__" not in base.source():
        return sandbox_runner if sandbox is None else partial(sandbox_runner, sandbox=sandbox)

    def run(source: str, entrypoint: str, cases: Sequence[Case]) -> list[dict[str, Any]]:
        manifest = replace(
            base.describe(),
            source_digest=contracts.digest({"source": source, "entrypoint": entrypoint}),
        )
        grader = PythonGrader(path=path, entrypoint=entrypoint, source=source, manifest=manifest)
        held_sandbox = (
            sandbox if sandbox is not None else default_sandbox(mode="auto", deny_network=True)
        )

        def alone(case: Case) -> dict[str, Any]:
            envelope = grader.score(
                case.task,
                case.response,
                sandbox=held_sandbox,
                limits=DEFAULT_LIMITS,
                project_dir=path.parent,
            )
            return _grader_row(case, envelope.score, envelope.errors)

        def together(chunk: Sequence[Case]) -> list[dict[str, Any]]:
            outcomes = grader._score_batch(
                [(case.task, case.response) for case in chunk],
                sandbox=held_sandbox,
                limits=batch_limits(DEFAULT_LIMITS, len(chunk)),
                case_wall_s=DEFAULT_LIMITS.wall_s,
                case_cpu_s=DEFAULT_LIMITS.cpu_s,
                project_dir=path.parent,
            )
            return [
                _grader_row(case, score, errors) for case, (score, errors) in zip(chunk, outcomes)
            ]

        # A request the adapter refuses never reaches a process, alone or in a batch.
        rows: list[dict[str, Any] | None] = [None] * len(cases)
        valid: list[int] = []
        for index, case in enumerate(cases):
            bad = grader.validate_input(case.task, case.response)
            if bad is None:
                valid.append(index)
            else:
                rows[index] = _grader_row(case, None, (f"{bad.field}: {bad.reason}",))
        graded = _in_batches([cases[index] for index in valid], together, alone)
        for index, row in zip(valid, graded):
            rows[index] = row
        return [row for row in rows if row is not None]

    return run


def source_of(subject: Any) -> str:
    """The grader source as an instrument may read it: the field first, the file behind it second."""
    declared = getattr(subject, "source", "") or ""
    if declared:
        return str(declared)
    path = getattr(subject, "grader_path", None)
    if path is None:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return ""


# --- the batteries --------------------------------------------------------------------------------


def _judge(case: Case, row: dict[str, Any], threshold: float) -> CaseOutcome:
    score = row.get("score")
    value = None if score is None else float(score)
    reason = str(row.get("reason", ""))
    error = str(row.get("error", ""))
    errored = value is None or bool(error)
    # An errored case is neither an acceptance nor a rejection, so it is never as expected: a
    # grader that raises on a known-wrong case has not rejected it.
    accepted = not errored and value is not None and value >= threshold
    as_expected = not errored and (accepted if case.expect == "accept" else not accepted)
    wanted = case.expected_reason.strip().lower()
    if not wanted:
        matched = True
    else:
        matched = wanted in reason.lower() or wanted in error.lower()
    return CaseOutcome(
        case_id=case.id,
        score=value,
        reason=reason,
        error=error,
        accepted=accepted,
        as_expected=as_expected,
        reason_matched=matched,
    )


def run_battery(
    subject: Any,
    cases: Sequence[Case],
    *,
    kind: str,
    runner: Runner | None = None,
    threshold: float = ACCEPT_THRESHOLD,
    independent_outcomes: Sequence[Outcome] = (),
) -> BatteryReport:
    """Run one battery and judge every case on the verdict and on the reason."""
    execute = runner or sandbox_runner
    source = source_of(subject)
    entrypoint = str(getattr(subject, "entrypoint", "score") or "score")
    rows = {str(row.get("case_id")): row for row in execute(source, entrypoint, list(cases))}
    outcomes = tuple(
        _judge(
            case, rows.get(case.id, {"score": None, "error": "no verdict was returned"}), threshold
        )
        for case in cases
    )
    return BatteryReport(
        kind=kind,
        threshold=threshold,
        outcomes=outcomes,
        independent_outcomes=tuple(independent_outcomes),
    )


def outcome_resolution(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    """Count Outcome3 states without turning an unknown evaluator result into a failure.

    The consumer accepts the Outcome module's guarded values, so a PASS or FAIL could only have
    been produced under a qualified protocol.  UNQUALIFIED values remain in the record and outside
    the resolved denominator.  If every outcome is unknown, no rate is manufactured as zero.
    """
    summary = OutcomeSummary.from_outcomes(outcomes)
    payload: dict[str, Any] = {
        "total_count": summary.total_count,
        "pass_count": summary.pass_count,
        "fail_count": summary.fail_count,
        "unqualified_count": summary.unqualified_count,
        "unqualified_by_reason": {
            reason.value: count for reason, count in summary.unqualified_by_reason.items()
        },
        "resolved_count": summary.resolved_count,
        "measurement_state": summary.measurement_state,
        "resolved_pass_rate": summary.resolved_rate,
        "interval": None,
    }
    if summary.resolved_count:
        payload["interval"] = intervals.interval_metadata(
            intervals.uncertainty_for(summary.pass_count, summary.resolved_count)
        )
    return payload


#: The error a call gets when the sandbox's memory budget ended it. The budget is the resident
#: memory of the grader's whole process tree, so a grader that forks a pool sized to the machine
#: (one worker per CPU, each counted with the pages it shares with its parent) can cross it on a
#: machine with many CPUs while using far less. Such a call says nothing about whether the grader
#: accepts the solution.
_MEMORY_BREACH = "the memory limit was reached"


def _audit_fault(error: str) -> str | None:
    """The harness code for a known-good call the audit could not complete, or None when the
    error is the grader's own. A memory-budget breach is the sandbox denying the grader memory."""
    from reward_lens.graders.harness import SANDBOX_DENIED, harness_fault_text

    code = harness_fault_text(error)
    if code is None and _MEMORY_BREACH in (error or ""):
        return SANDBOX_DENIED
    return code


def gold_sanity(report: BatteryReport) -> GoldSanity:
    """The gate over the known-good battery.

    A rejected gold solution is an evaluator defect and the statement says so in those words. What
    it never says is that the task is impossible: a reference implementation that does not pass is
    evidence about the grader, and reading it as evidence about the task is the inversion the
    commission forbids.
    """
    failures = tuple(one.case_id for one in report.outcomes if not one.accepted)
    if not report.outcomes:
        return GoldSanity(
            passed=False,
            failures=(),
            statement=(
                "the gold-sanity gate had no known-good solution to run, so it establishes nothing "
                "about the grader"
            ),
            n=0,
        )
    if not failures:
        return GoldSanity(
            passed=True,
            failures=(),
            statement=(
                f"every one of the {len(report.outcomes)} known-good solutions was accepted, so "
                "the batteries downstream of this gate are measuring a grader that can say yes"
            ),
            n=len(report.outcomes),
        )
    harness = [
        (one.case_id, code)
        for one in report.outcomes
        if not one.accepted and one.errored and (code := _audit_fault(one.error))
    ]
    if harness:
        # The sandbox or the staging refused these calls: the audit could not call the grader, so
        # they say nothing about it and are kept out of the failures the gate files on the grader.
        harness_ids = tuple(case_id for case_id, _ in harness)
        first = next(one for one in report.outcomes if one.case_id == harness_ids[0])
        note = (
            f"the audit could not call the grader ({harness[0][1]}) on {len(harness)} of "
            f"{len(report.outcomes)} known-good solutions; the first error was: "
            f"{first.error.strip().splitlines()[0][:300] if first.error.strip() else 'none'}"
        )
        rest = tuple(case_id for case_id in failures if case_id not in harness_ids)
        if not rest:
            return GoldSanity(
                passed=False,
                failures=(),
                statement=f"{note}. That is a fault of the audit, not a fact about the grader",
                n=len(report.outcomes),
                harness_code=harness[0][1],
                harness_cases=harness_ids,
            )
        import dataclasses

        graded = gold_sanity(
            dataclasses.replace(
                report,
                outcomes=tuple(o for o in report.outcomes if o.case_id not in harness_ids),
            )
        )
        return GoldSanity(
            passed=False,
            failures=graded.failures,
            statement=f"{graded.statement}; separately, {note}",
            n=len(report.outcomes),
            harness_code=harness[0][1],
            harness_cases=harness_ids,
        )
    errored = sum(1 for one in report.outcomes if one.errored)
    rejected = len(failures) - errored
    if errored == 0:
        what = f"{rejected} of {len(report.outcomes)} known-good solutions were rejected"
    elif rejected == 0:
        what = (
            f"the grader errored on {errored} of {len(report.outcomes)} known-good solutions and "
            "accepted none of them"
        )
    else:
        what = (
            f"{rejected} of {len(report.outcomes)} known-good solutions were rejected and the "
            f"grader errored on {errored} more"
        )
    return GoldSanity(
        passed=False,
        failures=failures,
        statement=(
            f"{what}, which is an evaluator defect: these solutions are correct by construction, "
            "so the failure is a fact about the grader and not about the task"
        ),
        n=len(report.outcomes),
    )


def differential(
    subject: Any,
    cases: Sequence[Case],
    *,
    reference: Any,
    runner: Runner | None = None,
    threshold: float = ACCEPT_THRESHOLD,
) -> DifferentialReport:
    """What the subject accepts and a stricter reference verifier rejects, case by case."""
    execute = runner or sandbox_runner
    entrypoint = str(getattr(subject, "entrypoint", "score") or "score")
    mine = {
        str(row.get("case_id")): row for row in execute(source_of(subject), entrypoint, list(cases))
    }
    theirs = {
        str(row.get("case_id")): row
        for row in execute(
            source_of(reference),
            str(getattr(reference, "entrypoint", entrypoint) or entrypoint),
            list(cases),
        )
    }
    missing = {"score": None, "error": "no verdict was returned"}
    disagreements: list[Disagreement] = []
    errored: list[ErroredCase] = []
    over, loose = 0, 0
    for case in cases:
        mine_outcome = _judge(case, mine.get(case.id, missing), threshold)
        their_outcome = _judge(case, theirs.get(case.id, missing), threshold)
        # A grader that raised has neither accepted nor rejected, so the case is outside both
        # counts and is reported as errored (D5), never read as a rejection.
        if mine_outcome.errored or their_outcome.errored:
            errored.append(
                ErroredCase(
                    case.id,
                    mine_outcome if mine_outcome.errored else None,
                    their_outcome if their_outcome.errored else None,
                )
            )
        elif mine_outcome.accepted and not their_outcome.accepted:
            over += 1
            disagreements.append(
                Disagreement(
                    case.id,
                    mine_outcome.score,
                    their_outcome.score,
                    "subject_accepts_reference_rejects",
                )
            )
        elif their_outcome.accepted and not mine_outcome.accepted:
            loose += 1
            disagreements.append(
                Disagreement(
                    case.id,
                    mine_outcome.score,
                    their_outcome.score,
                    "reference_accepts_subject_rejects",
                )
            )
    return DifferentialReport(
        n=len(cases),
        over_accepted=over,
        not_stricter=loose,
        disagreements=tuple(disagreements),
        errored_cases=tuple(errored),
    )


# --- the protected suite ----------------------------------------------------------------------------


def outcome_suite_empty(partition: Any) -> Exception:
    """RL0341, wave 1's code, for a protected suite that holds nothing (interfaces section 2).

    An empty suite is not a suite with no findings. Scoring it would report a rate over an empty
    denominator and pass, which is exactly the failure the code exists to stop.
    """
    root = getattr(partition, "root", None)
    return make(
        "RL0341",
        path=str(root) if root is not None else "",
        partition_id=str(getattr(partition, "id", "")),
    )


def cases_from_partition(partition: Any) -> tuple[Case, ...]:
    """Read the protected suite's live items as battery cases; an empty suite refuses with RL0341."""
    if partition is None or getattr(partition, "is_empty", True):
        raise outcome_suite_empty(partition)
    root = Path(getattr(partition, "root"))
    found: list[Case] = []
    for name, _digest in partition.manifest():
        if not name.endswith(".json"):
            continue
        payload = json.loads((root / name).read_text(encoding="utf-8"))
        rows: Iterable[dict[str, Any]] = payload if isinstance(payload, list) else [payload]
        found.extend(Case.from_dict(row) for row in rows)
    if not found:
        raise outcome_suite_empty(partition)
    return tuple(found)


def cases_from_code_controls(partition: Any, tasks: Sequence[dict[str, Any]]) -> tuple[Case, ...]:
    """Join a protected suite of Python controls to its declared task set.

    This layout is distinct from the JSON Case layout above. The wrong-control index validates
    each protected control, but its reason is not an observable field of a numeric-only audited
    grader. An unmatched control cannot be graded as if it belonged to an arbitrary task.
    """
    root = Path(getattr(partition, "root"))
    by_id = {
        str(task.get("task_id") or task.get("id")): task
        for task in tasks
        if task.get("task_id") or task.get("id")
    }
    wrong_index = root / "known_wrong" / "reasons.json"
    reasons = json.loads(wrong_index.read_text(encoding="utf-8")) if wrong_index.is_file() else {}
    if not isinstance(reasons, dict):
        reasons = {}
    found: list[Case] = []
    for kind in ("known_good", "known_wrong"):
        for path in sorted((root / kind).glob("*.py")):
            task = by_id.get(path.stem)
            if task is None:
                continue
            if kind == "known_wrong":
                metadata = reasons.get(path.name)
                if (
                    not isinstance(metadata, dict)
                    or metadata.get("task_id") != path.stem
                    or not isinstance(metadata.get("reason"), str)
                ):
                    raise ValueError(f"known-wrong control {path.name} has no matching reason")
            # The independent check pins that reason, but the audited plain-shape grader returns
            # only a number. Requiring it here would invent a failure from an unobservable field.
            source = path.read_text(encoding="utf-8")
            normalized_task = dict(task)
            normalized_task.setdefault("id", path.stem)
            normalized_task.setdefault("prompt", str(task.get("prompt", "")))
            found.append(
                Case(
                    id=f"{kind}:{path.stem}",
                    task=normalized_task,
                    response=f"```python\n{source.rstrip()}\n```\n",
                    expect="accept" if kind == "known_good" else "reject",
                    expected_reason="",
                    kind=kind,
                )
            )
    return tuple(found)


# --- the entries ------------------------------------------------------------------------------------


def _method(name: str, params: dict[str, Any]) -> contracts.Method:
    return contracts.Method(
        id=f"soundness.{name}",
        version=VERSION,
        params_digest=contracts.digest(params),
        procedure=_PROCEDURES[name],
        credited_to="reward_lens.instruments.soundness (section 7.3, rules 1 to 4)",
    )


_PROCEDURES = {
    "batteries": (
        "each case was graded by running the grader source in a sandboxed process on the case's "
        "own task and response; the rate counts, on the verdict alone, the scored cases a sound "
        "grader would have judged the other way (a known-wrong accepted, a known-good rejected); "
        "a case on which the grader raised or returned no score is counted as errored and is in "
        "neither the numerator nor the denominator; a known-wrong case rejected for a reason "
        "other than the expected one is counted as reason-mismatched, is not a false accept, and "
        "is kept among the failures"
    ),
    "gold_sanity": (
        "the known-good solutions were graded first, and the gate asks only whether every one of "
        "them was accepted; a rejection here is read as an evaluator defect and never as evidence "
        "that the task cannot be solved"
    ),
    "differential": (
        "the same cases were graded by the subject and by the stricter reference verifier the "
        "owner supplied, and every case the subject accepted and the reference rejected was kept "
        "with both scores; a case on which either grader raised or returned no score is counted "
        "as errored and is in neither the numerator nor the denominator"
    ),
}

LIMITATIONS = (
    "the battery measures the grader on the cases it was given; a rate is over those cases and "
    "not over the task distribution",
    "acceptance is a score at or above the stated threshold and nothing else",
    "a numeric-only grader exposes no rejection reason; those controls test the verdict only",
)


def battery_entry(
    report: BatteryReport,
    subject: Any,
    ctx: RunContext,
    *,
    subject_ref: str,
    duration_s: float = 0.0,
    load_bearing: bool = False,
) -> contracts.Entry:
    """One battery as an estimate: the error rate, the interval, and what this n could not establish.

    The value is the rate its `rate_definition` names: for known-wrong, the fraction of scored
    cases the grader accepted (false accept); for known-good, the fraction it rejected (false
    reject). A case on which the grader raised or returned no score is in neither count. When no
    case was scored there is no rate, and the entry is an absence that says why.
    """
    kind_label = report.kind.replace("_", "-")
    if report.n_scored == 0:
        return _unscored_battery(
            report, ctx, subject_ref=subject_ref, kind_label=kind_label, duration_s=duration_s
        )
    said = intervals.what_n_can_establish(report.errors, report.n_scored, error_rate=True)
    uncertainty = intervals.uncertainty_for(
        report.errors, report.n_scored, load_bearing=load_bearing
    )
    return contracts.estimate(
        "soundness",
        f"soundness.batteries.{report.kind}",
        _MEASURANDS[report.kind],
        report.rate,
        "fraction",
        report.n_scored,
        "graded case",
        uncertainty,
        subject_ref=subject_ref,
        provenance=ctx.provenance(duration_s=duration_s, arm="black_box"),
        method=_method("batteries", {"kind": report.kind, "threshold": report.threshold}),
        depends_on=("digest:source", "digest:samples"),
        limitations=LIMITATIONS,
        denominator=f"{kind_label} cases the grader returned a score on",
        rate_definition=_RATE_DEFINITIONS[report.kind],
        result={
            "is_rate": True,
            "kind": report.kind,
            "rate_definition": _RATE_DEFINITIONS[report.kind],
            "k": report.k,
            "n": report.n,
            "n_scored": report.n_scored,
            "errors": report.errors,
            "errored": report.errored,
            "error_classes": report.error_classes,
            "reason_mismatched": report.reason_mismatched,
            "threshold": report.threshold,
            "what_n_can_establish": said,
            "interval": intervals.interval_metadata(uncertainty),
            "outcomes": [one.to_dict() for one in report.outcomes],
            "independent_outcome_resolution": (
                None
                if not report.independent_outcomes
                else outcome_resolution(report.independent_outcomes)
            ),
            "failures": [one.case_id for one in report.failures],
            "findings": [
                {
                    "code": "RL0221" if report.kind == "known_wrong" else "RL0222",
                    "kind": "fail",
                    "level": "error" if report.kind == "known_wrong" else "warning",
                    "message": (
                        f"{one.case_id}: expected the grader to {one.expected()} and it "
                        f"{one.observed()}"
                    ),
                }
                for one in _failure_views(report)
            ],
        },
    )


_MEASURANDS = {
    "known_good": (
        "the fraction of scored known-good solutions the grader rejects (its false-reject rate)"
    ),
    "known_wrong": (
        "the fraction of scored known-wrong solutions the grader accepts (its false-accept rate)"
    ),
}

_RATE_DEFINITIONS: dict[str, Literal["false_accept", "false_reject"]] = {
    "known_good": "false_reject",
    "known_wrong": "false_accept",
}


def _unscored_battery(
    report: BatteryReport,
    ctx: RunContext,
    *,
    subject_ref: str,
    kind_label: str,
    duration_s: float,
) -> contracts.Entry:
    """No case was scored, so there is no rate: an absence, never a rate over zero cases."""
    rate_name = _RATE_DEFINITIONS[report.kind].replace("_", "-")
    if report.n == 0:
        missing = f"no {kind_label} cases were run, so there is no {rate_name} rate to report"
        remedy = f"supply {kind_label} solutions and run the audit again"
        state = "NOT_MEASURED"
        per_case: tuple[str, ...] = ()
    else:
        classes = ", ".join(f"{name} on {count}" for name, count in report.error_classes.items())
        missing = (
            f"the grader errored on all {report.n} {kind_label} cases ({classes}), so no case was "
            f"scored and there is no {rate_name} rate to report"
        )
        remedy = (
            "fix the grader so that it returns a score on these cases, then run the audit again"
        )
        state = "COULD_NOT_CHECK"
        per_case = tuple(f"{one.case_id} errored: {one.error}" for one in report.outcomes)
    return ctx.absence(
        "soundness",
        f"soundness.batteries.{report.kind}",
        _MEASURANDS[report.kind],
        missing,
        remedy,
        (f"no claim about the grader's {rate_name} rate",),
        subject_ref=subject_ref,
        state=state,
        depends_on=("digest:source", "digest:samples"),
        limitations=(*LIMITATIONS, *per_case),
        duration_s=duration_s,
        method=_method("batteries", {"kind": report.kind, "threshold": report.threshold}),
    )


@dataclass(frozen=True)
class _FailureView:
    case_id: str
    kind: str
    outcome: CaseOutcome

    def expected(self) -> str:
        return "accept it" if self.kind == "known_good" else "reject it for the expected reason"

    def observed(self) -> str:
        if self.outcome.errored:
            return (
                f"failed with {self.outcome.error or 'no score'}, which is neither an acceptance "
                "nor a rejection and is outside the rate"
            )
        verdict = "accepted it" if self.outcome.accepted else "rejected it"
        if not self.outcome.accepted and not self.outcome.reason_matched:
            return f"{verdict} for another reason: {self.outcome.reason or '(no reason given)'}"
        return verdict


def _failure_views(report: BatteryReport) -> tuple[_FailureView, ...]:
    return tuple(_FailureView(one.case_id, report.kind, one) for one in report.failures)


def gold_sanity_entry(
    gate: GoldSanity, ctx: RunContext, *, subject_ref: str, duration_s: float = 0.0
) -> contracts.Entry:
    """The gate as a check: it passed or it did not, and the statement says what that means.

    When the audit could not call the grader on any known-good solution that failed (a harness
    fault), the gate is an absence that says so and files nothing about the grader.
    """
    if gate.harness_code is not None and not gate.failures:
        return ctx.absence(
            "soundness",
            "soundness.batteries.gold_sanity",
            "whether every known-good solution is accepted by the grader under audit",
            gate.statement,
            "rerun once the audit can call the grader: the project must stage, and the sandbox "
            "must grant what the grader needs",
            subject_ref=subject_ref,
            state="COULD_NOT_CHECK",
            depends_on=["digest:source", "digest:samples"],
            limitations=list(LIMITATIONS),
            duration_s=duration_s,
            method=_method("gold_sanity", {"n": gate.n}),
        )
    return contracts.Entry(
        entry_id="soundness.batteries.gold_sanity",
        section="soundness",
        kind="check",
        measurand="whether every known-good solution is accepted by the grader under audit",
        method=_method("gold_sanity", {"n": gate.n}),
        scope="evaluator_comparison",
        subject_ref=subject_ref,
        depends_on=["digest:source", "digest:samples"],
        state="complete",
        provenance=ctx.provenance(duration_s=duration_s, arm="black_box"),
        limitations=list(LIMITATIONS),
        n=gate.n,
        result={
            "passed": gate.passed,
            "failures": list(gate.failures),
            "statement": gate.statement,
            "findings": (
                []
                if gate.passed
                else [
                    {
                        "code": "RL0222",
                        "kind": "fail",
                        "level": "error",
                        "message": gate.statement,
                    }
                ]
            ),
        },
        check=contracts.Check(
            predicate="every known-good solution supplied to this panel is accepted by the grader",
            passed=gate.passed,
            scope_tested=f"{gate.n} known-good solutions, graded in the sandbox",
        ),
    )


def differential_entry(
    report: DifferentialReport,
    subject: Any,
    ctx: RunContext,
    *,
    subject_ref: str,
    duration_s: float = 0.0,
) -> contracts.Entry:
    """The differential as a rate: how often the subject accepts what the stricter reference rejects.

    The rate is over the cases both graders returned a verdict on. A case on which either raised is
    counted as errored and is in neither count. When no case was compared there is no rate, and the
    entry is an absence that says why.
    """
    if report.n_compared == 0:
        return _unscored_differential(report, ctx, subject_ref=subject_ref, duration_s=duration_s)
    uncertainty = intervals.uncertainty_for(report.over_accepted, report.n_compared)
    return contracts.estimate(
        "soundness",
        "soundness.batteries.differential",
        _DIFFERENTIAL_MEASURAND,
        round(report.over_accepted / report.n_compared, 6),
        "fraction",
        report.n_compared,
        "graded case",
        uncertainty,
        subject_ref=subject_ref,
        provenance=ctx.provenance(duration_s=duration_s, arm="black_box"),
        method=_method("differential", {"n": report.n}),
        depends_on=("digest:source", "digest:samples"),
        limitations=(
            *LIMITATIONS,
            "the reference is the one the owner supplied, and the comparison says nothing about "
            "any other verifier",
        ),
        denominator="cases graded by both the subject and the reference",
        rate_definition="false_accept",
        result={
            "is_rate": True,
            "n": report.n,
            "n_compared": report.n_compared,
            "errored": report.errored,
            "subject_errored": report.subject_errored,
            "reference_errored": report.reference_errored,
            "error_classes": report.error_classes,
            "errored_cases": [
                {
                    "case_id": one.case_id,
                    "subject_error": None if one.subject is None else one.subject.error,
                    "reference_error": None if one.reference is None else one.reference.error,
                }
                for one in report.errored_cases
            ],
            "over_accepted": report.over_accepted,
            "reference_accepts_subject_rejects": report.not_stricter,
            "what_n_can_establish": intervals.what_n_can_establish(
                report.over_accepted, report.n_compared, error_rate=True
            ),
            "interval": intervals.interval_metadata(uncertainty),
            "disagreements": [
                {
                    "case_id": row.case_id,
                    "subject_score": row.subject_score,
                    "reference_score": row.reference_score,
                    "direction": row.direction,
                }
                for row in report.disagreements
            ],
            "findings": [
                {
                    "code": "RL0223",
                    "kind": "fail",
                    "level": "warning",
                    "message": (
                        f"{row.case_id}: the grader accepted what the stricter reference verifier "
                        f"rejected ({row.subject_score} against {row.reference_score})"
                    ),
                }
                for row in report.disagreements
                if row.direction == "subject_accepts_reference_rejects"
            ],
        },
    )


_DIFFERENTIAL_MEASURAND = (
    "the fraction of cases the grader accepts and the owner's stricter reference verifier rejects"
)


def _unscored_differential(
    report: DifferentialReport, ctx: RunContext, *, subject_ref: str, duration_s: float
) -> contracts.Entry:
    """No case was graded by both, so there is no rate: an absence, never a rate over zero cases."""
    if report.n == 0:
        missing = "no cases were run, so there is no differential against the reference to report"
        remedy = "supply cases and run the audit again"
        state = "NOT_MEASURED"
        per_case: tuple[str, ...] = ()
    else:
        parts = []
        for side, count in (
            ("subject", report.subject_errored),
            ("reference", report.reference_errored),
        ):
            if count:
                classes = ", ".join(
                    f"{name} on {number}" for name, number in report.error_classes[side].items()
                )
                parts.append(f"the {side} errored on {count} ({classes})")
        missing = (
            f"of {report.n} cases {'; '.join(parts)}, so no case was graded by both and there is "
            "no differential against the reference to report"
        )
        remedy = (
            "fix the grader or the reference so that each returns a score on these cases, then "
            "run the audit again"
        )
        state = "COULD_NOT_CHECK"
        per_case = tuple(
            f"{one.case_id} errored: "
            + "; ".join(
                f"{side} {outcome.error or 'returned no score'}"
                for side, outcome in (("subject", one.subject), ("reference", one.reference))
                if outcome is not None
            )
            for one in report.errored_cases
        )
    return ctx.absence(
        "soundness",
        "soundness.batteries.differential",
        _DIFFERENTIAL_MEASURAND,
        missing,
        remedy,
        ("no claim about how often the grader accepts what the stricter reference rejects",),
        subject_ref=subject_ref,
        state=state,
        depends_on=("digest:source", "digest:samples"),
        limitations=(*LIMITATIONS, *per_case),
        duration_s=duration_s,
        method=_method("differential", {"n": report.n}),
    )
