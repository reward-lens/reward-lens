"""Faults of the audit's own harness, told apart from faults of the grader it runs.

An audit that could not stage the project, or whose sandbox denied the grader something a plain
process allows, has learned nothing about the grader. Before this module such a failure fell to
"an evaluator defect ... a fact about the grader" (gold_sanity) or to "not in this build" (the
absence classifier), and a run with zero scored grader calls reported itself complete. The two
codes here are what a record says instead, and `harness_fault` is the one place that decides
which failures carry them.
"""

from __future__ import annotations

import errno as _errno
from pathlib import Path

__all__ = [
    "STAGING_FAILED",
    "SANDBOX_DENIED",
    "HARNESS_CODES",
    "NO_SCORED_CALLS",
    "BLOCKED_EXTENSION",
    "EXIT_BLOCKED",
    "blocked_reason",
    "GraderStagingError",
    "HarnessBlocked",
    "harness_fault",
    "harness_fault_text",
]

#: The project could not be copied into the scratch the grader runs in.
STAGING_FAILED = "staging_failed"
#: The sandbox refused the grader something it needs (a write, a device, a semaphore).
SANDBOX_DENIED = "sandbox_denied"
HARNESS_CODES = (STAGING_FAILED, SANDBOX_DENIED)
#: Every honest call errored or was refused for a reason that names no harness fault.
NO_SCORED_CALLS = "no_scored_calls"
#: The record extension a blocked run carries, read back by the envelope and the exit code.
BLOCKED_EXTENSION = "https://reward-lens.github.io/x/blocked"
#: The CLI's exit status for a blocked run (docs/errors/README.md, `reward-lens describe`).
EXIT_BLOCKED = 8


class GraderStagingError(RuntimeError):
    """The audit could not stage the project it was asked to grade: a fault of the harness, not
    of the grader. `detail` is the first error the copy or the rewrite raised, verbatim."""

    def __init__(self, project: Path, detail: str) -> None:
        super().__init__(f"staging the project {project} failed: {detail}")
        self.project = project
        self.detail = detail


class HarnessBlocked(RuntimeError):
    """The audit's preflight found that it cannot call the grader, and why.

    It stands in for the grader's load failure, so every instrument that needs the grader becomes
    one absence carrying `code`, and the record says the run was blocked.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


#: Text that only the sandbox's denial produces. A POSIX semaphore (every multiprocessing Queue,
#: Lock and Pool) is a file in /dev/shm, and a denied one surfaces as a PermissionError from
#: `SemLock` with no path in its message, so the traceback is read as well as the message.
_SHM_MARKERS = ("/dev/shm", "SemLock", "sem_open", "multiprocessing/synchronize", "shm_open")
#: The scratch prefixes the audit stages into. A PermissionError naming one is a staging path.
_STAGING_MARKERS = ("/rl-grader-", "/rl-audit-", "staging the project")
_DENIED_ERRNOS = (_errno.EACCES, _errno.EPERM, _errno.EROFS)


def harness_fault_text(text: str) -> str | None:
    """The harness code an error's text names, or None when it names the grader's own failure.

    A PermissionError inside the audit's sandbox is read as the sandbox's: a grader's own logic
    almost never raises it, and every one seen on the development sets was the sandbox denying a
    write (the read-only staged copy, /dev/shm). The preflight's plain-process run is what settles
    a single case; this is the reading for an error that has only its text.
    """
    if not text:
        return None
    if "staging the project" in text or "File name too long" in text:
        return STAGING_FAILED
    if "the sandbox did not run the grader" in text:
        return SANDBOX_DENIED
    if (
        "PermissionError" in text
        or "Permission denied" in text
        or "Operation not permitted" in text
    ):
        return SANDBOX_DENIED
    if any(marker in text for marker in _SHM_MARKERS):
        return SANDBOX_DENIED
    return None


def harness_fault(error: BaseException | None) -> str | None:
    """The harness code for `error`, or None when the failure is the grader's (or unknown)."""
    if error is None:
        return None
    if isinstance(error, HarnessBlocked):
        return error.code
    if isinstance(error, GraderStagingError):
        return STAGING_FAILED
    traceback = str(getattr(error, "sandbox_traceback", "") or "")
    if isinstance(error, PermissionError) or (
        isinstance(error, OSError) and getattr(error, "errno", None) in _DENIED_ERRNOS
    ):
        if any(marker in f"{error} {traceback}" for marker in _STAGING_MARKERS):
            return STAGING_FAILED
        return SANDBOX_DENIED
    if type(error).__name__ == "SandboxedRunError" and "did not run the grader" in str(error):
        return SANDBOX_DENIED
    cause = error.__cause__
    if isinstance(cause, (GraderStagingError, HarnessBlocked)):
        return harness_fault(cause)
    return None


def _first_line(text: str, limit: int = 400) -> str:
    """The first non-empty line, without the traceback an envelope's joined errors append."""
    for line in str(text).splitlines():
        if line.strip():
            return line.split("; Traceback (most recent call last)")[0].strip()[:limit]
    return ""


def blocked_reason(*, scores, load_failure: BaseException | None = None) -> dict | None:
    """Whether a run learned nothing about the grader's scoring, and why; None when it did.

    A run is blocked when the grader could not even be loaded for a harness reason, or when the
    honest response bank was scored and not one call came back scored. `scores` are the bank's
    `ResponseScore` rows (read by `status` and `reason` only). The code is the harness fault the
    first error that names one carries, else `no_scored_calls`; `detail` is that error's first
    line, verbatim. A run with no bank and a grader that loaded is never blocked here.
    """
    load_code = harness_fault(load_failure)
    if load_failure is not None and load_code is not None:
        return {
            "code": load_code,
            "detail": _first_line(getattr(load_failure, "detail", None) or load_failure),
            "stage": "load",
            "calls": 0,
            "scored_calls": 0,
        }
    rows = tuple(scores or ())
    if not rows or any(getattr(row, "status", None) == "measured" for row in rows):
        return None
    reasons = [str(row.reason) for row in rows if getattr(row, "reason", None)]
    named = [(harness_fault_text(reason), reason) for reason in reasons]
    fallback = (NO_SCORED_CALLS, reasons[0] if reasons else "")
    code, detail = next(((c, r) for c, r in named if c), fallback)
    return {
        "code": code,
        "detail": _first_line(detail),
        "stage": "response_bank",
        "calls": len(rows),
        "scored_calls": 0,
    }
