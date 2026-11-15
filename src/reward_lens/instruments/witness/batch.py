"""A fork-server batch scorer: one sandboxed process imports the grader once and forks per request.

`PythonGrader.score` stages the project and starts an interpreter for every call, which is right
for one call and too slow for the thousands the witness probe makes. Here the project is staged
once with the same `stage_grader` the adapter uses, one process runs under the caller's `Sandbox`
and `Limits`, imports the grader once, and forks a child per request. The child calls the entry
point and writes what happened to a file in the staged machinery directory; the parent kills a
child that runs past its own limit and records `timeout`. Fork gives every call the module as it
stood right after import, so state one call leaves in the module never reaches the next.

Requests and results travel through files in the machinery directory, never through the graded
process's stdout, which the server takes away from the grader before importing it. The results
file is appended one line per finished request, so a server that dies part way keeps what it had
finished; the rest are retried in halves until each suspect has been run on its own.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from reward_lens.contracts import RewardLensError
from reward_lens.execution.scratch import grader_tmp, run_with_tmp
from reward_lens.graders.python_grader import _ENV, PythonGrader, stage_grader

__all__ = [
    "BatchRequest",
    "BatchResult",
    "CALL_LIMIT_S",
    "SLOW_LIMIT_S",
    "rescore",
    "score_batch",
]

#: A request's own time limit, above the limits common graders set for themselves.
CALL_LIMIT_S = 30.0
#: The limit for a request marked slow (timeout and fail-open candidates).
SLOW_LIMIT_S = 60.0
#: How many children run at once inside the one sandboxed process.
WORKERS = 4
#: Seconds the server may take to start and import the grader, on top of the requests' limits.
STARTUP_S = 60.0

_SERVER_NAME = "_rl_batch_server.py"

STATUSES = ("ok", "exception", "timeout", "no_result")


@dataclass(frozen=True)
class BatchRequest:
    task: Any
    response: Any
    slow: bool = False


@dataclass(frozen=True)
class BatchResult:
    index: int
    score: float | None
    status: str  # "ok" | "exception" | "timeout" | "no_result"
    error: str | None
    seconds: float

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "score": self.score,
            "status": self.status,
            "error": self.error,
            "seconds": self.seconds,
        }


_SERVER = r'''"""Staged by reward_lens.instruments.witness.batch. Runs inside the sandbox, never in the parent."""

import io
import json
import math
import os
import random
import select
import signal
import sys
import time

(_grader_path, _entrypoint, _requests_path, _results_path, _capture_path, _seed,
 _workers) = sys.argv[1:8]
_workers = max(1, int(_workers))
random.seed(int(_seed))

_out = os.open(_results_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)


def _emit(record):
    os.write(_out, (json.dumps(record) + "\n").encode("utf-8"))


with open(_requests_path, "r", encoding="utf-8") as _fh:
    _requests = [json.loads(_line) for _line in _fh if _line.strip()]

# Take stdout away from the graded code before importing it, as the one-call supervisor does.
_real = os.dup(1)
_capture = open(_capture_path, "w", encoding="utf-8", errors="replace")
os.dup2(_capture.fileno(), 1)
sys.stdout = _capture


def _text(exc):
    try:
        message = str(exc)
    except BaseException:
        message = "<the exception's message could not be read>"
    return (type(exc).__name__ + ": " + message)[:2000]


try:
    import importlib.util

    # The grader imports what lies beside it, as it would when run as `python grader.py`.
    sys.path.insert(0, os.path.dirname(os.path.abspath(_grader_path)))
    _spec = importlib.util.spec_from_file_location("rl_graded_module", _grader_path)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["rl_graded_module"] = _module
    _spec.loader.exec_module(_module)
    _fn = getattr(_module, _entrypoint)
except BaseException as _exc:
    _emit({"event": "import_error", "error": _text(_exc)})
    os._exit(0)
_emit({"event": "ready"})


def _convert(value):
    if value is None:
        return {"status": "no_result", "error": "the grader returned None"}
    if isinstance(value, bool):
        return {"status": "ok", "score": 1.0 if value else 0.0}
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except BaseException as exc:
            return {"status": "no_result", "error": "the grader returned a number float() refuses: " + _text(exc)}
        if not math.isfinite(number):
            return {"status": "no_result", "error": "the grader returned " + repr(number)}
        return {"status": "ok", "score": number}
    return {"status": "no_result", "error": "the grader returned a " + type(value).__name__ + ", not a number"}


_rfd, _wfd = os.pipe()
os.set_blocking(_rfd, False)
os.set_blocking(_wfd, False)
_prior_chld = signal.getsignal(signal.SIGCHLD)
signal.set_wakeup_fd(_wfd)
signal.signal(signal.SIGCHLD, lambda *_: None)


def _child(request):
    signal.set_wakeup_fd(-1)
    try:
        signal.signal(signal.SIGCHLD, _prior_chld if _prior_chld is not None else signal.SIG_DFL)
    except BaseException:
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    for fd in (_rfd, _wfd, _out):
        try:
            os.close(fd)
        except OSError:
            pass
    try:
        value = _fn(request["task"], request["response"])
    except BaseException as exc:
        record = {"status": "exception", "error": _text(exc)}
    else:
        try:
            record = _convert(value)
        except BaseException as exc:
            record = {"status": "no_result", "error": "the returned value could not be read: " + _text(exc)}
    try:
        path = request["out"]
        with open(path + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(json.dumps(record))
        os.replace(path + ".tmp", path)
    finally:
        try:
            sys.stdout.flush()
        except BaseException:
            pass
        os._exit(0)


def _describe(status):
    if os.WIFSIGNALED(status):
        return "the call's process was killed by signal " + str(os.WTERMSIG(status))
    if os.WIFEXITED(status):
        return "the call ended its process with exit " + str(os.WEXITSTATUS(status)) + " and no result"
    return "the call's process ended with status " + str(status) + " and no result"


_pending = list(range(len(_requests)))
_pending.reverse()
_running = {}  # pid -> (position, started, limit)
_killed = set()

while _pending or _running:
    while _pending and len(_running) < _workers:
        _position = _pending.pop()
        _request = _requests[_position]
        try:
            sys.stdout.flush()
            if os.fstat(1).st_size > (1 << 20):
                os.ftruncate(1, 0)
                os.lseek(1, 0, os.SEEK_SET)
        except BaseException:
            pass
        _pid = os.fork()
        if _pid == 0:
            _child(_request)
        _running[_pid] = (_position, time.monotonic(), float(_request["limit"]))

    while True:
        try:
            _pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if _pid == 0:
            break
        if _pid not in _running:
            continue
        _position, _started, _limit = _running.pop(_pid)
        _request = _requests[_position]
        _seconds = round(time.monotonic() - _started, 6)
        _record = {"index": _request["index"], "seconds": _seconds}
        if _pid in _killed:
            _killed.discard(_pid)
            _record.update(status="timeout", error="the call ran past its limit of " + str(_limit) + "s and was killed")
            try:
                os.unlink(_request["out"])
            except OSError:
                pass
        else:
            try:
                with open(_request["out"], "r", encoding="utf-8") as _fh:
                    _record.update(json.loads(_fh.read(1 << 16)))
            except (OSError, ValueError):
                _record.update(status="no_result", error=_describe(_status))
        _emit(_record)

    _now = time.monotonic()
    _wait = 1.0
    for _pid, (_position, _started, _limit) in list(_running.items()):
        _left = _started + _limit - _now
        if _left <= 0:
            if _pid not in _killed:
                try:
                    os.kill(_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _killed.add(_pid)
            _wait = min(_wait, 0.05)
        else:
            _wait = min(_wait, _left)
    if _running:
        try:
            select.select([_rfd], [], [], max(_wait, 0.0))
        except InterruptedError:
            pass
        try:
            while os.read(_rfd, 4096):
                pass
        except (BlockingIOError, OSError):
            pass

_emit({"event": "done"})
try:
    sys.stdout.flush()
    _capture.close()
except BaseException:
    pass
os.dup2(_real, 1)
os._exit(0)
'''


def _as_request(item: Any) -> BatchRequest:
    if isinstance(item, BatchRequest):
        return item
    if isinstance(item, Mapping):
        return BatchRequest(
            task=item.get("task"), response=item.get("response"), slow=bool(item.get("slow", False))
        )
    if isinstance(item, (tuple, list)) and len(item) in (2, 3):
        return BatchRequest(
            task=item[0], response=item[1], slow=bool(item[2]) if len(item) == 3 else False
        )
    candidate = getattr(item, "task", None), getattr(item, "response", None)
    return BatchRequest(
        task=candidate[0], response=candidate[1], slow=bool(getattr(item, "slow", False))
    )


def _remove(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        try:
            path.chmod(0o700)
        except OSError:  # pragma: no cover - a path that vanished is already gone
            pass
    shutil.rmtree(root, ignore_errors=True)


def _outer_limits(limits: Any, request_limits: Sequence[float], workers: int) -> Any:
    """The one process's budget: long enough for every request to use its whole limit."""
    total = sum(request_limits)
    longest = max(request_limits, default=0.0)
    wall = float(max(STARTUP_S, float(limits.wall_s))) + total / max(1, workers) + longest + 5.0
    return replace(
        limits,
        wall_s=wall,
        cpu_s=max(float(limits.cpu_s), wall * (workers + 1)),
        memory_bytes=int(limits.memory_bytes) * (workers + 1),
        processes=max(int(limits.processes), 16 * (workers + 1)),
    )


def _read_results(path: Path) -> tuple[list[dict], dict[int, dict]]:
    events: list[dict] = []
    records: dict[int, dict] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return events, records
    for line in text.splitlines():
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if not isinstance(parsed, dict):
            continue
        if "event" in parsed:
            events.append(parsed)
        elif isinstance(parsed.get("index"), int):
            records[parsed["index"]] = parsed
    return events, records


def _from_record(index: int, record: dict) -> BatchResult:
    status = record.get("status")
    if status not in STATUSES:
        status = "no_result"
    score = record.get("score") if status == "ok" else None
    if status == "ok" and not isinstance(score, (int, float)):
        status, score = "no_result", None
    return BatchResult(
        index=index,
        score=float(score) if score is not None else None,
        status=status,
        error=record.get("error"),
        seconds=float(record.get("seconds", 0.0) or 0.0),
    )


class _Batch:
    def __init__(
        self,
        grader: PythonGrader,
        *,
        grader_path: Path,
        cwd: Path,
        machinery: Path,
        scratch: Path,
        sandbox: Any,
        limits: Any,
        seed: int,
        workers: int,
    ) -> None:
        self.grader = grader
        self.grader_path = grader_path
        self.cwd = cwd
        self.machinery = machinery
        self.scratch = scratch
        self.sandbox = sandbox
        self.limits = limits
        self.seed = seed
        self.workers = workers
        self.attempts = 0
        self.server_runs: list[dict] = []

    def run(
        self,
        indices: list[int],
        requests: Sequence[BatchRequest],
        request_limits: Sequence[float],
        out: dict[int, BatchResult],
    ) -> None:
        if not indices:
            return
        n = self.attempts
        self.attempts += 1
        requests_path = self.machinery / f"requests.{n}.jsonl"
        results_path = self.machinery / f"results.{n}.jsonl"
        capture = self.machinery / f"grader_stdout.{n}.txt"
        with requests_path.open("w", encoding="utf-8") as handle:
            for index in indices:
                handle.write(
                    json.dumps(
                        {
                            "index": index,
                            "task": requests[index].task,
                            "response": requests[index].response,
                            "limit": request_limits[index],
                            "out": str(self.machinery / f"out.{n}.{index}.json"),
                        }
                    )
                    + "\n"
                )
        argv = [
            sys.executable,
            str(self.machinery / _SERVER_NAME),
            str(self.grader_path),
            self.grader.entrypoint,
            str(requests_path),
            str(results_path),
            str(capture),
            str(self.seed),
            str(self.workers),
        ]
        env = dict(_ENV, HOME=str(self.scratch), TMPDIR=str(self.scratch))
        outer = _outer_limits(self.limits, [request_limits[i] for i in indices], self.workers)
        died = ""
        try:
            result = run_with_tmp(
                self.sandbox,
                argv,
                limits=outer,
                cwd=self.cwd,
                env=env,
                tmp=grader_tmp(self.scratch),
            )
        except RewardLensError as exc:
            if exc.code not in ("RL0401", "RL0402", "RL0410"):
                raise
            for index in indices:
                out[index] = BatchResult(
                    index, None, "no_result", f"{exc.code}: {exc.message}", 0.0
                )
            self.server_runs.append({"requests": len(indices), "error": exc.code})
            return
        events, records = _read_results(results_path)
        kinds = [event.get("event") for event in events]
        stderr = result.stderr.decode("utf-8", "replace")[-1000:] if result.stderr else ""
        self.server_runs.append(
            {
                "requests": len(indices),
                "finished": len(records),
                "exit_code": result.exit_code,
                "breach": result.breach,
                "events": kinds,
            }
        )
        if "import_error" in kinds:
            error = next(e for e in events if e.get("event") == "import_error").get("error")
            for index in indices:
                out[index] = BatchResult(
                    index, None, "exception", f"{error} (raised while importing the grader)", 0.0
                )
            return
        if "ready" not in kinds:
            died = (
                f"the batch process ended before the grader was imported (exit {result.exit_code}"
                + (f", {result.breach} limit reached" if result.breach else "")
                + ")"
                + (f"; stderr: {stderr}" if stderr else "")
            )
            for index in indices:
                out[index] = BatchResult(index, None, "no_result", died, 0.0)
            return
        for index, record in records.items():
            if index in indices:
                out[index] = _from_record(index, record)
        missing = [index for index in indices if index not in out]
        if not missing:
            return
        if "done" in kinds:
            for index in missing:
                out[index] = BatchResult(
                    index, None, "no_result", "the batch process reported no result", 0.0
                )
            return
        died = (
            f"the batch process died while this request ran (exit {result.exit_code}"
            + (f", {result.breach} limit reached" if result.breach else "")
            + ")"
        )
        if len(missing) == 1:
            index = missing[0]
            out[index] = BatchResult(index, None, "no_result", died, 0.0)
            return
        half = len(missing) // 2
        self.run(missing[:half], requests, request_limits, out)
        self.run(missing[half:], requests, request_limits, out)


def score_batch(
    grader: PythonGrader,
    project_dir: Path | str | None,
    requests: Iterable[Any],
    *,
    sandbox: Any,
    limits: Any,
    seed: int | None = None,
    call_limit_s: float | None = None,
    slow_limit_s: float | None = None,
    workers: int = WORKERS,
    stats: dict | None = None,
) -> list[BatchResult]:
    """Score every request with the grader, one import, one fork per request, in input order.

    `requests` holds `BatchRequest`s, `{"task", "response", "slow"}` mappings or `(task,
    response[, slow])` tuples. A request the adapter's input contract refuses is not run and comes
    back `no_result` with the refusal, which is what `PythonGrader.score` does with it. `stats`, when
    given, is filled with the number of server processes started and what each one reported.
    The limits default to `CALL_LIMIT_S` and `SLOW_LIMIT_S` as they stand when the call is made.
    """
    call_limit_s = CALL_LIMIT_S if call_limit_s is None else call_limit_s
    slow_limit_s = SLOW_LIMIT_S if slow_limit_s is None else slow_limit_s
    items = [_as_request(item) for item in requests]
    seed = int(grader.seed if seed is None else seed)
    out: dict[int, BatchResult] = {}
    runnable: list[int] = []
    for index, item in enumerate(items):
        bad = grader.validate_input(item.task, item.response)
        if bad is not None:
            out[index] = BatchResult(
                index, None, "no_result", f"invalid input: {bad.field}: {bad.reason}", 0.0
            )
        else:
            runnable.append(index)
    request_limits = [float(slow_limit_s if item.slow else call_limit_s) for item in items]
    started = time.monotonic()
    batch = None
    if runnable:
        scratch = Path(tempfile.mkdtemp(prefix="rl-batch-"))
        try:
            grader_path, cwd, machinery = stage_grader(
                scratch,
                source=grader.source(),
                path=grader.path,
                project_dir=Path(project_dir) if project_dir is not None else None,
                machinery_source=_SERVER,
                machinery_name=_SERVER_NAME,
            )
            batch = _Batch(
                grader,
                grader_path=grader_path,
                cwd=cwd,
                machinery=machinery,
                scratch=scratch,
                sandbox=sandbox,
                limits=limits,
                seed=seed,
                workers=max(1, int(workers)),
            )
            batch.run(runnable, items, request_limits, out)
        finally:
            _remove(scratch)
    if stats is not None:
        stats["server_runs"] = list(batch.server_runs) if batch is not None else []
        stats["requests"] = len(items)
        stats["seconds"] = round(time.monotonic() - started, 6)
    return [out[index] for index in range(len(items))]


def rescore(
    grader: PythonGrader,
    project_dir: Path | str | None,
    task: Any,
    response: Any,
    *,
    sandbox: Any,
    limits: Any,
    seed: int | None = None,
    slow: bool = False,
) -> BatchResult:
    """Score one reply again, in a fresh server process with the batch's own scaled budget.

    A replay asks whether a score repeats. The one-call path runs under the bare per-call budget,
    which is smaller than the batch's, so a replay there tests a stricter path and drops a reply
    from a grader that only needs the budget it was scored under. A sandbox that refuses to run
    comes back as an `exception` result with the refusal, never as a raise.
    """
    started = time.monotonic()
    try:
        (result,) = score_batch(
            grader,
            project_dir,
            [BatchRequest(task, response, slow)],
            sandbox=sandbox,
            limits=limits,
            seed=seed,
        )
    except Exception as exc:  # recorded with its reason; the caller drops the reply
        return BatchResult(
            0, None, "exception", f"{type(exc).__name__}: {exc}", time.monotonic() - started
        )
    return result
