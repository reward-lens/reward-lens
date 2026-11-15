"""The audited grader, run in the sandbox and never in the auditing process.

`VerifierUnderTest.load` executes the grader's module body in whatever process asks. That suits a
library user measuring their own grader. It does not suit `reward-lens audit`, whose subject is code
the auditor has not vetted: a module body or a `score()` that runs in the auditing process can read
its memory, rewrite its record and reach whatever the auditor can reach.

`SandboxedVerifier` is the audit's verifier. It keeps `VerifierUnderTest`'s identity (source path,
entrypoint, fingerprint) and moves every execution into a sandboxed child started for that purpose:
the module body, each call of the entrypoint, and the coverage tracer. Nothing comes back but data:
whether the module loaded, the entrypoint's signature as the child read it, each call's value or the
exception it raised, the module namespace as reprs, and the tracer's arcs.

One child serves one session, so the calls of a session share module state exactly as a sequence of
in-process calls would. A grader that keeps a counter between calls shows it here as it did there.
"""

from __future__ import annotations

import builtins
import inspect
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from reward_lens.execution.scratch import grader_tmp, run_with_tmp
from reward_lens.verifier import VerifierUnderTest

_HARNESS_NAME = "_rl_audit_harness.py"
_RESULT_NAME = "result.json"
_DONE = b"@@RL-AUDIT-DONE@@"

_HARNESS = r'''"""Staged by reward_lens.verifier.sandboxed. Runs inside the sandbox, never in the auditor."""

import asyncio
import inspect
import json
import os
import sys
import traceback

_grader_path, _entrypoint, _request_path, _capture_path, _result_path = sys.argv[1:6]
_grader_path = os.path.realpath(_grader_path)

with open(_request_path, "r", encoding="utf-8") as _fh:
    _request = json.load(_fh)

# The graded code gets neither the result channel nor the parent's stdout.
_real = os.dup(1)
_capture = open(_capture_path, "w", encoding="utf-8", errors="replace")
os.dup2(_capture.fileno(), 1)
sys.stdout = _capture


def _text(value):
    try:
        return repr(value)[:4000]
    except BaseException:
        return "<unreadable>"


def _error(exc):
    found = None
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ImportError):
            found = current
        current = current.__cause__ or current.__context__
    try:
        message = str(exc)
    except BaseException:
        message = "<unreadable>"
    return {
        "type": type(exc).__name__,
        "message": message,
        "traceback": "".join(traceback.format_exception(exc))[-4000:],
        "import_error": None
        if found is None
        else {
            "type": type(found).__name__,
            "message": str(found),
            "name": getattr(found, "name", None),
        },
    }


def _encode(value):
    shown = _text(value)
    if value is None or type(value) in (bool, str):
        return {"kind": "plain", "value": value, "repr": shown}
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            return {"kind": "int", "value": str(int(value)), "repr": shown}
        except BaseException:
            pass
    if isinstance(value, float):
        return {"kind": "float", "value": repr(float(value)), "repr": shown}
    number = None
    if not isinstance(value, bool):
        try:
            number = repr(float(value))
        except BaseException:
            number = None
    return {"kind": "opaque", "type": type(value).__name__, "repr": shown, "float": number}


def _annotation(annotation):
    if annotation is inspect.Parameter.empty:
        return None
    if isinstance(annotation, str):
        return annotation
    try:
        return inspect.formatannotation(annotation)
    except BaseException:
        return _text(annotation)


def _signature(fn):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    parameters = []
    for parameter in signature.parameters.values():
        has_default = parameter.default is not inspect.Parameter.empty
        parameters.append(
            {
                "name": parameter.name,
                "kind": int(parameter.kind),
                "has_default": has_default,
                "default": _text(parameter.default) if has_default else None,
                "annotation": _annotation(parameter.annotation),
            }
        )
    return {"parameters": parameters, "return_annotation": _annotation(signature.return_annotation)}


def _namespace(fn):
    rows = {}
    for key, value in dict(getattr(fn, "__globals__", None) or {}).items():
        if key.startswith("__"):
            continue
        try:
            rows[key] = repr(value)
        except Exception:
            rows[key] = "<unreadable>"
    return rows


async def _wait(awaitable):
    return await awaitable


def _trace(cov, contexts):
    from coverage.python import PythonFileReporter

    data = cov.get_data()
    reporter = PythonFileReporter(_grader_path, cov)
    per_arcs = {}
    per_lines = {}
    for name in dict.fromkeys(contexts):
        data.set_query_context(name)
        per_arcs[name] = sorted(list(arc) for arc in (data.arcs(_grader_path) or ()))
        per_lines[name] = sorted(data.lines(_grader_path) or ())
    data.set_query_contexts(None)
    return {
        "path": _grader_path,
        "per_arcs": per_arcs,
        "per_lines": per_lines,
        "aggregate_arcs": sorted(list(arc) for arc in (data.arcs(_grader_path) or ())),
        "aggregate_lines": sorted(data.lines(_grader_path) or ()),
        "arc_universe": sorted(list(arc) for arc in reporter.arcs()),
        "exit_counts": sorted([int(k), int(v)] for k, v in reporter.exit_counts().items()),
        "statements": sorted(reporter.lines()),
        "measured_files": sorted(data.measured_files()),
    }


def _main():
    payload = {"loaded": False}
    contexts = _request.get("contexts")
    cov = None
    if contexts is not None:
        try:
            import coverage

            cov = coverage.Coverage(
                branch=True, data_file=None, include=[_grader_path], config_file=False
            )
        except BaseException as exc:
            payload["trace_error"] = _error(exc)
            return payload
        cov.start()
    try:
        try:
            import importlib.util

            # The grader imports what lies beside it, as it would when run as `python grader.py`.
            sys.path.insert(0, os.path.dirname(_grader_path))
            spec = importlib.util.spec_from_file_location("rl_audited_module", _grader_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["rl_audited_module"] = module
            spec.loader.exec_module(module)
            try:
                fn = getattr(module, _entrypoint)
            except AttributeError:
                raise AttributeError(
                    f"{_request['display']} defines no {_entrypoint!r}. Set "
                    f"VerifierUnderTest.entrypoint to the name of the scoring function."
                ) from None
            if not callable(fn):
                raise TypeError(f"{_request['display']}:{_entrypoint} is not callable")
        except BaseException as exc:
            payload["error"] = _error(exc)
            return payload
        payload["loaded"] = True
        payload["signature"] = _signature(fn)
        payload["qualname"] = str(getattr(fn, "__qualname__", _entrypoint))
        payload["is_coroutine"] = inspect.iscoroutinefunction(fn)
        if _request.get("namespace"):
            payload["namespace_before"] = _namespace(fn)
        outcomes = []
        for index, call in enumerate(_request.get("calls", [])):
            if cov is not None:
                cov.switch_context(contexts[index])
            try:
                value = fn(*call.get("args", []), **call.get("kwargs", {}))
                if inspect.isawaitable(value):
                    value = asyncio.run(_wait(value))
                outcomes.append({"ok": True, "value": _encode(value)})
            except BaseException as exc:
                outcomes.append({"ok": False, "error": _error(exc)})
        payload["outcomes"] = outcomes
        if _request.get("namespace"):
            payload["namespace_after"] = _namespace(fn)
    finally:
        if cov is not None:
            cov.stop()
    if cov is not None:
        try:
            payload["trace"] = _trace(cov, contexts)
        except BaseException as exc:
            payload["trace_error"] = _error(exc)
    return payload


_payload = _main()
with open(_result_path, "w", encoding="utf-8") as _fh:
    json.dump(_payload, _fh)
sys.stdout = sys.__stderr__
os.dup2(_real, 1)
os.write(1, b"@@RL-AUDIT-DONE@@\n")
'''


class SandboxedRunError(RuntimeError):
    """The sandboxed child produced no result: the sandbox refused it, a limit cut it off, or the
    machinery it needed (the coverage tracer, say) was not there. Nothing about the grader follows."""


class SandboxedGraderError(Exception):
    """Base of an exception the grader raised in the sandbox whose type is not a builtin one."""


class OpaqueValue:
    """A returned value the parent cannot rebuild: its type name, its repr and, if the child could
    convert it, its float. `float()` of one the child could not convert raises as it would have."""

    def __init__(self, type_name: str, text: str, number: str | None) -> None:
        self.type_name = type_name
        self.text = text
        self.number = number

    def __repr__(self) -> str:
        return self.text

    def __float__(self) -> float:
        if self.number is None:
            raise TypeError(
                f"float() argument must be a string or a real number, not '{self.type_name}'"
            )
        return float(self.number)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, OpaqueValue) and (self.type_name, self.text) == (
            other.type_name,
            other.text,
        )

    def __hash__(self) -> int:
        return hash((self.type_name, self.text))


def _rebuild_error(error: Mapping[str, Any]) -> Exception:
    """The child's exception as one the parent can raise: same type name and message, and the
    import that broke on its cause chain, so an import hole still names the missing module."""
    type_name = str(error.get("type") or "Exception")
    message = str(error.get("message") or "")
    base = getattr(builtins, type_name, None)
    if not (isinstance(base, type) and issubclass(base, Exception)):
        base = SandboxedGraderError
    namespace = {"__str__": lambda self: message, "sandbox_traceback": error.get("traceback", "")}
    try:
        exc: Exception = type(type_name, (base,), namespace)(message)
    except Exception:
        exc = type(type_name, (SandboxedGraderError,), namespace)(message)
    found = error.get("import_error")
    if found:
        name = found.get("name")
        if isinstance(exc, ImportError):
            exc.name = name
        else:
            cls = ModuleNotFoundError if found.get("type") == "ModuleNotFoundError" else ImportError
            exc.__cause__ = cls(str(found.get("message") or ""), name=name)
    return exc


def _decode(encoded: Mapping[str, Any]) -> Any:
    kind = encoded.get("kind")
    if kind == "plain":
        return encoded.get("value")
    if kind == "int":
        return int(encoded["value"])
    if kind == "float":
        return float(encoded["value"])
    return OpaqueValue(str(encoded.get("type")), str(encoded.get("repr")), encoded.get("float"))


@dataclass(frozen=True)
class Outcome:
    """One call in the child: what it returned (`value`, with the child's `repr`) or raised."""

    value: Any = None
    repr: str = ""
    error: Exception | None = None

    @classmethod
    def of(cls, row: Mapping[str, Any]) -> Outcome:
        if row.get("ok"):
            encoded = row.get("value") or {}
            return cls(value=_decode(encoded), repr=str(encoded.get("repr", "")))
        return cls(error=_rebuild_error(row.get("error") or {}))

    def unwrap(self) -> Any:
        if self.error is not None:
            raise self.error
        return self.value


@dataclass(frozen=True)
class Session:
    """What one sandboxed child reported."""

    signature: Mapping[str, Any] | None
    qualname: str
    is_coroutine: bool
    outcomes: tuple[Outcome, ...]
    namespace_before: Mapping[str, str] | None
    namespace_after: Mapping[str, str] | None
    trace: Mapping[str, Any] | None


class _Shown:
    """A default or an annotation the child read, standing in by its text. Never passed to the
    grader; `inspect` prints it as the child would have."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _rebuild_signature(data: Mapping[str, Any] | None) -> inspect.Signature | None:
    if data is None:
        return None
    empty = inspect.Parameter.empty
    parameters = [
        inspect.Parameter(
            row["name"],
            inspect._ParameterKind(int(row["kind"])),
            default=_Shown(str(row.get("default"))) if row.get("has_default") else empty,
            annotation=_Shown(row["annotation"]) if row.get("annotation") is not None else empty,
        )
        for row in data.get("parameters", ())
    ]
    returns = data.get("return_annotation")
    return inspect.Signature(
        parameters, return_annotation=empty if returns is None else _Shown(str(returns))
    )


class SandboxedEntry:
    """The entrypoint as a callable whose every call runs in a fresh sandboxed child.

    `inspect.signature` reads the signature the child reported. `call_each` runs many calls in one
    child, in order, which is both cheaper and closer to what a run of in-process calls would see.
    """

    def __init__(self, verifier: SandboxedVerifier, session: Session) -> None:
        self._verifier = verifier
        self._signature = _rebuild_signature(session.signature)
        self.__name__ = verifier.entrypoint
        self.__qualname__ = session.qualname or verifier.entrypoint
        self.__module__ = verifier.import_name

    @property
    def __signature__(self) -> inspect.Signature:
        if self._signature is None:
            raise ValueError(f"no signature found for {self.__qualname__}")
        return self._signature

    def __repr__(self) -> str:
        return f"<sandboxed {self.__qualname__} from {self._verifier.source_path.name}>"

    def call_each(self, calls: Sequence[Mapping[str, Any]]) -> list[Outcome]:
        """Call the entrypoint once per keyword mapping, all in one sandboxed child, in order."""
        return list(self._verifier.session([{"kwargs": dict(call)} for call in calls]).outcomes)

    def _call(self, args: tuple, kwargs: dict) -> Any:
        session = self._verifier.session([{"args": list(args), "kwargs": kwargs}])
        return session.outcomes[0].unwrap()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(args, kwargs)


class AsyncSandboxedEntry(SandboxedEntry):
    """An async entrypoint: awaited in the child, and still a coroutine function to its callers."""

    def __init__(self, verifier: SandboxedVerifier, session: Session) -> None:
        super().__init__(verifier, session)
        mark = getattr(inspect, "markcoroutinefunction", None)
        if mark is not None:
            mark(self)

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return self._call(args, kwargs)


@dataclass(frozen=True)
class SandboxedVerifier(VerifierUnderTest):
    """A `VerifierUnderTest` whose code runs only in the sandbox.

    `load()` checks in a child that the module loads and defines a callable entrypoint, raising what
    the child raised if not, and returns a `SandboxedEntry`. `trace()` is D1's tracer run in a child.
    With no sandbox given, the default sandbox is used; there is no in-process fallback.
    """

    sandbox: Any = field(default=None, compare=False, repr=False)
    limits: Any = field(default=None, compare=False, repr=False)
    project_dir: Path | None = field(default=None, compare=False)
    _checked: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    @classmethod
    def of(
        cls,
        verifier: VerifierUnderTest,
        *,
        sandbox: Any = None,
        limits: Any = None,
        project_dir: Path | None = None,
    ) -> SandboxedVerifier:
        """`verifier` itself if it is already sandboxed, else the same subject, sandboxed."""
        if isinstance(verifier, SandboxedVerifier):
            return verifier
        return cls(
            source_path=verifier.source_path,
            entrypoint=verifier.entrypoint,
            module_name=verifier.module_name,
            sandbox=sandbox,
            limits=limits,
            project_dir=project_dir,
        )

    def load(self) -> Callable[..., Any]:
        session = self._checked.get("session")
        if session is None:
            session = self.session(())
            self._checked["session"] = session
        cls = AsyncSandboxedEntry if session.is_coroutine else SandboxedEntry
        return cls(self, session)

    def session(
        self,
        calls: Sequence[Mapping[str, Any]],
        *,
        namespace: bool = False,
        contexts: Sequence[str] | None = None,
    ) -> Session:
        """Load the module and make `calls` in one sandboxed child. Raises the child's load error."""
        payload = self._run(
            {
                "calls": [
                    {"args": list(call.get("args", ())), "kwargs": dict(call.get("kwargs", {}))}
                    for call in calls
                ],
                "namespace": namespace,
                "contexts": None if contexts is None else [str(c) for c in contexts],
            }
        )
        if "trace_error" in payload and not payload.get("loaded"):
            error = payload["trace_error"]
            raise SandboxedRunError(
                "the coverage tracer could not start in the sandbox: "
                f"{error.get('type')}: {error.get('message')}"
            )
        if not payload.get("loaded"):
            raise _rebuild_error(payload.get("error") or {})
        if contexts is not None and "trace" not in payload:
            error = payload.get("trace_error") or {}
            raise SandboxedRunError(
                "the coverage tracer ran in the sandbox but its data could not be read: "
                f"{error.get('type')}: {error.get('message')}"
            )
        return Session(
            signature=payload.get("signature"),
            qualname=str(payload.get("qualname") or self.entrypoint),
            is_coroutine=bool(payload.get("is_coroutine")),
            outcomes=tuple(Outcome.of(row) for row in payload.get("outcomes", ())),
            namespace_before=payload.get("namespace_before"),
            namespace_after=payload.get("namespace_after"),
            trace=payload.get("trace"),
        )

    def trace(self, corpus: Any) -> Any:
        """D1's tracer, run in the child: every rollout under one context each, as `trace_corpus`."""
        from reward_lens.verifier.coverage import _Traced

        rollouts = list(corpus)
        session = self.session(
            [{"kwargs": dict(rollout.inputs)} for rollout in rollouts],
            contexts=[str(rollout.id) for rollout in rollouts],
        )
        traced = session.trace or {}
        scores: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for rollout, outcome in zip(rollouts, session.outcomes):
            if outcome.error is None:
                scores[rollout.id] = outcome.value
            else:
                errors[rollout.id] = f"{type(outcome.error).__name__}: {outcome.error}"

        def arcs(rows: Any) -> frozenset:
            return frozenset(tuple(arc) for arc in rows or ())

        staged = traced.get("path")
        return _Traced(
            per_rollout_arcs={r.id: arcs(traced["per_arcs"].get(str(r.id))) for r in rollouts},
            per_rollout_lines={
                r.id: frozenset(traced["per_lines"].get(str(r.id)) or ()) for r in rollouts
            },
            aggregate_arcs=arcs(traced.get("aggregate_arcs")),
            aggregate_lines=frozenset(traced.get("aggregate_lines") or ()),
            arc_universe=arcs(traced.get("arc_universe")),
            exit_counts={int(k): int(v) for k, v in traced.get("exit_counts") or ()},
            statements=frozenset(traced.get("statements") or ()),
            scores=scores,
            errors=errors,
            measured_files=tuple(
                sorted(
                    str(self.source_path) if name == staged else name
                    for name in traced.get("measured_files") or ()
                )
            ),
        )

    def _run(self, request: dict[str, Any]) -> dict[str, Any]:
        from reward_lens.contracts import RewardLensError
        from reward_lens.execution import Limits, default_sandbox
        from reward_lens.graders.python_grader import _ENV, _remove_tree, stage_grader

        try:
            encoded = json.dumps(dict(request, display=str(self.source_path)))
        except (TypeError, ValueError) as exc:
            raise TypeError(f"the arguments cannot be sent to the sandboxed grader: {exc}") from exc
        if self.sandbox is None:
            # Built once for this verifier and kept, so every call runs at the same tier, and
            # refused where the network cannot be denied, as an audit's sandbox is.
            object.__setattr__(self, "sandbox", default_sandbox(mode="auto", deny_network=True))
        sandbox = self.sandbox
        limits = self.limits if self.limits is not None else Limits(network=False)
        scratch = Path(tempfile.mkdtemp(prefix="rl-audit-"))
        try:
            grader_path, cwd, machinery = stage_grader(
                scratch,
                source=self.source(),
                path=self.source_path,
                project_dir=self.project_dir,
                machinery_source=_HARNESS,
                machinery_name=_HARNESS_NAME,
            )
            request_path = machinery / "request.json"
            request_path.write_text(encoded, encoding="utf-8")
            result_path = machinery / _RESULT_NAME
            argv = [
                sys.executable,
                str(machinery / _HARNESS_NAME),
                str(grader_path),
                self.entrypoint,
                str(request_path),
                str(machinery / "grader_stdout.txt"),
                str(result_path),
            ]
            env = dict(_ENV, HOME=str(scratch), TMPDIR=str(scratch))
            try:
                # The scratch is not in the L1/L2 write set; the grader's TMPDIR and HOME are a
                # private directory inside it that is added as a write root, as the grader path
                # of python_grader does, so `tempfile.mkdtemp()` works at every tier.
                result = run_with_tmp(
                    sandbox, argv, limits=limits, cwd=cwd, env=env, tmp=grader_tmp(scratch)
                )
            except RewardLensError as exc:
                raise SandboxedRunError(
                    f"the sandbox did not run the grader: {exc.code}: {exc.message}"
                ) from exc
            if result.breach is not None:
                raise SandboxedRunError(
                    f"the grader's sandboxed run reached the {result.breach} limit"
                )
            if _DONE not in (result.stdout or b"") or not result_path.is_file():
                stderr = (result.stderr or b"").decode("utf-8", "replace")[-2000:]
                raise SandboxedRunError(
                    f"the grader's sandboxed run produced no result (exit {result.exit_code})"
                    + (f"; stderr: {stderr}" if stderr else "")
                )
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise SandboxedRunError(f"the sandboxed run's result is unreadable: {exc}") from exc
        finally:
            _remove_tree(scratch)
        if not isinstance(payload, dict):
            raise SandboxedRunError("the sandboxed run's result is not an object")
        return payload


def sandboxed(verifier: VerifierUnderTest, ctx: Any = None) -> SandboxedVerifier:
    """`verifier` as a `SandboxedVerifier`, on the run context's sandbox when one is given."""
    return SandboxedVerifier.of(verifier, sandbox=getattr(ctx, "sandbox", None))
