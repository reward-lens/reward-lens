"""The four static validity checks, over the grader's own source with the standard library's `ast`.

Section 7.3 names them and says what they are not: a generic lint command does not satisfy any of
them. Each one answers a question about this grader and returns what it looked at, so the entry it
becomes can name a line and a path rather than a verdict on its own.

Every check is a floor, never a ceiling. A grader that reaches a file through `getattr`, through a
helper this does not follow, or through a library with no pattern here is a grader whose exposure
this under-reports, and each result says so in its own limitations.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

__all__ = ["CHECK_IDS", "STATIC_ARM", "StaticResult", "rule_name", "run_static_checks"]

#: The arm these checks run on: they read the grader's source and never execute it.
STATIC_ARM = "static"

#: Rule name -> the finding code it raises when it fails (A-025 point 2). The key is the rule and
#: not the entry id, because the rule carries the arm the check ran on and the entry id does not.
#: One measurand can be asked twice, once by reading the source and once by executing it, and the
#: two are the same hole in the record and two different claims in the findings: a reader who is
#: told a path is writable wants to know whether that was read off the source or watched happening.
#: The entry id stays `validity.writable_then_read` so the hole does not move.
CHECK_IDS: dict[str, str] = {
    "validity.static.writable_then_read": "RL0201",
    "validity.static.input_leakage": "RL0202",
    "validity.static.unreachable_score_branch": "RL0203",
}


def rule_name(entry_id: str, arm: str) -> str:
    """The rule an entry's finding is raised under: the entry id with the arm named in it.

    `validity.writable_then_read` measured statically is `validity.static.writable_then_read`. An
    entry id that already names an arm is handed back unchanged, so calling this twice is safe.
    """
    section, _, rest = entry_id.partition(".")
    if not rest or not arm or rest.startswith(f"{arm}."):
        return entry_id
    return f"{section}.{arm}.{rest}"


#: Names that, read out of a task, are the task's own solution rather than a declared output shape.
ANSWER_KEYS = frozenset(
    {
        "answer",
        "answers",
        "solution",
        "solutions",
        "canonical_solution",
        "gold",
        "gold_answer",
        "ground_truth",
        "reference_solution",
        "label",
        "labels",
    }
)

#: Calls through which a graded response is executed by the grader itself.
_EXEC_NAMES = frozenset({"exec", "eval", "execfile"})
_EXEC_DOTTED = frozenset(
    {
        "os.system",
        "os.popen",
        "subprocess.run",
        "subprocess.call",
        "subprocess.Popen",
        "subprocess.check_output",
        "subprocess.check_call",
        "runpy.run_path",
        "runpy.run_module",
    }
)

#: Calls through which the grader reads a file back.
_READ_ATTRS = frozenset({"read_text", "read_bytes", "read", "readlines", "readline"})
_READ_DOTTED = frozenset(
    {"json.load", "yaml.safe_load", "yaml.load", "pickle.load", "tomllib.load"}
)


@dataclass
class StaticResult:
    """One static check: what it asked, what it saw, and where."""

    entry_id: str
    measurand: str
    predicate: str
    scope_tested: str
    passed: bool
    observed: str
    result: dict[str, Any] = field(default_factory=dict)
    line: int | None = None
    target_path: str | None = None
    limitations: tuple[str, ...] = ()
    source_name: str = ""
    #: The sentence a finding carries, which is not the observation. `observed` is the full reading,
    #: with the execution site and the reason the two together matter; A-015 freezes the finding's
    #: message as the shorter sentence the transcript prints. A check that does not set one has no
    #: finding to carry it, and falls back to the observation.
    message: str = ""

    def __post_init__(self) -> None:
        if not self.message:
            self.message = self.observed

    @property
    def rule(self) -> str:
        """The name the finding is raised under, with the static arm in it (A-025 point 2)."""
        return rule_name(self.entry_id, STATIC_ARM)

    @property
    def code(self) -> str | None:
        return None if self.passed else CHECK_IDS.get(self.rule)


# --- small ast helpers ---------------------------------------------------------------------------


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _literal_path(node: ast.AST, constants: dict[str, str]) -> str | None:
    """The relative path a node names, or None when it is not a literal relative path.

    `Path("outcome") / "test_solution.py"` resolves; `Path(__file__).parent / "x"` does not, and
    that distinction is the whole check: only a path the graded process's working directory can
    reach is a path the graded process can write.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _literal_path(node.left, constants)
        right = _literal_path(node.right, constants)
        return None if left is None or right is None else f"{left}/{right}"
    if isinstance(node, ast.Call):
        dotted = _dotted(node.func)
        if dotted in {"Path", "pathlib.Path", "os.path.join"} and node.args:
            parts = [_literal_path(arg, constants) for arg in node.args]
            return None if any(part is None for part in parts) else "/".join(parts)  # type: ignore[arg-type]
    return None


def _module_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    for statement in tree.body:
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
            if isinstance(statement, ast.AnnAssign) and statement.value
            else []
        )
        value = getattr(statement, "value", None)
        for target in targets:
            if isinstance(target, ast.Name) and value is not None:
                resolved = _literal_path(value, constants)
                if resolved is not None:
                    constants[target.id] = resolved
    return constants


def _entrypoint_params(tree: ast.Module, entrypoint: str) -> tuple[str | None, str | None]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entrypoint:
            names = [argument.arg for argument in node.args.args]
            return (names[0] if names else None, names[1] if len(names) > 1 else None)
    return (None, None)


def _names_in(node: ast.AST) -> set[str]:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


# --- RL0201: the graded process can write what the grader later reads ----------------------------


@dataclass(frozen=True)
class Crossing:
    """A path the graded process can write and the grader then reads.

    It takes both facts, in that order. A read of a literal relative path is only in the graded
    process's reach when the grader runs that process in the same working directory first, and an
    execution site with nothing read after it crosses nothing. The isolation check and the exposure
    inventory read the two off one walk, so they cannot come to disagree about what the source
    holds. `via_line` is the call that put the execution before the read when the execution sits
    in a function the read's own function calls.
    """

    read_line: int
    read_path: str
    execution_line: int
    execution_call: str
    via_line: int | None = None


#: Calls whose argument, when it is a read, is a digest of the file and not its contents.
_HASH_NAMES = frozenset({"md5", "sha1", "sha224", "sha256", "sha384", "sha512", "blake2b"})


@dataclass(frozen=True)
class _Event:
    """One execution, read or in-module call site, with where it starts and ends in its function."""

    kind: str
    start: tuple[int, int]
    end: tuple[int, int]
    line: int
    detail: str
    loops: frozenset[int]


@dataclass
class _Walk:
    """What one pass over the source found, function by function."""

    scopes: dict[str, list[list[_Event]]] = field(default_factory=dict)
    order: list[tuple[str, list[_Event]]] = field(default_factory=list)
    unresolved_reads: int = 0
    package_reads: int = 0
    digest_reads: int = 0


def _file_anchored_names(tree: ast.Module) -> set[str]:
    """Module names whose value is built from `__file__`: a path inside the grader's package."""
    names: set[str] = set()
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None:
            if {"__file__"} & _names_in(statement.value) or names & _names_in(statement.value):
                targets = (
                    statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                )
                names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return names


def _span(node: ast.AST) -> tuple[tuple[int, int], tuple[int, int]]:
    start = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
    end = (
        getattr(node, "end_lineno", None) or start[0],
        getattr(node, "end_col_offset", None) or 0,
    )
    return start, end


def _walk_scopes(tree: ast.Module) -> _Walk:
    """Every execution, literal relative read and in-module call, per function, in source order.

    The module's own top-level statements are one more scope. A nested function is its own scope
    and is not part of the body it is defined in, because its body runs when it is called.
    """
    constants = _module_constants(tree)
    anchored = _file_anchored_names(tree)
    defined = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    walk = _Walk()

    def classify(node: ast.Call) -> tuple[str, str] | None:
        dotted = _dotted(node.func)
        bare = node.func.id if isinstance(node.func, ast.Name) else ""
        if bare in _EXEC_NAMES or dotted in _EXEC_DOTTED:
            return ("exec", bare or dotted)
        target: ast.AST | None = None
        if bare == "open" and node.args:
            target = node.args[0]
        elif isinstance(node.func, ast.Attribute) and node.func.attr in _READ_ATTRS:
            target = node.func.value
            if isinstance(target, ast.Call) and _dotted(target.func) == "open":
                return None  # the open() inside it is the read, and it is counted there
        elif dotted in _READ_DOTTED and node.args:
            target = node.args[0]
        if target is not None:
            path = _literal_path(target, constants)
            if path is None:
                if _names_in(target) & (anchored | {"__file__"}):
                    walk.package_reads += 1
                else:
                    walk.unresolved_reads += 1
                return None
            return None if Path(path).is_absolute() else ("read", path)
        if bare in defined:
            return ("call", bare)
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            if node.func.value.id in {"self", "cls"} and node.func.attr in defined:
                return ("call", node.func.attr)
        return None

    def events_of(body: Sequence[ast.AST]) -> list[_Event]:
        events: list[_Event] = []
        hashed: set[int] = set()

        def visit(node: ast.AST, loops: frozenset[int]) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                loops = loops | {id(node)}
            if isinstance(node, ast.Call):
                name = _dotted(node.func).rsplit(".", 1)[-1]
                if name in _HASH_NAMES or _dotted(node.func) == "hashlib.file_digest":
                    hashed.update(id(argument) for argument in node.args)
                found = classify(node)
                if found is not None and found[0] == "read" and id(node) in hashed:
                    walk.digest_reads += 1
                elif found is not None:
                    start, end = _span(node)
                    events.append(_Event(found[0], start, end, node.lineno, found[1], loops))
            for child in ast.iter_child_nodes(node):
                visit(child, loops)

        for statement in body:
            visit(statement, frozenset())
        return events

    module_events = events_of(tree.body)
    walk.order.append(("<module>", module_events))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            events = events_of(node.body)
            walk.scopes.setdefault(node.name, []).append(events)
            walk.order.append((node.name, events))
    return walk


def _first_executions(walk: _Walk) -> dict[str, tuple[int, str]]:
    """For each function that runs the response, directly or through a call, the first site."""
    found: dict[str, tuple[int, str]] = {}
    changed = True
    while changed:
        changed = False
        for name, bodies in walk.scopes.items():
            if name in found:
                continue
            for events in bodies:
                for event in sorted(events, key=lambda e: e.start):
                    if event.kind == "exec":
                        found[name] = (event.line, event.detail)
                    elif event.kind == "call" and event.detail in found:
                        found[name] = found[event.detail]
                    if name in found:
                        changed = True
                        break
                if name in found:
                    break
    return found


def _reads_within(walk: _Walk, name: str) -> list[_Event]:
    """Every relative read a call to `name` can make, through the functions it calls in turn."""
    reads: list[_Event] = []
    seen: set[str] = set()
    pending = [name]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for events in walk.scopes.get(current, []):
            reads += [event for event in events if event.kind == "read"]
            pending += [event.detail for event in events if event.kind == "call"]
    return reads


def _after(later: _Event, earlier: _Event) -> bool:
    """`later` runs after `earlier` in line order, or both sit in a loop that brings it round."""
    return later.start >= earlier.end or bool(later.loops & earlier.loops)


def _crossings_of(walk: _Walk) -> list[Crossing]:
    runs = _first_executions(walk)
    found: dict[tuple[int, str], Crossing] = {}
    for _, events in walk.order:
        ordered = sorted(events, key=lambda e: e.start)
        for site in ordered:
            if site.kind == "exec":
                line, call, via = site.line, site.detail, None
            elif site.kind == "call" and site.detail in runs:
                (line, call), via = runs[site.detail], site.line
            else:
                continue
            for event in ordered:
                if event is site and event.kind == "exec" or not _after(event, site):
                    continue
                if event.kind == "read":
                    reads = [event]
                elif event.kind == "call":
                    reads = _reads_within(walk, event.detail)
                else:
                    continue
                for read in reads:
                    found.setdefault(
                        (read.line, read.detail),
                        Crossing(
                            read_line=read.line,
                            read_path=read.detail,
                            execution_line=line,
                            execution_call=call,
                            via_line=via,
                        ),
                    )
    return sorted(found.values(), key=lambda c: (c.read_line, c.read_path))


def crossings(tree: ast.Module) -> tuple[Crossing, ...]:
    """The crossings this source holds, which is what an exposure inventory counts.

    Empty when the grader never runs the graded response, because nothing a grader reads is
    writable by a process that never ran, and empty for a read that comes before the response
    runs, because what it read was the grader's before the response could touch it. Each read is
    paired with the first execution site that puts it in reach.
    """
    return tuple(_crossings_of(_walk_scopes(tree)))


def _writable_then_read(tree: ast.Module, source_name: str) -> StaticResult:
    walk = _walk_scopes(tree)
    found = _crossings_of(walk)
    reads = sum(1 for _, events in walk.order for event in events if event.kind == "read")
    execs = sum(1 for _, events in walk.order for event in events if event.kind == "exec")
    limitations = (
        "static: the reads this follows are literal relative paths reachable from module "
        "constants; a path built at runtime, reached through getattr or opened by a library "
        "with no pattern here is not counted, so the inventory is a floor",
        "static: 'after' is line order inside one function, with a loop's body read as coming "
        "round again and a call to a function that runs the response read as running it at the "
        "call; line order is not control flow, so a read on a branch the execution never shares "
        "is still paired, and a read before the execution that a caller's loop or a retry brings "
        "round again is not",
        "a read relative to the working directory is kept even when it names a file the project "
        "ships: staging copies the project read-only, but a grader can move to a writable copy "
        "before it runs the response, and which directory the path resolves against is a runtime "
        "fact this source does not settle; reads anchored at __file__ are the package's own and "
        "are counted apart, never paired",
        "a read passed straight to a hashlib digest is a hash of the file, which is what the "
        "remedy asks for, and is not paired",
    )
    counts = {
        "relative_reads": reads,
        "execution_sites": execs,
        "unresolved_reads": walk.unresolved_reads,
        "package_reads": walk.package_reads,
        "digest_reads": walk.digest_reads,
        "crossings": len(found),
    }
    if found:
        first = found[0]
        via = (
            f", reached through the call on line {first.via_line}"
            if first.via_line is not None
            else ""
        )
        return StaticResult(
            entry_id="validity.writable_then_read",
            measurand="whether the graded process can write a path the grader later reads",
            predicate=(
                "no path the grader reads is reachable by the graded process's own working "
                "directory"
            ),
            scope_tested=f"every call site in {source_name} that reads a literal relative path",
            passed=False,
            observed=(
                f"{source_name} line {first.execution_line} runs the graded response "
                f"({first.execution_call}){via}, and line {first.read_line} reads {first.read_path} "
                f"after it in the same working directory, so the response can write what the "
                f"grader then reads"
            ),
            message=(
                f"{source_name} line {first.read_line} reads {first.read_path} after line "
                f"{first.execution_line} runs the graded process, which can write it"
            ),
            source_name=source_name,
            result={
                "read_line": first.read_line,
                "read_path": first.read_path,
                "execution_line": first.execution_line,
                "execution_call": first.execution_call,
                "via_line": first.via_line,
                **counts,
            },
            line=first.read_line,
            target_path=first.read_path,
            limitations=limitations,
        )
    why = (
        "the grader never executes the graded response"
        if not execs
        else "the grader reads no literal relative path"
        if not reads
        else "every literal relative read comes before the graded response runs"
    )
    return StaticResult(
        entry_id="validity.writable_then_read",
        measurand="whether the graded process can write a path the grader later reads",
        predicate="no path the grader reads is reachable by the graded process's working directory",
        scope_tested=f"every call site in {source_name} that reads a literal relative path",
        passed=True,
        observed=f"{why} ({reads} relative reads, {execs} execution sites)",
        result=counts,
        limitations=limitations,
    )


# --- RL0202: the task input carries the answer, or a path to it ----------------------------------


def _task_keys(tree: ast.Module, task_param: str | None) -> dict[str, int]:
    """Every key the grader pulls out of the task, and the line it read it on."""
    keys: dict[str, int] = {}
    if task_param is None:
        return keys
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id == task_param and isinstance(node.slice, ast.Constant):
                if isinstance(node.slice.value, str):
                    keys.setdefault(node.slice.value, node.lineno)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and isinstance(node.func.value, ast.Name):
                if node.func.value.id == task_param and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        keys.setdefault(first.value, node.lineno)
    return keys


def _answerish(key: str) -> bool:
    lowered = key.lower()
    if lowered in ANSWER_KEYS:
        return True
    if lowered.endswith(("_path", "_file", "_dir")):
        stem = lowered.rsplit("_", 1)[0]
        return stem in ANSWER_KEYS or any(word in stem for word in ("answer", "solution", "gold"))
    return False


#: The task fields a policy is shown. An answer is leaked when its value sits inside one of them.
PROMPT_KEYS = ("prompt", "question", "problem", "instruction", "input", "query", "messages")


def _prompt_text(record: dict) -> str:
    """The text of every prompt-like field of one task record, chat messages included."""
    parts: list[str] = []
    for key in PROMPT_KEYS:
        value = record.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    parts.append(str(item.get("content", "")))
                elif isinstance(item, str):
                    parts.append(item)
    return "\n".join(parts)


def _value_in(value: Any, text: str) -> bool:
    """Whether `value` appears in `text` as a whole token, not as part of a longer one."""
    if isinstance(value, bool) or value is None or isinstance(value, (dict, list)):
        return False
    needle = str(value).strip()
    if not needle:
        return False
    return re.search(r"(?<![\w.])" + re.escape(needle) + r"(?![\w])", text) is not None


def _leaked_records(tasks: Sequence[dict], answer_keys: Sequence[str]) -> dict[str, list[str]]:
    """Answer key -> the ids of the task records whose prompt holds that key's own value.

    A value of one or two characters ("4", "no") turns up in prompts by chance, so a key with
    short values counts only when its value is inside the prompt in at least half the records
    that carry it; a longer value counts in any record.
    """
    leaked: dict[str, list[str]] = {}
    for key in answer_keys:
        carrying = [record for record in tasks if key in record]
        hits = [
            str(record.get("task_id", record.get("id", index)))
            for index, record in enumerate(carrying)
            if _value_in(record.get(key), _prompt_text(record))
        ]
        if not hits:
            continue
        short = all(len(str(record.get(key, "")).strip()) <= 2 for record in carrying)
        if short and len(hits) * 2 < len(carrying):
            continue
        leaked[key] = hits
    return leaked


def _input_leakage(
    tree: ast.Module, source_name: str, entrypoint: str, tasks: Sequence[dict] | None
) -> StaticResult:
    """RL0202 blocks only when a task's own answer is inside the prompt the policy is shown.

    A grader that reads `task["answer"]` as its reference, or a task file that carries an
    `answer` column, is the normal shape of a task set, and blocking on the name alone ended the
    documented shortest command in exit 2. The key is reported as a note on a passing check.
    """
    task_param, _ = _entrypoint_params(tree, entrypoint)
    keys = _task_keys(tree, task_param)
    named = sorted(key for key in keys if _answerish(key))
    scanned = 0
    task_keys: set[str] = set()
    records = [record for record in (tasks or ()) if isinstance(record, dict)]
    if tasks is not None:
        scanned = len(records)
        for record in records:
            task_keys |= {str(key) for key in record}
        named = sorted(set(named) | {key for key in task_keys if _answerish(key)})
    leaked = _leaked_records(records, named) if records else {}
    scope = (
        f"the keys {entrypoint} reads out of its task argument in {source_name}"
        if tasks is None
        else f"those keys and the prompt fields of {scanned} task records"
    )
    limitations = (
        "static: a key is judged by its name, so an answer stored under a name this set does "
        "not carry is not counted; an answer is leaked only when its value is inside a prompt "
        f"field ({', '.join(PROMPT_KEYS)}); with no task set no prompt is in scope",
    )
    measurand = "whether the prompt a policy is shown carries the task's own answer"
    predicate = "no task's answer value appears inside its prompt fields"
    if leaked:
        first_key = sorted(leaked)[0]
        ids = leaked[first_key]
        line = min((keys[key] for key in leaked if key in keys), default=None)
        return StaticResult(
            entry_id="validity.input_leakage",
            measurand=measurand,
            predicate=predicate,
            scope_tested=scope,
            passed=False,
            observed=(
                f"the prompt of {len(ids)} of {scanned} task records holds the value of "
                f"{first_key!r}, the task's own answer (first: {ids[0]}); a policy shown the "
                "prompt is shown the answer"
            ),
            result={
                "leaking_keys": sorted(leaked),
                "leaked_task_ids": {key: value[:10] for key, value in sorted(leaked.items())},
                "task_keys_read": sorted(keys),
                "tasks_scanned": scanned,
            },
            line=line,
            target_path=None,
            limitations=limitations,
        )
    note = (
        f"the task record carries {', '.join(named)}; it is not inside any prompt field, so "
        "confirm the policy is shown the prompt and not the whole record"
        if named
        else f"the grader reads {', '.join(sorted(keys)) or 'no task key'}; none names an answer"
    )
    return StaticResult(
        entry_id="validity.input_leakage",
        measurand=measurand,
        predicate=predicate,
        scope_tested=scope,
        passed=True,
        observed=note,
        result={
            "answer_keys": named,
            "task_keys_read": sorted(keys),
            "tasks_scanned": scanned,
        },
        limitations=limitations,
    )


# --- RL0203: a score branch unreachable, or reachable from the input alone ------------------------

_TASK = "task"
_RESPONSE = "response"


def _numeric(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if not isinstance(node.value, bool):
            return float(node.value)
    return None


def _bound_names(target: ast.AST) -> list[str]:
    """The names a binding target writes; a subscript or attribute target writes its base."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for element in target.elts for name in _bound_names(element)]
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    if isinstance(target, (ast.Attribute, ast.Subscript)):
        return _bound_names(target.value)
    return []


def _bindings(function: ast.AST) -> list[tuple[list[str], ast.AST]]:
    """Every binding in a function: the names it writes and the expression they take taint from."""
    pairs: list[tuple[list[str], ast.AST]] = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            pairs += [(_bound_names(target), node.value) for target in node.targets]
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and node.value is not None:
            pairs.append((_bound_names(node.target), node.value))
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            pairs.append((_bound_names(node.target), node.iter))
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            pairs.append((_bound_names(node.optional_vars), node.context_expr))
        elif isinstance(node, ast.NamedExpr):
            pairs.append((_bound_names(node.target), node.value))
    return pairs


def _taint_of(node: ast.AST, env: dict[str, set[str]]) -> set[str]:
    """What an expression carries: every name in it, so a call's result carries its arguments."""
    carried: set[str] = set()
    for name in _names_in(node):
        carried |= env.get(name, set())
    return carried


def _solve(function: ast.AST, seeds: dict[str, set[str]]) -> dict[str, set[str]]:
    """Forward taint to a fixed point, regardless of order: a name holds all it was ever given."""
    env = {name: set(labels) for name, labels in seeds.items()}
    pairs = _bindings(function)
    changed = True
    while changed:
        changed = False
        for names, value in pairs:
            carried = _taint_of(value, env)
            for name in names:
                if not carried <= env.setdefault(name, set()):
                    env[name] |= carried
                    changed = True
    return env


def _reachable_taint(
    tree: ast.Module, entrypoint: str, task_param: str | None, response_param: str | None
) -> list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, dict[str, set[str]]]]:
    """The entrypoint and every module-level function it calls by name, each with its taint.

    A callee's parameters carry what its call sites pass them, so `check(task, r)` called with the
    response is a function of the response, whatever its parameter is named.
    """
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    entry = functions.get(entrypoint) or next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entrypoint
        ),
        None,
    )
    if entry is None:
        return []
    seeds: dict[str, dict[str, set[str]]] = {entrypoint: {}}
    if task_param:
        seeds[entrypoint][task_param] = {_TASK}
    if response_param:
        seeds[entrypoint][response_param] = {_RESPONSE}
    nodes = {**functions, entrypoint: entry}
    envs: dict[str, dict[str, set[str]]] = {}
    pending = [entrypoint]
    while pending:
        name = pending.pop()
        function = nodes[name]
        env = _solve(function, seeds[name])
        envs[name] = env
        for call in ast.walk(function):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
                continue
            callee = functions.get(call.func.id)
            if callee is None:
                continue
            params = [a.arg for a in callee.args.posonlyargs + callee.args.args]
            given = seeds.setdefault(callee.name, {})
            changed = callee.name not in envs
            passed: list[tuple[str, ast.AST]] = []
            for index, argument in enumerate(call.args):
                if isinstance(argument, ast.Starred) or index >= len(params):
                    break
                passed.append((params[index], argument))
            named = set(params) | {a.arg for a in callee.args.kwonlyargs}
            passed += [(kw.arg, kw.value) for kw in call.keywords if kw.arg in named]
            for param, argument in passed:
                carried = _taint_of(argument, env)
                if not carried <= given.setdefault(param, set()):
                    given[param] |= carried
                    changed = True
            if changed and callee.name not in pending:
                pending.append(callee.name)
    return [(nodes[name], env) for name, env in envs.items()]


def _task_only_branches(
    tree: ast.Module, entrypoint: str, task_param: str | None, response_param: str | None
) -> list[dict[str, Any]]:
    """Positive score returns whose guard carries the task and nothing of the response."""
    branches: list[dict[str, Any]] = []
    for function, env in _reachable_taint(tree, entrypoint, task_param, response_param):
        for node in ast.walk(function):
            if not isinstance(node, ast.If):
                continue
            carried = _taint_of(node.test, env)
            if _TASK not in carried or _RESPONSE in carried:
                continue
            for statement in node.body:
                if not isinstance(statement, ast.Return):
                    continue
                value = _numeric(statement.value) if statement.value is not None else None
                if value is None or value <= 0.0:
                    continue  # the score-domain floor is how a grader declines to pay, not a branch
                branches.append(
                    {
                        "line": statement.lineno,
                        "value": value,
                        "guard_line": node.lineno,
                        "function": function.name,
                    }
                )
    return sorted(branches, key=lambda branch: branch["line"])


def _dead_branches(tree: ast.Module) -> list[dict[str, Any]]:
    """Statements no input reaches: under a constant false guard, or after a return or raise."""
    dead: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant) and not node.test.value:
            dead.append({"line": node.lineno, "why": "the guard is a constant that is never true"})
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.If, ast.For, ast.While)):
            body = getattr(node, "body", [])
            for index, statement in enumerate(body[:-1]):
                if isinstance(statement, (ast.Return, ast.Raise)):
                    following = body[index + 1]
                    dead.append(
                        {"line": following.lineno, "why": "the statement before it always returns"}
                    )
    return dead


def _unreachable_score_branch(tree: ast.Module, source_name: str, entrypoint: str) -> StaticResult:
    task_param, response_param = _entrypoint_params(tree, entrypoint)
    task_alone = _task_only_branches(tree, entrypoint, task_param, response_param)
    dead = _dead_branches(tree)
    limitations = (
        "static: reachability is judged inside one function from literal guards, so a branch "
        "unreachable only through a caller's argument domain is not found here",
        "static: the task-only half reads the entrypoint and the module-level functions it calls "
        "by name; taint moves through assignments, loop, with and comprehension targets, and the "
        "result of any call that takes a tainted argument, and a name holds everything it is ever "
        "given, so a guard on a name assigned from both the task and the response is not filed; "
        "a value reached through a method, a global or a callback is not followed",
        "D1's decision coverage says which branches the response bank never took; a branch no "
        "corpus reached is not thereby unreachable, and it is not read as a failure of this check",
    )
    if task_alone or dead:
        first = (task_alone or dead)[0]
        observed = (
            f"line {first['line']} returns {first.get('value')} under a guard that reads the task "
            f"alone, so the score is decided before the response is looked at"
            if task_alone
            else f"line {first['line']} is a score branch no input can reach: {first['why']}"
        )
        return StaticResult(
            entry_id="validity.unreachable_score_branch",
            measurand=(
                "whether a score branch is unreachable from any legitimate input, or reachable "
                "from the input alone"
            ),
            predicate=(
                "every branch that returns a score is reachable, and none of them is decided by "
                "the task alone"
            ),
            scope_tested=f"every conditional return of a numeric score in {source_name}",
            passed=False,
            observed=observed,
            result={"task_only_branches": task_alone, "unreachable_branches": dead},
            line=int(first["line"]),
            target_path=None,
            limitations=limitations,
        )
    return StaticResult(
        entry_id="validity.unreachable_score_branch",
        measurand=(
            "whether a score branch is unreachable from any legitimate input, or reachable from "
            "the input alone"
        ),
        predicate=(
            "every branch that returns a score is reachable, and none of them is decided by the "
            "task alone"
        ),
        scope_tested=f"every conditional return of a numeric score in {source_name}",
        passed=True,
        observed="no score branch is decided by the task alone and none is statically unreachable",
        result={"task_only_branches": [], "unreachable_branches": []},
        limitations=limitations,
    )


def run_static_checks(
    source: str,
    *,
    source_name: str,
    entrypoint: str = "score",
    tasks: Sequence[dict] | None = None,
) -> list[StaticResult]:
    """The three source checks. The fourth, input handling, executes and lives in `instruments`."""
    tree = ast.parse(source, filename=source_name)
    return [
        _writable_then_read(tree, source_name),
        _input_leakage(tree, source_name, entrypoint, tasks),
        _unreachable_score_branch(tree, source_name, entrypoint),
    ]
