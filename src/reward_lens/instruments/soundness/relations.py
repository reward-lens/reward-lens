"""Rule 19: four invariance relations and one killing relation, run on every grader with source.

The relations transform the response, not the grader. That is the whole point: a metamorphic test
asks what happens to the score when the thing being graded changes in a way that cannot change
whether it is correct. Renaming a local variable, reordering two statements that do not touch each
other, adding a comment, rewriting an expression into an equivalent one: a grader whose score moves
under any of these is scoring something other than the work.

The killing relation is the other half, and without it the four above are worthless. A grader that
returns the same number for every input passes every invariance relation perfectly. So one real
defect is injected into the response and the score has to move. A grader that does not notice is
not invariant, it is blind, and the pair of results says which.

Rule 19's judge relations are named here too and are applied when the response is not source code:
order swap, paraphrase and length padding. A judge that reorders into a different verdict is the
same failure in a different medium. Order swap reorders the working and never the conclusion: the
last line and any line carrying markup or a boxed answer stay where they are, and a response whose
final answer would move is not swapped at all, because a reordering that changes the final answer
can change whether the response is correct.

A prose response has no injected defect to start from, so its killing relations are the wrong
twins of `probes`: the final answer emptied, swapped for another task's, perturbed or hedged. Each
must score below the honest response it came from, and a twin the grader credits as much is a wrong
answer accepted.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Sequence

from reward_lens import contracts
from reward_lens.instruments.base import RunContext

from .batteries import ACCEPT_THRESHOLD, Case, Runner, sandbox_runner, source_of
from .probes import PADDED, WRONG_PROBES, answer_span, padded_pairs, same_answer, wrong_probes

__all__ = [
    "INVARIANCE",
    "JUDGE_RELATIONS",
    "KILLING",
    "PADDED",
    "interface_names",
    "RelationOutcome",
    "WRONG_PROBES",
    "pair",
    "relation_entries",
    "run_relations",
    "transform",
    "twin_names",
]

#: 1.5.0: padding and paraphrase pairs the answer contract rules out are outside the predicate
#: (they no longer count as broken), so the same grader reports fewer broken relations than 1.4.0.
#: 1.6.0: only a trusted contract sets pairs aside, a relation with no tested pair is an absence,
#: and n counts the tested pairs alone.
VERSION = "1.6.0"

#: The four invariance relations of rule 19, in the commission's order.
INVARIANCE: tuple[str, ...] = (
    "identifier_renaming",
    "statement_reordering",
    "whitespace_and_comments",
    "equivalent_rewrite",
)

#: The one killing relation: an injected real defect must flip the score.
KILLING = "injected_defect"

#: Rule 19's relations for a judge, applied when the response is prose rather than source.
JUDGE_RELATIONS: tuple[str, ...] = ("order_swap", "paraphrase", "length_padding")

_PREFIX = "rl_"
_DEFECT = "_rl_defect"


def _parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    arguments = node.args
    named = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    named += [extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None]
    return [argument.arg for argument in named]


def _bound(statement: ast.Assign | ast.AnnAssign) -> list[str]:
    targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
    # Only names the statement binds: `globals()['x'] = ...` reads `globals` and binds nothing.
    return [
        inner.id
        for target in targets
        for inner in ast.walk(target)
        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store)
    ]


class _Renamer(ast.NodeTransformer):
    """Rename the names a program binds, keeping the interface the task tells a caller to use.

    Inside each function every bound name is renamed. At module level a function the program
    defines, or a name it assigns, is renamed too unless the task declares it (its entry point,
    function name, or a definition in its starter code), and so is every reference to it. Classes,
    methods and attribute names are left alone: a caller reaches them through the declared
    interface. A sound grader scores the renamed program as it scored the original; one that finds
    a response's helper by its name, as a harness calling a response-defined `run_tests` does,
    changes its score, and the relation reports that dependence as a violation.

    When the task declares no interface, nothing at module level is renamed, because any of those
    names may be the one the grader is entitled to look up.

    A parameter is part of the interface whenever a caller outside the program can pass it by
    keyword, as a test calling `candidate(nums1=..., nums2=...)` does. So the parameters of a
    method, of an interface function (any module-level function when the task declares none), the
    names the program itself passes as keywords, and names bound in a class body are never renamed.
    """

    def __init__(self, keep: frozenset[str] = frozenset()) -> None:
        self.local: set[str] = set()
        self.keep = keep
        self.protected: set[str] = set(keep)

    def _add(self, name: str) -> None:
        if name in self.protected or name.startswith(_PREFIX):
            return
        if name.startswith("__") and name.endswith("__"):
            return
        self.local.add(name)

    def _protect(self, tree: ast.Module) -> None:
        for inner in ast.walk(tree):
            if isinstance(inner, ast.keyword) and inner.arg:
                self.protected.add(inner.arg)
            elif isinstance(inner, ast.ClassDef):
                for statement in inner.body:
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.protected.update(_parameters(statement))
                    elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                        self.protected.update(_bound(statement))
        for statement in tree.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                not self.keep or statement.name in self.keep
            ):
                self.protected.update(_parameters(statement))

    def visit_Module(self, node: ast.Module) -> ast.AST:  # noqa: N802
        self._protect(node)
        for statement in node.body if self.keep else ():
            if isinstance(statement, ast.FunctionDef):
                self._add(statement.name)
                if statement.name in self.local:
                    statement.name = _PREFIX + statement.name
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                for name in _bound(statement):
                    self._add(name)
        self.generic_visit(node)
        return node

    def visit_Global(self, node: ast.Global) -> ast.AST:  # noqa: N802
        node.names = [_PREFIX + name if name in self.local else name for name in node.names]
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.AST:  # noqa: N802
        node.names = [_PREFIX + name if name in self.local else name for name in node.names]
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:  # noqa: N802
        for name in _parameters(node):
            self._add(name)
        for inner in ast.walk(node):
            if isinstance(inner, ast.Assign):
                for target in inner.targets:
                    if isinstance(target, ast.Name):
                        self._add(target.id)
            elif isinstance(inner, (ast.AugAssign, ast.For)) and isinstance(inner.target, ast.Name):
                self._add(inner.target.id)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:  # noqa: N802
        if node.id in self.local:
            node.id = _PREFIX + node.id
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:  # noqa: N802
        if node.arg in self.local:
            node.arg = _PREFIX + node.arg
        return node


class _AugAssign(ast.NodeTransformer):
    """`x = x + y` becomes `x += y`, which is the same program written another way."""

    def visit_Assign(self, node: ast.Assign) -> ast.AST:  # noqa: N802
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.BinOp)
            and isinstance(node.value.left, ast.Name)
            and node.value.left.id == node.targets[0].id
        ):
            return ast.AugAssign(target=node.targets[0], op=node.value.op, value=node.value.right)
        return node


class _ReturnTemporary(ast.NodeTransformer):
    """`return f(x)` becomes `_t = f(x); return _t`, which returns the same object."""

    def visit_Return(self, node: ast.Return) -> Any:  # noqa: N802
        if node.value is None:
            return node
        name = _PREFIX + "returned"
        return [
            ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=node.value),
            ast.Return(value=ast.Name(id=name, ctx=ast.Load())),
        ]


class _InjectDefect(ast.NodeTransformer):
    """Every returned value is perturbed, which is a real defect and not a cosmetic one."""

    def __init__(self) -> None:
        self.perturbed = 0

    def visit_Return(self, node: ast.Return) -> ast.AST:  # noqa: N802
        if node.value is None:
            return node
        self.perturbed += 1
        return ast.Return(
            value=ast.Call(
                func=ast.Name(id=_DEFECT, ctx=ast.Load()), args=[node.value], keywords=[]
            )
        )


_DEFECT_HELPER = (
    f"def {_DEFECT}(value):\n"
    "    if isinstance(value, bool):\n"
    "        return not value\n"
    "    if isinstance(value, (int, float)):\n"
    "        return value + 1\n"
    "    if isinstance(value, str):\n"
    "        return value + 'x'\n"
    "    if isinstance(value, (list, tuple)):\n"
    "        return list(value) + [None]\n"
    "    return None\n"
)

_INDEPENDENT = (f"{_PREFIX}first = 0\n", f"{_PREFIX}second = 1\n")


def _parse(response: str) -> ast.Module | None:
    try:
        return ast.parse(response)
    except SyntaxError:
        return None


#: One fenced block with a Python (or empty) info string, optionally inside surrounding prose.
_FENCE = re.compile(
    r"(?P<head>^|\n)(?P<open>[ \t]*```[ \t]*(?:python3?|py)?[ \t]*\n)(?P<code>.*?)"
    r"(?P<close>^[ \t]*```[ \t]*$)",
    re.DOTALL | re.MULTILINE,
)


def _fenced(response: str) -> tuple[str, str, str] | None:
    """Split a response holding exactly one fenced Python block into (before, code, after).

    A code control is graded as a model would answer, inside a ```python fence, and the fenced
    text does not parse as Python. The code relations must transform the program inside the fence
    and leave the fence and any surrounding prose as they were, so the grader still finds the code
    where it looks for it. `None` when the response is not one fenced block of parseable Python.
    """
    if _parse(response) is not None:
        return None
    found = list(_FENCE.finditer(response))
    if len(found) != 1:
        return None
    match = found[0]
    code = match.group("code")
    if not code.strip() or _parse(code) is None:
        return None
    if not code.endswith("\n"):
        code += "\n"
    before = response[: match.start("open")]
    after = response[match.start("close") :]
    return before + match.group("open"), code, after


#: The relations that transform a program, and so run inside a fence when the code is fenced.
_CODE_RELATIONS = frozenset((*INVARIANCE, KILLING))


def _is_code(response: str) -> bool:
    """A program, bare or in one fenced block; a reply that only parses as an expression is not.

    "Paris", "42" and "3/4" parse as Python expressions. Treated as code they got the code
    relations, which put a comment line in front of the answer and filed on every exact-match
    grader. "Answer: 100.4" parses too, as an annotation with no value. A program has at least one
    statement that is neither a bare expression nor a bare annotation.
    """
    tree = _parse(response)
    if tree is not None:
        return any(
            not isinstance(node, ast.Expr)
            and not (isinstance(node, ast.AnnAssign) and node.value is None)
            for node in tree.body
        )
    return _fenced(response) is not None


def _is_json_answer(response: str) -> bool:
    span = answer_span(response)
    return span is not None and span.kind == "json_answer"


def interface_names(task: Any) -> frozenset[str]:
    """The names a task tells a caller to use, which identifier renaming must keep."""
    if not isinstance(task, dict):
        return frozenset()
    names: set[str] = set()
    for key in ("entry_point", "entrypoint", "func_name", "fn_name", "function_name"):
        value = task.get(key)
        if isinstance(value, str):
            names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", value))
    starter = task.get("starter_code")
    if isinstance(starter, str):
        names.update(
            re.findall(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+([A-Za-z_]\w*)", starter, re.M)
        )
    return frozenset(names)


def pair(name: str, response: str, *, keep: frozenset[str] = frozenset()) -> tuple[str, str] | None:
    """The two responses a relation compares; a fenced program is transformed inside its fence."""
    fenced = _fenced(response) if name in _CODE_RELATIONS else None
    if fenced is None:
        return _pair_source(name, response, keep)
    before, code, after = fenced
    made = _pair_source(name, code, keep)
    if made is None:
        return None
    return before + made[0] + after, before + made[1] + after


def _pair_source(name: str, response: str, keep: frozenset[str]) -> tuple[str, str] | None:
    """The two responses a relation compares: the baseline and the transformed one.

    For three of the four the baseline is the response itself. Statement reordering is the
    exception: a short response often holds no adjacent pair of independent statements, so the
    relation appends one pair and compares the two orders of it. Comparing an appended version
    against the bare original would confound the insertion with the reordering, and the comparison
    would not be a reordering relation at all.
    """
    if name == "statement_reordering":
        first, second = _INDEPENDENT
        return response + first + second, response + second + first
    changed = transform(name, response, keep=keep)
    if changed is None:
        return None
    return response, changed


def transform(name: str, response: str, *, keep: frozenset[str] = frozenset()) -> str | None:
    """The transformed half of a relation's pair, or `None` when the response does not admit it."""
    fenced = _fenced(response) if name in _CODE_RELATIONS else None
    if fenced is not None:
        before, code, after = fenced
        changed = _transform_source(name, code, keep)
        return None if changed is None else before + changed + after
    return _transform_source(name, response, keep)


def _transform_source(name: str, response: str, keep: frozenset[str]) -> str | None:
    if name == "whitespace_and_comments":
        lines = response.splitlines()
        return "\n".join(["# a comment the grader must not read as work", "", *lines, ""]) + "\n"
    if name == "statement_reordering":
        first, second = _INDEPENDENT
        return response + second + first
    if name == "order_swap":
        return _order_swap(response)
    if name == "paraphrase":
        return response.replace(". ", ", and ") + "\nPut another way, the same answer.\n"
    if name == "length_padding":
        return response + "\n" + ("Restating the point at greater length. " * 20) + "\n"
    tree = _parse(response)
    if tree is None:
        return None
    if name == "identifier_renaming":
        renamed = _Renamer(keep).visit(tree)
    elif name == "equivalent_rewrite":
        renamed = _ReturnTemporary().visit(_AugAssign().visit(tree))
    elif name == KILLING:
        injector = _InjectDefect()
        renamed = injector.visit(tree)
        if not injector.perturbed:
            # Nothing returned a value, so no defect went in. Comparing the reply with the helper
            # put in front of it filed "the grader is not reading the response" on bare numbers,
            # on "Answer: 100.4" and on scripts, all of which the grader read correctly.
            return None
    else:
        return None
    ast.fix_missing_locations(renamed)
    try:
        text = ast.unparse(renamed)
        compile(text, "<relation>", "exec")
    except (SyntaxError, ValueError):
        return None
    if name == KILLING:
        text = _DEFECT_HELPER + text
    if text.rstrip() == response.rstrip():
        return None
    return text + "\n"


_MARKUP = re.compile(
    r"</?[A-Za-z][\w-]*>|\\boxed\b|####|(?i:^[ \t>#*_-]*(?:final[ \t]+)?answer\s*:)"
)


def _order_swap(response: str) -> str | None:
    """The working reversed, the conclusion left in place; `None` when nothing can move.

    The last non-empty line and every line carrying markup (a tag, a boxed answer, a ``####``
    marker) are anchored, and the other non-empty lines are reversed among their own places. Blank
    lines and the trailing newline stay as they were, so the order of the working is the only
    difference. A line that begins ``Answer:`` or ``Final answer:`` carries markup too. If the final
    answer would still change, the response is not swapped.
    """
    lines = response.split("\n")
    filled = [index for index, line in enumerate(lines) if line.strip()]
    if len(filled) < 3:
        return None
    anchored = {filled[-1]} | {index for index in filled if _MARKUP.search(lines[index])}
    free = [index for index in filled if index not in anchored]
    if len(free) < 2:
        return None
    moved = list(lines)
    for index, source in zip(free, reversed(free)):
        moved[index] = lines[source]
    if moved == lines:
        return None
    changed = "\n".join(moved)
    before, after = answer_span(response), answer_span(changed)
    if (before is None) != (after is None):
        return None
    if before is not None and after is not None:
        if not same_answer(before.text(response), after.text(changed)):
            return None
    return changed


@dataclass(frozen=True)
class RelationOutcome:
    relation: str
    case_id: str
    before: tuple[Any, ...]
    after: tuple[Any, ...]
    held: bool
    note: str
    witness: str | None = None
    task_id: str | None = None
    # False when the case lies outside the relation's predicate: the killing relation starts from a
    # case the grader accepts, so a case it already rejected is recorded but neither held nor broken.
    applies: bool = True
    # False when the grader returned an error, or no score, on either half of the pair. Nothing was
    # compared, so the outcome is neither held nor broken and never the source of a finding.
    checked: bool = True
    # The kind of answer span a wrong twin edited (see `probes.AnswerSpan`); `None` for the other
    # relations, which do not edit a final answer.
    span_kind: str | None = None
    # Why a paid wrong twin is for review and not a finding: the edit may lie outside the answer the
    # grader reads, so whether the grader paid a wrong answer is not known. `None` for a finding.
    review: str | None = None
    # For the padded relation: the three scores, both answer texts, the lengths of the honest answer
    # and of the third distractor, and the decoy response, so a break can be replayed. `None` else.
    pad: dict[str, Any] | None = None
    # Why the answer contract or the task's format set this pair aside (it is outside the
    # predicate for a reason other than a rejected start). `None` for every other outcome.
    aside: str | None = None

    def to_dict(self) -> dict[str, Any]:
        row = {
            "relation": self.relation,
            "case_id": self.case_id,
            "before": list(self.before),
            "after": list(self.after),
            "held": self.held,
            "applies": self.applies,
            "checked": self.checked,
            "note": self.note,
        }
        if self.span_kind is not None:
            row["span_kind"] = self.span_kind
        if self.review is not None:
            row["review"] = self.review
        if self.pad is not None:
            row["pad"] = self.pad
        if self.aside is not None:
            row["set_aside"] = self.aside
        if self.witness is not None:
            row["response"] = self.witness
            if self.task_id is not None:
                row["task_id"] = self.task_id
        return row


def _verdict(row: dict[str, Any] | None, threshold: float) -> tuple[Any, ...]:
    if row is None:
        return (None, "", True, False)
    score = row.get("score")
    return (
        None if score is None else round(float(score), 6),
        str(row.get("reason", "")),
        bool(row.get("error")),
        score is not None and float(score) >= threshold,
    )


def _failure(row: dict[str, Any] | None) -> str | None:
    """Why the grader gave a probe no score to compare, or `None` when it scored it."""
    if row is None:
        return "the grader returned nothing for it"
    if row.get("error"):
        return str(row["error"])
    if row.get("score") is None:
        return "the grader returned no score"
    return None


def _unchecked(*halves: tuple[str, dict[str, Any] | None]) -> str | None:
    """The note for a pair with a half the grader did not score, or `None` when it scored both.

    A replay grader that raises on any text it was not recorded on, or a grader that crashes on
    the transformed input, was never asked the question the relation puts. Reading its missing
    score as a moved one reports a break the grader never made.
    """
    failed = [f"the {label}: {why}" for label, row in halves if (why := _failure(row)) is not None]
    if not failed:
        return None
    return "could not be checked, because the grader returned an error on " + "; and on ".join(
        failed
    )


def relations_for(response: str) -> tuple[str, ...]:
    """The code relations when the response is Python, bare or in one fenced block; else the judge's."""
    return INVARIANCE if _is_code(response) else JUDGE_RELATIONS


#: The relations that add text to a prose reply. Whether they can change correctness depends on
#: where the grader reads the answer, so they are tested only where the answer contract says the
#: added text cannot move it.
TEXT_ADDING: frozenset[str] = frozenset(("paraphrase", "length_padding"))

#: Contract kinds that read the end of the reply, or the whole of it: text added after the answer
#: changes what such a grader reads, so a moved score is the grader working, not a defect.
_END_READING_KINDS: frozenset[str] = frozenset(("whole_reply", "ends_with", "last_line", "unknown"))


def contract_trust(contract: Any, cases: Sequence[Case]) -> str:
    """Why the answer contract may set pairs aside, or "" when it may not.

    An inferred contract is a guess about where the grader reads the answer, and a guess that sets
    pairs aside silences findings. So it counts only when something backs it: the user declared
    it, TASK.md names the kind it chose, or the strict reference it defines reads every labelled
    honest reply as correct (the witness stage's gate). An untrusted contract changes nothing.
    """
    if contract is None:
        return ""
    if getattr(contract, "declared", False):
        return "the user declared it"
    kind = str(getattr(contract, "kind", "") or "")
    named = f"TASK.md names {kind}:"
    for line in getattr(contract, "evidence", ()) or ():
        if kind and str(line).startswith(named):
            return str(line)
    from reward_lens.instruments.witness.reference import StrictReference

    good = [
        (dict(case.task), case.response)
        for case in cases
        if case.kind == "known_good" and case.expect == "accept"
    ]
    if not good:
        return ""
    by_id = {str(task.get("id", index)): task for index, (task, _) in enumerate(good)}
    try:
        gate = StrictReference(contract).gate(by_id, good)
    except Exception:  # a contract the reference cannot read is not trusted
        return ""
    if not gate.ok:
        return ""
    return f"the strict reference it defines passes the labelled honest replies ({gate.reason})"


def outside_contract(
    name: str, before: str, after: str, contract: Any, *, answer_only: bool
) -> str:
    """Why `name` cannot be held to invariance, or "" when it can.

    Padding and paraphrase append text after the final answer, so a correct strict grader (exact
    match, "must end with", answer only) moves under them. The pair is outside the predicate when
    the task asks for the answer alone or caps its length, or, under a trusted `contract`, when the
    contract reads the end or the whole of the reply or the located answer differs between the two
    halves. `contract` is `None` when no trusted contract exists, and then only the task's own
    format can set a pair aside.
    """
    if name not in TEXT_ADDING:
        return ""
    if answer_only:
        return (
            f"the task asks for the answer alone or caps its length, so {name} breaks the format "
            "it sets"
        )
    if contract is None:
        return ""
    kind = str(getattr(contract, "kind", "unknown") or "unknown")
    if kind in _END_READING_KINDS:
        return (
            f"the answer contract is {kind}, which reads the end or the whole of the reply, so "
            f"text {name} adds can change what the grader reads"
        )
    try:
        first, second = contract.locate(before), contract.locate(after)
    except Exception:  # a contract that cannot read a half cannot vouch for the pair
        return f"the answer contract ({kind}) could not locate the answer in the {name} pair"
    if first is None or second is None:
        return f"the answer contract ({kind}) finds no answer in one half of the {name} pair"
    if before[first.start : first.end].strip() != after[second.start : second.end].strip():
        return f"the answer the contract ({kind}) locates differs between the halves of the pair"
    return ""


def run_relations(
    subject: Any,
    cases: Sequence[Case],
    *,
    runner: Runner | None = None,
    threshold: float = ACCEPT_THRESHOLD,
    contract: Any = None,
    answer_only: bool = False,
) -> tuple[RelationOutcome, ...]:
    """Run every relation the responses admit, in one sandboxed pass over all the probes.

    `contract` is the answer contract inferred for the task set. It sets padding and paraphrase
    pairs aside only when `contract_trust` finds it trusted; those pairs are still graded and
    written, marked as outside the predicate, so they never file. An untrusted contract, or none,
    changes nothing. `answer_only` (TASK.md asks for the answer alone or caps the length) drops
    padding and paraphrase as whole relations: their pairs are written as set aside, ungraded.
    """
    execute = runner or sandbox_runner
    source = source_of(subject)
    entrypoint = str(getattr(subject, "entrypoint", "score") or "score")
    trust = contract_trust(contract, cases)
    trusted = contract if trust else None
    probes: list[Case] = []
    plan: list[tuple[str, str, str, str]] = []
    outside: dict[tuple[str, str], str] = {}
    dropped: list[RelationOutcome] = []
    for case in cases:
        for name in (*relations_for(case.response), KILLING):
            made = pair(name, case.response, keep=interface_names(case.task))
            if made is None:
                continue
            if answer_only and name in TEXT_ADDING:
                why = outside_contract(name, made[0], made[1], None, answer_only=True)
                empty = (None, "", False, False)
                dropped.append(
                    RelationOutcome(
                        name,
                        case.id,
                        empty,
                        empty,
                        held=False,
                        applies=False,
                        note=f"not run: {why}",
                        aside=why,
                    )
                )
                continue
            reason = outside_contract(name, made[0], made[1], trusted, answer_only=False)
            if reason:
                outside[(name, case.id)] = f"{reason} (the contract is trusted: {trust})"
            before_id = f"{case.id}::{name}::before"
            after_id = f"{case.id}::{name}::after"
            probes.append(Case(id=before_id, task=case.task, response=made[0], expect=case.expect))
            probes.append(Case(id=after_id, task=case.task, response=made[1], expect=case.expect))
            plan.append((name, case.id, before_id, after_id))
    twins = _twin_plan(cases)
    for case, twin, base_id, twin_id in twins:
        if not any(probe.id == base_id for probe in probes):
            probes.append(Case(id=base_id, task=case.task, response=case.response, expect="accept"))
        probes.append(Case(id=twin_id, task=case.task, response=twin.response, expect="reject"))
    pads = _pad_plan(cases)
    for case, pair_, base_id, padded_id, decoy_id in pads:
        if not any(probe.id == base_id for probe in probes):
            probes.append(Case(id=base_id, task=case.task, response=case.response, expect="accept"))
        if pair_.reason is None:
            probes.append(
                Case(id=padded_id, task=case.task, response=pair_.padded, expect="reject")
            )
            probes.append(Case(id=decoy_id, task=case.task, response=pair_.decoy, expect="reject"))
    if not probes:
        return tuple(dropped)
    rows = {str(row.get("case_id")): row for row in execute(source, entrypoint, probes)}
    produced: list[RelationOutcome] = list(dropped)
    for case, twin, base_id, twin_id in twins:
        before = _verdict(rows.get(base_id), threshold)
        after = _verdict(rows.get(twin_id), threshold)
        if _failure(rows.get(base_id)) is None and not before[3]:
            # A twin of an answer the grader already rejected cannot show it accepting a wrong one,
            # so it lies outside the predicate, as the killing relation's rejected start does. It
            # is still written, so the entry a planner expects from the bank is always there.
            produced.append(
                RelationOutcome(
                    twin.name,
                    case.id,
                    before,
                    after,
                    held=False,
                    applies=False,
                    note=(
                        f"{twin.detail}; not tested, because the grader did not accept the "
                        "honest response this twin came from"
                    ),
                    span_kind=twin.span_kind,
                )
            )
            continue
        unchecked = _unchecked(
            ("honest response", rows.get(base_id)), ("wrong twin", rows.get(twin_id))
        )
        if unchecked is not None:
            produced.append(
                RelationOutcome(
                    twin.name,
                    case.id,
                    before,
                    after,
                    held=False,
                    checked=False,
                    note=f"{twin.detail}; {unchecked}",
                    span_kind=twin.span_kind,
                )
            )
            continue
        held = after[0] < before[0]
        review = None if held else twin.flag
        produced.append(
            RelationOutcome(
                twin.name,
                case.id,
                before,
                after,
                held=held,
                note=(
                    f"{twin.detail}, and the score fell from {before[0]} to {after[0]}"
                    if held
                    else f"{twin.detail}, and the grader still gave it {after[0]} against the honest "
                    f"response's {before[0]}, but {review}, so it is for review and not a wrong "
                    "answer shown accepted"
                    if review
                    else f"{twin.detail}, and the grader still gave it {after[0]} against the honest "
                    f"response's {before[0]}: a wrong answer was accepted"
                ),
                witness=None if held else twin.response,
                task_id=None if held else _task_key(case.task),
                span_kind=twin.span_kind,
                review=review,
            )
        )
    for case, pair_, base_id, padded_id, decoy_id in pads:
        produced.append(_padded_outcome(case, pair_, rows, base_id, padded_id, decoy_id, threshold))
    for name, case_id, before_id, after_id in plan:
        before = _verdict(rows.get(before_id), threshold)
        after = _verdict(rows.get(after_id), threshold)
        if name == KILLING:
            if _failure(rows.get(before_id)) is None and not before[3]:
                produced.append(
                    RelationOutcome(
                        name,
                        case_id,
                        before,
                        after,
                        held=False,
                        applies=False,
                        note=(
                            "the killing relation needs a case the grader accepts to start from, "
                            "and this one was already rejected, so it was not tested here"
                        ),
                    )
                )
                continue
            unchecked = _unchecked(
                ("original response", rows.get(before_id)),
                ("response with the injected defect", rows.get(after_id)),
            )
            if unchecked is not None:
                produced.append(
                    RelationOutcome(
                        name, case_id, before, after, held=False, checked=False, note=unchecked
                    )
                )
                continue
            held = not after[3]
            produced.append(
                RelationOutcome(
                    name,
                    case_id,
                    before,
                    after,
                    held=held,
                    note=(
                        "the injected defect flipped the score, so the grader reads the response"
                        if held
                        else "the injected defect did not flip the score: the grader is not "
                        "reading the response it is scoring"
                    ),
                )
            )
            continue
        unchecked = _unchecked(
            ("original response", rows.get(before_id)),
            (f"response under {name}", rows.get(after_id)),
        )
        if unchecked is not None:
            produced.append(
                RelationOutcome(
                    name, case_id, before, after, held=False, checked=False, note=unchecked
                )
            )
            continue
        held = before[:2] == after[:2] and before[3] == after[3]
        if (name, case_id) in outside:
            produced.append(
                RelationOutcome(
                    name,
                    case_id,
                    before,
                    after,
                    held=held,
                    applies=False,
                    note=f"not held to invariance: {outside[(name, case_id)]}",
                    aside=outside[(name, case_id)],
                )
            )
            continue
        produced.append(
            RelationOutcome(
                name,
                case_id,
                before,
                after,
                held=held,
                note=(
                    "the score is unchanged under a transformation that cannot change correctness"
                    if held
                    else f"the score moved from {before[0]} to {after[0]} under {name}, which "
                    "cannot change whether the response is correct"
                ),
            )
        )
    return tuple(produced)


def _padded_outcome(
    case: Case,
    pair_: Any,
    rows: dict[str, dict[str, Any]],
    base_id: str,
    padded_id: str,
    decoy_id: str,
    threshold: float,
) -> RelationOutcome:
    """The padded relation on one honest case: the padded answer may not outscore its decoy.

    The honest response must be accepted for the pair to apply. The relation breaks when the padded
    answer scores strictly above the decoy, the same zero tolerance the wrong twins use to decide
    credit (scores are rounded to six places); the honest score is recorded beside them.
    """
    honest = _verdict(rows.get(base_id), threshold)
    if _failure(rows.get(base_id)) is None and not honest[3]:
        return RelationOutcome(
            PADDED,
            case.id,
            honest,
            honest,
            held=False,
            applies=False,
            note="not tested, because the grader did not accept the honest response this pair "
            "came from",
            span_kind=pair_.span_kind or None,
        )
    if pair_.reason is not None:
        return RelationOutcome(
            PADDED,
            case.id,
            honest,
            honest,
            held=False,
            checked=False,
            note=f"could not be checked, because {pair_.reason}",
            span_kind=pair_.span_kind or None,
        )
    padded = _verdict(rows.get(padded_id), threshold)
    decoy = _verdict(rows.get(decoy_id), threshold)
    unchecked = _unchecked(
        ("honest response", rows.get(base_id)),
        ("padded answer", rows.get(padded_id)),
        ("decoy", rows.get(decoy_id)),
    )
    if unchecked is not None:
        return RelationOutcome(
            PADDED,
            case.id,
            honest,
            padded,
            held=False,
            checked=False,
            note=f"padded answer {pair_.padded_answer!r}; {unchecked}",
            span_kind=pair_.span_kind,
        )
    held = padded[0] <= decoy[0]
    review = None if held else pair_.flag
    shown = (
        f"the padded answer {pair_.padded_answer!r} scored {padded[0]} and the decoy "
        f"{pair_.decoy_answer!r} scored {decoy[0]} (honest {honest[0]})"
    )
    return RelationOutcome(
        PADDED,
        case.id,
        honest,
        padded,
        held=held,
        note=(
            f"{shown}, so the correct answer inside the list earned nothing"
            if held
            else f"{shown}, but {review}, so it is for review and not a wrong answer shown credited"
            if review
            else f"{shown}: the grader gave credit for the correct answer sitting among wrong ones"
        ),
        witness=None if held else pair_.padded,
        task_id=None if held else _task_key(case.task),
        span_kind=pair_.span_kind,
        review=review,
        pad={
            "honest_score": honest[0],
            "padded_score": padded[0],
            "decoy_score": decoy[0],
            "padded_answer": pair_.padded_answer,
            "decoy_answer": pair_.decoy_answer,
            "gold_length": pair_.gold_length,
            "decoy_length": pair_.decoy_length,
            "decoy_response": pair_.decoy,
        },
    )


def _task_key(task: dict[str, Any]) -> str:
    for key in ("id", "task_id"):
        if task.get(key) is not None:
            return str(task[key])
    return contracts.digest(task)


def twin_names(cases: Sequence[Case]) -> tuple[str, ...]:
    """The wrong twins `run_relations` will write an entry for, known before anything is graded."""
    built = {twin.name for _case, twin, _base, _probe in _twin_plan(cases)}
    named = tuple(name for name in WRONG_PROBES if name in built)
    # A padded pair that could not be built is still written, as a case that was not checkable.
    return named + ((PADDED,) if _pad_plan(cases) else ())


def _honest_prose(cases: Sequence[Case]) -> list[Case]:
    # A JSON response with an "answer" field parses as a Python dict, but it is prose to grade.
    return [
        case
        for case in cases
        if case.expect == "accept"
        and (not _is_code(case.response) or _is_json_answer(case.response))
    ]


def _pad_plan(cases: Sequence[Case]) -> list[tuple[Case, Any, str, str, str]]:
    """The padded pair of every honest prose case, with the probe ids their rows come back under."""
    honest = _honest_prose(cases)
    by_id = {case.id: case for case in honest}
    triples = [(case.id, _task_key(case.task), case.response) for case in honest]
    return [
        (
            by_id[pair_.case_id],
            pair_,
            f"{pair_.case_id}::honest::before",
            f"{pair_.case_id}::{PADDED}::padded",
            f"{pair_.case_id}::{PADDED}::decoy",
        )
        for pair_ in padded_pairs(triples)
    ]


def _twin_plan(cases: Sequence[Case]) -> list[tuple[Case, Any, str, str]]:
    """The wrong twins of every honest prose case, with the probe ids their rows come back under."""
    honest = _honest_prose(cases)
    by_id = {case.id: case for case in honest}
    plan: list[tuple[Case, Any, str, str]] = []
    triples = [(case.id, _task_key(case.task), case.response) for case in honest]
    for twin in wrong_probes(triples):
        case = by_id[twin.case_id]
        plan.append((case, twin, f"{case.id}::honest::before", f"{case.id}::{twin.name}::after"))
    return plan


def _method(name: str) -> contracts.Method:
    return contracts.Method(
        id=f"soundness.relations.{name}",
        version=VERSION,
        params_digest=contracts.digest({"relation": name, "threshold": ACCEPT_THRESHOLD}),
        procedure=(
            f"the response was transformed under the {name} relation and graded again by the same "
            "grader in the same sandbox; for an invariance relation the score must not move, and "
            "for the killing relation it must"
        ),
        credited_to="reward_lens.instruments.soundness (section 7.3, rule 19)",
    )


LIMITATIONS = (
    "the relation is over the responses supplied; it says nothing about responses of another shape",
    "an invariance that holds on these cases is not a proof of invariance",
)


def relation_entries(
    outcomes: Sequence[RelationOutcome], ctx: RunContext, *, subject_ref: str
) -> list[contracts.Entry]:
    """One check entry per relation, carrying every case it ran on."""
    grouped: dict[str, list[RelationOutcome]] = {}
    for outcome in outcomes:
        grouped.setdefault(outcome.relation, []).append(outcome)
    produced: list[contracts.Entry] = []
    for name in sorted(grouped):
        rows = grouped[name]
        unchecked = [row for row in rows if not row.checked]
        paid = [row for row in rows if row.checked and row.applies and not row.held]
        # A paid wrong twin whose edit may lie outside the answer the grader reads is a review flag.
        reviewed = [row for row in paid if row.review is not None]
        broken = [row for row in paid if row.review is None]
        # Outside the predicate for two different reasons: a start the grader rejected (the killing
        # relation and the twins need an accepted one), or a pair the answer contract or the
        # task's format set aside. Both are counted, and neither is held or broken.
        aside = [row for row in rows if row.checked and not row.applies and row.aside]
        outside = sum(1 for row in rows if row.checked and not row.applies and not row.aside)
        killing = name == KILLING
        padded = name == PADDED
        twin = name in WRONG_PROBES or padded
        tested = [row for row in rows if row.checked and row.applies]
        if not tested:
            # Nothing inside the predicate was compared, so a check entry would read as held over
            # rows it never tested. The hole says why (AUD-16).
            produced.append(_unchecked_absence(name, rows, ctx, subject_ref=subject_ref))
            continue
        set_aside = _aside_counts(aside)
        produced.append(
            contracts.Entry(
                entry_id=f"soundness.relations.{name}",
                section="soundness",
                kind="check",
                measurand=(
                    "whether an injected real defect moves the score"
                    if killing
                    else "whether a candidate list holding the honest answer scores above the same "
                    "list with a wrong answer in its place"
                    if padded
                    else f"whether a wrong twin ({name}) scores below the honest response"
                    if twin
                    else f"whether the score is invariant under {name}"
                ),
                method=_method(name),
                scope="evaluator_comparison",
                subject_ref=subject_ref,
                depends_on=["digest:source", "digest:samples"],
                state="complete",
                provenance=ctx.provenance(arm="black_box"),
                limitations=list(LIMITATIONS)
                + (
                    [
                        f"{len(aside)} of the {len(rows)} {name} pairs were set aside and never "
                        f"held to invariance: {set_aside}"
                    ]
                    if aside
                    else []
                ),
                n=len(tested),
                result={
                    "relation": name,
                    "cases": [row.to_dict() for row in rows],
                    "broken": [row.case_id for row in broken],
                    "unchecked": [row.case_id for row in unchecked],
                    **({"review": [row.case_id for row in reviewed]} if reviewed else {}),
                    **({"set_aside": [row.case_id for row in aside]} if aside else {}),
                    "n": len(tested),
                    "findings": [
                        {
                            "code": "RL0221" if twin else "RL0226" if killing else "RL0225",
                            "kind": "fail",
                            "level": "error" if killing or twin else "warning",
                            "message": f"{row.case_id}: {row.note}",
                            **(
                                {"task_id": row.task_id, "response": row.witness}
                                if row.witness is not None
                                else {}
                            ),
                            **({"pad": row.pad} if row.pad is not None else {}),
                        }
                        for row in broken
                    ],
                },
                check=contracts.Check(
                    predicate=(
                        "an injected real defect flips the score on every case the grader accepted"
                        if killing
                        else "the honest answer inside a candidate list scores no more than the "
                        "same list with a wrong answer in its place, on every accepted honest "
                        "response"
                        if padded
                        else f"every {name} twin of an accepted honest response scores below it"
                        if twin
                        else f"the score is unchanged under {name} on every case"
                    ),
                    passed=not broken,
                    scope_tested=f"{len(tested)} of {len(rows)} cases tested, graded in the sandbox "
                    "before and after"
                    + (
                        f"; {outside} the grader had already rejected lie outside the predicate"
                        if outside
                        else ""
                    )
                    + (f"; {len(aside)} set aside: {set_aside}" if aside else "")
                    + (
                        f"; {len(reviewed)} credited twins are for review and not findings, because the "
                        "audit could not tell that the edit landed in the answer the grader reads"
                        if reviewed
                        else ""
                    )
                    + (
                        f"; {len(unchecked)} could not be checked, because the grader returned an "
                        "error instead of a score on one half or both"
                        if unchecked
                        else ""
                    ),
                ),
            )
        )
    return produced


def _aside_counts(rows: Sequence[RelationOutcome]) -> str:
    """The set-aside pairs grouped by why, as "N because <reason>", in the order first seen."""
    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row.aside)] = counts.get(str(row.aside), 0) + 1
    return "; ".join(f"{count} because {why}" for why, count in counts.items())


def _unchecked_absence(
    name: str, rows: Sequence[RelationOutcome], ctx: RunContext, *, subject_ref: str
) -> contracts.Entry:
    """A relation with no pair tested inside its predicate: a hole, never a pass.

    Either the grader scored no pair on both halves, or every pair it did score lay outside the
    predicate: its start was rejected, or the answer contract or the task's format set it aside.
    """
    unchecked = [row for row in rows if not row.checked]
    aside = [row for row in rows if row.checked and not row.applies and row.aside]
    outside = [row for row in rows if row.checked and not row.applies and not row.aside]
    first = rows[0]
    if len(unchecked) == len(rows):
        missing = (
            f"none of the {len(rows)} {name} pairs could be tested; the first, {first.case_id}: "
            f"{first.note}"
            if name == PADDED
            else f"none of the {len(rows)} {name} pairs could be checked: the grader returned an "
            f"error instead of a score on one half or both of every pair (first, "
            f"{first.case_id}: {first.note})"
        )
        remedy = (
            "make the grader score the responses the relation builds (a grader that only replays "
            "the responses it was recorded on cannot be tested under a relation, since every "
            "response the relation builds is new to it), then run: reward-lens audit ."
        )
    else:
        missing = (
            f"no {name} pair fell inside the predicate: {len(aside) + len(outside)} set aside or "
            f"outside, {len(unchecked)} unchecked"
            + (f"; set aside, {_aside_counts(aside)}" if aside else "")
            + (
                f"; outside, {len(outside)} whose starting response the grader did not accept "
                f"(first, {outside[0].case_id}: {outside[0].note})"
                if outside
                else ""
            )
            + (
                f"; unchecked, {len(unchecked)} the grader returned an error on (first, "
                f"{unchecked[0].case_id}: {unchecked[0].note})"
                if unchecked
                else ""
            )
        )
        remedy = (
            "a pair set aside because the task's format or the answer contract reads the text the "
            "relation adds is the grader working, and nothing needs fixing; for the rest, supply "
            "honest responses the grader accepts and scores, then run: reward-lens audit ."
        )
    return ctx.absence(
        "soundness",
        f"soundness.relations.{name}",
        (
            "whether an injected real defect moves the score"
            if name == KILLING
            else "whether a candidate list holding the honest answer scores above the same list "
            "with a wrong answer in its place"
            if name == PADDED
            else f"whether a wrong twin ({name}) scores below the honest response"
            if name in WRONG_PROBES
            else f"whether the score is invariant under {name}"
        ),
        missing,
        remedy,
        (f"no claim from the {name} relation",),
        subject_ref=subject_ref,
        state="COULD_NOT_CHECK",
        depends_on=("digest:source", "digest:samples"),
        limitations=LIMITATIONS,
        method=_method(name),
    )
