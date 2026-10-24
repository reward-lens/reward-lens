"""Every field of every command's request object is read by the code that runs the command.

A request field that nothing reads is an option the command accepts and then ignores. This test
finds such fields by reading the source. For each request class it looks in the package that
implements the command, and in the shared dispatch modules, for code that reads the field off a
request variable. A field counts as read when one of these holds:

- some code reads ``request.<field>`` or calls ``getattr(request, "<field>", ...)``;
- some code reads a property or method of the request class whose body reads the field, as
  ``request.weight_map`` reads ``weights``;
- a call passes the request together with the field's name as a string, as
  ``_replay_version(request, "baseline_config")`` does.

``NOT_READ`` lists the fields that nothing reads today. The list is strict in both directions. A
field that is not on it and that nothing reads fails the test, and so does a listed field that
some code now reads, so an entry leaves the list in the same commit that wires or removes its
option. Reading a field is necessary for honouring it and does not prove it: each option still
needs a test that shows it changes what the command does.
"""

from __future__ import annotations

import ast
import pathlib

import reward_lens
from reward_lens.api import requests

PACKAGE = pathlib.Path(reward_lens.__file__).resolve().parent

# The package that runs each request, as paths under the installed package.
READERS: dict[str, tuple[str, ...]] = {
    "AuditRequest": ("product/audit/",),
    "TraceRequest": ("product/trace/",),
    "CompareRequest": ("product/compare/",),
    "ForecastIssueRequest": ("product/forecast/",),
    "ForecastResolveRequest": ("product/forecast/",),
    "ForecastLedgerRequest": ("product/forecast/",),
    "ImproveRequest": ("product/improve/",),
    "SeekerProposalRequest": ("product/audit/proposal.py",),
    "ExportRequest": ("product/export/",),
    "ImportRequest": ("product/ingest/",),
    "DoctorRequest": ("product/access/",),
}

# Modules every command passes through. A function there whose parameter is annotated with one
# request class counts for that class only; any other function counts for every class.
SHARED = ("api/__init__.py", "api/_dispatch.py")

IGNORED = "accepted and ignored"
CONSTANT = "a constant: the type allows one value"

# (request class, field) -> why nothing reads it. Remove an entry when its option is wired or
# removed; the test fails until you do.
NOT_READ: dict[tuple[str, str], str] = {
    ("AuditRequest", "outcome"): IGNORED,
    ("AuditRequest", "sandbox"): IGNORED,
    ("AuditRequest", "require_tier"): IGNORED,
    ("AuditRequest", "dry_run"): IGNORED,
    ("AuditRequest", "non_interactive"): IGNORED,
    ("TraceRequest", "only"): IGNORED,
    ("TraceRequest", "max_budget_usd"): IGNORED,
    ("TraceRequest", "sandbox"): IGNORED,
    ("TraceRequest", "require_tier"): IGNORED,
    ("TraceRequest", "run_dir"): IGNORED,
    ("TraceRequest", "name"): IGNORED,
    ("TraceRequest", "non_interactive"): IGNORED,
    ("CompareRequest", "max_budget_usd"): IGNORED,
    ("CompareRequest", "sandbox"): IGNORED,
    ("CompareRequest", "require_tier"): IGNORED,
    ("CompareRequest", "non_interactive"): IGNORED,
    ("ForecastIssueRequest", "resolves_by"): IGNORED,
    ("ForecastIssueRequest", "horizon"): IGNORED,
    ("ForecastIssueRequest", "name"): IGNORED,
    ("ForecastIssueRequest", "non_interactive"): IGNORED,
    ("ForecastResolveRequest", "name"): IGNORED,
    ("ForecastResolveRequest", "non_interactive"): IGNORED,
    ("ForecastLedgerRequest", "since"): IGNORED,
    ("ForecastLedgerRequest", "name"): IGNORED,
    ("ForecastLedgerRequest", "non_interactive"): IGNORED,
    ("ImproveRequest", "only"): IGNORED,
    ("ImproveRequest", "sandbox"): IGNORED,
    ("ImproveRequest", "run_dir"): IGNORED,
    ("ExportRequest", "offline"): IGNORED,
    ("ExportRequest", "non_interactive"): IGNORED,
    ("SeekerProposalRequest", "spend"): CONSTANT,
}

VALIDATOR_DECORATORS = {"field_validator", "model_validator", "validator", "root_validator"}


def request_classes() -> dict[str, type]:
    return {
        name: value
        for name, value in vars(requests).items()
        if isinstance(value, type)
        and issubclass(value, requests.Request)
        and value is not requests.Request
        and name.endswith("Request")
    }


def _is_request_variable(node: ast.AST) -> bool:
    """`req`, `request`, `audit_request`, and the same names as an attribute (`self.request`)."""
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    else:
        return False
    name = name.lstrip("_")
    return name == "req" or name.endswith("request")


def names_read(tree: ast.AST, fields: frozenset[str] = frozenset()) -> set[str]:
    """Attribute names read off a request variable anywhere under `tree`.

    `fields` adds the third rule: a string constant naming one of them, passed in a call that also
    passes a request variable.
    """
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if _is_request_variable(node.value):
                found.add(node.attr)
        elif isinstance(node, ast.Call):
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            if not any(_is_request_variable(argument) for argument in arguments):
                continue
            for argument in arguments:
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    is_getattr = isinstance(node.func, ast.Name) and node.func.id == "getattr"
                    if is_getattr or argument.value in fields:
                        found.add(argument.value)
    return found


def accessors(source: str) -> dict[str, dict[str, set[str]]]:
    """For each class in `source`: its plain methods and properties, and the fields each reads."""
    table: dict[str, dict[str, set[str]]] = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.ClassDef):
            continue
        methods: dict[str, set[str]] = {}
        for item in node.body:
            if not isinstance(item, ast.FunctionDef) or item.name.startswith("__"):
                continue
            decorators = {
                getattr(getattr(d, "func", d), "id", getattr(getattr(d, "func", d), "attr", ""))
                for d in item.decorator_list
            }
            if decorators & VALIDATOR_DECORATORS:
                continue
            methods[item.name] = {
                sub.attr
                for sub in ast.walk(item)
                if isinstance(sub, ast.Attribute)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == "self"
            }
        table[node.name] = methods
    return table


def _annotated_request_classes(function: ast.AST, known: set[str]) -> set[str]:
    named: set[str] = set()
    arguments = function.args
    for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
        if argument.annotation is None:
            continue
        for sub in ast.walk(argument.annotation):
            if isinstance(sub, ast.Name) and sub.id in known:
                named.add(sub.id)
            elif isinstance(sub, ast.Attribute) and sub.attr in known:
                named.add(sub.attr)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                named.update(name for name in known if name in sub.value)
    return named


def unread_fields(package: pathlib.Path = PACKAGE) -> set[tuple[str, str]]:
    classes = request_classes()
    known = set(classes)
    derived = accessors((package / "api" / "requests.py").read_text(encoding="utf-8"))
    roots = tuple({root for group in READERS.values() for root in group})
    trees = {
        relative: ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(package.rglob("*.py"))
        if (relative := path.relative_to(package).as_posix()).startswith(roots)
        or relative in SHARED
    }
    unread: set[tuple[str, str]] = set()
    for name, cls in classes.items():
        fields = frozenset(cls.model_fields)
        read: set[str] = set()
        for relative, tree in trees.items():
            if relative.startswith(READERS[name]):
                read |= names_read(tree, fields)
            elif relative in SHARED:
                functions = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                for function in functions:
                    owners = _annotated_request_classes(function, known)
                    if not owners or name in owners:
                        read |= names_read(function, fields)
        for accessor, touched in derived.get(name, {}).items():
            if accessor in read:
                read |= touched
        unread |= {(name, field) for field in fields if field not in read}
    return unread


def test_every_request_class_names_the_package_that_runs_it() -> None:
    assert sorted(READERS) == sorted(request_classes())
    for name, roots in READERS.items():
        for root in roots:
            assert (PACKAGE / root).exists(), (name, root)


def test_the_fields_nothing_reads_are_exactly_the_listed_ones() -> None:
    unread = unread_fields()
    listed = set(NOT_READ)
    newly_unread = sorted(unread - listed)
    now_read = sorted(listed - unread)
    assert not newly_unread, (
        f"no code reads these request fields, so the options behind them do nothing: "
        f"{newly_unread}. Read the field where the command runs, or remove the option."
    )
    assert not now_read, (
        f"these fields are read now: {now_read}. Remove them from NOT_READ in this commit."
    )


def test_every_listed_field_still_exists() -> None:
    classes = request_classes()
    for name, field in NOT_READ:
        assert name in classes, name
        assert field in classes[name].model_fields, (name, field)


def test_the_scanner_counts_reads_and_only_reads() -> None:
    source = """
def run(request, ctx):
    request.seed = 3
    a = request.path
    b = getattr(request, "tasks", None)
    c = _replay(request, "bank")
    d = ctx.request.offline
    e = other.rungs
    f = helper("name")
    return a, b, c, d, e, f
"""
    fields = frozenset({"seed", "path", "tasks", "bank", "offline", "rungs", "name"})
    assert names_read(ast.parse(source), fields) == {"path", "tasks", "bank", "offline"}


def test_a_property_of_the_request_class_carries_the_fields_it_reads() -> None:
    source = """
class AuditRequest(Request):
    weights: tuple = ()

    @field_validator("weights")
    def _check(cls, value):
        return value

    @property
    def weight_map(self):
        return dict(item.split("=") for item in self.weights)
"""
    assert accessors(source) == {"AuditRequest": {"weight_map": {"weights"}}}
