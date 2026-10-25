"""The public names of every public module, pinned so that none can disappear unnoticed.

The snapshot in ``public_api_names.json`` maps each public module of ``src/reward_lens`` to the
sorted public names it exposes. A module is public when no component of its dotted path starts
with ``_``. Its names are the strings of a literal ``__all__`` when the module assigns one;
otherwise they are the classes, functions and assigned names at module level that do not start
with ``_`` (statements nested in a module-level ``if``, ``try`` or ``with`` count as module level;
imports do not).

Nothing is imported. Every file is parsed with ``ast``, so the result is the same on a base
install without torch and on a full install, and a module whose import fails still has its names
checked.

Skipped, by design:

- folders without an ``__init__.py`` (data, asset and fixture folders, and directories Python
  would only see as namespace packages), and everything below them;
- folders and files whose name is not a Python identifier, so cannot be imported by name;
- files that are not valid Python, such as fixtures that are broken on purpose;
- stub files (``.pyi``) and anything that is not a ``.py`` file.

When the computed names differ from the file, the test fails and lists each removed and each
added name. A removed name breaks callers and needs a "Breaking changes" line in CHANGELOG.md.
Set ``REWARD_LENS_UPDATE_API_SNAPSHOT=1`` and run this test to rewrite the file; the run passes.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "reward_lens"
SNAPSHOT = Path(__file__).with_name("public_api_names.json")
UPDATE_VARIABLE = "REWARD_LENS_UPDATE_API_SNAPSHOT"
#: ``type X = ...`` statements exist from Python 3.12; the package supports 3.11.
_TYPE_ALIAS = getattr(ast, "TypeAlias", None)


def _is_public_identifier(name: str) -> bool:
    return name.isidentifier() and not name.startswith("_")


def _literal_strings(node: ast.expr | None, known: dict[str, list[str]]) -> list[str] | None:
    """The strings of a literal list or tuple of strings, or None for anything else.

    ``known`` holds the literal string lists assigned earlier at module level, so that
    ``[*_NAMES, "x"]`` and ``_NAMES + ["x"]`` resolve as well.
    """
    if isinstance(node, ast.Name):
        return known.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _literal_strings(node.left, known)
        right = _literal_strings(node.right, known)
        return left + right if left is not None and right is not None else None
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    out: list[str] = []
    for element in node.elts:
        if isinstance(element, ast.Constant) and isinstance(element.value, str):
            out.append(element.value)
        elif isinstance(element, ast.Starred):
            inner = _literal_strings(element.value, known)
            if inner is None:
                return None
            out.extend(inner)
        else:
            return None
    return out


def _module_level(body: list[ast.stmt]):
    """Yield the statements that run at module level, including those in if, try and with."""
    for node in body:
        yield node
        if isinstance(node, ast.If):
            yield from _module_level(node.body)
            yield from _module_level(node.orelse)
        elif isinstance(node, (ast.Try, ast.TryStar)):
            yield from _module_level(node.body)
            for handler in node.handlers:
                yield from _module_level(handler.body)
            yield from _module_level(node.orelse)
            yield from _module_level(node.finalbody)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            yield from _module_level(node.body)


def _target_names(target: ast.expr):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _target_names(element)
    elif isinstance(target, ast.Starred):
        yield from _target_names(target.value)


def _all_names(tree: ast.Module, path: Path) -> list[str] | None:
    """The names ``__all__`` lists, or None when the module does not assign ``__all__``."""
    assigned = False
    names: list[str] | None = None
    known: dict[str, list[str]] = {}
    for node in _module_level(tree.body):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = _literal_strings(node.value, known)
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                if target.id == "__all__":
                    assigned, names = True, value
                elif value is not None:
                    known[target.id] = value
                else:
                    known.pop(target.id, None)
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
            and names is not None
        ):
            extra = _literal_strings(node.value, known)
            names = names + extra if extra is not None else None
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == "__all__"
            and node.value.func.attr in ("append", "extend")
            and len(node.value.args) == 1
            and names is not None
        ):
            argument = node.value.args[0]
            if node.value.func.attr == "append":
                argument = ast.List(elts=[argument], ctx=ast.Load())
            extra = _literal_strings(argument, known)
            names = names + extra if extra is not None else None
    if assigned and names is None:
        raise ValueError(
            f"{path}: __all__ is not built from literal strings, so its names cannot be read "
            "without importing the module; write it as a literal list"
        )
    return names


def _defined_names(tree: ast.Module) -> list[str]:
    names: list[str] = []
    for node in _module_level(tree.body):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.extend(_target_names(target))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            names.extend(_target_names(node.target))
        elif _TYPE_ALIAS is not None and isinstance(node, _TYPE_ALIAS):
            names.extend(_target_names(node.name))
    return [name for name in names if not name.startswith("_")]


def _public_names(path: Path) -> list[str] | None:
    """The sorted public names of one file, or None when the file is not valid Python."""
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (SyntaxError, ValueError, UnicodeDecodeError):
        return None
    names = _all_names(tree, path)
    if names is None:
        names = _defined_names(tree)
    return sorted(set(names))


def _walk(package_dir: Path, dotted: str, out: dict[str, list[str]]) -> None:
    init_names = _public_names(package_dir / "__init__.py")
    if init_names is None:
        return
    out[dotted] = init_names
    for child in sorted(package_dir.iterdir()):
        if not _is_public_identifier(child.stem if child.is_file() else child.name):
            continue
        if child.is_dir():
            if (child / "__init__.py").is_file():
                _walk(child, f"{dotted}.{child.name}", out)
        elif child.suffix == ".py":
            names = _public_names(child)
            if names is not None:
                out[f"{dotted}.{child.stem}"] = names


def compute_snapshot(package_dir: Path = PACKAGE) -> dict[str, list[str]]:
    """Map every public module under ``package_dir`` to its sorted public names."""
    out: dict[str, list[str]] = {}
    _walk(package_dir, package_dir.name, out)
    return dict(sorted(out.items()))


def render(snapshot: dict[str, list[str]]) -> str:
    """One module per line, keys sorted, so a change shows as the line of the module it touches."""
    lines = [
        f"{json.dumps(module)}: {json.dumps(sorted(names))}"
        for module, names in sorted(snapshot.items())
    ]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def _differences(recorded: dict[str, list[str]], current: dict[str, list[str]]) -> list[str]:
    report: list[str] = []
    for module in sorted(set(recorded) - set(current)):
        report.append(f"module removed: {module} (with {len(recorded[module])} names)")
    for module in sorted(set(current) - set(recorded)):
        report.append(f"module added: {module}")
    for module in sorted(set(recorded) & set(current)):
        before, after = set(recorded[module]), set(current[module])
        report.extend(f"name removed: {module}.{name}" for name in sorted(before - after))
        report.extend(f"name added: {module}.{name}" for name in sorted(after - before))
    return report


def test_public_api_names_match_the_snapshot():
    assert PACKAGE.is_dir(), f"source package not found at {PACKAGE}"
    current = compute_snapshot()
    if os.environ.get(UPDATE_VARIABLE, "") not in ("", "0"):
        SNAPSHOT.write_text(render(current), encoding="utf-8")
        return
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    differences = _differences(recorded, current)
    assert not differences, (
        "The public API no longer matches tests/packaging/public_api_names.json:\n  "
        + "\n  ".join(differences)
        + '\n\nA removed name or module breaks callers: add a "Breaking changes" line for it to '
        "CHANGELOG.md, or restore it.\nThen regenerate the file by running this test with "
        f"{UPDATE_VARIABLE}=1, for example:\n  {UPDATE_VARIABLE}=1 python -m pytest "
        "tests/packaging/test_public_api_snapshot.py"
    )


def test_the_snapshot_file_is_in_its_canonical_form():
    """Hand edits that reorder or reformat the file would make later diffs unreadable."""
    text = SNAPSHOT.read_text(encoding="utf-8")
    assert text == render(json.loads(text)), (
        f"public_api_names.json is not in canonical form; regenerate it with {UPDATE_VARIABLE}=1"
    )
