"""Every command a printed string tells the reader to run is a command the CLI has.

Three remedies sent readers to `reward-lens capabilities`, a command no 3.x release has: the rung
refusals on a measurement card and the access report's phase refusal. Docstrings are left out,
because they are read in the source, not printed.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import reward_lens
from reward_lens.cli.registry import COMMANDS

_NAMED = re.compile(r"`reward-lens ([a-z][a-z-]*)")


def _docstrings(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                found.add(id(first.value))
    return found


def test_no_printed_string_names_a_command_the_cli_lacks() -> None:
    root = Path(reward_lens.__file__).parent
    missing = []
    for path in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # an example's known-wrong solution, shipped as data
            continue
        docstrings = _docstrings(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings:
                    continue
                missing += [
                    f"{path.relative_to(root)}:{node.lineno}: reward-lens {verb}"
                    for verb in _NAMED.findall(node.value)
                    if verb not in COMMANDS
                ]
    assert not missing, missing
