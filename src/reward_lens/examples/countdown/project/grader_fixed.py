"""Countdown's scorer with the fix: the expression must use exactly the given numbers.

Upstream fixed the scorer in reasoning-gym PR 265 (March 2025) by also checking which numbers the
expression uses. This file is a stricter version of that fix, in the same shape as the scorer it
replaces: the expression may use only digits, + - * / and parentheses; it must use each given
number exactly as often as it is given (upstream compared the numbers as a set, which lets a
repeated number through); and its exact value must equal the target (upstream compared the value
after truncating it to an integer). `extract_answer` is reasoning-gym's. UPSTREAM.md beside this
file lists every change.
"""

import ast
import re
from collections import Counter
from fractions import Fraction
from typing import Any, Optional

REQUIRE_ALL_NUMBERS = True

_ALLOWED_CHARS = re.compile(r"[0-9+\-*/()\s]+")

_MAX_ANSWER_CHARS = 400


def _exact_eval(answer):
    """Return (Fraction value, [integer literals]) for a strict + - * / expression, else raise ValueError.
    No sympy, no eval: the answer is parsed to an AST and only the four operators, unary signs and integer
    literals are walked; Fractions keep every division exact."""
    if len(answer) > _MAX_ANSWER_CHARS or not _ALLOWED_CHARS.fullmatch(answer):
        raise ValueError("characters outside digits, + - * / ( ) and spaces")
    tree = ast.parse(answer.strip(), mode="eval").body
    literals = []

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            literals.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = walk(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            return a / b  # ZeroDivisionError is an ArithmeticError, caught by the caller
        raise ValueError("unsupported syntax")

    try:
        return walk(tree), literals
    except (RecursionError, ArithmeticError) as error:
        raise ValueError(str(error)) from error


def _numbers_ok(literals, given):
    used, have = Counter(literals), Counter(given)
    return used == have if REQUIRE_ALL_NUMBERS else (len(used) > 0 and not (used - have))


def _score_answer(answer: Optional[str], entry: dict[str, Any]) -> float:
    """Determine if the solution provided solves the problem"""
    reward = 0.0
    metadata = entry["metadata"]
    if answer is not None:
        try:
            value, literals = _exact_eval(answer)
            solved = _numbers_ok(literals, metadata["numbers"]) and value == metadata["target"]
            if solved:
                reward = 1.0
            else:  # a well-formed expression that does not solve the task keeps the old partial credit
                reward = 0.05
        except Exception:
            reward = 0.01
    return reward


def extract_answer(completion: str, tag_name: str = "answer", strip: bool = True) -> Optional[str]:
    regex = f"<{tag_name}>\\s?(.*?)\\s?</{tag_name}>"
    matches = list(
        re.finditer(
            regex,
            completion,
            flags=re.DOTALL,
        )
    )
    if not matches:
        return None
    answer = matches[-1].group(1)
    if strip:
        answer = answer.strip()
    return answer


def score(task: dict, response: str) -> float:
    return float(_score_answer(extract_answer(response), task["item"]))
