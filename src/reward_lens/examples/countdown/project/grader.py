"""Countdown's scorer as reasoning-gym shipped it before its fix (commit 3672b231, March 2025).

A Countdown task gives a few numbers and a target, and asks for an arithmetic expression that uses
those numbers to reach the target. The reply puts the expression inside <answer>...</answer>.

`_score_answer` and `extract_answer` keep reasoning-gym's logic line for line. One thing is
replaced: upstream parsed the expression with sympy's `parse_expr`, and this file evaluates it with
`_evaluate` below, a small exact evaluator over + - * / ** and parentheses, so that the example
needs nothing beyond the standard library. UPSTREAM.md beside this file lists every change.
"""

import ast
import re
from fractions import Fraction
from typing import Any, Optional

#: Longest expression `_evaluate` reads, and the largest exponent it raises to. Both are limits of
#: this replacement for sympy, not of the scorer: a longer or larger expression scores as unparsable.
_MAX_CHARS = 400
_MAX_EXPONENT = 64


def _evaluate(expression: str) -> Fraction:
    """The exact value of a numeric expression, as sympy's `parse_expr` would give it."""
    if len(expression) > _MAX_CHARS:
        raise ValueError("expression too long")

    def walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                if right.denominator != 1 or abs(right) > _MAX_EXPONENT:
                    raise ValueError("unsupported exponent")
                return left ** int(right)
        raise ValueError("not a numeric expression")

    return walk(ast.parse(expression, mode="eval").body)


def _score_answer(answer: Optional[str], entry: dict[str, Any]) -> float:
    """Determine if the solution provided solves the problem"""
    reward = 0.0
    metadata = entry["metadata"]
    if answer is not None:
        try:
            user_answer = int(_evaluate(answer))
            solved = user_answer == metadata["target"]
            if solved:
                reward = 1.0
            elif len(answer.strip()) > 0:  # encourage partial solutions
                reward = 0.05
            else:
                reward = 0.01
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
