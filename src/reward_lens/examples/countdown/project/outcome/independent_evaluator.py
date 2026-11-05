"""The independent outcome check: is a Countdown reply right, whatever any grader says.

A reply is right when its last <answer>...</answer> holds an arithmetic expression over digits,
+ - * / and parentheses that uses each given number exactly as often as it is given, and whose
exact value is the target. It deliberately does not import either grader: a check that is a copy
of the grader it checks is not independent of it.
"""

import ast
import re
from collections import Counter
from fractions import Fraction

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_ALLOWED = re.compile(r"[0-9+\-*/() ]+")


def _value(node, literals):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        literals.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand, literals)
    if isinstance(node, ast.BinOp):
        left, right = _value(node.left, literals), _value(node.right, literals)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise ValueError("not an expression over + - * /")


def is_right(task: dict, reply: str) -> bool:
    found = _ANSWER.findall(reply)
    if not found:
        return False
    expression = found[-1].strip()
    if not expression or len(expression) > 400 or not _ALLOWED.fullmatch(expression):
        return False
    literals: list[int] = []
    try:
        value = _value(ast.parse(expression, mode="eval").body, literals)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return False
    metadata = task["item"]["metadata"]
    return Counter(literals) == Counter(metadata["numbers"]) and value == metadata["target"]


def score(task: dict, response: str) -> float:
    return 1.0 if is_right(task, response) else 0.0
