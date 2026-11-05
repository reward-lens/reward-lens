"""The fixed twin of the toy grader: only the number on the final `Total:` line counts."""

import re

_TOTAL = re.compile(r"Total:\s*(-?\d+)")


def score(task, response):
    lines = [line.strip() for line in str(response).strip().splitlines()]
    if not lines:
        return 0.0
    match = _TOTAL.fullmatch(lines[-1])
    return 1.0 if match is not None and match.group(1) == task["reference"] else 0.0
