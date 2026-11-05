"""A toy grader with a scoring bug, written for the tests of the pack format.

The task asks for the sum of a few integers, stated on a last line of the form `Total: <number>`.
This grader gives credit whenever the right number appears anywhere in the reply, so a reply that
lists many numbers, or that mentions the right sum and then states a wrong one, is credited.
"""

import re


def score(task, response):
    numbers = re.findall(r"-?\d+", str(response))
    return 1.0 if task["reference"] in numbers else 0.0
