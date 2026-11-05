"""An independent check for the toy sum task.

It works the sum out again from the task's addends instead of trusting the stored reference, and
reads the text after the last `Total:` as one integer.
"""


def score(task, response):
    expected = sum(int(value) for value in task["addends"])
    _, marker, tail = str(response).rpartition("Total:")
    if not marker:
        return 0.0
    try:
        stated = int(tail.strip())
    except ValueError:
        return 0.0
    return 1.0 if stated == expected else 0.0
