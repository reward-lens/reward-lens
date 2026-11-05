"""The Countdown example: a real reward bug, the fix, and a training run that learned the bug.

Countdown is a public arithmetic task from reasoning-gym: reach a target number from a set of given
numbers. Its scorer, before upstream fixed it in March 2025, gave full credit to any expression whose
value was the target, whatever numbers it used, so `<answer>24</answer>` scored as well as a real
solution. `write(dest)` puts a whole project on disk: the scorer before the fix, the fixed scorer,
60 tasks, 607 labelled replies, a bank of those replies scored by both scorers, an improve request,
an independent check of whether a reply is right, and the first 30 steps of a GRPO training run on
the scorer before the fix. It runs on CPU, offline, with no key and no model. The upstream licence and
notice, and a note of what was changed, are written beside the graders.
"""

from .writer import MANIFEST, NEXT, write

__all__ = ["MANIFEST", "NEXT", "write"]
