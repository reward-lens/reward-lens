"""Coverage of the task interval on sparse 0/1 task values, by seeded simulation.

verify/t5b measured `uncertainty_for_tasks` on Bernoulli(0.1) task values at 15 tasks: the studentized
task-cluster bootstrap (3d315c4) covered 0.452, the Rademacher wild cluster bootstrap-t covered 0.798.
The bar here is a floor that separates the two measured values, not a coverage target. It does not
claim nominal coverage: the interval is about 0.80 on sparse 0/1 values at 15 tasks, and the
docstring says so.
"""

from __future__ import annotations

import numpy as np

from reward_lens.instruments.signal.bootstrap import uncertainty_for_tasks

REPLICATES = 400
TASKS = 15
RATE = 0.1
BAR = 0.70


def test_sparse_binary_task_values_keep_coverage_at_fifteen_tasks():
    rng = np.random.default_rng(91000 + TASKS + int(100 * RATE))
    hit = 0
    for r in range(REPLICATES):
        x = rng.binomial(1, RATE, TASKS).astype(float).tolist()
        interval = uncertainty_for_tasks(x, lambda v: float(np.mean(v)), seed=r).interval
        hit += interval[0] <= RATE <= interval[1]
    assert hit / REPLICATES >= BAR, (
        f"coverage {hit / REPLICATES:.3f} on Bernoulli({RATE}) at {TASKS} tasks"
    )
