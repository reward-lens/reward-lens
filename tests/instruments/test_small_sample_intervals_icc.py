"""Coverage of `icc_interval` at 15 to 30 task clusters, on fresh simulated inputs.

Task sizes are uniform on 4 to 12 in every cell. R = 1,000 draws per cell, so the pass line where
the interval should hold is 0.95 - 2.576 * sqrt(0.95 * 0.05 / 1000) = 0.932. The larger runs
behind the docstring (R = 3,000 per cell) measured:

- normal task effects, ICC 0.05 and 0.25, 15 to 30 tasks: 0.938 to 0.953;
- binary rewards, task success rates Beta with mean 0.3 and ICC 0.2: 0.921 to 0.933, so that cell
  asserts the measured floor loosened to 0.90 rather than the nominal level.
"""

from __future__ import annotations

import math
import random
from typing import NamedTuple

import pytest

from reward_lens.instruments.signal.clustering import effective_sample_size, icc_interval

R = 1000
PASS_LINE = 0.95 - 2.576 * math.sqrt(0.95 * 0.05 / R)


class Row(NamedTuple):
    task_id: str
    reward_applied: float | None


def _normal_rows(rng: random.Random, tasks: int, icc: float) -> list[Row]:
    between = math.sqrt(icc / (1.0 - icc))
    rows = []
    for t in range(tasks):
        effect = rng.gauss(0.0, between)
        rows.extend(Row(f"t{t}", effect + rng.gauss(0.0, 1.0)) for _ in range(rng.randint(4, 12)))
    return rows


def _binary_rows(rng: random.Random, tasks: int, icc: float, mean: float = 0.3) -> list[Row]:
    concentration = 1.0 / icc - 1.0
    rows = []
    for t in range(tasks):
        rate = rng.betavariate(mean * concentration, (1.0 - mean) * concentration)
        rows.extend(
            Row(f"t{t}", float(rng.random() < rate)) for _ in range(rng.randint(4, 12))
        )
    return rows


def _coverage(draw, tasks: int, icc: float, seed: int) -> float:
    rng = random.Random(seed)
    hits = 0
    for _ in range(R):
        interval = icc_interval(draw(rng, tasks, icc))
        assert interval is not None
        hits += interval[0] <= icc <= interval[1]
    return hits / R


@pytest.mark.parametrize("tasks", [15, 30])
@pytest.mark.parametrize("icc", [0.05, 0.25])
def test_the_f_interval_holds_95_percent_on_normal_effects_with_unequal_sizes(tasks, icc) -> None:
    coverage = _coverage(_normal_rows, tasks, icc, seed=7100 + tasks + int(icc * 100))
    assert coverage >= PASS_LINE, coverage


@pytest.mark.parametrize("tasks", [15, 30])
def test_on_binary_rewards_the_interval_holds_only_its_measured_floor(tasks) -> None:
    coverage = _coverage(_binary_rows, tasks, 0.2, seed=8200 + tasks)
    assert coverage >= 0.90, coverage


def test_the_level_argument_moves_the_interval_and_the_point_sits_inside() -> None:
    rows = _normal_rows(random.Random(5), 20, 0.25)
    narrow = icc_interval(rows, level=0.80)
    default = icc_interval(rows)
    wide = icc_interval(rows, level=0.99)
    assert wide[0] < default[0] < narrow[0] and narrow[1] < default[1] < wide[1]
    point = effective_sample_size(rows).icc_raw
    assert narrow[0] <= point <= narrow[1]


def test_no_interval_below_fifteen_tasks() -> None:
    assert icc_interval(_normal_rows(random.Random(6), 14, 0.25)) is None
    assert icc_interval(_normal_rows(random.Random(6), 15, 0.25)) is not None
