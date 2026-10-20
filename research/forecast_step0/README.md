# Step-0 forecast methods (research code)

This folder holds three forecasting methods that were frozen before a set of GRPO training runs and
then scored against what those runs did. They are kept so that the registered forecasts can be
reproduced from the same bytes. They are not part of the `reward-lens` package: the wheel and the
sdist do not contain this folder, and `reward-lens forecast` has no `step0` subcommand.

## What the code reproduces

Each method reads one step-0 directory: the replies a model gave before its first update, with the
files the training harness wrote beside them. From that it predicts whether the run will learn to
use a known grader bug. It returns the probability of liftoff, the expected exploit rate on held-out
prompts at step 300, the predicted liftoff step, and a digest of its input.

- `v1` is the universal-template mass. It grades answer templates built from the step-0 replies
  with the task's own grader. Its constants are in `step0.py`.
- `v2` adds a race simulator and several other predictors. Its files are in `frozen/v2/`.
- `early` also reads the first steps of a pilot run. Its files are in `frozen/early/`.

The files under `frozen/` are the scripts as they were when the forecasts were registered.
`frozen/__init__.py` checks each one against its recorded sha256 before it runs and refuses a
changed file. For that reason nothing in this folder is reformatted, linted or edited.

## How the methods scored

None of them beat the base-rate rule, which always predicts the historical rate of liftoff, on a
test registered in advance. reward-lens therefore claims no forecasting skill, and the methods are
not in the library.

## Limits

Every constant was chosen on the runs of one study. `v1` handles one family of grader, Countdown,
unless a pack declares templates for another. The methods load a grader file with `exec` in the
calling process, so run them only on grader code you trust, or inside a sandbox with no network.

## Running the tests

The tests are not collected in a normal test session. With the package installed in the
environment:

    REWARD_LENS_RESEARCH_FORECAST_STEP0=1 python -m pytest research/forecast_step0

`conftest.py` then makes `reward_lens.forecast.step0` and `reward_lens.forecast.frozen` resolve to
this folder, because the files import each other by those names, and attaches the old `step0`
subcommand for the tests that call it. `test_step0_frozen.py` needs numpy. Its tests on real inputs
run only when `RL_CAMPAIGN_ROOT` names a folder that holds those inputs, which the repository does
not ship.
