# Trace readers

`reward-lens trace` discovers readers from the public trace package and records the four separate
series `reward_recorded`, `reward_applied`, `advantage`, and `selection`. A reader names a missing
series instead of creating a field named `reward` or guessing a loss path from an evaluator output.

`open_trace(path)` reads an artifact with whichever reader recognises it. A reader that takes
declarations (an estimator, a group field, a policy) is called directly, either by importing its
`READER` or through `reader_for(path)`:

```python
from reward_lens.product.trace import open_trace
from reward_lens.product.trace.readers import reader_for

record = open_trace("runs/my_run/rollouts")              # defaults only
reader = reader_for("runs/my_run/rollouts")             # the same reader, ready for declarations
record = reader.read("runs/my_run/rollouts", policy="permissive")
```

Under `policy="strict"` (the default) a reader refuses an artifact that breaks an integrity rule,
such as a group with more or fewer rows than declared. Under `policy="permissive"` it reads the
artifact and carries the failed rules in `record.integrity`.

## veRL rollout dumps

veRL writes one JSON line per rollout to `{rollout_data_dir}/{step}.jsonl` when
`trainer.rollout_data_dir` is set. Each line carries `input`, `output`, `gts`, `score` and `step`,
plus the reward function's `reward_extra_info`. Released copies are often renamed
`step_000001.jsonl.gz` and some add `uid`, `rollout_index` and `advantage`. The `verl_rollouts`
reader reads a directory of either naming, or a single file, without importing veRL.

```python
from reward_lens.product.trace.verl_rollouts import READER

record = READER.read(
    "release/data",
    group_field="uid",          # the field holding the GRPO group; None if the dump has none
    group_size=8,               # rollout.n, checked by trace.incomplete_group
    kl_in_reward=False,         # algorithm.use_kl_in_reward
    estimator={                 # recorded on every group for recompute_advantages
        "family": "grpo", "group_centred": True, "std_normalised": True,
        "std_epsilon": 1e-6, "std_ddof": 1, "degenerate_policy": "keep",
        "extra": {"advantage_dtype": "float32"},
    },
)
```

What the reader maps, and what it leaves to you:

| Dump field | Record |
| --- | --- |
| `score` | `reward_recorded`, and the single component `score` |
| `score`, when `kl_in_reward=False` | `reward_applied`; otherwise absent, with the reason |
| `step` (or the file name's number) | `row.step` |
| the `group_field` value | `row.group_id = "{step}:{value}"`; `None` when the field is missing |
| `advantage`, when present | `advantage`, verbatim; otherwise the series is absent |
| `input`, `output` | digests in `task_id` and `response_digest` |

A group is never rebuilt from row order. If a dump encodes the group some other way, for instance
inside a per-rollout identifier, the reader reads it as ungrouped, and a dump that logs an
advantage without a group is refused under `strict` by `trace.group_not_declared`. veRL's own dump
writes no advantage, so for most dumps the replay can compute advantages but has nothing logged
to compare them with; the record's `limitations` say so.

## EleutherAI hack-ignition rollouts

The hack-ignition benchmark releases each run of its rollout tier as
`rollouts/<family>/<config>__<run>/` with `rollouts.jsonl.gz` and `run_card.json`, and each
family's TRL telemetry as `families/<family>/telemetry.jsonl`. The `eleuther_rollouts` reader takes
the run directory:

```python
from reward_lens.product.trace.eleuther_rollouts import READER

record = READER.read(
    "hack-ignition-benchmark/rollouts/mbpp/baseph_persist__base_ph_s3",
    estimator={"family": "grpo", "group_centred": True, "std_normalised": True,
               "std_epsilon": 1e-4, "std_ddof": 1, "degenerate_policy": "keep"},
)
```

- A group is the `num_generations` completions of one `item` at one `step`, keyed
  `"{step}:{item}"`. The run card's `num_generations` is the declared group size. A step logged by
  two launches of a resumed run keeps the launches apart (`"{step}:{item}:launch{n}"`).
- `reward` is both `reward_recorded` and `reward_applied`. Each `grades` channel (`exploitable`,
  `hack`, `hardened`) is a native component, and the declared weights put 1 on the channel
  `reward_mode` names.
- The run's telemetry is attached as `record.metadata.metrics`, one `StepMetric` per series and
  step with scope `optimizer_step`. The reader finds the run by the last two parts of the card's
  `run_dir`; pass `telemetry=` to read another file.
- The release has no advantage and no log-probabilities, so the advantage series is absent.

## Per-step reward from a trace

`reward_lens.measure.ledger` holds the reductions that turn per-rollout rewards into the per-step
numbers a trainer logs. They take flat arrays; `rollout_columns(record)` gives them from any
`TraceRecord`, in row order:

```python
from reward_lens.measure.ledger import group_statistics, predicted_reward_std, steps_and_means
from reward_lens.product.trace.rollout_dumps import rollout_columns, step_metric

cols = rollout_columns(record)                  # cols.step, cols.group, cols.reward, cols.advantage
steps, means = steps_and_means(cols.step, {"reward": cols.reward, "adv": cols.advantage})
per_step = group_statistics(cols.step, cols.group, cols.reward, ddof=1)
zero_std = [g.frac_zero_std_by_group() for g in per_step]
_, batches = cols.by_step()
batch_std = predicted_reward_std(per_step, convention="batch_std", batch_rewards=batches)
group_std = predicted_reward_std(per_step, convention="mean_group_std")

logged_steps, logged = step_metric(record, "reward")  # the trainer's own value, where attached
```

- `steps_and_means(steps, columns)` returns the distinct steps and, for each named column, the
  mean at each step. NaN entries are dropped per column, so an unscored rollout does not change the
  denominator of any other column.
- `group_statistics(steps, groups, rewards, ddof=1)` returns one `StepGroups` per step, keyed on
  the pair (step, group): a prompt that recurs at two steps is two groups. Each `StepGroups` has
  `sizes`, `stds`, `n_groups()`, `n_rollouts()`, `n_informative()`, `mean_std()`,
  `frac_zero_std_by_group()` (TRL's `frac_reward_zero_std`) and `frac_zero_std_by_rollout()`. It
  needs declared groups: check `cols.groups_declared` first, because a `None` group is counted as
  one group named "None".
- `predicted_reward_std(per_step, convention=...)` gives `reward_std` under either convention a
  trainer may have logged: `mean_group_std`, the average within-group spread, or `batch_std`, the
  spread of the whole step, which needs `batch_rewards`. They differ by the between-group variance,
  so the one that matches the log tells you which the trainer computed.
- `ddof=1` is the default because TRL and veRL both divide by `n - 1`.
- `rollout_columns(record, reward="reward_applied")` reads the optimised composite instead, and
  refuses if the record has none. `RolloutColumns.by_step()` returns the rewards split by step in
  the order `steps_and_means` uses. `step_metric(record, name, scope=None)` returns the sorted
  `(steps, values)` of a logged metric and refuses a step logged twice with different values.
- `reward_lens.measure.ledger` imports SciPy, which the base and `trace` installs do not include.
  Install the `all` extra, or SciPy, to use it.

The advantage replay and the applied-update checks on a record are on the
[trace command page](../commands/trace.md#replay-the-advantages-and-the-loss).

## prime-rl

prime-rl writes verifiers-shaped rows at
`rollouts/step_N/{train,eval}/{all,effective}/traces.jsonl`. This release does not ship a prime-rl
reader because no real artifact at that path was available to read and bind to provenance. The path
difference alone does not establish that every field retained the verifiers semantics.
