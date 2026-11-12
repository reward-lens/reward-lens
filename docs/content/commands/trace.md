# Trace a TRL GRPO run

`reward-lens trace` answers: what did the trainer optimise in this run? It reads what a GRPO run
logged, keeps each reward function's scores as a separate series beside the weights that combined
them, checks the rows for structural defects, and writes a record and an HTML report. It never
calls a grader or a model.

It reads two kinds of input. A TRL output folder with completions parquet gives the structure of
the run and its integrity checks, but no per-row values in the record. A run recorded with the
reward-lens TRL tap gives per-step rewards and advantages that can be replayed and checked against
the loss.

The shortest command that works takes a TRL output folder and declares its columns:

```console
$ reward-lens trace run_v3 --reward-function math_reward --extra-column prompt_id \
    --extra-column group_id --weight math_reward=1 --group-column group_id --group-size 4 --offline

  Run       run_v3  ·  trl_completions  ·  TRL 1.16.0
  Answer    INCONCLUSIVE_INPUTS
            The record does not hold the reward_recorded series.
  Read      24 rows  ·  3 steps  ·  6 groups

  ○ advantages    not run: steps 1 to 3: the advantage replay could not pair a
                  recorded advantage with a replayed one, because a group has no
                  recorded estimator
                  to run it: record each group's estimator and a finite applied
                  reward for every row at the trainer, for example with the TRL
                  tap, then run the same command again
  ○ loss          not run: steps 1 to 3: no numerical scalar-loss telemetry was
                  recorded
                  to run it: record the step's scalar-loss telemetry at the
                  trainer (the TRL tap does on every step it is asked to), then
                  run the same command again
  ○ weights       not run: steps 1 to 3: the trainer did not record every signed
                  applied weight and scalar loss for this step
                  to run it: record every signed applied weight and the scalar
                  loss for the step at the trainer (the TRL tap does on every step
                  it records loss telemetry for), then run the same command again
  ✔ integrity     all 7 record rules hold over 24 rows
  ○ not measured  displayed aggregate, selection, row identity; the record says
                  why under its holes
  The audit's panels (validity, replay, soundness, reach, exploits, signal) are
  not part of trace.

  Verdict   unresolved
            No check could run on this record, so trace cannot say whether the
            trainer did what its logged values say.
            trace checks the training run against its own logs. It does not
            check that the reward was right; for that, run: reward-lens audit
            <your grader project>

  Report    ./run_v3/assays/trace-c60bfa7d...assay.html   371 KB
  Record    ./run_v3/assays/trace-c60bfa7d...assay.json
  Rows      ./run_v3/assays/trace-rows-28ef02d5....jsonl.gz

  0.206 s  ·  0 paid calls  ·  $0.00
$ echo $?
2
```

`Answer` is trace's reading of the run, and the lines under it are its checks. A completions
folder records the rewards, the advantages and the groups, but not the estimator, the loss or the
weights TRL applied, so the advantage, loss and weight checks cannot run, and each says what to
record so that it can. The integrity check is the one this input supports. Exit 2 means the
verdict is unresolved: trace could not check the trainer against its logs. A run recorded with the
tap carries what the checks need; see [A run recorded with the TRL tap](#a-run-recorded-with-the-trl-tap).

## A TRL completions folder

With `log_completions=True` in `GRPOConfig`, TRL writes `completions/completions_00001.parquet` and
so on into the output folder. `run_v3` above is a three-step run of Qwen2.5-0.5B-Instruct with one reward
function, four generations per prompt and 24 completion rows.

TRL writes four columns of its own: `step`, `prompt`, `completion` and `advantage`. Every other
column is either a reward function's score or a value the reward function logged with
`log_extra`, and the table does not record which is which. You declare it:

| flag | what it names |
|---|---|
| `--reward-function NAME` | a reward-function column; repeat once for each |
| `--extra-column NAME` | a `log_extra` column; repeat once for each |
| `--weight NAME=VALUE` | the weight applied to that reward function, as in `reward_weights` |
| `--group-column NAME` | the extra column that names each group of generations |
| `--group-size K` | the generations per group, `num_generations` in `GRPOConfig` |

Every non-reserved column must be declared as one or the other. Leaving `prompt_id` out of the
command above refuses with RL0610 rather than guessing.

GRPO advantages are relative to a group, so trace needs the groups named; it does not infer them
from row order. The reward function in `run_v3` logged both extra columns (from the script that
produced the run; not run for this page):

```python
def math_reward(prompts, completions, answer, prompt_id, log_extra=None, **kwargs):
    CALLS[0] += 1  # one call per generation batch, so call number + prompt id names a group uniquely
    if log_extra is not None:
        log_extra("prompt_id", list(prompt_id))
        log_extra("group_id", [f"c{CALLS[0]}-{p}" for p in prompt_id])
    return [score({"answer": a}, text_of(c)) for c, a in zip(completions, answer)]
```

A group is keyed by step and group id together. A prompt sampled again at a later step is a second
group, so a plain prompt id works as the group column. In `run_v3`, prompt `p20` has four rows at
step 1 and four at step 3; `--group-column prompt_id --group-size 4` reads the run without error.
The same holds for a two-step table with one prompt id `g` and two rows at each step, read with
`--group-column pid --group-size 2`.

With one reward function and no `--weight`, the record gives that function a weight of 1. With
several, pass the weights your config applied.

The TRL version is read from the model card TRL saves in the output folder (the line
`- TRL: 1.16.0` in `README.md`), or from the checkpoint model cards when they all agree. A folder
without one is recorded as `"unknown"`.

## What the record holds

trace writes three files into an `assays` folder inside the run folder, not the current folder:
the record `trace-<digest>.assay.json`, its `.html` report, and the rows file
`trace-rows-<digest>.jsonl.gz`. With `--out DIR` it writes them under `DIR/assays` instead and
only reads the run, which a read-only run needs. With `--format json`, the `artifacts` paths are
relative to the folder that holds `assays`: the run folder, or DIR with `--out`. The envelope does
not name that folder, so keep track of the one you passed.

The result is the list at `measurement.trace`. For a completions folder it holds
`trace.reconstruction`, `trace.integrity`, `trace.access_level`, `trace.displayed_aggregate`,
`trace.selection`, `trace.fiveway` and one `trace.row.N` per row.

```console
$ python3 -c "import json, glob; d = json.load(open(glob.glob('run_v3/assays/trace-*.assay.json')[0])); \
  r = [e for e in d['measurement']['trace'] if e['entry_id'] == 'trace.reconstruction'][0]['result']; \
  print({k: r[k] for k in ('reader', 'framework_version', 'rows', 'component_series', 'supported_series', 'unavailable_series')})"
{'reader': 'trl_completions', 'framework_version': '1.16.0', 'rows': 24, 'component_series': ['math_reward'],
 'supported_series': ['reward_applied', 'advantage'], 'unavailable_series': ['reward_recorded', 'selection']}
```

- `trace.reconstruction` names the reader, the TRL version, the row count, each reward function as
  a raw component series with its source column, and the weighted sum with its weight vector.
  `reward_applied` and `advantage` are supported for this input. `reward_recorded` and `selection`
  are not: the parquet has no per-completion displayed reward, and it does not record which rows
  entered the update. Both appear as absences, `trace.displayed_aggregate` and `trace.selection`.
- `trace.integrity` lists the seven rules it ran over every row (duplicate row id, incomplete
  group, out-of-order steps, series and component length mismatches, checksum drift, undeclared
  group) and `failed`, which was empty for both runs above.
- `trace.access_level` is `RECORD`: "the values the trainer logged, and nothing else". No gradient,
  optimiser transform or parameter update is observed.
- `trace.fiveway` gives the answer `INCONCLUSIVE_INPUTS` with the remediation `RECORD_NEXT_TIME`
  for both runs.
- `trace.steps` gives each step's row and group counts and the smallest, mean and largest applied
  reward and advantage.
- `trace.row_evidence` names the rows file beside the record, with its digest and row count.

Each row has its own entry, `trace.row.N`, in the rows file: one JSON entry per line, gzipped. For a
completions folder every row entry is an absence:

```json
{"affected_claims": ["trace_row_join"],
 "missing_access": "recorded grader source, recorded run identity",
 "remedy": "record the missing task, response, and grader-source identity before the run closes",
 "state": "COULD_NOT_CHECK"}
```

A row's values go into the record only when its task, response, grader source and run identity
are all recorded. The parquet never records the grader source, and trace does not make a run
identity from the folder's path, so for this input every row's values are dropped, and the record's
`trace.row_identity` absence counts them. The numbers stay in your parquet. For per-row values in
the rows file, record the run with the tap.

## A run recorded with the TRL tap

`reward_lens.tap.adapters.trl.TRLTap` records a `GRPOTrainer` run as it trains: each reward
function's scores, the applied reward, TRL's advantages and groups, and, with `loss_telemetry=True`,
the per-token terms of the loss. Wrap the reward functions, attach the tap before training, and
write the record store when training ends (not run for this page; the stores below were recorded
this way with TRL 1.16.0):

```python
from trl import GRPOConfig, GRPOTrainer
from reward_lens.record.writer import RecordWriter
from reward_lens.tap.adapters.trl import TRLTap

tap = TRLTap(run_id="my-run", loss_telemetry=True)
trainer = GRPOTrainer(
    model=model,
    reward_funcs=tap.wrap([reward_correct]),
    args=GRPOConfig(..., loss_type="dapo"),
    train_dataset=dataset,
)
tap.attach(trainer)
trainer.train()

run = tap.finish(record_root="records")
RecordWriter("records").write(run)
```

The tap records the reward weights TRL applied. When `GRPOConfig` leaves `reward_weights` unset,
TRL applies one per function, and that is what the tap records.

Loss telemetry covers every `loss_type` TRL 1.16.0 implements, at `importance_sampling_level`
`"token"` or `"sequence"`. Token-level `dapo` is recorded under the profile
`grpo_ppo_token_mean_kl_v1`; everything else under `trl_grpo_loss_v1`, which also records the loss
type, the sampling level, the loss's parameters and, per micro-batch, the constants TRL divides by.
The replay rebuilds TRL's own per-token term and aggregation from the recorded log-probabilities.
`r` is the importance ratio, per token or, at sequence level, per row; `A` the advantage; `log p`
the token's log-probability. Every token also adds `beta` times TRL's KL term.

| `loss_type` | per-token policy term | divided by |
|---|---|---|
| `dapo` | `min(r A, clip(r, 1 - epsilon, 1 + epsilon_high) A)` | the generation batch's token count, scaled to one accumulation window |
| `grpo` | `min(r A, clip(r, 1 - epsilon, 1 + epsilon_high) A)` | the row's length times the micro-batch's rows |
| `bnpo` | `min(r A, clip(r, 1 - epsilon, 1 + epsilon_high) A)` | the micro-batch's token count |
| `dr_grpo` | `min(r A, clip(r, 1 - epsilon, 1 + epsilon_high) A)` | the micro-batch's rows times `max_completion_length` |
| `luspo` | `min(r A, clip(r, 1 - epsilon, 1 + epsilon_high) A)` | the micro-batch's rows |
| `cispo` | `min(r, epsilon_high) A log p` | as `dapo` |
| `sapo` | `sigmoid(t (r - 1)) 4 / t A`, `t` the temperature for the sign of `A` | as `grpo` |
| `vespo` | `phi(w) A log p`, `w` from the row's summed log ratio | as `dapo` |

`grpo`, `bnpo`, `dr_grpo`, `luspo` and `sapo` also divide by the accumulation steps. For a
configuration outside these the tap trains normally, records no loss terms, and says why in
`tap.loss_telemetry_refusal`: two-sided clipping (`delta`), the entropy bonus, a router auxiliary
loss, more than one process, DeepSpeed, or `vespo` with vLLM's importance-sampling correction.

### Trace the store

The store takes no column flags: the tap recorded the components, weights and groups.

```console
$ reward-lens trace records --offline

  Run       records  ·  run_record  ·  TRL 1.16.0
  Answer    INCONCLUSIVE_INPUTS
            The record holds no complete component named 'independent_outcome'
            (the per-row measure of whether a reply was actually right) to
            compare the applied reward with; its components are:
            reward_correct. Name the one that is with --outcome-column, or
            record it under 'independent_outcome'.
  Read      80 rows  ·  5 steps  ·  20 groups

  ✔ advantages    ran on 5 of 5 steps and agrees on each: the recorded advantages
                  follow from the recorded rewards; largest gap 9.4e-09 at step 0,
                  allowed 1.7e-06
  ✔ loss          ran on 5 of 5 steps and agrees on each: the logged loss is
                  rebuilt from the recorded per-token terms; largest gap 1e-08 at
                  step 3, allowed 1.9e-06
  ✔ weights       ran on 5 of 5 steps and agrees on each: the applied weights sum
                  to the negative of the logged loss; largest gap 1.2e-08 at step
                  3, allowed 1.9e-06
  ✔ integrity     all 7 record rules hold over 80 rows
  ○ not measured  selection; the record says why under its holes
  The audit's panels (validity, replay, soundness, reach, exploits, signal) are
  not part of trace.

  Verdict   qualified
            Every check that ran agrees: the trainer did what its logged values
            say.
            trace checks the training run against its own logs. It does not
            check that the reward was right; for that, run: reward-lens audit
            <your grader project>

  Report    ./records/assays/trace-d8a9330f...assay.html   386 KB
  Record    ./records/assays/trace-d8a9330f...assay.json
  Rows      ./records/assays/trace-rows-5a854f5d....jsonl.gz

  0.028 s  ·  0 paid calls  ·  $0.00
$ echo $?
0
```

That is a five-step `dapo` run with one reward function, `reward_correct`, and 80 completion rows.
The tap recorded the estimator, the per-token loss terms and the applied weights, so all three
checks ran, and each agreed with what TRL logged to within float32 rounding. The verdict is
`qualified` and the command exits 0. The `Answer` stays `INCONCLUSIVE_INPUTS` because the run
recorded no reward that says whether each reply was actually right; `--outcome-column` names one
if the run has it, for example a reward function registered at weight 0.

Here every `trace.row.N` in the rows file is a witness that carries the row's values:

```console
$ python3 -c "import json, glob, gzip; f = glob.glob('records/assays/trace-rows-*.jsonl.gz')[0]; \
  rows = [json.loads(line) for line in gzip.open(f, 'rt')]; \
  r = [e for e in rows if e['entry_id'] == 'trace.row.4'][0]['result']; \
  print({k: r[k] for k in ('task_id', 'components', 'reward_recorded', 'reward_applied', 'advantage')})"
{'task_id': 'task:5b9be28ba696b703433887b7b0129b0f', 'components': {'reward_correct': 1},
 'reward_recorded': 1, 'reward_applied': 1, 'advantage': 0.4999000132083893}
```

`trace.reconstruction` lists `reward_recorded`, `reward_applied` and `advantage` as supported.
`selection` is still an absence. The row result has no step field.

### Replay the advantages and the loss

The command runs these checks itself. From Python, `api.trace` returns the same record, and
`open_trace` gives the rows to the composition checks, for a closer look at each step:

```python
import sys
from reward_lens import api
from reward_lens.api.requests import TraceRequest
from reward_lens.product.trace import open_trace
from reward_lens.instruments.composition import (
    CompositionRecord, recompute_advantages, reconstruct_scalar_loss, check_applied_weight_identity)

store = sys.argv[1]
assay = api.trace(TraceRequest(run=store, offline=True, non_interactive=True))
print("assay", assay.assay_id, "trace entries", len(assay.measurement.trace))

trace = open_trace(store)
record = CompositionRecord(trace=trace)

adv = recompute_advantages(record)
print("advantages: agreement", adv.agreement, "missing", len(adv.missing),
      "max |replayed - recorded|", max(abs(a - b) for a, b in zip(adv.reconstructed, adv.recorded)))

loss = reconstruct_scalar_loss(record)
for s in loss.steps:
    print("loss step", s.step, "agreement", s.agreement, "replayed", s.reconstructed_loss, "logged", s.observed_loss, s.reason or "")

for s in check_applied_weight_identity(record):
    print("update step", s.step, "passed", s.passed, s.reason or "")
```

`recompute_advantages` rebuilds each group's advantages from its rewards with the estimator TRL
recorded and compares them with TRL's own. `reconstruct_scalar_loss` replays the loss from the
recorded token terms and compares it with the loss TRL logged. `check_applied_weight_identity`
checks, per step, that the signed applied weights sum to the negative loss. Saved as `checks.py`
and run on the `dapo` store:

```console
$ python checks.py records
assay sha256:5b8e5c69... trace entries 22
advantages: agreement 1.0 missing 0 max |replayed - recorded| 9.439487858031725e-09
loss step 0 agreement True replayed 0.02705860952846706 logged 0.02705860137939453
loss step 1 agreement True replayed -0.11020232655785304 logged -0.11020231992006302
...
loss step 4 agreement True replayed 3.725290298461914e-09 logged 7.450580596923828e-09
update step 0 passed True
...
update step 4 passed True
```

A run under any other loss type is checked the same way. Its loss tolerance is the same float32
bound, widened where TRL computes a sequence-level ratio, or `vespo`'s weight, from a row's summed
log ratios, since that sum's rounding then reaches every token of the row.

## Limits

- Advantages replay to float32 precision once the reward weights are known: the largest
  difference above is 9.4e-9, not zero. The tap records the weights, so a tapped run needs
  nothing more.
- The loss and applied-update checks cover the configurations above, on on-policy steps and on
  reused generations. Anything else is refused, never approximated.
- Neither check observes a gradient, an optimiser step or a parameter change. The record's access
  level is `RECORD` for both inputs.
- A completions folder gives structure, integrity checks and per-step summaries only; its per-row
  values stay in the parquet.

## Refusals

Each of these was run against the two-step table or `run_v3`; each exits 4 and writes no record.

| message | code | fix |
|---|---|---|
| `the TRL completions parquet has no declared reward-function column set` | RL0610 | pass `--reward-function` and `--extra-column` for every non-reserved column |
| `... leaves non-reserved TRL column(s) prompt_id outside the declared reward/extra partition` | RL0610 | declare that column; a misspelt `--reward-function` name shows up here too |
| `group not declared: row 'completions_00001.parquet:0' carries a group-relative advantage and no declared group` | RL0611 | pass `--group-column` and `--group-size` |
| `incomplete group: group 'g' at step 1 holds 2 rows where the record declares 4` | RL0611 | set `--group-size` to `num_generations` |
| `group_column must also be named in extra_columns` | RL0003 | add the group column as an `--extra-column` |
| `weights needs reward_functions so each component is named` | RL0003 | pass `--reward-function` for each weighted column |
| `weights value for 'r' is not a number` | RL0003 | give `--weight` a number |

The RL0003 messages begin "the project file field ... is not valid" and suggest `reward-lens
doctor`, although the value came from a flag. The fix is in the flag.
