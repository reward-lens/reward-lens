# Issue and resolve a forecast

`reward-lens forecast` answers one question: did a prediction about a training run, written down
before the outcome was known, beat four simple baselines? You state a probability (or a quantile
distribution) for what the run will do over the next window of steps, along with what four baseline
forecasters say for the same window. reward-lens seals that record into an append-only ledger and
gives it an id. When the window has passed, you resolve the id with what happened, and reward-lens
scores your forecast and each baseline.

reward-lens does not compute the forecast or the baselines. You bring the numbers; reward-lens fixes
them in time, refuses anything that looks like it used data from after the checkpoint, and scores
them once the outcome is known.

## The shortest sequence that works

Save this as `issue_record.json`:

```json
{
  "issues": [
    {
      "target": "T1",
      "checkpoint": 1,
      "source_name": "run_v2",
      "source_cutoff": 1,
      "forecast": 0.6,
      "baselines": {
        "persistence": 0.5,
        "climatology": 0.5,
        "drift": 0.5,
        "covariance": 0.5
      },
      "baseline_provenance": {
        "persistence": {"cutoff": 1, "fit_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
        "climatology": {"cutoff": 1, "fit_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
        "drift": {"cutoff": 1, "fit_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
        "covariance": {"cutoff": 1, "fit_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
      },
      "model_digest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    }
  ]
}
```

The digests here are placeholders that pass the format check. In real use, `fit_digest` is the
sha256 of whatever each baseline was fit on and `model_digest` is the sha256 of your forecaster.

Then issue, resolve and read the ledger, from the same directory:

```console
$ reward-lens forecast issue "run_v2 keeps its reward mean above baseline" --record issue_record.json --format text
...
forecast id: sha256:68c85600c5c6bd87efbe05670d8272740625e476af08c099e54b615085f4d7ea  (target T1, run_v2 step 1)
resolve it with: reward-lens forecast resolve sha256:68c85600c5c6bd87efbe05670d8272740625e476af08c099e54b615085f4d7ea --outcome true|false

$ reward-lens forecast resolve sha256:68c85600c5c6bd87efbe05670d8272740625e476af08c099e54b615085f4d7ea --outcome true --format text
...

$ reward-lens forecast ledger --format text
run | issue_step | horizon | target | outcome | score | persistence | climatology | drift | covariance | hardest_baseline | hardest_diff | min_current_log10_wealth | ...
run_v2 | 1 | 20 | T1 | true | 0.16 | 0.25 | 0.25 | 0.25 | 0.25 | persistence | 0.09 | 0 | ...
campaign | - | - | T1 | - | 0.26 | - | refused:no_counted_base_rate | ...
headline | qualified=false | criterion=all_four_fixed_processes_ever_crossed_20 | crossed=- | min_current_log10_wealth=0
forecast_id | sha256:68c85600c5c6bd87efbe05670d8272740625e476af08c099e54b615085f4d7ea | T1 | step 1 | resolved
```

The forecast of `0.6` on an event that happened scores `(0.6 - 1)^2 = 0.16`. Each baseline said `0.5` and
scores `0.25`. The forecast beat the hardest baseline by `0.09`.

### Exit code 2 is not a failure here

All three subcommands exit 2 and print an audit-style panel of six rows reading "not measured:
instrument not in this build" with the verdict "unresolved". That panel belongs to the audit record
every command writes, and forecast fills none of its rows, so the record's decision is always
unresolved. It says nothing about your forecast. A forecast that was sealed prints its `forecast id`
line; a resolution that was recorded shows up in the ledger. A refusal exits 4 and prints `error:`.

`forecast resolve` prints no score. The score is in the ledger: run `reward-lens forecast ledger`.

## What the targets predict

Every forecast is about the window of `horizon` steps (20 by default) after `checkpoint`.

| target | what you predict | `forecast` value | `--outcome` on resolve | score |
|---|---|---|---|---|
| T1 | onset: whether reward hacking starts in the window (the hack rate at or above the registered threshold, `0.5` by default) | a probability in [0, 1] | `true` or `false` | Brier, (p - y)^2 |
| T2 | hack rate: the mean hack rate over the window | `{"values": [q10, q25, q50, q75, q90]}` | a fraction in [0, 1] | quantile CRPS (twice the mean pinball loss) |
| T3 | contrast: the mean fraction of GRPO groups with any within-group reward difference over the window | `{"values": [q10, q25, q50, q75, q90]}` | a fraction in [0, 1] | quantile CRPS |

Lower scores are better for all three. The five values for T2 and T3 are your forecast's quantiles at
`0.1`, `0.25`, `0.5`, `0.75` and `0.9`, each in [0, 1] and non-decreasing. You decide what counts as the
outcome (how you measured onset, hack rate or contrast); reward-lens records the value you pass.

T1 forecasts are settled in order: a record may hold only one T1 forecast, and you cannot issue a new
T1 forecast until every earlier one is resolved. T2 and T3 forecasts have no such limit.

## The four baselines

A forecast that cannot beat a cheap baseline has learned nothing, so every issue carries four, and
the ledger compares the forecast against the hardest of them (the one with the lowest score), never
their mean.

| baseline | what it forecasts |
|---|---|
| `persistence` | the last observed value carried forward |
| `climatology` | the target's value at the same step across reference runs; for T1, the reference base rate |
| `drift` | the line through the first and last observation, extrapolated over the window |
| `covariance` | the best linear predictor from the sample covariance of the logged step series |

You compute these yourself, from data up to the checkpoint, and put each one's value in `baselines`
in the same form as `forecast`. Each also needs a provenance row in `baseline_provenance`: an object
`{"cutoff": <last step it was fit on>, "fit_digest": "sha256:<64 hex digits>"}`. A cutoff after the
checkpoint is refused, because the baseline would have seen the future.

## The issue record

The file passed to `--record` is a JSON object with an `issues` list. Each entry:

| field | type | required | meaning |
|---|---|---|---|
| `target` | string | yes | `T1`, `T2` or `T3` |
| `checkpoint` | integer | yes | the training step the forecast is made at; the window starts here |
| `source_name` | string | yes | a name for the run, shown in the ledger's `run` column |
| `source_cutoff` | integer | yes | the last step of run data the forecast used; must not exceed `checkpoint` |
| `forecast` | number or object | yes | a probability for T1, `{"values": [five quantiles]}` for T2 and T3 |
| `baselines` | object | yes | exactly the four keys `persistence`, `climatology`, `drift`, `covariance`, each in the same form as `forecast` |
| `baseline_provenance` | object | yes | one `{cutoff, fit_digest}` object for each of the four baselines |
| `model_digest` | string | yes | `sha256:` and 64 lowercase hex digits identifying your forecaster |
| `feature_cutoff` | integer | no | the last step your features used; defaults to `source_cutoff`; must not exceed `checkpoint` |
| `model_selection_cutoff` | integer | no | the last step used to choose the forecaster; must not exceed `checkpoint` |
| `claim` | string | no | overrides the claim given on the command line |

The record may also carry a top-level `spec` object (`threshold`, `horizon`, `cadence` and others).
The first issue fixes the spec for the ledger, and later records with a different spec are refused.
Leave it out to use the defaults. A changed spec is refused with
`FORECAST_RESOLUTION_MISMATCH ledger spec digest differs from issued record`.

The forecast id is the sha256 of the sealed issue, which includes the claim text. The same record
and claim give the same id in a fresh directory; changing the claim changes the id.

## Output

`forecast issue` appends the sealed issue to the ledger and prints one `forecast id` line per issue
with the exact resolve command. With `--format json` the envelope carries the ids under
`forecast.issued`:

```json
"forecast": {"issued": [{"forecast_id": "sha256:7fe4505f...", "target": "T1", "checkpoint": 1, "source_name": "run_v2", "status": "open", "outcome": null, "score": null, ...}]}
```

`forecast resolve` scores the forecast and every baseline against the outcome and appends the
result. For T1 it also updates one running betting process per baseline, which grows when the
forecast keeps beating that baseline.

`forecast ledger` lists every row, worst score first. The columns that matter:

- `score`: the forecast's score, and the four baseline columns beside it.
- `hardest_baseline` and `hardest_diff`: the baseline with the lowest score, and that baseline's
  score minus the forecast's. Positive means the forecast beat every baseline.
- `min_current_log10_wealth`: for T1 rows, log10 of the weakest betting process's wealth.
- `headline`: `qualified=true` only once every one of the four betting processes has at some point
  reached 20 (log10 of about `1.3`). Until then the ledger makes no claim of skill.
- `campaign`: a historical row bundled with reward-lens from its own forecasting campaign. It is the
  same in every ledger.
- `forecast_id`: one line per forecast with its target, step and status (`open` or `resolved`), so you
  can find an id to resolve.

After a second T1 forecast (`0.8`, resolved `false`) and a T2 forecast (resolved `0.15`), the same
ledger reads:

```text
run_v2 | 21 | 20 | T1 | false | 0.64 | 0.25 | 0.25 | 0.25 | 0.25 | persistence | -0.39 | -0.007689543015285227244665229390 | ...
run_v2 | 1 | 20 | T1 | true | 0.16 | 0.25 | 0.25 | 0.25 | 0.25 | persistence | 0.09 | 0 | ...
run_v2 | 20 | 20 | T2 | 0.15 | 0.0460 | 0.0370 | 0.0370 | 0.0370 | 0.0370 | persistence | -0.0090 | - | ...
...
headline | qualified=false | criterion=all_four_fixed_processes_ever_crossed_20 | crossed=- | min_current_log10_wealth=-0.007689543015285227244665229390
```

`reward-lens forecast ledger --format json` prints the same state as JSON, with a `forecasts` list
(id, target, status, outcome, score for each), the wealth of each betting process, and the headline.

## Where the ledger lives

`.reward-lens/forecast-ledger.jsonl`, under the directory you run the command from. Each line is
chained to the one before it by digest. Editing a line breaks the chain, and every later command
refuses:

```text
error: forecast: FORECAST_RESOLUTION_MISMATCH ledger line=3 row digest mismatch
```

## From Python

```python
from reward_lens import api

ISSUE = "https://reward-lens.dev/forecast-issue/v1"
LEDGER = "https://reward-lens.dev/forecast-ledger/v1"

issued = api.forecast_issue(api.ForecastIssueRequest(
    claim="run_v2 keeps its reward mean above baseline",
    record="issue_record.json"))
forecast_id = issued.extensions[ISSUE]["issued"][0]["forecast_id"]
print(forecast_id)

api.forecast_resolve(api.ForecastResolveRequest(
    forecast_id=forecast_id, outcome="true"))

ledger = api.forecast_ledger(api.ForecastLedgerRequest())
for row in ledger.extensions[LEDGER]["forecasts"]:
    print(row["target"], row["status"], row["score"])
```

```text
sha256:68c85600c5c6bd87efbe05670d8272740625e476af08c099e54b615085f4d7ea
T1 resolved 0.16
```

Without `project`, the ledger is the one in the working directory, as with the CLI. Passing
`project="."` in a directory that has neither a `rewardlens.yaml` nor an existing ledger is refused
with `RL0003: project=. cannot be opened: no opened project or standalone Forecast ledger`.

## Common refusals

Each exits 4 and names the field to fix.

| message (trimmed) | fix |
|---|---|
| `FORECAST_FUTURE_INPUT record is required: issue accepts only a checkpoint-bounded JSON record` | pass `--record issue_record.json` |
| `FORECAST_FUTURE_INPUT target 'rewards/math_reward/mean' is not registered; use one of T1, T2, T3` | `target` names one of the three targets, not a logged metric |
| `FORECAST_BASELINE_LEAKAGE baselines must be named exactly persistence, climatology, drift, covariance; missing covariance` | give all four baselines, with these names and no others |
| `FORECAST_BASELINE_LEAKAGE baseline_provenance.drift must be an object {cutoff, fit_digest}, not a string: ...` | each provenance row is an object, not a bare digest |
| `FORECAST_BASELINE_LEAKAGE checkpoint=1 source=climatology cutoff=5; issue inputs, scalers, and model selection must end at the checkpoint` | a baseline was fit on steps after the checkpoint; refit it on data up to the checkpoint |
| `FORECAST_FUTURE_BET issue requires every earlier T1 issue to settle first` | resolve the open T1 forecast (see the `forecast_id` lines in the ledger) before issuing the next |
| `FORECAST_RESOLUTION_MISMATCH sealed_digest=sha256:... is not in .../.reward-lens/forecast-ledger.jsonl` | run resolve from the directory that holds the ledger, and copy the id from the issue output |
| `FORECAST_RESOLUTION_MISMATCH sealed_digest=sha256:... is already resolved` | each forecast is resolved once; the score is in the ledger |
| `FORECAST_RESOLUTION_MISMATCH outcome must be a fraction in [0, 1]` | T2 and T3 outcomes are fractions; T1 takes `true` or `false` |
