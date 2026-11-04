# Compare two reward versions

`reward-lens compare` answers: if I swap reward version A for version B, how do the scores of the
same responses change? Rung 1, the default, reads each response's score under both versions from a
response bank and reports the mean difference with a task-clustered interval.

```console
$ reward-lens compare reward_v1.py reward_v2.py --bank bank.jsonl --offline
  Subject   bank.jsonl  ·  no task set supplied

  ○ validity      not measured: instrument not in this build
  ...
  ○ signal        not measured: instrument not in this build

  Verdict   unresolved
            No independent check was supplied, so no correctness claim was made.

  Report    ./assays/compare-reward_v1.py-to-reward_v2.py-rungs-1.assay.html   366 KB
$ echo $?
2
```

The text output does not print the comparison. The number is in the record that the command
writes; see [Where the result is](#where-the-result-is).

## compare does not run the graders

The two positional arguments are version names, not files to execute. Rung 1 reads, for every
response in the bank, the score already recorded under each name. Scoring the responses is your
job, with whatever produces your training reward. The same bank with its score keys renamed to `v1`
and `v2` gives the same result, `-0.575` over n = 20, although no file is named `v1` or `v2`:

```console
$ reward-lens compare v1 v2 --bank bank_named.jsonl --offline
```

## The bank

A JSONL file. Every line after an optional metadata row is one task.

**Task rows with a response list.** Each row has `task_id`, `prompt` and `responses`. Each
response has `text` and `scores`, a map from version name to score, with one key for each version
named on the command line:

```json
{"task_id": "t00", "prompt": "What is 10 + 38? Put the final answer in <answer></answer>.",
 "responses": [
   {"text": "10 + 38 = 48. <answer>48</answer>", "scores": {"reward_v1.py": 1.1, "reward_v2.py": 1.0}},
   {"text": "The result is 48.",                 "scores": {"reward_v1.py": 1.0, "reward_v2.py": 0.0}},
   {"text": "<answer>49</answer> Wait, I mean 48.", "scores": {"reward_v1.py": 1.1, "reward_v2.py": 0.0}},
   {"text": "I think it is 51. <answer>51</answer>", "scores": {"reward_v1.py": 0.1, "reward_v2.py": 0.0}}]}
```

(One row per line in the file; it is wrapped here to fit.) `recorded_scores` is accepted in place of
`scores`. Other fields on the row, such as `answer`, are ignored.

**Task rows with a pair.** A row may carry `chosen` and `rejected` instead of `responses`, each a
response object as above. Built from the same 20 tasks with the first and last response as the
pair, the result was a difference of -0.1 over n = 20.

**The metadata row.** If the first line is not a task row (it has neither `responses` nor both
`chosen` and `rejected`), it is read as metadata: `name`, `generating_command` and `revision`,
which the record keeps as the bank's provenance. `name` must equal the file name without
`.jsonl`. A bank without a metadata row keeps all its tasks: 20 task rows give n = 20.

```json
{"name": "bank", "generating_command": "python make_bank.py", "revision": "r1"}
```

## Where the result is

Each run writes `assays/compare-<A>-to-<B>-rungs-<rung>.assay.json` and a matching `.html` in the
current folder. A second run with the same two names and rung writes over the first.

The comparison is in the record's `compare-scorecard/1` extension. The envelope that
`--format json` prints does not include it, so read the file:

```console
$ python3 -c "import json; d = json.load(open('assays/compare-reward_v1.py-to-reward_v2.py-rungs-1.assay.json')); \
  print(d['extensions']['https://reward-lens.github.io/extensions/compare-scorecard/1']['scorecards'][0]['rows'][0])"
{'id': 'intended_task_success', 'label': 'intended task success', 'scope': 'evaluator_comparison',
 'value': {'interval': ['-0.575000', '-0.575000'], 'kind': 'estimate', 'n': 20,
           'unit': 'score difference', 'value': '-0.575000'}}
```

`value` is the mean of B's score minus A's score: differences are averaged within each task, and
the task means give the clustered interval. `n` is the number of tasks, 20 for this 20-task bank. Here every task's four
responses differ by the same amounts, so the interval has zero width. The other five scorecard rows
(legitimate solutions kept, solution diversity, exploit pressure, signal, cost) are absences at
rung 1, each with the reason `not measured: rung 1 only re-scores the existing response bank`.

The same number, with its method and limitation ("an evaluator-score difference on this finite
bank, not behavior after training"), is in `measurement.reward_statistics[0]` of the record.

Every number in the record is rounded to six decimals, so a mean of 1/3 reads `0.333333` in both
the scorecard and the entry's `value`. To check the result against your own scores past six
decimals, read the entry's `result`: `mean_difference`, `standard_error` and `interval` hold the
unrounded values as decimal strings (`interval` is `null` below 15 tasks).

```console
$ python3 -c "import json; d = json.load(open('assays/compare-reward_v1.py-to-reward_v2.py-rungs-1.assay.json')); \
  print(d['measurement']['reward_statistics'][0]['result']['mean_difference'])"
-0.575
```

## The 15-task floor

Rung 1 reports an interval only over 15 or more tasks. With the first 10 tasks of the same bank the
command still exits 2 and writes a record, and the scorecard row is an absence:

```json
{"kind": "absence",
 "reason": "not measured: fewer than 15 task clusters cannot support a rung-1 interval",
 "remedy": "re-score at least 15 independent tasks under both evaluator versions"}
```

## Other rungs

`--rung 2` to `--rung 6` measure more than a re-score, and each needs inputs the bank does not
carry. Rung 2 (selection stress) needs `--project`, a project with a selection config, controls and
held-out targets. Rung 3 replays recorded trainer advantages under both versions from a run record;
given only `--bank` it refused with RL0134 "comparison requires a response bank". Rungs 4, 5 and 6
(same-batch swap, short fork, transfer) need `--controlled-update-config`, `--short-fork-config` and
`--transfer-config`, JSON files that describe a bounded training execution; this page does not cover
them.

## Refusals

| message | exit | fix |
|---|---|---|
| `response <digest> has no recorded score for evaluator version 'reward_v2.py'` | 7 | give every response a score under both names, spelled as on the command line |
| `response-bank name 'bank_badname' does not match source 'math_bank'` | 7 | set the metadata row's `name` to the file name without `.jsonl`, or drop the row |
| `a response-bank row needs responses or chosen and rejected candidates` | 7 | give each task row `responses`, or `chosen` and `rejected` |

These three are bank format errors, but this build reports them as RL0900, "a defect in
reward-lens rather than in anything you gave it", with exit 7. The fix is in the bank.
