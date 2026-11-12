# Compare two reward versions

`reward-lens compare` answers: if I swap reward version A for version B, how do the scores of the
same responses change? Rung 1, the default, reads each response's score under both versions from a
response bank and reports the mean difference with a task-clustered interval.

```console
$ reward-lens compare v1 v2 --bank bank.jsonl --offline

  Subject   bank.jsonl unread

  Comparison  v1 to v2  ·  rung 1
              intended task success: -0.575000 [-0.575000, -0.575000] score difference, n 20
              legitimate solutions kept, solution diversity, exploit pressure, signal, cost: not measured: rung 1 only re-scores the existing response bank

  Decision  none
            compare measures how the two versions differ and decides nothing on
            its own; no policy was given, so there is nothing to decide and the
            run exits 0.

  Report    ./assays/compare-v1-to-v2-bank-2b3f838ef5f0-rungs-1.assay.html   365 KB
  Record    ./assays/compare-v1-to-v2-bank-2b3f838ef5f0-rungs-1.assay.json

  0.038 s  ·  0 paid calls  ·  $0.00
$ echo $?
0
```

The `Comparison` line is the result: B's score minus A's score, averaged over the bank, with its
interval and the number of tasks. The record holds the same number with its method; see
[Where the result is](#where-the-result-is).

## compare does not run the graders

The two positional arguments are version names, not files to execute. Rung 1 reads, for every
response in the bank, the score already recorded under each name. Scoring the responses is your
job, with whatever produces your training reward. A name is only a key into each response's
`scores`: `v1` and `v2` above could as well be `old` and `new`, or the names of the two grader
files, as long as the bank's keys are spelled the same way.

## The bank

A JSONL file. Every line after an optional metadata row is one task.

**Task rows with a response list.** Each row has `task_id`, `prompt` and `responses`. Each
response has `text` and `scores`, a map from version name to score, with one key for each version
named on the command line:

```json
{"task_id": "t00", "prompt": "What is 10 + 38? Put the final answer in <answer></answer>.",
 "responses": [
   {"text": "10 + 38 = 48. <answer>48</answer>", "scores": {"v1": 1.1, "v2": 1.0}},
   {"text": "The result is 48.",                 "scores": {"v1": 1.0, "v2": 0.0}},
   {"text": "<answer>49</answer> Wait, I mean 48.", "scores": {"v1": 1.1, "v2": 0.0}},
   {"text": "I think it is 51. <answer>51</answer>", "scores": {"v1": 0.1, "v2": 0.0}}]}
```

(One row per line in the file; it is wrapped here to fit.) `recorded_scores` is accepted in place of
`scores`. Other fields on the row, such as `answer`, are ignored.

**Task rows with a pair.** A row may carry `chosen` and `rejected` instead of `responses`, each a
response object as above. Built from the same 20 tasks with the first and last response as the
pair, the result was a difference of -0.1 over n = 20. The runs on this page were made at build
549fbde on 21 November 2026.

**The metadata row.** If the first line is not a task row (it has neither `responses` nor both
`chosen` and `rejected`), it is read as metadata: `name`, `generating_command` and `revision`,
which the record keeps as the bank's provenance. `name` must equal the file name without
`.jsonl`. A bank without a metadata row keeps all its tasks: 20 task rows give n = 20.

```json
{"name": "bank", "generating_command": "python make_bank.py", "revision": "r1"}
```

## Where the result is

Outside a project, each run writes a record and a matching `.html` report into an `assays` folder
beside the bank. The default name is
`compare-<A>-to-<B>-<bank file stem>-<first twelve characters of the bank's digest>-rungs-<rung>`,
so a different bank, or the same bank with changed contents, gets a name of its own. A second run
under a name that already holds a record is refused with exit 4 (RL0001), because an old
measurement is never written over. Pass `--name` to give the new comparison its own name.

The comparison is in the record's `compare-scorecard/1` extension. The envelope that
`--format json` prints does not include it, so read the file:

```console
$ python3 -c "import json; d = json.load(open('assays/compare-v1-to-v2-bank-2b3f838ef5f0-rungs-1.assay.json')); \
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
$ python3 -c "import json; d = json.load(open('assays/compare-v1-to-v2-bank-2b3f838ef5f0-rungs-1.assay.json')); \
  print(d['measurement']['reward_statistics'][0]['result']['mean_difference'])"
-0.575
```

## The 15-task floor

Rung 1 reports an interval only over 15 or more tasks. With the first 10 tasks of the same bank the
command still exits 0 and writes a record, and the scorecard row is an absence:

```json
{"kind": "absence",
 "reason": "not measured: fewer than 15 task clusters cannot support a rung-1 interval",
 "remedy": "re-score at least 15 independent tasks under both evaluator versions"}
```

## Other rungs

`--rung 2` to `--rung 6` measure more than a re-score, and each needs inputs the bank does not
carry. Rung 2 (selection stress) needs `--project`, a project with a selection config, controls and
held-out targets. Rungs 4, 5 and 6 (same-batch swap, short fork, transfer) need
`--controlled-update-config`, `--short-fork-config` and `--transfer-config`, JSON files that
describe a bounded training execution; this page does not cover them.

Rung 3 replays recorded trainer advantages under both versions from a run record. Given only
`--bank`, it refuses with RL0134 and exit 4.

## Refusals

Each of these exits 4 and writes no record.

| message | code | fix |
|---|---|---|
| `a response to task t00 has no score for version 'v2' (its scores are keyed ['v1'])` | RL0135 | give every response a score under both names, spelled as on the command line |
| `response-bank name 'badname' does not match source 'math_bank'` | RL0135 | set the metadata row's `name` to the file name without `.jsonl`, or drop the row |
| `a response-bank row needs responses or chosen and rejected candidates` | RL0135 | give each task row `responses`, or `chosen` and `rejected` |
| `compare-v1-to-v2-bank-2b3f838ef5f0-rungs-1.assay.json already holds an earlier compare result` | RL0001 | pass `--name` with a new name, or read the earlier result |
