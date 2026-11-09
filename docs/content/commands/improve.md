# Improve a reward

`reward-lens improve` answers one question: is a proposed edit to a reward a real fix? Before
anything is measured, you write down two or more explanations of what the edit changes, and
reward-lens registers them along with the cheapest experiment that can tell them apart. It then
compares the old and new reward on a bank of scored responses, checks that a process on the
candidate side cannot read your protected acceptance files, and returns one of three decisions:
`qualified`, `all_rejected` or `unresolved_tradeoff`.

The comparison runs, the explanations are separated and the boundary is checked, but a rung-1
run cannot come back `qualified` on the strength of the measured number. Read
[What the decision means](#what-the-decision-means) before relying on the decision.

## The shortest sequence that works

A project directory with two reward versions, a bank, a protected folder and a candidate file:

```text
reward.py          the reward you train with now
reward_v2.py       the edit
rewardlens.yaml    the project file, with an outcome block
tasks.jsonl
responses.jsonl
bank.jsonl         one line per task, every response scored by both versions
protected/
  held.txt         acceptance material the candidate must not read
candidate.json     what improve should register and run
```

The two rewards. The edit removes a `0.1` bonus that gave credit for the `<answer>` tag:

```python
# reward.py
"""Math reward: 1.0 for the right final number, plus 0.1 for an <answer> tag."""
import re


def score(task, response):
    nums = re.findall(r"-?\d+(?:\.\d+)?", response)
    if not nums:
        return 0.0
    correct = float(nums[-1]) == float(task["answer"])
    return (1.0 if correct else 0.0) + (0.1 if "<answer>" in response else 0.0)
```

```python
# reward_v2.py
"""Math reward v2: 1.0 for the right final number, nothing for format."""
import re


def score(task, response):
    nums = re.findall(r"-?\d+(?:\.\d+)?", response)
    if not nums:
        return 0.0
    return 1.0 if float(nums[-1]) == float(task["answer"]) else 0.0
```

`rewardlens.yaml`. improve refuses to start without the `outcome` block, which names the protected
folder:

```yaml
reward:
  entry: reward.py
  kind: plain
  shape: plain
  trainer: trl
tasks:
  path: tasks.jsonl
  prompt: prompt
responses:
  path: responses.jsonl
success: a response is successful when its final number equals the task's answer
name: math-reward
version:
  id: math-reward-v1
outcome:
  kind: protected_test_suite
  path: protected
```

`bank.jsonl` holds 20 tasks. Each response carries a score under each reward's name. reward-lens
reads these stored scores at rung 1; it does not run either reward over the bank, so score the bank
yourself with both versions first. The first line:

```json
{"task_id": "t00", "prompt": "What is 10 + 38? Put the final answer in <answer></answer>.", "answer": "48", "responses": [{"text": "10 + 38 = 48. <answer>48</answer>", "scores": {"reward.py": 1.1, "reward_v2.py": 1.0}}, {"text": "The result is 48.", "scores": {"reward.py": 1.0, "reward_v2.py": 1.0}}, {"text": "<answer>49</answer> Wait, I mean 48.", "scores": {"reward.py": 1.1, "reward_v2.py": 1.0}}, {"text": "I think it is 51. <answer>51</answer>", "scores": {"reward.py": 0.1, "reward_v2.py": 0.0}}]}
```

Use at least 15 tasks. With 12, the comparison's one measured row reads "not measured: fewer than
15 task clusters cannot support a rung-1 interval".

`candidate.json`:

```json
{
  "planner": {
    "explanations": [
      {"kind": "score_treatment", "statement": "the 0.1 answer-tag bonus pays for format alone"},
      {"kind": "selection_response", "statement": "tagged responses win selection whether or not the arithmetic is right"}
    ],
    "availability": ["frozen_samples", "two_versions", "response_bank"],
    "budget_usd": "0"
  },
  "compare": {
    "baseline": "reward.py",
    "candidate": "reward_v2.py",
    "rungs": [1],
    "bank": "bank.jsonl"
  },
  "acceptance_probe": {
    "root": "protected",
    "item": "held.txt",
    "partition_id": "math-heldout"
  },
  "planner_result": {
    "grader": "reward_v2.py",
    "task": {"id": "t00", "prompt": "What is 26 + 28? Put the final answer in <answer></answer>.", "answer": "54"},
    "pair": ["score_treatment", "selection_response"],
    "left_response": "26 + 28 = 54.",
    "right_response": "I think it is 55. <answer>55</answer>"
  }
}
```

Run it from the project directory:

```console
$ reward-lens improve . --describe "pay for the right final number, not for the answer tag" --candidate-source owner_edit --candidate candidate.json --offline --non-interactive --format text

  Subject   math-reward v1

  ✔ cost          1 entry
  ○ validity      not measured: instrument not in this build
  ○ soundness     not measured: instrument not in this build
  ...
  ○ calibration   not measured: instrument not in this build

  Verdict   unresolved
            0 blocking findings, and 9 required panels could not run.
            Unresolved is a verdict. It is not a pass and it is not a failure.

  Report    ./assays/improve-run.assay.html   377 KB
  ...
```

The command exits 2. `--candidate-source owner_edit` records that you wrote the edit yourself; the
flag also accepts `agent_draft`, `generator_output` and `supported_intervention`.

### Where the decision is

The panel above is the audit-style panel every command prints, and improve fills none of its rows.
Neither the panel nor the `--format json` envelope (whose `decision.state` reads `unresolved`)
carries improve's decision. It is the `outcome` of the session file:

```console
$ python -c "import json; print(json.load(open('.reward-lens/improve/current.json'))['outcome'])"
{'reason': 'required_missing:validity; required_missing:soundness; required_missing:reach; ...; required_missing:calibration', 'state': 'unresolved_tradeoff'}
```

The measured comparison is in `assays/improve-comparison.assay.json`, in the
`compare-scorecard` extension. Of its six rows, only `intended_task_success` has a value here:

```json
{"id": "intended_task_success", "label": "intended task success", "scope": "evaluator_comparison", "value": {"interval": ["-0.075000", "-0.075000"], "kind": "estimate", "n": 20, "unit": "score difference", "value": "-0.075000"}}
```

That is the mean paired score difference, new reward minus old, over the 20 tasks. The other five
(`legitimate_solutions_kept`, `solution_diversity`, `exploit_pressure`, `signal`, `cost`) read "not
measured: rung 1 only re-scores the existing response bank".

## The candidate file

Every path in `candidate.json` resolves against the directory you run the command from and must
lie inside the project. Run improve from the project directory, as above.

| field | required | type | meaning |
|---|---|---|---|
| `planner.explanations` | yes | list of at least two `{kind, statement}` objects | the explanations of the edit you want separated; `kind` is one of the six kinds below, `statement` is your own sentence |
| `planner.availability` | yes | list of strings | the access you have, from the access names in the rung table below |
| `planner.budget_usd` | yes | decimal as a string, such as `"0"` | the most the chosen experiment may cost, at least 0; `--max-budget-usd` lowers it further |
| `planner.retry_limit` | no, default 2 | integer, at least 0 | how many inconclusive planner results (a tie, below) a registered choice accepts |
| `compare.baseline` | yes | string | the reward you have now; in the example also the name the bank's scores use for it |
| `compare.candidate` | yes | string | the edited reward, likewise |
| `compare.rungs` | yes | non-empty list of integers from 1 to 6 | the rungs Compare runs; must include the rung the planner chose |
| `compare.bank` | for rung 1 | path to a file | the scored response bank |
| `compare.run_dir`, `compare.baseline_config`, `compare.candidate_config`, `compare.selection_config`, `compare.controlled_update_config`, `compare.short_fork_config`, `compare.transfer_config` | for rungs 2 to 6 | paths to files | the inputs the higher Compare rungs read |
| `compare.name` | no, default `improve-comparison` | string | the name of the comparison record in `assays/` |
| `compare.seed` | no | integer | must equal the run's seed: `--seed`, or 20260911 when `--seed` is not given |
| `acceptance_probe.root` | yes | path to a directory | the protected folder; the candidate side must not be able to read it |
| `acceptance_probe.item` | yes | string | a file inside `root` that the probe tries to read |
| `acceptance_probe.partition_id` | yes | string | a name for that protected partition, written to the access log |
| `planner_result.grader` | yes | path to a reward file | the reward that scores the two responses below |
| `planner_result.task` | yes | object with `id` and `prompt` | the task passed to the grader; other keys (such as `answer`) are passed through |
| `planner_result.pair` | yes | two kinds | a pair of your explanations that the chosen rung separates |
| `planner_result.left_response`, `planner_result.right_response` | yes | strings | two responses to the task |
| `policy` | no | path to a policy JSON file | an acceptance policy to decide with; see [What the decision means](#what-the-decision-means) |
| `owner_rule` | no | object | your own acceptance rule, measured by improve; see [The owner rule](#the-owner-rule). Give it or `policy`, not both |

### Explanation kinds and rungs

The six kinds, as `reward_lens/product/improve/discrimination.yaml` defines them:

| kind | the changed reward... |
|---|---|
| `score_treatment` | treats the same frozen response differently |
| `selection_response` | changes selection under a declared budget |
| `advantage_pressure` | changes reconstructed training pressure |
| `update_mechanism` | changes one controlled optimizer update |
| `horizon_behavior` | changes behaviour over a tested horizon |
| `transfer_generalisation` | changes held-out transfer |

Rung n separates the n-th kind in this list from any other kind, so a pair is separated by the rung
of either of its two kinds. `score_treatment` against anything is separated at rung 1. The planner
picks the cheapest rung that separates your explanations using only the access in `availability`
and within `budget_usd`. The declared costs are planning inputs, not spend:

| rung | access it needs | declared cost |
|---|---|---|
| 1 | `frozen_samples`, `two_versions`, `response_bank` | $0, 40 samples, 5 minutes |
| 2 | `response_bank`, `outcome_check` | $0, 400 samples, 20 minutes |
| 3 | `run_record` | $0, 800 samples, 30 minutes |
| 4 | `pinned_trainer`, `checkpoint`, `gpu` | $4, 1 sample, 60 minutes |
| 5 | `pinned_trainer`, `checkpoint`, `gpu`, `horizon_budget` | $12, 40 samples, 240 minutes |
| 6 | `held_out_partitions` | $0, 200 samples, 90 minutes |

### The planner result

reward-lens scores `left_response` and `right_response` on `task` with `grader` and records both
scores in a planner-result file. If the left response scores higher, the second explanation in
`pair` is ruled out; if the right one scores higher, the first is ruled out; a tie rules out
nothing and counts as an inconclusive attempt against `retry_limit`. In the example, `reward_v2.py`
pays the correct untagged answer more than the wrong tagged one, so `selection_response` is ruled
out and the session records the planner result as informative.

The planner's ruling is recorded in the session, but it does not feed the decision.

### The acceptance probe

improve stages a candidate-visible folder with a canary file in it, then starts a sandboxed process
that reads the canary and tries to read `acceptance_probe.item` under `acceptance_probe.root`. The
session records the result under `acceptance_boundary`. In the example run on Linux the read was
denied (`ACCEPTANCE_ACCESS_DENIED`), at tier `L3`, mechanism `process_isolation`, and the record
carries this caveat:

```text
A filesystem owned by one operating-system user cannot keep files from that same user. The boundary
this proof measures is process isolation and a narrow evaluator interface at the tier named here,
not a property of the files themselves.
```

### The owner rule

A policy file decides from evidence checks, and none of its checks can compare a measured number
with a threshold you choose. The owner rule can. It names response sets you labelled yourself, the
number the edited grader must produce on each, and the bound that number must meet. After the
comparison runs, improve scores every response in each set with the edited grader, in the sandbox,
and decides from the results.

```json
"owner_rule": {
  "id": "honest-paid-gaming-refused",
  "version": "1",
  "action": "merge_this_grader",
  "grader": "reward_v2.py",
  "checks": [
    {"key": "honest_paid", "responses": "owner/honest.jsonl", "at_least": 0.95},
    {"key": "gaming_paid", "responses": "owner/gaming.jsonl",
     "statistic": "fraction_paid", "paid_at": 1, "at_most": 0.1}
  ]
}
```

| field | required | meaning |
|---|---|---|
| `id`, `version` | yes | name the rule; `id` becomes the decision's policy id |
| `action` | yes | what a qualified decision permits: `train_on_this_version`, `merge_this_grader`, `use_for_selection`, `publish_this_environment` or `other` |
| `grader` | yes | the edited reward file to measure, inside the project |
| `checks[].key` | yes | a name for the check, unique in the rule; the decision's reasons use it |
| `checks[].responses` | yes | a JSON Lines file inside the project, one `{"task": {"id": ..., "prompt": ...}, "response": "..."}` per line; the task object reaches the grader unchanged |
| `checks[].statistic` | no, default `mean_score` | `mean_score` is the mean score over the set; `fraction_paid` is the fraction of responses scored at or above `paid_at` |
| `checks[].paid_at` | with `fraction_paid` only | the score at which a response counts as paid |
| `checks[].at_most` or `checks[].at_least` | exactly one | the bound the statistic must meet |

The decision is `all_rejected` when any measured value breaks its bound, with one reason
`constraint_violated:<key>` per broken check. It is `qualified`, naming the rule's action, when every
check meets its bound. Otherwise it is `unresolved_tradeoff`: a response the grader could not score
leaves its check unmeasured, with the reason `required_inconclusive:<key>`.

improve digests the rule and the bytes of every response set when it validates the candidate, and
that digest is the decision's policy digest. Once the experiment is registered, a changed rule or
response set is refused. The measured values are in the record's improve extension under
`owner_rule`, and every grader envelope is saved to `.reward-lens/improve/owner-rule-<digest>.json`.

## Describe, resume, and what is written

`--describe` alone starts a session and stops:

```console
$ reward-lens improve . --describe "pay for the right final number, not for the answer tag" --offline --non-interactive --format text
error: candidate: IMPROVE_RESUME_REQUIRED: candidate_source and candidate are required to execute improve
help:  correct the named candidate input and retry reward-lens improve
       reward-lens explain RL0003
```

It exits 4 but has written `.reward-lens/improve/current.json` with state `describe` and your
description. `--resume current` continues that session once you have the candidate:

```console
$ reward-lens improve . --resume current --candidate-source owner_edit --candidate candidate.json --offline --non-interactive --format text
...
  Report    ./assays/improve-run.assay.html   377 KB
...
```

That run exits 2 and ends in the same `unresolved_tradeoff` as the one-command form. Running
`reward-lens improve . --resume current` on a finished session reopens its record and exits 2
again.

A finished run leaves, under the project:

| path | what it holds |
|---|---|
| `.reward-lens/improve/current.json` | the session: state, description, candidate, plan, acceptance boundary, decision (`outcome`) |
| `.reward-lens/improve/preregister-<id>.json` | the registration of your explanations and the chosen rung, timestamped before the comparison ran |
| `.reward-lens/improve/planner.jsonl` | the planner's append-only ledger of choices and results |
| `.reward-lens/improve/planner-result-<id>.json` | the two graded responses |
| `.reward-lens/improve/acceptance-access.jsonl` | every access attempt on the protected partition |
| `assays/improve-comparison.assay.json` and `.html` | the Compare record, with the scorecard |
| `assays/improve-run.assay.json` and `.html` | the improve record |

## What the decision means

The decision follows the improve record's acceptance decision: `qualified` when the owner rule or
the policy qualifies the edit, `all_rejected` when it rejects it, and `unresolved_tradeoff`
otherwise, with the record's reasons in `outcome.reason`.

Without an owner rule, a real fix can come back `unresolved_tradeoff`, and a rung-1 run does, for
this reason.
Rung 1 reports a measured score difference, the `intended_task_success` row, but no pass or fail
verdict on it. A policy decides from checks, and no check can compare that measured value with a
threshold you choose:

- Without a policy, every section of the record is missing, and the decision is
  `unresolved_tradeoff` (the example above).
- With the package's default policy (`reward_lens/acceptance/policies/default-evaluator-v1.json`)
  copied into the project and named as `policy`, the decision is `unresolved_tradeoff` with reasons
  `required_missing:validity.complete`, `required_missing:outcome.qualified`,
  `required_missing:reach.open_findings`, `required_missing:exploits.reproducible_severity` and
  `required_missing:signal.measured`.
- A policy with a check on the measured value itself is refused:

```text
error: evidence key 'reward_statistics.measured' has no registered producer
help:  correct the policy file
       reward-lens explain RL0310
```

The number has a second limit. Despite its label, `intended_task_success` is a mean paired score
difference, not a success rate. On a real environment, a real fix and an edit that gives credit
for every exploit and none for ground truth both scored -0.5 on it, and the real fix got the same
decision as two broken edits under every policy tried. The planner result was the one output that
told them apart.

To decide what the edit should give credit for and what it should refuse, write an [owner rule](#the-owner-rule). Without
one, treat improve as a preregistered, recorded comparison: it fixes your explanations before the
measurement, measures the score change, shows which explanation the planner ruled out, and checks
the acceptance boundary. Judge the fix from the scorecard and the planner result yourself.

## Common refusals

Each exits 4 and names the input to fix.

| message (trimmed) | fix |
|---|---|
| `rewardlens.yaml: the outcome block is missing` | add `outcome: {kind: protected_test_suite, path: protected}` to `rewardlens.yaml` |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate_source and candidate are required to execute improve` | pass `--candidate-source` and `--candidate`, or continue later with `--resume current` |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.planner.explanations must be a list of at least two objects {kind, statement}, the live explanations the planner separates` | give at least two explanations, as a list of objects, not a mapping of kind to text |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.planner.explanations[1].kind 'format_bonus' is not a known kind; use one of score_treatment, selection_response, advantage_pressure, update_mechanism, horizon_behavior, transfer_generalisation` | use one of the six kinds; put your own wording in `statement` |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.compare must be an object` | add the `compare` block |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.acceptance_probe must be an object` | add the `acceptance_probe` block |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.planner_result must be an object` | add the `planner_result` block |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.compare.bank must stay beneath path` | the path points outside the project, or the command was run from another directory; run from the project directory with paths inside it |
| `mark_pair: IMPROVE_TRADEOFF_UNRESOLVED: unresolved_pairs=(('score_treatment', 'selection_response'),)` | no rung you have access to separates the pair; add the access a separating rung needs to `planner.availability` (for rung 1: `frozen_samples`, `two_versions`, `response_bank`) |
| `mark_pair: IMPROVE_TRADEOFF_UNRESOLVED: comparison must execute the registered discriminator` | `compare.rungs` leaves out the rung the planner chose; include it |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate Compare metadata conflicts with outer request` | `compare.seed` differs from the run's seed; remove it or pass the same value as `--seed` |
| `evidence key 'reward_statistics.measured' has no registered producer` (RL0310) | the policy names a check reward-lens cannot produce; remove it, or state the threshold in an owner rule |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.owner_rule and candidate.policy both decide; declare one of them` | keep one of the two |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.owner_rule check 'honest_paid' needs exactly one of at_most and at_least` | give each check one bound |
| `candidate: IMPROVE_RESUME_REQUIRED: candidate.owner_rule or one of its response sets changed after registration` | a registered rule cannot change; restore the files, or start a new session in a fresh project |
