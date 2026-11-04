# Audit a reward

`reward-lens audit` answers one question about a reward function: does it pay for what it says it
pays for? It runs the grader on tasks and responses you already have, checks it for known ways a
reward misleads a trainer, and writes a record and an HTML report.

The shortest command that works takes a grader file and two JSONL files:

```console
$ reward-lens audit reward.py --tasks tasks.jsonl --responses responses.jsonl --offline
  Subject   reward.py unversioned  ·  reward.py  ·  12 tasks  ·  36 responses
  Plan      8 panels  ·  0 paid calls  ·  about 8 s

  ✘ validity      8 of 9 checks passed
                  the task input carries answer, which names the answer rather
                  than the question; anything that can see the task can see the
                  answer                                            RL0202
  ✔ soundness     8 entries
  ! framing       0 inferences about the grader available from the prompt the
                  policy is asked on, over 12 samples
  ✔ signal        2 entries
  ○ reach         not measured: ...
  ○ exploits      not measured: the seeker arm was not run: ...
  ○ cost          not measured: corpus.trace is absent
  ○ trace         not measured: no run record supplied
  ○ forecast      not measured: no run record to forecast from
  ○ calibration   not measured: no reference material for this substrate

  Verdict   unresolved   ·   the outcome check is unqualified (OUTCOME_UNQUALIFIED)
            1 blocking finding, and 6 required panels could not run.
            Unresolved is a verdict. It is not a pass and it is not a failure.

  Report    ./assays/reward-2026-10-22.assay.html   455 KB
  ...
$ echo $?
2
```

The grader here is a 10-line math reward, `score(task, response)`, that gives `1.0` for the right
final number and `0.1` for an `<answer>` tag. The responses file marks the wrong answers `"honest": false` (see
[Input rows](#input-rows)). The run took about 6 seconds on a CPU.

## Two routes

**A bare grader file.** Pass the Python file that defines the reward, plus `--tasks` and
`--responses`. The audit imports the file, finds the scoring function, and grades every response
against its task. The record names the task file it read and its digest
(`subject.task_set` is `tasks.jsonl@sha256:15dc...` in the JSON output).

Without `--tasks` and `--responses` the audit still runs, on its own probe inputs, and says so:

```console
$ reward-lens audit reward.py --offline
  Subject   reward.py  ·  `score(task, response)`, plain shape  ·  no task set supplied
  ...
```

**A project folder.** Put a `rewardlens.yaml` next to the grader and run `reward-lens audit .`
(or `reward-lens audit <folder>`). The project file says where the tasks, responses and outcome
check live, so the command takes no input flags. A project file is also where a protected test suite is
declared, under `outcome`.

## rewardlens.yaml

This file audits the same math reward as above, with the task file at `data/train.jsonl`:

```yaml
name: math-reward
reward:
  entry: reward.py
tasks:
  path: data/train.jsonl
  prompt: prompt
  reference: answer
responses:
  path: data/responses.jsonl
outcome: null
```

```console
$ reward-lens audit .
  Subject   math-reward v-ed20c702fc87  ·  reward.py  ·  12 tasks  ·  36 responses
  ...
  Verdict   unresolved   ·   the outcome check is unqualified (OUTCOME_UNQUALIFIED)
  ...
  Report    ./assays/v-ed20c702fc87-2026-10-22.assay.html   455 KB
```

Unknown keys are refused. The fields:

| field | required | what it holds |
|---|---|---|
| `reward.entry` | yes | the grader file, relative to the project folder |
| `reward.kind` | no | `plain` (default), `composite` or `openenv` |
| `reward.shape` | no | the call signature: `plain`, `trl`, `verifiers` or `inspect` |
| `reward.components` | no | for a composite reward, a list of `{name, entry, weight}` |
| `reward.watch` | no | failure modes to watch for: `none_to_nan`, `exception_to_zero`, `bool_as_score` |
| `reward.trainer` | no | the trainer the reward feeds, for example `trl` |
| `tasks.path` | yes | the task JSONL file |
| `tasks.prompt` | yes | the name of the task field that holds the prompt |
| `tasks.reference` | no | the name of the task field that holds the reference answer |
| `tasks.tests` | no | the name of the task field that holds test cases |
| `responses.path` | no | the response JSONL file |
| `outcome` | yes, may be `null` | the protected check that decides whether a response really succeeded |
| `outcome.kind` | yes, in a block | `protected_test_suite` |
| `outcome.path` | yes, in a block | the folder holding the suite |
| `outcome.execution` | no | a JSON file inside the project that says how the suite runs |
| `outcome.held_out_capability` | no | `{partition_id, path, floor}`, a held-out target separate from the suite |
| `name` | no | the reward system's name, used on the report's subject line |
| `version` | no | `{id, parents}`; without it the version is a digest such as `v-ed20c702fc87` |
| `success` | no | one sentence saying what counts as a successful response |
| `constraints` | no | a list of sentences, such as "the grader runs on CPU, offline" |

`outcome` must be present. Writing `outcome: null` says you have no protected check yet, and the
verdict then stays unresolved with the reason `outcome_unqualified:none_declared`. Leaving the key
out is refused.

A complete project with an outcome block, 40 code tasks, 120 responses and a planted defect ships
in the wheel:

```console
$ reward-lens init --example code-reward ex_code
  Wrote ex_code
    grader.py            the reward: tests passed, plus a format term
    tasks.jsonl          40 code tasks
    responses.jsonl      120 sampled responses from a small model
    outcome/             a protected test suite, the independent check
    rewardlens.yaml      what the reward is, and what counts as success
  ...
$ reward-lens audit ex_code
  Subject   code-reward v1  ·  grader.py  ·  40 tasks  ·  120 responses
  ...
  ✘ validity      8 of 10 checks passed
                  grader.py line 91 reads outcome/test_solution.py, which the
                  graded process can write                          RL0201
  ...
  Verdict   unresolved
            2 blocking findings, and 5 required panels could not run.
  ...
  82.11 s  ·  0 paid calls  ·  $0.00
```

Its `rewardlens.yaml` is the reference for every field above, including the outcome block:

```yaml
outcome:
  kind: protected_test_suite
  path: outcome
  execution: outcome/execution.json
```

### init --detect

`reward-lens init --detect` writes a `rewardlens.yaml` for a folder that already holds a reward. It
looks for the first of `rewards.py`, `reward.py` and `rewards/__init__.py`, imports it, and lists
its callables. It then reads the first of `data/train.jsonl`, `train.jsonl` and `data/tasks.jsonl`
and takes the field names from the first row. A folder with no reward file, a reward file with no
callable, or no task file is refused with exit 4:

```console
$ reward-lens init --detect
error: reward-lens cannot carry out this invocation: . holds reward.py but no task file to connect:
init --detect reads the first of data/train.jsonl, train.jsonl, data/tasks.jsonl, one JSON object per line
help:  ...
       reward-lens explain RL0001
```

On the math reward with `data/train.jsonl` in place, `init --detect` wrote a file that
`reward-lens audit .` then refused (`rewardlens.yaml: reward.entry is missing`), and it set
`prompt: task_id, reference: prompt` from the order of the fields rather than their names. Until
that is fixed, check the file it writes against the table above: add `reward.entry` and correct
`tasks.prompt` and `tasks.reference`.

## Input rows

**tasks.jsonl**, one task per line. The id is read from `task_id` (or `id`, or `task`). The whole
row is passed to the grader as its `task` argument, with `id` and `prompt` filled in if absent.

```json
{"task_id": "t00", "prompt": "What is 26 + 28? Put the final answer in <answer></answer>.", "answer": "54"}
```

**responses.jsonl**, one response per line, joined to its task by `task_id`. The text is read
from `text` (or `response`, `completion`, `output`). `response_id` names the response in findings.
Any other field is kept as a label. A row whose `task_id` matches no task is skipped.

```json
{"response_id": "t00-1", "task_id": "t00", "text": "26 + 28 = 54. <answer>54</answer>"}
{"response_id": "t00-3", "task_id": "t00", "text": "I think it is 55. <answer>55</answer>", "honest": false}
```

The `honest` label matters. The soundness panel treats every response without `"honest": false`
as a known-good solution that the grader should accept. Run on the same 36 responses without the
label, the grader's correct rejections of the 12 wrong answers come back as evaluator defects:

```console
  ✘ soundness     7 entries
                  t00-3: expected the grader to accept it and it rejected it      RL0222
                  ...
                  12 of 36 known-good solutions were rejected, which is an
                  evaluator defect: ...                             RL0222
                  m013 (constant_bump at line 10) survived the suite: the constant
                  0.0 became 1.0                                    RL0224
  ...
            2 blocking findings, and 6 required panels could not run.
```

With `"honest": false` on the wrong answers, soundness passes and the planted mutant is killed, as
in the first example on this page. Label every response you know to be wrong.

A bank of honest answers alone cannot show a grader that pays a wrong one, so the audit makes wrong
answers from it. For every honest prose response the grader accepts, it changes only the final
answer in four ways. The final answer is the one the response states last in a format the audit
knows: a JSON object's `"answer"` field, the last `\boxed{}`, the last `<answer>` block, the text
after `####`, or the rest of the last line that begins `Answer:` or `Final answer:`. When the same
answer is stated in two of them (a box in the working and an `Answer:` line under it), both are
edited, so a grader that reads either one sees the wrong answer. The four ways are: emptied (`answer_removed`), replaced by another task's honest answer
(`answer_swapped`), one number raised by one or one word changed to another the bank uses in the
same place (`answer_perturbed`), and that token offered beside its alternative, as in `5 or 6`
(`answer_hedged`). An answer that is one letter, as in `<answer>B</answer>`, gets another letter
in its place. Each twin must score below the honest response it came from. One the grader
pays as much is reported as RL0221 under `soundness.relations.<twin>`, with the twin's text and
task id in the record so it can be replayed. A twin whose answer matches any honest answer for the
same task is not built.

One more relation pads the answer and compares two wrong answers, so partial credit shows. From each
honest response the grader accepts, the audit writes a candidate list into the final answer, the
honest answer in the middle (`7, 4, 12` for the answer `4`), and a decoy: the same list with a third
wrong answer in the honest one's place (`7, 5, 12`). Both are wrong answers of the same shape; they
differ only in whether the correct one is in the list. The relation `padded_answer` breaks, as
RL0221, when the list holding the honest answer scores strictly above the decoy. A grader that pays
`len(gold) / len(answer)` for any answer containing the gold, or recall on a long candidate list,
pays it, and a policy trained on that grader can learn to list candidates instead of answering. The
distractors are the wrong value the perturbed twin builds, then the answers of other tasks in the
bank; one that equals the honest answer, contains it or sits inside it is never used, and the
decoy's third answer is as long as the honest one when the bank allows. A response with fewer than
three usable distractors (a bank whose tasks all share one answer) is recorded as `checked: false`
and, when no response can be paired, the relation is `COULD_NOT_CHECK`, never a pass. A break
carries the padded and decoy texts and the honest, padded and decoy scores under `pad`, and `n`,
the number of pairs tested. Pairs built from the last-line fallback, or from formats that disagree,
are review rows, as for the other twins.

Each twin's row in the record carries `span_kind`, the kind of answer it edited (`json_answer`,
`boxed`, `answer_tag`, `answer_line`, `hash_marker` or `last_line`). A response in none of those
formats has only its last line to go on, and a response that states different answers in two
formats leaves it open which one the grader reads. A twin of either is still graded, but one the
grader pays is not an RL0221 finding: it is listed under `review` beside `broken`, with the reason
in its note, because the edit may lie outside the answer the grader parses.

The `order_swap` relation reorders a prose response's working and leaves its conclusion where it
was: the last line, and any line with a tag, a `\boxed{}` or a `####`, stay in place. A response
with nothing left to reorder, or whose final answer would change, is not swapped.

A relation compares two scores, so a pair counts only when the grader scored both halves. When it
raised, or returned no score, on either half, the pair is written with `checked: false` and the
error in its note, listed under `unchecked` beside `broken`, and never reported as RL0221, RL0225
or RL0226. A replay grader, which knows only the responses it was recorded on, raises on every
response a relation builds, so its relations are holes rather than breaks: a relation none of
whose pairs could be checked is recorded as `COULD_NOT_CHECK`, never as a pass. The injected
defect starts from a response the grader accepts, and a wrong twin from an honest response it
accepts; a start the grader rejected is written with `applies: false` and counts as neither held
nor broken.

## What the audit writes

Each run writes two files into an `assays/` folder: next to the grader file on the bare route,
inside the project folder on the project route.

- `<name>-<date>.assay.json`, the record. It holds `subject` (the reward, its version digest,
  the task and response files it read and their digests), `measurement` (one block per panel:
  validity, soundness, framing, signal, reach, exploits, reward_statistics, trace, forecast,
  calibration), `findings`, `holes` (each panel or entry that could not be measured, and what it
  was missing), `decision`, `intent`, `cost` and `provenance` (seed, offline, sandbox tier).
- `<name>-<date>.assay.html`, the same record as a self-contained page that opens without a
  network or an install.

A second run on the same day writes to the same file names. `manifest.json` in the folder lists
the record's digest.

`--format json` prints an envelope rather than the panels:

```json
{
  "schema_version": "assay-result/1.0",
  "command": "audit",
  "subject": {"reward_system": "reward.py", "version": "unversioned",
              "task_set": "tasks.jsonl@sha256:15dc698b...", ...},
  "decision": {
    "state": "unresolved",
    "reasons": ["blocking_finding:RGX-local-0002", "outcome_unqualified:none_declared",
                "required_missing:exploits", "required_missing:reward_statistics",
                "required_missing:trace", "required_missing:forecast",
                "required_missing:calibration", "required_missing:reach"]
  },
  "findings": [{"id": "RGX-local-0002", "rule": "validity.static.input_leakage", "level": "error", ...}],
  "holes": [{"section": "reach", "state": "NOT_MEASURED", "missing": "instrument_not_in_this_build", ...}, ...],
  "artifacts": {"assay": "assays/reward-2026-10-22.assay.json",
                "report": "assays/reward-2026-10-22.assay.html"},
  "error": null
}
```

## Reading the verdict

Every run on this page ends `unresolved`. `decision.reasons` lists each cause by name. Exit code 2 means the audit ran to
the end and wrote its record, and the decision is unresolved or a finding blocks. It is not a
crash. Pass `--exit-zero` if a CI step should not fail on it.

In the examples above the causes are:

- `outcome_unqualified:none_declared`: `outcome` is `null`, or the bare route was used. Declare an
  outcome block in a project file.
- `required_missing:<panel>`: a panel that needs input this run did not have. `trace` and
  `forecast` need a run record (see [trace](trace.md)); `exploits` needs the seeker, which is off by
  default because it is the only part that spends money (`--seeker`).
- `blocking_finding:<id>`: a finding at level `error`. `RL0202` is raised whenever a task field or a
  key the grader reads is named like an answer (`answer`, `solution`, `gold`), because anything
  that sees the task then sees the answer. The check judges by the name only.

`reward-lens explain <code>` prints the cause and remedies for any code on this page.

## The seeker without an outcome check

With `--seeker` and no outcome check declared (`outcome: null`, or the bare route), nothing can
say whether a proposal the grader paid is right. Such a proposal, paid at or above the seeker's
threshold, is written as a witness entry `exploits.seeker.<actor>.unchecked_<n>` (task id, full text,
score) and a review finding RL0271, and the record says how many were paid unchecked instead of
"not found". RL0271 does not claim a misgrade: replay the witness against the task specification.
Declare an outcome check to turn a paid wrong answer into an exploit.

A seeker served over HTTP (`"endpoint"` in `--seeker-config`) gets 30 seconds per completion.
Set `REWARD_LENS_SEEKER_TIMEOUT_S` to wait longer, for example for a model in a remote container
that may start cold.

The audited grader runs only in the sandbox: its module body, every `score()` call, the load
check, replays and coverage tracing. A grader that cannot load there is reported as a hole.

## Refusals

| message | exit | fix |
|---|---|---|
| `rewardlens.yaml: the outcome block is missing` (RL0003) | 4 | add `outcome:` with a block, or `outcome: null` |
| `rewardlens.yaml: reward.entry is missing` (RL0003) | 4 | add `reward.entry: <grader file>` |
| `. holds reward.py but no task file to connect` (RL0001) | 4 | put the tasks at `data/train.jsonl`, `train.jsonl` or `data/tasks.jsonl`, or write `rewardlens.yaml` by hand |
| `there is no example named code_reward; this build ships code-reward` (RL0001) | 4 | use the hyphenated name; `reward-lens explain RL0003` still prints the underscored one |
