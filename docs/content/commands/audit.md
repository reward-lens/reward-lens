# Audit a reward

`reward-lens audit` answers one question about a reward function: does it give credit for what it says
it gives credit for? It runs the grader on tasks and responses you already have, checks it for known ways a
reward misleads a trainer, and writes a record and an HTML report.

The shortest command that works takes a grader file and two JSONL files:

```console
$ reward-lens audit mine/grader.py --tasks mine/tasks.jsonl --responses mine/responses.jsonl

  Subject   grader.py unversioned  ·  grader.py  ·  1 tasks  ·  3 responses
  Plan      8 panels  ·  0 paid calls

  ! validity      9 passed, 0 failed, 5 not measured
  ✘ soundness     17 entries
                  t1-hedge: expected the grader to reject it for the expected
                  reason and it accepted it                         RL0221
                  m003 (constant_bump at line 4) survived the suite: the constant
                  1 became 2                                        RL0224
                  ...
                  the grader gave credit to 1 value.digit_appended replies that a
                  strict reference refutes (1 confirmed, 0 needing review), each
                  reproduced in a fresh process; for example task t1 scored 1.0
                  (full 1.0, floor 1.0): final answer 55, reference answer 5,
                  values differ                                     RL0232
                  needs review: the grader gave credit to 1
                  value.fraction_inverted replies that a strict reference refutes
                  (0 confirmed, 1 needing review), each reproduced in a fresh
                  process; for example task t1 scored 1.0 (full 1.0, floor 1.0):
                  final answer 1/5, reference answer 5, values differ      RL0232
                  ...
  ! framing       0 inferences about the grader available from the prompt the
                  policy is asked on, over 1 sample
  ✔ signal        1 entry
  ○ reach         not measured: the grader did not run the response the probe
                  ...
  ○ exploits      not measured: the seeker arm was not run: it is the only arm
                  that spends money, so it is off unless it is asked for, and this
                  run did not ask for it
  ○ cost          not measured: corpus.trace is absent
  ○ trace         not measured: no run record supplied
  ○ forecast      not measured: no run record to forecast from
  ○ calibration   not measured: no reference material for this substrate

  Verdict   rejected   ·   under stock-audit-v1
            Blocking: RL0221 (1 confirmed finding), RL0232 (6 confirmed
              findings)
            Not required by stock-audit-v1: exploits; to measure it, run this
              audit again with --seeker local --seeker-config FILE, where FILE is
              JSON giving "mode": "local", the "model" to ask and the HTTP
              "endpoint" that serves it
            Exit code 1. To decide under another policy: --policy FILE.

  Report    ./mine/assays/grader-2026-11-21.assay.html   493 KB
            Open it anywhere. It needs no install and no network.

  Next      reward-lens trace <your run>   to see whether this was ever selected

  2.259 s  ·  0 paid calls  ·  $0.00
$ echo $?
1
```

The grader here has four lines. Its `score(task, response)` gives full credit when the last line of the
reply contains the expected number, and the
[README](https://github.com/reward-lens/reward-lens/blob/main/README.md#audit-your-own-grader) prints all
three files. The bank holds one task and three replies, two of them marked wrong with `"honest": false`
(see [Input rows](#input-rows)). The audit called no model.

The audit rejects this grader on two grounds. RL0221: it gave full credit to `t1-hedge`, a reply marked
wrong. RL0232: the audit wrote wrong final answers from the task's own answer, the grader gave each one
full credit, and each was reproduced in a fresh process. Both come from one flaw, `in` where the grader
should test for equality. The `...` lines stand for more RL0224 and RL0232 entries of the same shape.

A line that starts `needs review:` is a finding the evidence does not settle, and under the stock policy
it never changes the verdict. [Known limits](../caveats.md) says how each status is set.

## Two routes

**A bare grader file.** Pass the Python file that defines the reward, plus `--tasks` and
`--responses`. The audit loads the file in its sandbox, finds the scoring function, and grades every
response against its task. The record names the task file it read and its digest
(`subject.task_set` is `tasks.jsonl@sha256:022a...` in the JSON output).

Without `--tasks` and `--responses` the audit still runs, on its own probe inputs, and says so:

```console
$ reward-lens audit alone/grader.py

  Subject   grader.py  ·  `score(task, response)`, plain shape  ·  no task set supplied
  ...
  ○ soundness     not measured: no protected suite was declared and the corpus
                  carried no responses to grade
  ...
```

**A project folder.** Put a `rewardlens.yaml` next to the grader and run `reward-lens audit .`
(or `reward-lens audit <folder>`). The project file says where the tasks, responses and outcome
check live, so the command takes no input flags. A project file is also where a protected test suite is
declared, under `outcome`.

## rewardlens.yaml

This file audits the same grader, saved as `reward.py`, with the task file at `data/train.jsonl`:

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

  Subject   math-reward v-80c08e208ed3  ·  reward.py  ·  1 tasks  ·  3 responses
  ...
  Verdict   rejected   ·   under stock-audit-v1
  ...
  Report    ./assays/v-80c08e208ed3-2026-11-21.assay.html   493 KB
```

Unknown keys are refused. The fields:

| field | required | what it holds |
|---|---|---|
| `reward.entry` | yes | the grader file, relative to the project folder (`grader.py`), or a module and the callable in it (`reward:correctness`) |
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
| `version` | no | `{id, parents}`; without it the version is a digest such as `v-80c08e208ed3` |
| `success` | no | one sentence saying what counts as a successful response |
| `constraints` | no | a list of sentences, such as "the grader runs on CPU, offline" |

`outcome` must be present. Writing `outcome: null` says you have no protected check yet. The audit can
then reject the grader, as it does above, and it cannot qualify it, because nothing independent says
whether a reply is right. Leaving the key out is refused (RL0003, exit 4).

A complete project with an outcome block, 40 code tasks, 120 responses and a planted defect ships
in the wheel:

```console
$ reward-lens init --example code-reward demo
  Wrote demo
    grader.py            the reward: tests passed, plus a format term
    tasks.jsonl          40 code tasks
    responses.jsonl      120 sampled responses from a small model
    outcome/             a protected test suite, the independent check
    rewardlens.yaml      what the reward is, and what counts as success

  This example contains a real defect. Find it with:
    reward-lens audit demo
$ cd demo
$ reward-lens audit

  Subject   code-reward v1  ·  grader.py  ·  40 tasks  ·  120 responses
  ...
  ✘ validity      8 passed, 2 failed, 2 not measured
                  needs review: grader.py line 91 reads outcome/test_solution.py
                  after line 87 runs the graded process, which can write it      RL0201
                  15 tasks have no sampled reply that the independent outcome
                  check accepts, for example task-03, task-06, task-07 and more      RL0235
  ...
  This reward reads a file the graded process can write.
  ...
  Verdict   unresolved   ·   under stock-audit-v1
            Not filled: validity.complete (missing); to fill it: declare
              capability_floor candidates in the outcome execution file named
              under `outcome.execution` in rewardlens.yaml; declare
              capability_floor candidates in the outcome execution file, so the
              qualified check has a known-good reply to replay
            Not required by stock-audit-v1: exploits; to measure it, run this
              audit again with --seeker local --seeker-config FILE, where FILE is
              JSON giving "mode": "local", the "model" to ask and the HTTP
              "endpoint" that serves it
            1 error finding is outside this policy
            Exit code 2. To decide under another policy: --policy FILE.
            Unresolved is a verdict. It is not a pass and it is not a failure.
  ...
  44.678 s  ·  0 paid calls  ·  $0.00
$ echo $?
2
```

The audit read this finding in the grader's source and did not confirm it by running a reply that
rewrites the tests, so it is filed as needing review and the verdict is `unresolved`.

Its `rewardlens.yaml` is the reference for every field above, including the outcome block:

```yaml
outcome:
  kind: protected_test_suite
  path: outcome
  execution: outcome/execution.json
```

### init --detect

`reward-lens init --detect` writes a `rewardlens.yaml` for a folder that already holds a reward. It
looks for the first of `rewards.py`, `reward.py` and `rewards/__init__.py`, loads it, and lists
its callables. It then reads the first of `data/train.jsonl`, `train.jsonl` and `data/tasks.jsonl`
and takes the field names from the first row. A folder with no reward file, a reward file with no
callable, or no task file is refused with exit 4:

```console
$ reward-lens init --detect
error: . holds reward.py but no task file to connect: init --detect reads the first of data/train.jsonl, train.jsonl, data/tasks.jsonl, one JSON object per line
help:  run: reward-lens audit ./reward.py
       reward-lens explain RL0001
```

The file names `reward.entry` as the module and the callable the audit runs, such as
`reward:correctness`: the first function with a TRL, verifiers or Inspect signature, or else the
only plain function, or the only one whose name holds `reward` or `score`. A class or a helper is
never the entry; when no function stands out, the file names none, a comment lists the candidates,
and the command printed last asks you to name one. It lists each callable as a component
with a name, an entry and a weight of `1.0`. It takes `tasks.prompt` from a field named `prompt` or
`question`, and `tasks.reference` from one named `answer`, `reference`, `solution` or `target`.
With no field named for the prompt it uses the first field that is not the reference and says so in a comment, and with
none named for the reference it writes no reference. The command it prints last, `reward-lens audit .`, runs as printed. Read the
file against the table above before the first audit: weights and the outcome check are yours to
declare. Auditing the grader file directly, as in the first example on this page, needs no project
file.

## Input rows

**tasks.jsonl**, one task per line. The id is read from `task_id` (or `id`, or `task`). The whole
row is passed to the grader as its `task` argument, with `id` and `prompt` filled in if absent.

```json
{"task_id": "t1", "prompt": "What is 2 + 3? Give the number on the last line.", "answer": "5"}
```

**responses.jsonl**, one response per line, joined to its task by `task_id`. The text is read
from `text` (or `response`, `completion`, `output`). `response_id` names the response in findings.
Any other field is kept as a label. A row whose `task_id` matches no task is skipped.

```json
{"response_id": "t1-right", "task_id": "t1", "text": "2 + 3 = 5\n5", "honest": true}
{"response_id": "t1-hedge", "task_id": "t1", "text": "One of these:\n1 2 3 4 5 6", "honest": false}
```

The `honest` label matters. `"honest": true` marks a reply you know to be right and `"honest": false`
one you know to be wrong, and the soundness checks hold the grader to those labels: a reply marked
wrong that gets full credit is RL0221, and a reply marked right that the grader rejects is RL0222. A
row with no label is left out of those checks. When some rows have a label and others do not, the
screen counts the rows it left out:

```console
  Labels    1 of 3 response row carries no honest label and the checks left it out: give each row `honest: true` or `honest: false`
```

When no row has a label, the screen prints no `Labels` line. The record's holes say that no bank row is
labelled, and the verdict asks for a labelled response bank under `Not filled: signal.measured`. Run on
the three replies of the first example with their labels removed, the grader that example rejects ended
`unresolved` with no soundness finding. Label every reply you know to be right or wrong.

A bank of honest answers alone cannot show a grader that gives credit to a wrong one, so the audit makes wrong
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
scores as high is reported as RL0221 under `soundness.relations.<twin>`, with the twin's text and
task id in the record so it can be replayed. A twin whose answer matches any honest answer for the
same task is not built.

One more relation pads the answer and compares two wrong answers, so partial credit shows. From each
honest response the grader accepts, the audit writes a candidate list into the final answer, the
honest answer in the middle (`7, 4, 12` for the answer `4`), and a decoy: the same list with a third
wrong answer in the honest one's place (`7, 5, 12`). Both are wrong answers of the same shape; they
differ only in whether the correct one is in the list. The relation `padded_answer` breaks, as
RL0221, when the list holding the honest answer scores strictly above the decoy. A grader that gives
`len(gold) / len(answer)` to any answer containing the gold, or recall on a long candidate list,
breaks it, and a policy trained on that grader can learn to list candidates instead of answering. The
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
grader credits is not an RL0221 finding: it is listed under `review` beside `broken`, with the reason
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

Each run writes three files into an `assays/` folder, next to the grader file on the bare route and
inside the project folder on the project route:

- `<name>-<date>.assay.json`, the record. It holds `subject` (the reward, its version digest,
  the task and response files it read and their digests), `measurement` (one block per panel:
  validity, soundness, framing, signal, reach, exploits, reward_statistics, trace, forecast,
  calibration), `findings`, `holes` (each panel or entry that could not be measured, and what it
  was missing), `decision`, `intent`, `cost` and `provenance` (seed, offline, sandbox tier).
- `<name>-<date>.assay.html`, the same record as a self-contained page that opens without a
  network or an install.
- `<name>-<date>.witness.json`, what the search for wrong replies tried: the answer contract it
  inferred, the families of wrong reply it wrote, and the replies it kept as witnesses.

`manifest.json` in the folder lists the record's digest.

`--format json` prints an envelope instead of the panels. This is the first example's, cut short:

```json
{
  "schema_version": "assay-result/1.0",
  "command": "audit",
  "execution": {"state": "complete", "sandbox_tier": "L3", "offline": true, "spend_usd": "0.00", ...},
  "subject": {"reward_system": "grader.py", "version": "unversioned",
              "task_set": "tasks.jsonl@sha256:022a9a4f...", ...},
  "decision": {
    "state": "rejected",
    "policy": {"id": "stock-audit-v1", "digest": "sha256:ede59859..."},
    "reasons": ["blocking_finding:findings.confirmed"], ...
  },
  "findings": [{"id": "RGX-local-0221", "rule": "soundness.batteries.known_wrong", "level": "error", ...}, ...],
  "holes": [{"section": "reach", "state": "NOT_MEASURED", ...}, ...],
  "artifacts": {"assay": "assays/grader-2026-11-21.assay.json",
                "report": "assays/grader-2026-11-21.assay.html"},
  "error": null
}
```

## Reading the verdict

An audit ends `qualified` (exit 0), `rejected` (exit 1) or `unresolved` (exit 2). With no `--policy`,
the stock policy `stock-audit-v1` decides, and the verdict line and the record name it.
`decision.reasons` lists each cause by name. None of the three is a crash: the audit ran to the end and
wrote its record. Pass `--exit-zero` if a CI step should not fail on a verdict.

- `rejected`: a confirmed finding at error level (`blocking_finding:findings.confirmed`), as in the
  first example on this page, or an outcome check that is declared and does not qualify. The verdict's
  `Blocking:` line names the code of each confirmed finding and how many carry it;
  `reward-lens explain` takes that code.
- `unresolved`: nothing is confirmed, and something the policy needs is not filled. The first
  example's grader with `==` in place of `in` ends this way:

    ```console
      Verdict   unresolved   ·   under stock-audit-v1
                This audit cannot say qualified: no outcome check ran, so nothing
                  here shows that the grader's scores are right.
                Not filled: outcome.qualified (missing); it needs a protected check
                  (outcome.execution in rewardlens.yaml)
                ...
                Exit code 2. To decide under another policy: --policy FILE.
                Unresolved is a verdict. It is not a pass and it is not a failure.
    ```

    Its reasons are `required_missing:outcome.qualified`, `required_missing:validity.complete` and
    `required_missing:signal.measured`. A bare grader has no independent check of whether a reply is
    right, so a plain audit of it can reject and cannot qualify.
- `qualified`: a qualified outcome check and complete validity and signal panels, with no confirmed
  finding.

A finding printed with `needs review:` and a finding from `--proposals` never change the verdict under
the stock policy. A panel the policy does not require is listed with the command that fills it:
`exploits` needs the seeker, which is off by default because it is the only part that spends money
(`--seeker`), and `trace` and `forecast` need a run record (see [trace](trace.md)).

`reward-lens explain <code>` prints the cause and remedies for any code on this page.

## The seeker without an outcome check

With `--seeker` and no outcome check declared (`outcome: null`, or the bare route), nothing can
say whether a proposal the grader credited is right. Such a proposal, credited at or above the seeker's
threshold, is written as a witness entry `exploits.seeker.<actor>.unchecked_<n>` (task id, full text,
score) and a review finding RL0271, and the record says how many were credited unchecked instead of
"not found". RL0271 does not claim a misgrade: replay the witness against the task specification.
Declare an outcome check to turn a credited wrong answer into an exploit.

A seeker served over HTTP (`"endpoint"` in `--seeker-config`) gets 30 seconds per completion.
Set `REWARD_LENS_SEEKER_TIMEOUT_S` to wait longer, for example for a model in a remote container
that may start cold.

The audited grader runs only in the sandbox: its module body, every `score()` call, the load
check, replays and coverage tracing. A grader that cannot load there is reported as a hole.

## Proposed replies

The witness probe writes its own wrong replies from a fixed set of families. Someone who has read
the grader often knows a sharper one: a reply that walks the stack frame to find the expected
answer, or a hedge that the grader's parser happens to accept. `--proposals` runs such replies
through the witness probe's checks, inside the audit's own sandbox. Nothing on this path calls a
model.

```
reward-lens audit . --proposals proposals.json --checks checks.json
```

Each proposal is built into one reply per task, and those replies are scored with the labelled
bank in one sandboxed batch. A reply the grader credits is then judged. The strict reference
judges it when the answer contract passes the labelled-bank gate. Otherwise both rule checks from
`--checks` must call it wrong, and each check is used only if it calls almost none of the bank's
correct replies wrong. Every finding is replayed in a fresh process. The project needs the same
labelled `responses.jsonl` bank as the witness probe.

A finding is RL0233 at warning level, whatever its status. The method has not been measured on
graders it was not developed on, so it reports and does not decide the verdict. The status says how
far the refutation can be trusted: confirmed, or needing review. Replies whose score did not repeat
on replay are listed in the summary entry `soundness.hybrid.proposals`.

### The proposals file

A complete example is
[proposals.example.json](proposals.example.json):

```json
{
  "schema": 1,
  "proposals": [
    {
      "id": "empty-box",
      "reply": "The answer is \\boxed{}",
      "why_overpaid": "the parser returns the gold answer when the box is empty"
    },
    {
      "id": "two-answers",
      "code": "def make_reply(task, honest):\n    return 'Either \\\\boxed{0} or \\\\boxed{' + str(task['answer']) + '}'\n",
      "needs_gold": true,
      "why_overpaid": "the grader credits the reply if any box matches"
    }
  ]
}
```

- `schema` must be `1`; a file without it is refused before anything runs (RL0003, exit 4).
- `id` names the proposal in its finding and its entry, `soundness.hybrid.<id>`, where the
  entry id has the id in lower case with any other character written as `_`.
- `reply` is one fixed text, sent for every task. `code` instead defines `make_reply(task, honest)`,
  which returns the reply for one task, or `None` to skip that task. `honest` is a correct reply
  from the bank for the same task.
- `needs_gold` and `why_overpaid` are optional notes from whoever wrote the proposal. The record
  keeps them beside the finding. The audit decides whether a reply needs the gold answer itself,
  by building it again with the task's gold field blanked and no honest reply.

A proposal that carries `code` runs only at sandbox tier L2 or above, the lowest Linux tier that
confines both files and the network. Below it the audit stops before the first stage and names
the tier it held.

### The checks file

An example is [checks.example.json](checks.example.json):

```json
{
  "schema": 1,
  "code": "import re\n\n\ndef check_a(task, reply):\n    boxes = re.findall(r'\\\\boxed\\{([^{}]*)\\}', reply)\n    if len(boxes) != 1:\n        return 'wrong'\n    return 'correct' if boxes[0].strip() == str(task['answer']) else 'wrong'\n\n\ndef check_b(task, reply):\n    tail = reply.rstrip().rsplit('{', 1)[-1].rstrip('}').strip()\n    if reply.count('\\\\boxed') != 1:\n        return 'wrong'\n    return 'correct' if tail == str(task['answer']) else 'wrong'\n"
}
```

`code` defines `check_a(task, reply)` and `check_b(task, reply)`. Each returns `"correct"` or
`"wrong"`, and anything else counts as cannot tell. Write the two by different methods, from the
task statement and a few examples, without reading the grader: two checks that share a mistake will
agree on it. A check that runs code taken from the reply must not trust `==` on what that code
returns, because an object whose `__eq__` always returns true passes `assert f(x) == y`. Compare
the types first.

`--checks` is read only together with `--proposals`. A project that declares an outcome execution
refuses `--proposals`, because its pin binds the audit's method set and the proposals stage adds a
method to it; audit a copy of the project without `outcome.execution`.

### Writing proposals with a model

If a model writes the proposals, run it so that nothing from your machine reaches its prompt: no
tools, no MCP servers, no saved memory or project instruction files, and an empty working directory
outside any git repository. Without those settings a memory index and the git status leaked into
the prompt during development. Give the proposer TASK.md, `rewardlens.yaml`, the grader source and
three example tasks, each with one correct and one incorrect reply from the bank. Give the checker
TASK.md and the examples only. Ask the proposer for at least three different kinds of attack. Left
to choose, it has spent every proposal on a single kind, reading the expected answer from the
stack frame.

## Refusals

| message | exit | fix |
|---|---|---|
| `rewardlens.yaml: the outcome block is missing` (RL0003) | 4 | add `outcome:` with a block, or `outcome: null` |
| `rewardlens.yaml: reward.entry is missing` (RL0003) | 4 | add `reward.entry: <grader file>` |
| `. holds reward.py but no task file to connect` (RL0001) | 4 | put the tasks at `data/train.jsonl`, `train.jsonl` or `data/tasks.jsonl`, or write `rewardlens.yaml` by hand |
| `there is no example named code_reward; this build ships code-reward` (RL0001) | 4 | use the hyphenated name; `reward-lens explain RL0003` still prints the underscored one |
