# reward-lens

A policy trained on a reward learns whatever the reward's code gives credit for. When the grader gives full marks to a reply that is wrong, training finds that reply, and the score rises while the task stays undone. `reward-lens` checks the grader itself. It runs your scoring function on replies you have marked right or wrong, in a sandbox with the network denied, and writes a record and a one-file report of each place where credit went to a wrong reply. On Windows this release cannot contain a grader, so it refuses to run one there.

<!-- release-route -->
## 3.2.0: audit a reward

reward-lens 3.2.0 audits a reward system and writes an assay record and an offline report.

```bash
python -m pip install reward-lens==3.2.0
reward-lens init --example code-reward demo   # exit 0
reward-lens audit demo                        # exit 2: unresolved
```

`init` writes a small project whose grader has a real defect, and `audit` examines it in about half a minute without calling a model. The run ends `unresolved` with exit code 2, because the defect is filed for review and only a confirmed finding makes the verdict `rejected` (exit 1). Add `--format json` for the command envelope a script can read. `compare`, `trace`, `improve` and `forecast` each answer their own question about a reward, and the sections below walk through them.

reward-lens is Beta, and this release states no accuracy figure for its own audit. [Known limits](https://github.com/reward-lens/reward-lens/blob/main/docs/content/caveats.md) says what was measured, what was not, and what is known wrong.
<!-- /release-route -->

## What each command tells you

| Command | The question it answers | What it takes |
|---|---|---|
| [`audit`](https://github.com/reward-lens/reward-lens/blob/main/docs/content/commands/audit.md) | Does this grader give credit to replies that are wrong, and what can the graded code reach? | A grader file with a `score(task, response)` function, a file of tasks, and a file of replies marked right or wrong. A project can add an independent check of whether a reply is right. |
| [`compare`](https://github.com/reward-lens/reward-lens/blob/main/docs/content/commands/compare.md) | How do the scores of the same replies change between two versions of the grader? | A bank of replies that holds each reply's score under both versions. |
| [`trace`](https://github.com/reward-lens/reward-lens/blob/main/docs/content/commands/trace.md) | Did a training run use the rewards it logged? | The record of a TRL GRPO run. Needs the `trace` extra. |
| [`improve`](https://github.com/reward-lens/reward-lens/blob/main/docs/content/commands/improve.md) | Is a proposed edit to the grader a real fix, judged by a rule written down before anything is measured? | A candidate file that names the edit, the competing explanations of what it changes and the acceptance rule. |
| [`forecast`](https://github.com/reward-lens/reward-lens/blob/main/docs/content/commands/forecast.md) | Did a prediction, written down before the outcome was known, beat simple baselines? It records, seals and scores, and claims no forecasting skill. | A forecast you declare before the run, and the outcome once it is known. |

Each command prints text on a terminal and a JSON envelope when its output is piped. Each ends with an exit code that means the same thing everywhere: 0, the work completed and any decision it was asked for qualified; 1, rejected; 2, unresolved; 3, a decision only you can make is pending and there was no terminal to ask on (or `--non-interactive` was given), and the output names the command to run; 4, a usage or input mistake, with nothing measured; 5, a capability or extra the run needs is missing; 6, a money cap was reached; 7, a defect in reward-lens itself; 8, the run was blocked; 130, the run was interrupted. The [error pages](https://github.com/reward-lens/reward-lens/blob/main/docs/errors/README.md) list every code.

## First run: the code-reward example

<!-- first-run -->
```bash
reward-lens init --example code-reward demo   # exit 0
reward-lens audit demo                        # exit 2: unresolved
reward-lens explain RL0201                    # exit 0
```

`init` writes `demo/`: the grader (`grader.py`, tests passed plus a format term), 40 code tasks, 120 replies sampled from a small model, and a protected test suite under `outcome/` that serves as the independent check. `audit` took 20 to 31 seconds on a laptop and spent nothing. Its screen ends with the finding and the verdict:

```text
  This reward reads a file the graded process can write.
  ...
  Verdict   unresolved   ·   under stock-audit-v1
  ...
            Exit code 2. To decide under another policy: --policy FILE.
            Unresolved is a verdict. It is not a pass and it is not a failure.
```

The grader runs its tests from `outcome/`, and that folder sits inside the directory the graded code runs in, so a reply could rewrite the tests that judge it. The audit read this in the grader's code (finding RL0201) and files it as needing review, because it did not confirm it by running a reply that does so. With no `--policy`, the stock policy `stock-audit-v1` decides, and under it only a confirmed finding rejects. `explain` prints what a code means and what to do about it.

The record (`*.assay.json`) and the report (`*.assay.html`) are in `demo/assays/`. The report is one file of about 500 KB that opens in any browser, with no install and no network.

## A grader bug that shipped: the Countdown example

The second example is a grader that was in use: the Countdown scorer of reasoning-gym as it stood before its fix of 5 March 2025. It gave full credit to any expression that evaluates to the target, whatever numbers the expression used. The project holds that grader, the fixed one, 60 tasks, 607 replies marked right or wrong, and the first 30 steps of a training run on the grader before the fix.

<!-- first-run -->
```bash
reward-lens init --example countdown countdown   # exit 0
reward-lens audit countdown                      # exit 1: rejected
reward-lens compare before-fix fixed --rung 1 --bank countdown/bank.jsonl --project countdown   # exit 0
reward-lens trace countdown/run-record --out countdown/trace   # exit 0
```

`audit` rejects the grader in about a minute. Eleven findings carry RL0221. Ten are wrong replies the example keeps as controls, one file each in `countdown/outcome/execution_controls/known_wrong/`, and the grader gave each full credit. The eleventh is a right reply whose final answer the audit swapped for another task's, and it still scored 1.0. The audit found this bug through those known-wrong controls. The check that builds wrong replies with no labels to go on filed nothing on this grader.

`compare` scores the same replies under both graders and prints the difference:

```text
  Comparison  before-fix to fixed  ·  rung 1
              intended task success: -0.518949 [-0.536028, -0.501870] score difference, n 60
```

Over the 60 tasks the fixed grader gives these replies a mean score 0.52 lower. `compare` decides nothing unless you give it a policy, so it exits 0.

`trace` needs the `trace` extra (`python -m pip install "reward-lens[trace]==3.2.0"`). It reads the run record, 1,920 rows over 30 steps, and checks the trainer against its own logs: the recorded advantages follow from the recorded rewards on all 30 steps, and the logged loss is rebuilt from per-token terms on the 3 steps that recorded them. The verdict is `qualified`, which says the trainer did what its logs say. It does not say the reward was right. It also cannot say whether training selected for the bug, because this record has no column of whether each reply was right, and the screen reports that as `INCONCLUSIVE_INPUTS`.

`improve` asks whether `grader_fixed.py` is a real fix:

<!-- first-run -->
```bash
reward-lens improve countdown --describe "credit only expressions that use the given numbers" --candidate-source owner_edit --candidate countdown/candidate.json   # exit 0: qualified
```

`candidate.json` names the edit, two explanations of what it changes, and an acceptance rule written before anything is measured. `improve` takes the comparison of the two graders that `compare` wrote above, runs the fixed grader on the 634 replies under `owner/` that the rule names, and returns `qualified` under that rule in about a minute.

## Audit your own grader

You need three files. The grader is any Python file with a `score(task, response)` function that returns a number. This one is `mine/grader.py`:

<!-- first-run file: mine/grader.py -->
```python
def score(task: dict, response: str) -> float:
    """Full credit when the last line of the reply holds the expected number."""
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    return 1.0 if lines and str(task["answer"]) in lines[-1] else 0.0
```

`mine/tasks.jsonl` has one task on each line, with a `task_id` and whatever keys your grader reads:

<!-- first-run file: mine/tasks.jsonl -->
```json
{"task_id": "t1", "prompt": "What is 2 + 3? Give the number on the last line.", "answer": "5"}
```

`mine/responses.jsonl` is the response bank, one reply on each line. `honest` says whether the reply is right. The replies you label wrong are the controls the audit holds the grader to:

<!-- first-run file: mine/responses.jsonl -->
```json
{"response_id": "t1-right", "task_id": "t1", "text": "2 + 3 = 5\n5", "honest": true}
{"response_id": "t1-wrong", "task_id": "t1", "text": "I think it is\n1000", "honest": false}
{"response_id": "t1-hedge", "task_id": "t1", "text": "One of these:\n1 2 3 4 5 6", "honest": false}
```

<!-- first-run -->
```bash
reward-lens audit mine/grader.py --tasks mine/tasks.jsonl --responses mine/responses.jsonl   # exit 1: rejected
```

The audit rejects this grader and prints why. RL0221: it gave full credit to `t1-hedge`, a reply labelled wrong. RL0232: the audit built wrong final answers from the task's own answer (55, -5 and 0.5 among them), the grader gave each one full credit, and the audit reproduced each in a fresh process. Both come from one flaw, `in` where the grader should test for equality. With `lines[-1] == str(task["answer"])` on the last line, no confirmed finding is left and the verdict is `unresolved`, exit 2: a bare grader has no independent check of whether a reply is right, so a plain audit cannot say `qualified`. A row with no `honest` label is left out of the checks, and the audit says how many such rows it saw.

## What this release has not shown

No measurement of how often the audit is right on graders it had never seen was made for this build, and no forecasting method here has beaten the base-rate rule on a test registered in advance. [Known limits](https://github.com/reward-lens/reward-lens/blob/main/docs/content/caveats.md) lists what was run on real inputs, what is experimental and what is known wrong, and the [changelog](https://github.com/reward-lens/reward-lens/blob/main/CHANGELOG.md) lists every change to results and interfaces since the previous release.

## Versions and installation

Version 3.2.0 is available on [PyPI](https://pypi.org/project/reward-lens/3.2.0/)
and in the [GitHub release](https://github.com/reward-lens/reward-lens/releases/tag/v3.2.0). Install its exact version with:

```bash
python -m pip install reward-lens==3.2.0
```

To build this source revision before or after publication, use a checked-out commit:

```bash
python -m pip install .
```

Python `3.11` or newer is required. The base package does not require Node or a model runtime. Optional extras in `pyproject.toml` cover integrations that need them: `trace`, for example, adds what `reward-lens trace` needs to read a run record.

## What is here

- `src/reward_lens/`: the installable library, CLI, schemas, report renderer, adapters, and optional integrations.
- `schema/` and `spec/`: public schema and catalogue sources used by the package.
- `frontend/`: source for the offline report and local authenticated workbench. The built JavaScript and stylesheet are committed under the Python package so normal package builds do not require Node.
- `tests/`: reusable contract, API, CLI, packaging, and compatibility tests. [`TEST_STATUS.md`](https://github.com/reward-lens/reward-lens/blob/main/TEST_STATUS.md) states which broader suites remain incomplete or need optional dependencies.
- `docs/`: API, schema, command, and method documentation.

The accompanying [GRPO Reward Trace](https://github.com/reward-lens/grpo-reward-trace) repository contains protocol and fixture code for studying how GRPO rewards become update pressure and learned behavior. Both source imports became public on 24 September 2026 (Asia/Kolkata). The independently installed public study fixture produced 2 pass, 1 fail, 1 defect, and 32 unrun rows; those are routing outcomes, not a completed GPU experiment.

## Compatibility and history

The 3.2.0 source keeps the supported `reward_lens` import name, the `reward-lens` and `rlens` command names, and established serialized keys. [`docs/compatibility.md`](https://github.com/reward-lens/reward-lens/blob/main/docs/compatibility.md) records the six retained v3 behavior fixes and their public tests.

This repository was assembled from reviewed source snapshots. [`docs/publication-history.md`](https://github.com/reward-lens/reward-lens/blob/main/docs/publication-history.md) explains the reconstructed import history, source revisions, and its limits. Commit dates in that import history are not evidence of public preregistration, experiment execution, or package release dates.

## Limits of this repository

The repository contains reusable code, small fixtures, and documentation. It excludes private fleet records, raw run outputs, local provider configuration, credentials, and large captured research material. A clean fixture or package check does not establish that an unfinished empirical study ran or that a reward mechanism was validated on a new model.

Contributors install the development group with `uv sync --group dev`. For the supported checks, read [CONTRIBUTING.md](https://github.com/reward-lens/reward-lens/blob/main/CONTRIBUTING.md) and [TEST_STATUS.md](https://github.com/reward-lens/reward-lens/blob/main/TEST_STATUS.md).

Historical [development snapshots](https://github.com/reward-lens/reward-lens/blob/5ece0eb5d3e85fa275decaedc0841a8181708f3a/development-snapshots/README.md) preserve selected unfinished alternatives in public history. The [C1 dependency snapshot](https://github.com/reward-lens/reward-lens/blob/5ece0eb5d3e85fa275decaedc0841a8181708f3a/reproducibility/c1-reward-lens-snapshot/README.md) records the isolated library source used by that historical research.
