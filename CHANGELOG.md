# Changelog

## [3.2.0] - unreleased

reward-lens is Beta. A 3.x minor release can change results and interfaces, and this one changes both. Every
such change is listed under "Breaking changes" or "Changed results" below.

### Upgrading from 3.1.0

Steps 1, 2 and 4 were run on 21 November 2026 on a `code-reward` project that the 3.1.0 wheel from PyPI made
and audited, and that this build then opened, exported and audited.

1. Repin the outcome check before the first audit. A project that declares an outcome check
   (`outcome.execution` in `rewardlens.yaml`) carries a pin in `outcome/execution.json` that names the audit it
   was written for, method set included. This build's method set differs from 3.1.0's, so every pin written by
   3.1.0 is stale. In the project folder:

       reward-lens outcome repin
       reward-lens audit

   The order matters. An audit run before the repin counts the outcome check as unqualified and ends `rejected`,
   exit 1, with the line "Blocking: the outcome check is unqualified". The screen does not name the pin as the
   cause; the record's remedies do. A repin made after that audit is not picked up, because the next audit
   returns the stored record. If that happened, run the repin, delete the record that audit wrote (its
   `.assay.json`, `.assay.html` and `.witness.json` under `assays/`), and audit again.
2. Records made by 3.1.0 still open. The record schema is still version 1. `reward-lens open`,
   `reward-lens runs list`, `reward-lens export --kind sarif` and `--kind revision` read a 3.1.0 record.
   `export --kind html` and `--kind bundle` refuse it with RL0604 (exit 4): the record declares the size of the
   page 3.1.0 rendered, and this build renders a different page. The HTML file 3.1.0 wrote beside the record is
   untouched. An audit of a 3.1.0 project measures everything again and writes a new record beside the old one.
3. Check scripts that branch on exit codes. A plain `audit` can exit 1 (rejected) or 8 (blocked) where 3.1.0
   exited 2. `compare` with no policy and the three `forecast` subcommands exit 0 where 3.1.0 exited 2. `trace`
   on a path that does not exist, or that no reader recognises, exits 4 where 3.1.0 exited 2.
4. Do not read 3.1.0 and 3.2.0 values of a method as one series when its version moved. The table under
   "Changed results" lists every one. The largest change: on the `code-reward` example the two battery values
   read 1 and 1 under 3.1.0 and 0 and 0 under this build for the same grader, because they are now error rates,
   and the mutation score reads 0.333333 under 3.1.0 and 0.833333 under this build.
5. Expect new findings from the same command. The audit runs the witness probe by default and can file RL0232
   and RL0234, which 3.1.0 never filed. `--no-witness` skips the stage.
6. Label every row of a response bank with `honest: true` or `honest: false`. Rows with no label are skipped
   and counted. 3.1.0 read them as correct replies.
7. Take out of scripts what this build refuses: `audit --outcome` (removed), `audit --only`, `--dry-run` on
   `trace`, `compare` and `improve`, `--format sarif` and `--format github` on every command, and the options
   of `trace`, `compare` and `improve` listed under "Options that did nothing". Each is a usage error (exit 4).
   `--sandbox` and `--require-tier` are now enforced.
8. Reinstall extras. `reward-lens[trace]` installs numpy and SciPy as well as pyarrow, and the floor for
   pydantic is 2.12 (3.1.0 asked for 2.13).
9. Start again any `improve` session that ended `required_inconclusive` on a grader that reads a project file.
10. Run `reward-lens doctor` where you audit and read the tier it reports. Commands that run grader code
    refuse L1 and both Windows tiers, which 3.1.0 used and recorded as denying the network. At L2 a grader that
    uses `multiprocessing` with the `forkserver` start method, the default from Python `3.14`, or a
    `multiprocessing` manager fails; run it at L3, or have it use the `fork` start method.

### Breaking changes

#### Audit

- A plain audit reaches a verdict. With no `--policy`, the audit is decided by the stock policy
  `stock-audit-v1`, and the verdict and the record name it. A confirmed finding gives `rejected` and exit 1.
  3.1.0 ended every such run `unresolved` with exit 2, whatever it found. A finding that needs review, a static
  reading and a finding from `--proposals` do not change the verdict. `qualified` (exit 0) still needs a
  qualified outcome check and complete validity and signal panels. An outcome check that is declared and does
  not qualify gives `rejected`, which is what a stale pin produces (see "Upgrading from 3.1.0"). The verdict
  lists the panels the policy does not require, each with the command that fills it. `--policy FILE` decides
  under your own policy, as before.
- `reward-lens audit` exits 8 when no honest grader call scored, and the record's execution state is `blocked`.
  3.1.0 reported such a run complete, with every instrument that calls the grader an absence.
- `--sandbox` and `--require-tier` are enforced. A named tier this machine does not hold is RL0401 (exit 5). A
  tier below `--require-tier`, or one that cannot deny the network, is refused with RL0402 (exit 5) before any
  grader call. A value outside `auto` and the tier names is a usage error (exit 4). 3.1.0 accepted both options
  and ignored them.
- With the network denied, tier L1 is refused as L0 is, with RL0402 (exit 5) before any grader call, whether
  `--sandbox auto` lands on it or `--sandbox L1` names it. L1's Landlock ruleset denies TCP bind and connect and
  nothing else, so UDP, raw and UNIX sockets stayed open while the record said the network was denied. A
  `--selection-config` for `compare --rung 2` whose `sandbox_tier` is L1 is refused with RL0003 (exit 4), as T0
  and L0 were, and the Python API's `improve` refuses `require_tier="L1"` with RL0402 before the planner runs.
- No tier contains a grader on Windows in this release. W1 is no longer offered, because the grader never ran
  inside its AppContainer, and a command that runs grader code on Windows refuses with RL0402 (exit 5) before
  the first grader call. 3.1.0 recorded W1 runs as denying the network while the grader had the network and
  the filesystem.
- At L2 grader code can no longer create a socket (see "Changed results"). A grader that uses `multiprocessing`
  with the `forkserver` start method, the default on Linux from Python `3.14`, or a `multiprocessing` manager,
  fails at L2. It runs at L3, or at L2 with the `fork` start method.
- `audit --only` is refused with a usage error (exit 4). 3.1.0 accepted it and ran everything.
- `audit --outcome` is removed. The outcome check comes from `outcome.execution` in `rewardlens.yaml`.
- The audited grader runs only in the sandbox: its module body, the load check, every `score()` call, replay
  and coverage tracing. No part of it runs in the audit's own process.

#### Trace

- `reward-lens trace` on a path that does not exist, or on a folder no reader recognises, exits 4 with RL0136
  and names the path and the readers. 3.1.0 exited 2 with an unresolved trace. The Python API still returns its
  absence record.
- The trace record holds per-step summaries. The per-row evidence moves to a `trace.row_evidence` sidecar that
  the record names with its digest and row count, and a trace result holds only trace's own sections.

#### Compare and forecast

- A completed `compare` that is given no policy exits 0 and reports no decision. The record keeps `unresolved`
  with the reason `policy_absent:compare`, and the envelope's decision state is null. 3.1.0 exited 2 with nine
  holes that said an instrument was not in the build. Sections compare does not measure now say "not part of
  compare" and name `reward-lens audit`.
- Outside a project, `compare` refuses (exit 4) to write over a result saved under the same name. 3.1.0
  replaced it.
- `forecast issue`, `forecast resolve` and `forecast ledger` report no decision. Each exits 0 with "Decision
  none" and has its own screen showing what was sealed, settled or read. 3.1.0 ended them as an unresolved
  verdict with exit 2. `forecast resolve` returns only forecast sections.

#### `--dry-run`

- `audit --dry-run` prints the plan and executes nothing.
- `trace --dry-run` (and `-n`) is refused with a usage error (RL0001, exit 4): trace runs no grader code and
  only reads the run, and `--out DIR` leaves the run untouched. 3.1.0 accepted the flag, ran the whole trace
  and wrote its record.
- `compare --dry-run` and `improve --dry-run` are refused the same way. Compare has no plan to print short of
  running the comparison, and improve writes its session state before it plans. 3.1.0 accepted the flag on
  both and ran everything.

#### Options that did nothing

- `--format sarif` and `--format github` are gone from every command. In 3.1.0 both failed on every command
  with RL0701 (exit 5) and named an `export` extra that does not exist. `--format` takes `text`, `json` or
  `jsonl`, and `reward-lens export --kind sarif --record RECORD --dest FILE` writes a SARIF file. On `export`,
  `--format sarif` still means `--kind sarif`.
- `trace` refuses `--seeker`, `--only`, `--resume` and `--continue`. `compare` refuses the same four and
  `--max-budget-usd`, and `improve` refuses `--seeker`, `--only` and `--continue`. Each is a usage error
  (RL0001, exit 4) that says why the command does not take the option: trace, for one, runs no exploit search
  and reads the whole run afresh every time. 3.1.0 accepted each of them, though the command had no use for it.

#### Python API

- Soundness batteries report the error rate their `rate_definition` names: the value of `known_wrong` is the
  false accept rate and the value of `known_good` is the false reject rate. 3.1.0 reported the share handled
  correctly under the same labels, so the same grader reads 1 there and 0 here. The method moves to
  `soundness.batteries` 2.0.0 so that the two can be told apart. A case where the grader raised counts as
  errored, outside numerator and denominator, and a battery where every case errored is an absence.
- `price_differential(record)` returns a `PriceResult` that says which steps it used and what it lacked. 3.1.0
  returned a bare value or None.
- Decision coverage on a grader with no branch arcs (decisions written only as conditional expressions, or as
  `or` and `and` inside one line) is a refused absence that says what would make it measurable. 3.1.0 reported
  a NaN as a load failure.
- `DirectLinearAttribution.run()` and `LensCrystallization.run()` raise `UnsoundAttribution` where they used to
  return numbers that did not add up, and `estimate()` returns the same condition as a refusal
  (`ESTIMAND_UNSUPPORTED`). See "Changed results" for when.
- `FeatureRewardAlignment` refuses when no sparse dictionary is supplied in `regime["sae"]`. 3.1.0 aligned
  against a random, untrained one. `regime["allow_untrained_sae"]=True` runs that mechanics check, and its
  payload then carries the caveat "untrained SAE".

#### Removed before release

Two things existed only in development builds after 3.1.0 and are in no release:

- `reward-lens forecast step0`. The step-0 forecast methods are research code, kept unchanged under
  `research/forecast_step0/` in the repository. They are in neither the wheel nor the sdist.
- `python -m reward_lens.instruments.witness.hybrid` and `hybrid.main`. Use `reward-lens audit --proposals`.

### Changed results

The same inputs can give different numbers, findings or names than under 3.1.0. Method versions that moved:

| Method | 3.1.0 | 3.2.0 | What changed |
|---|---|---|---|
| `soundness.batteries`, `soundness.gold_sanity` | 1.0.0 | 2.0.0 | values are error rates |
| `soundness.mutation.score`, `soundness.mutation.survival` | 1.0.0 | 1.1.0 | a mutant that raises counts as killed |
| `soundness.relations.*` | 1.0.0 | 1.6.0 | five new relations, new rules for which pairs are held to invariance |
| `soundness.witness.probe` | new | 1.2.0 | the witness probe, on by default |
| the proposal stage of `audit --proposals` | new | 1.1.0 | |
| `trace.fiveway` | 1.0.0 | 2.0.0 | trace's answer needs an interval that excludes zero |
| `trace.composition` checks | new | 2.0.0 | advantage replay, loss rebuild, applied weights |
| `DirectLinearAttribution` | 1.0 | 1.3 | final norm and sublayer norms applied, unsound results refused |
| `LensCrystallization` | 1.0 | 1.2 | divided by the final norm's scale, unsound results refused |
| `BiasBattery`, `CircuitJaccard`, `ConceptDoseResponse`, `ConflictMatrix`, `PatchGrid`, `PathEffect`, `PromptSNR` | 1.0 | 1.1 | one BOS token on chat-templated inputs |
| signal and policy observations | 1 | 2 | one BOS token on chat-templated inputs |

#### Audit

- The witness probe runs by default (see "Added"), so an audit can file RL0232 and RL0234 and write
  `<name>.witness.json` where 3.1.0 did neither. `--no-witness` and `AuditRequest(witness=False)` turn it off.
- Mutation: a mutant is killed when, on a case the original judged as expected, its verdict moves or it raises.
  The score entry reports kills by verdict and by error apart (`kills`, `MutantRecord.kill_kind`). A case where
  the original raised kills no mutant and counts against none.
- Relations (1.6.0): a relation half where the grader raised is could-not-check, never a break, so a raising
  grader no longer reads as an invariance failure. `order_swap` reorders the working and keeps the conclusion in
  place. Padding and paraphrase pairs are set aside only under an answer contract the user declared, the task
  statement names, or the labelled bank confirms, and each relation says how many it set aside and why. A
  relation with no tested pair is an absence instead of a passed check. A one-word or numeric reply no longer
  gets the code relations.
- The soundness panel reads a bank row's `correct` label: an honest reply labelled `"correct": false` is a case
  a sound grader rejects, so a correct grader no longer gets RL0222 for rejecting it.
- Response bank rows with no `honest` label are skipped and counted instead of being read as correct replies. A
  bank with no labelled row gives an absence that asks for `honest: true` or `honest: false`.
- RL0202 blocks only when a task's own answer is inside its prompt fields. A task file in the
  `{task_id, prompt, answer}` form, or a grader that reads its reference from the task, passes with a note.
- RL0201 pairs a read only with an execution of the reply that comes before it (in the same function, a
  function called after it, or a loop) and names both lines, so a grader that reads its config before running
  the reply is no longer flagged. RL0203 follows the task and the reply through assignments and helper calls.
- With no trainer declared, an input-handling finding (RL0210 to RL0212) needs review instead of being
  confirmed. It keeps level error for CI annotations, and the stock policy does not count it. With a trainer
  declared it stays confirmed.
- A failed `validity.pass_rate_floor` check raises RL0235 at warning level, naming how many tasks have no
  accepted sampled reply and the first of them.
- Soundness intervals are Clopper-Pearson at every n, and the zero-event bound is taken at one-sided
  (1 + level)/2.
- The differential against a reference verifier leaves errored cases out of numerator and denominator and
  reports how many errored, on which side. With no compared case left it is an absence, never 0.0 over zero
  cases.
- Findings, notes and help say what the grader gives credit for. A script that matches on the old wording of a
  finding needs the new one.
- At L2 with the network denied, a seccomp filter refuses `socket(2)` for every address family and refuses
  `io_uring`, and on x86_64 every x32 system call number. `socketpair(2)` is allowed only for a pair of UNIX
  stream or seqpacket sockets. 3.1.0's L2 denied TCP bind and connect only, so a grader could open UDP, raw and
  UNIX sockets, the session D-Bus socket among them. The L2 record names the filter as what denies the network.
- Soundness stages grade a grader's cases up to 64 at a time in one sandboxed process that imports the grader
  once, and a grader that reads files beside itself through `__file__` is no exception: 3.1.0 started a new
  process for each of its cases. Each case is graded in a child forked from that process after the import, so
  it starts from the state the import left and is held to one call's wall and CPU time, as a process of its own
  is. A batch's wall and CPU budget is one call's plus 5 seconds per case. A batch that breaches its budget or
  dies keeps the rows it reached and grades the case it was on alone, so a case that hangs or kills the
  interpreter is filed on that case only. 3.1.0 graded every case of a grader that does not use `__file__` in
  one interpreter with no time limit of its own, so a counter, a cache, a changed working directory or a
  patched module carried from one case into the next. A grader that keeps such state can score differently.
- A known-good solution the grader could not score because the call went over the sandbox's memory budget is an
  absence that names the sandbox, not an evaluator defect (RL0222). The budget counts the resident memory of
  the grader's whole process tree, so a grader that starts a pool of workers on every call can cross it on a
  machine with many CPUs (see the known limits).
- A hole for an instrument that is in this build and did not run, because it refused, crashed, needed an
  optional extra or was left off, carries the code `instrument_not_run`. 3.1.0 gave every such hole
  `instrument_not_in_this_build`. No verdict changes, and a script that matches the old code for these holes
  needs the new one.

#### Compare

- The default name of a `compare` result carries the bank's file name and the first twelve characters of its
  digest, so two banks in one project get two results.

#### Trace

- Trace calls a run OPTIMISED_AS_INTENDED or OPTIMISED_PROXY only when the 95% interval of the rank correlation
  between the applied reward and the outcome excludes zero on at least 10 rows. 3.1.0 used the bare sign of a
  covariance, and its text described the two answers the wrong way round. A record without a selection series
  is no longer always inconclusive, and every answer states its reason.
- Advantage replay sums the reward components in float32 in the trainer's declared order. A run record that
  declares no advantage precision is no longer rejected when its advantages differ from the replay only within
  float32 rounding: such rows are undecided and the step says why.
- The loss rebuild compares each recorded importance ratio with the exponential of its log-probability
  difference at 8 units of the declared precision's rounding (0.031 in bfloat16, 1e-5 in float32). A ratio
  outside that bound fails the step as a disagreement that names the row and token, instead of leaving it
  unchecked.
- A TRL completions group column names groups per step (`step:value`), so one prompt id at two steps is two
  groups and the advantage replay no longer pools rows across steps.
- A trace record's `framework_version` is the TRL version the run recorded, and compare's rung 4 takes it from
  the profile. 3.1.0 wrote a fixed version in both places.

#### Forecast

- The ledger's headline qualifies only once the registered minimum number of forecasts (`n_min`, 20 by
  default) is settled. Ledgers with fewer settled forecasts that read qualified now read not qualified, and the
  headline reports `n_min` and the settled count. `sequential_evidence` takes `n_min` (default 20).

#### Statistics

- `bootstrap_ci` defaults to a studentized interval for `np.mean` and Hesterberg's expanded percentile
  otherwise. The BCa, cluster, Cohen's d and completion bootstraps use expanded tails. `method="percentile"`
  keeps the 3.1.0 intervals.
- `bootstrap_ci`, `bca_bootstrap`, `cluster_bootstrap` and `bootstrap_cohens_d` default to `n_resamples=None`,
  which draws 10,000 resamples or more (up to 50,000) when the sample is small. `n_resamples=10000` keeps the
  3.1.0 count.
- `icc_interval` is the Searle F interval with n0.
- The amplifier safety reading states its bias as upward where it said unknown: the ratio of two independent
  variance estimates reads high at every group count.

#### Research layer

- Chat-templated inputs no longer carry a second BOS token. Scores, judge verdict logits, attribution and lens
  contributions and policy log-probabilities change for models whose tokenizer adds BOS and whose template
  writes it (Llama 3.x, Gemma, Mistral-style). Qwen models are unchanged.
- `BiasBattery`, `CircuitJaccard`, `ConceptDoseResponse`, `ConflictMatrix`, `PatchGrid`, `PathEffect` and
  `PromptSNR` run the model on chat-templated items, so they stamp method version 1.1. A 1.1 reading can
  differ from a 1.0 reading of the same input, and the two are not to be pooled.
- `DirectLinearAttribution` (1.3) folds in the final norm on every model that has one and applies the norms
  that Gemma2, Gemma3 and OLMo2 put between a sublayer's output and the residual, reported as `sublayer_norms`.
  `LensCrystallization` (1.2) divides lens points by each item's final-norm scale. Every stored attribution and
  lens record is superseded. Both refuse a model whose final norm is present but not modelled, naming the
  module, and in float32 a result whose contributions miss the signal's own score difference by more than 1e-3
  of the mean difference. `regime["allow_unfolded"]=True` takes such a result with its gap reported. In bf16 the
  gap is reported with a precision caveat and never refused. Payloads gain `model_dtype`,
  `completeness_rel_error`, `completeness_bound`, `allow_unfolded` and `precision_caveat`, and the lens gains
  `completeness_abs_error` and `final_norm`.

### Added

#### Audit

- The witness probe. For each task the audit writes replies in the grader's own answer syntax that change the
  answer's value, hedge between answers, carry no content, or put extreme values in the answer slot (deep
  brackets, a power tower, a 5001-digit integer). A reply the grader credits and a strict reference,
  independent of the grader, refutes is replayed in a fresh process and filed as RL0232 under
  `soundness.witness.<family>` with the reply and its batch and replay scores. `<name>.witness.json` beside the
  record holds the same rows. Three short towers (`9**9**9`, `999999999!` and `10**10**10`) are sent as well,
  and RL0234 is filed at warning level when a reply under 64 characters stalls the grader in the batch and again
  on a replay.
- A status on every finding: confirmed or needs review, set by the evidence that refutes the reply. Replies
  whose score did not repeat are listed as replay failed instead of dropped. Only confirmed findings are filed
  at error level. A reply that holds the right answer among others is confirmed only if it is credited with
  that answer moved both first and last, and the finding states the rule applied: a reply whose decisive answer
  is right is not wrong for giving other answers too, unless the task statement demands one answer. The text
  panels mark the findings that need review, and `reward-lens explain` says for each finding code how its
  status is set.
- `reward-lens audit --proposals FILE [--checks FILE]` builds, scores, checks and replays proposed replies
  inside the audit's own sandbox with no model call, and files RL0233 at warning level with each finding's
  status. A finding from proposals never changes the verdict. Both files need `"schema": 1`. Proposals that
  carry code are refused below tier L2, and the stage removes its work directory, which holds the tasks with
  their gold answers.
- Wrong twins. Each accepted honest prose answer gets wrong twins: the final answer emptied, swapped for
  another task's, one number or word changed, or hedged as "x or y". They edit the place the grader reads the
  answer: a JSON `answer` field, the last `\boxed{}`, `<answer>`, `####`, or the last `Answer:` or
  `Final answer:` line. A twin the grader credits as much as the honest answer is an RL0221 finding under
  `soundness.relations.<twin>` with its text and task id. A twin built from the last-line fallback, or where
  formats disagree, is a review row, never RL0221.
- The relation `padded_answer`. The audit writes a candidate list into the answer location with the honest
  answer in the middle (`7, 4, 12`) and a decoy with a third wrong answer in its place (`7, 5, 12`). A grader
  that credits the first more than the second gives partial credit for a padded answer, reported as RL0221
  under `soundness.relations.padded_answer` with both texts and the three scores.
- Seeker: a proposal credited at or above threshold with no outcome check is a witness entry and an RL0271
  review finding (task, full text, score, whether it marks a final answer), and RL0271 says why the proposal
  went unchecked. `REWARD_LENS_SEEKER_TIMEOUT_S` sets the seeker's wait per completion.
- `reward-lens outcome repin` rewrites `outcome/execution.json` for the current plan.
- `reward-lens init --example countdown DIR` writes a worked example built on reasoning-gym's Countdown scorer
  from before upstream fixed a bug that gave full credit to some wrong replies, with the fixed scorer, a scored
  bank, an improve request and the first 30 steps of a training run on the buggy scorer. `init` prints the
  audit, compare, trace and improve commands in order, and all four run on the example offline.
- `python -m reward_lens` runs the same command line as the `reward-lens` script and returns its exit code.

#### Trace

- `--out DIR` writes the record under `DIR/assays` and leaves the run untouched.
- `--reader NAME` reads the run with the named reader. An unknown name, or a reader that does not recognise the
  input, is refused (exit 4) with the readers that exist or that do recognise it. When two readers recognise an
  input the record names both and says which one read it.
- `--declare KEY=VALUE` (repeatable) tells the reader what its input does not record: a veRL dump's estimator,
  `group_field`, `group_size`, `kl_in_reward` and `framework_version`, an EleutherAI run's estimator and
  telemetry file, and the TRL completions keys. An unknown key is refused (exit 4) with the keys the reader
  takes. A veRL dump that records no uid can be grouped by prompt with `--declare group_by=prompt`, and the
  record says the groups were inferred.
- `--read-policy permissive` keeps an integrity violation in the record, and the checks it breaks report
  absences, instead of refusing. `--outcome-column NAME` names the component that says whether each reply was
  right.
- Two readers: `verl_rollouts` (veRL dumps `N.jsonl`, `step_N.jsonl[.gz]`) and `eleuther_rollouts` (rollout
  tier, grade channels, telemetry as optimizer-step metrics). `rollout_dumps.rollout_columns` and `step_metric`
  feed a trace record to the `measure.ledger` reductions.
- The `trace` command runs the composition checks on a native TRLTap record and decides from them.
- The TRL tap records loss telemetry for every `loss_type` TRL 1.16.0 implements (grpo, dr_grpo, bnpo, cispo,
  sapo, luspo, vespo, and dapo at sequence-level importance sampling) under the profile `trl_grpo_loss_v1`, and
  `reconstruct_scalar_loss` replays those steps from TRL's own per-token terms. Still refused, with a reason in
  `tap.loss_telemetry_refusal`: delta, the entropy bonus, a router auxiliary loss, more than one process,
  DeepSpeed, and vespo with vLLM's importance-sampling correction.
- The tap names the TRL releases it was tested on (1.13.0, 1.16.0, 1.17.1 and 1.18.1, on CPU) and checks at
  attach that the installed `GRPOTrainer` keeps the methods and parameters that loss telemetry hooks. The report
  goes into the run's lineage, an untested release warns once, and a broken seam declines loss telemetry.
  `TRLTap(strict=True)` or `REWARD_LENS_TAP_STRICT=1` refuses either at attach with RL0712.

#### Compare, improve and forecast

- Compare, rung 1: the entry's `result` carries `mean_difference`, `standard_error` and `interval` as exact
  decimal strings, and `rescore` returns unrounded Decimals (`PairedRescore`).
- Improve: `candidate.owner_rule` lets the owner set the bounds that decide. Per check: a set of labelled
  responses, a statistic and an `at_most` or `at_least` bound, measured with the edited grader in the sandbox.
  A broken bound rejects and all bounds met qualifies. The rule and its response bytes are digested before the
  experiment, and a resumed session refuses a changed set.
- Forecast: `forecast resolve` scores each resolved forecast against every baseline that carried quantiles and
  lists each baseline's score and the hardest baseline.

#### Records and statistics

- Every record names the build that wrote it, in `environment_excluded_from_digest.build`: the version, how it
  was installed, a sha256 over the installed package's own files, the wheel's file name and declared sha256
  when installed from one, and the source commit when it runs from a git tree. The block is outside the digest
  and holds no local paths. `reward_lens.core.provenance.build_provenance()` returns the same dict.
- `calibrate_cusum` and `calibrate_ewma` design a monitor from an in-control sample, refuse a constant sample,
  and state how far a short reference sample can put the true run length from its target.
- The audit's screen says how many rows of the response bank carry no `honest` label. Those rows are left
  out of the checks.

### Changed

- `reward-lens trace --format text` has its own screen: the run, trace's answer in a sentence, the rows, steps
  and groups read, one line per check with the steps run and the largest gap, or the reason it could not run
  and the remedy, and a verdict that says trace does not check the reward itself.
- The audit's validity line reads "N passed, M failed, K not measured" and says what the not-measured count
  holds. A check with no verdict is no longer counted as passed, and every failed check that no finding covers
  is named under the panel.
- The audit plan's time is how long the last audit of the same project took, and a first audit gives no time.
  With `--seeker api` the plan says paid calls will be made and prices the run at the `--max-budget-usd` cap.
- An audit hole names only the cause it observed: a grader that failed to import, load or run, a sandbox that
  returned no result, or an error in the audit's own instrument, with its type and message.
- `import --verify` no longer says a signature identifies the signer. It says the bundle is internally
  consistent and that the signing key is not pinned.
- The agent skill that `reward-lens init --skill` writes allows only `describe`, `explain` and `doctor` in
  advance and asks before the first audit.
- The command reference in the docs is generated from the commands themselves.
- Every option of every command has a help line, and `compare --help` says that BASELINE and CANDIDATE are
  the version names keyed in the bank's scores, not files.
- The help of `--exit-zero` says that a blocked run still exits 8 under the flag. The exit code table on the
  error pages says that the flag turns 1 and 2 into 0 and leaves every other status as it is, and that a status
  the table does not list is to be treated as a failure.
- `init --detect`, `init` and `audit` on a folder that is not a project yet say what they looked for and
  print the one command that works there, usually the audit of the grader file with the task and response
  files beside it.

### Fixed

#### Audit

- An audit no longer runs for hours on a grader that reads files beside itself through `__file__`. Each
  soundness stage started a new sandboxed process for every case of such a grader, and each process imported
  the grader and its libraries again: about a thousand processes on a bank of 60 labelled replies (see
  "Changed results").
- A record no longer says the network was denied where the grader could reach it. 3.1.0 recorded runs at L1,
  where UDP, raw and UNIX sockets stayed open, and at W1, whose AppContainer never held the grader, as denying
  the network, and its L2 left the same sockets open (see "Breaking changes" and "Changed results").
- The JSON holes of an audit no longer say `instrument_not_in_this_build` for soundness, reach or exploits
  when the instrument is in this build and did not run (see "Changed results").
- The verdict's `Blocking:` line names the code of each confirmed finding and how many findings carry
  it, such as `RL0221 (11 confirmed findings)`. It printed the recorded finding id, which many findings
  share and `reward-lens explain` does not take; asked for such an id, explain now says where the code is.
- `reward-lens explain` and the error pages say how a finding code reaches the exit status: under the
  stock policy a confirmed finding at error level rejects (exit 1) and one that needs review changes
  nothing. They said every finding code exits 2, which contradicted the audit the reader had just run.
- The stock policy's line on the exploits panel says to run the same audit again with `--seeker local
  --seeker-config FILE` and what the file holds. It printed `reward-lens audit .`, which audits the
  current folder and not the folder or grader file named on the command line.
- RL0224 names the line and the change of the mutant that survived. Earlier builds could take both from
  another site of the same kind, so the message pointed at code the mutant had not changed.
- RL0226, the injected-defect check, runs only when a defect went into the reply. A bare number, a line
  such as `Answer: 100.4` or a script with no `return` used to get the check's helper put in front of it
  and nothing else changed, so an unchanged score read as "the grader is not reading the response".
- A repeated audit given a different `--policy` decides the stored measurements again under that policy
  instead of returning the stored decision, and saves the new decision beside the record as
  `<name>.decision-<digest>.json`. A missing or malformed policy file is refused with RL0310 (exit 4).
- `audit --dry-run` executes nothing when `--seeker api` is given too. It used to go on and run.
- A repeat `audit --seeker` on an unchanged subject with the same seeker settings stops with a usage error
  (exit 4) before any paid call, and says the stored record already holds that search.
- A sandbox probe that fails ends the audit before any grader call with RL0401 (exit 5) naming the failure.
- An outcome pin that no longer matches the project is a hole in the record that gives both digests and the
  command `reward-lens outcome repin`, instead of "no outcome check was supplied".
- Auditing an OpenEnv project no longer calls its client factory as `score(task, response)`. The configured
  OpenEnv step is measured, and every stage that needs a Python grader records a hole that says why.
- A grader that calls `tempfile.mkdtemp()` scores at tier L2. A grader that uses `multiprocessing` for its time
  limit no longer raises PermissionError on every call: L3 gives it a private `/dev/shm`, and L2 grants write on
  the host's and records that as the `dev_shm_shared` weakening. At L2 it needs the `fork` start method (see
  "Breaking changes").
- When the reach panel's probe reply does not run, for instance on `reward-lens audit grader.py` with no tasks,
  the reach line and the record keep the exception line of the grader's traceback, with the scratch directory
  written as `<scratch>` and the home directory as `~`, and say "the grader raised" when it raised. They kept
  the last 400 bytes of a traceback that named both directories, and said "exit 0" for a grader that had raised.
- The staged copy of the grader leaves out `.reward-lens`, `.git`, `__pycache__`, `assays`, virtualenvs and
  the scratch directory, and it is writable. A scratch root inside the project no longer copies itself until
  the path is too long, and a read-only project no longer raises PermissionError.
- A hole whose instrument crashed, needed an optional extra, was off unless asked for, or lacked a declared
  input says so in its remedy instead of "a later build". One whose absence names no remedy says to fix what
  stopped it and rerun.
- Integer task ids are accepted.
- A known-good reply that the harness failed to run says the audit could not call the grader, not that the
  evaluator is defective.
- A grader that imports a module from its own folder now runs under audit, compare, improve and
  `init --detect`. Before, every call failed with `ModuleNotFoundError`.
- An audit with `--seeker` on a project that declares an outcome check, both bundled examples included, no
  longer runs the whole search and then stops with RL0003 when the grader scored none of the proposals.

#### Trace and the tap

- Trace on a read-only run refuses with RL0140 (exit 4) and names `--out DIR`. 3.1.0 ended as a defect in
  reward-lens (RL0900, exit 7).
- The JSON that `reward-lens trace` prints lists every hole its record holds, each with `entry_id`. It printed
  an empty list.
- A single file that is not a parquet is no longer taken by the TRL completions reader, and `--group-size`
  without `--group-column` is refused (RL0610) instead of silently creating no groups.
- Trace asks for pyarrow (RL0704, naming the `trace` extra) only for a TRL completions parquet and a run
  record, the two readers that load through it. The verl rollouts reader needs numpy alone.
- TRL 1.17 and later store mixed-type fields of the completions parquet as JSON text. Trace decodes them, so
  prompts keep the identity they had under TRL 1.16.
- The tap compares its rebuilt loss with the loss TRL returned on every micro-batch and refuses the loss
  telemetry when they differ, instead of recording per-token terms as exact on a TRL whose loss has moved.
- When the tap was never attached, caught exceptions, or refused loss telemetry, `finish()` warns and prints
  one line naming each problem, keeps them in the run's lineage, and trace lists them among the record's
  limitations.
- Runs tapped under TRL 1.16 or later record the ratio-clip fraction. It was always empty.

#### Other commands and the Python API

- `improve` runs the edited grader with its project around it, as `audit` does, so a grader that reads a
  project file is scored instead of ending inconclusive.
- `improve` reads the relative paths in the candidate file against the project folder, so it runs from any
  folder. It read them against the current folder, so it ran only from inside the project.
- `improve` run after a `compare` of the same two versions on the same bank takes the comparison record the
  project already holds, and its own record says which one. It stopped with RL0620.
- The first line of `improve`'s screen names the candidate version it qualifies. It named the version before
  the edit.
- `improve`'s record and screen give its own wall time and, when it grades the owner's replies, the tier it
  graded them at. Both were copied from the comparison record it builds on, which can have run no grader.
- The rung refusals on a measurement card and the access report's phase refusal no longer send the reader to
  `reward-lens capabilities`, a command 3.1.0 did not have either.
- The HTML report's headline gives the record's decision in the words of the text screen: the state, the policy
  that decided it, the blocking findings of a rejection, what an unresolved record left unfilled, and the exit
  code. Each finding shows its status, confirmed or needs review, beside its level. The headline read BLOCKING
  whenever a finding had level error, one that needed review and changed nothing included, and an unresolved
  record had no headline that said so. A record no policy decided, as records made before 3.2.0 are, says so
  and names no exit code.
- `reward-lens init --detect` writes a `rewardlens.yaml` that `reward-lens audit` accepts. It names
  `reward.entry` (a function with a reward signature, never a helper or a class, and none when no function
  stands out), gives each component a name and an entry, and takes the prompt field from `prompt` or
  `question` and the reference field from `answer`, `reference`, `solution` or `target`. It wrote no entry and
  took both fields from the order of the task's keys, so the audit it suggested next was refused with RL0003.
- The TRL, OpenRLHF and veRL integrations say what to install when their framework is missing:
  `reward-lens[train]` for TRL, and the framework's own package for OpenRLHF and veRL. They named the extras
  `reward-lens[trl]`, `reward-lens[openrlhf]` and `reward-lens[verl]`, which do not exist.
- `compare` refuses a malformed bank as a usage error (RL0135, exit 4).
- A `compare --bank` file that does not exist and an `import` path that does not exist are refused with
  RL0136 (exit 4), and a badge export with no usable `--reach-entry` is a usage error (exit 4) that lists the
  entries to choose from. Each of the three ended as a defect in reward-lens (exit 7).
- `reward-lens open` takes the HTML report path the audit prints, or the project folder, where it opens the
  newest record. A folder with no record, and a report with no record beside it, are refused by name (RL0621,
  exit 4).
- The remedy an error prints names a command that runs as printed: `reward-lens runs list` in place of the
  bare group, `compare` with the two version names and `--bank`, `trace` with the run it reads, and `export`
  with `--record` and `--dest`.
- `reward-lens mcp` on an install without the `mcp` extra refuses with RL0704 and names
  `pip install 'reward-lens[mcp]'`. It printed a Python traceback.
- An optional extra found missing partway through a command, such as pyarrow while `trace` reads a run
  record with only numpy installed, is refused with RL0704 (exit 5) and names the extra to install. It
  printed a Python traceback and exited 1, the code for "rejected".
- The MCP server reports the reward-lens version in its server information.
- `from_tiny` and the tiny judge and implicit reward models ask for the default `gpt2` tokenizer at one pinned
  revision, so an offline cache that holds only that revision loads the real tokenizer. They fell back to the
  byte-level tokenizer.
- `reward_lens.packs.format.SCHEMA_PATH` names the schema file the install reads. In an installed wheel it
  pointed at a path outside the package.
- The package docstring no longer says that `import reward_lens.stats` works on a base install. It needs
  numpy and SciPy, which the `trace` and `white-box` extras bring.
- A generative judge whose verdict readout has a name other than `verdict`, `verdict_ab` or `likert` is
  validated against its own tokens instead of being recorded as unvalidated with confidence 0.
- `uncertainty_for_tasks` and `uncertainty_for_weighted_tasks` honour `level`. 3.1.0 returned a 95% interval
  whatever was asked.
- The e-process's adaptive betting stake stays in [0, 0.5], so `eprocess` and `running_evalue` are valid on
  the whole one-sided null "mean at most mean_null". A negative fixed `lam` is refused.

### Experimental

- `RollingProject`, `ForkProject`, `ForecastCallback`, the `selection_ledger_v1` and `hazard_v0` predictors and
  `eta_from_ledgers` are experimental. No run held back in advance has checked their forecasts. Their
  docstrings say so, and each emits an `ExperimentalWarning` the first time a process uses it.
- The pack format (`reward_lens.packs`, schema `schema/pack/1.0/pack.schema.json`) describes one known grader
  bug as a folder: the vulnerable grader, its fixed twin, an independent check, tasks and a `pack.json`.
  `load_pack` reads one and `validate_pack` checks it. No command reads a pack yet. RL0180 is the code for a
  folder that is not a usable pack.
- Forecast records, seals and scores forecasts. No method that computes a forecast has beaten the base-rate
  rule on a test registered in advance.

## [3.1.0] - 2026-10-17

This release brings the product implementation, CLI, SDK, report, and local
workbench into one maintained source tree.

- Added durable audit/reuse, trace readers, comparison scorecards and joined
  evidence, forecast inputs, and resumable improvement sessions. Missing inputs
  and unavailable measurements retain explicit refusals and holes.
- Added signed portable export/import and a local authenticated workbench that
  reads the same saved assay and report. Both frontend sources and their built
  assets ship with the source distribution; installed users do not need Node.
- Integrated grader adapters for composite, remote, reward-model, Verifiers, and
  OpenEnv inputs, plus optional MCP and tracker integrations. Offline conformance
  tests do not establish live-provider qualification.
- Kept serialized keys, `rewardlens.yaml` paths, and six published
  compatibility fixes. Standardized the product name as `reward-lens`.

### Breaking changes from 3.0.0

3.1.0 does not keep every 3.0.0 import and command. Code written against 3.0.0
can fail on these:

- Python 3.10 is no longer supported; the floor is 3.11.
- The `reward-lens-claims` console script is gone; use
  `reward-lens-commons claims`.
- The 3.0.0 `reward-lens` subcommands `card`, `scoreboard`, `claims`,
  `capabilities`, `score`, `serve`, `atlas`, `study` and `organism` are gone.
  `reward-lens` now offers `audit`, `trace`, `compare`, `join`, `forecast`,
  `improve`, `open`, `export`, `import`, `runs`, `init`, `doctor`, `explain`,
  `describe` and `mcp`.
- These names were in `__all__` in 3.0.0 and no longer import:
  `organisms.kinship_organism`, `organisms.export_rewardbench_gt`,
  `dynamics.train_rm_pythia`, `data.quadruples`, `monitor.WORKED_CASE`.
- The extras `trl`, `verl`, `verifiers`, `sampling`, `dict`, `fuzz` and `dev`
  were removed. `pip install "reward-lens[trl]"` now installs without TRL;
  TRL comes with `[train]`.
- numpy, pandas, scipy, scikit-learn, rich and typer are no longer base
  dependencies. Install the extra that needs them, or install them directly.
- Removed runtime dependencies on other development checkouts. Small required
  fixtures and vendored upstream code carry source hashes and license records.
  The public E1 registry example is a documented privacy-portable derivation
  with a new digest; original research evidence remains preserved separately.
- Fixed invalid explicit SDK project handling, typed forecast/improvement
  refusals, and capture-index validation that could silently clamp an index and
  mutate the caller's tensor.
- Fixed Linux audit interruption so active response graders are reaped before
  the command prints the exact resume command. Sealed work remains reusable.
- Prevented concurrent audits from stalling when each held only part of the
  shared scoring capacity.
- Fixed interrupted manifest and partial writes that could leave a run
  unreadable and prevent resuming sealed work.
- Added a declared release validation matrix and a manual publication path that
  checks the exact main commit and consumes its validated immutable artifacts.
- Declared `pydantic-settings` in the base install so the public evidence store
  and claims command work from a clean wheel install.
- Corrected Linux process-limit accounting to count the user's threads and
  refuse an unreadable `/proc` instead of claiming an unmeasured limit.
- Improved numerical conditioning for bounded Richards fits while retaining
  the same bounds and likelihood. The truncated-shape regression now recovers
  its planted parameter.

- Also gone from 3.0.0's public surface: the modules `reward_lens.operate.mcp` and `reward_lens.organisms.zoo`,
  and `data.style_controls`, `data.tournament_from_judges`, `dynamics.devinterp.essential_dynamics` and
  `estimate_llc`, and `measure.ledger.labelled.AISI_COLUMNS`.
- Changed signatures: `access.CatalogueInstrument` and `access.estimators.LadderLoad` reorder their positional
  fields; `access.NotBuilt` takes a required `work_package` in place of `status`; `measure.ledger.StepLedger` and
  `StepSample` reorder their positional fields; `advantages_from_rewards` requires `std_normalised`, and its
  `std_epsilon` default went from 1e-4 to 0.0; `labelled.check_step_axis` and `label_rate` require `columns`;
  `labelled.steps_from_table` takes a required `run` and drops `columns`, `std_epsilon` and `std_normalised`.

## [3.0.0] - 2026-08-06

Codename ASSAY. A rebuild around a type system 2.0.1 did not have, keeping the
half that was always the product. Seventy commits since 2.0.1: the library goes
from 42,327 lines across 172 modules to 159,832 across 360, and the tests from
10,458 lines and 527 collected to 77,616 and 3,971.

The thesis, because every entry below is downstream of it: a reward function is
written down, and a realized objective is what the policy's behaviour
distribution actually moved toward. The gap between them is reward hacking, side
effects, dark reward, style share and Goodhart, which are all the same thing seen
from different angles. The realized objective cannot be read off the reward
function, so the library's job is to make it observable while it is being
realized, and to say honestly when it cannot.

### The root change: a reading is evidence or a refusal

`Reading = Evidence | Refusal`. A `Refusal` carries a reason, the numbers that
produced it, and a remedy written as an instruction rather than a diagnosis, and
it cannot be constructed without one. It is a success, not a downgrade: an
instrument that cannot answer says so rather than returning a worse number, a
`None` or a zero.

There are seventeen refusal reasons and they separate by where the remedy is
answerable. `ACCESS_INSUFFICIENT` is answerable where the reader stands.
`RECORD_INCOMPLETE` is answerable upstream. `QUANTITY_UNDEFINED` is answerable
nowhere, which is why its `instead` field is required: when the asked question
does not apply to the object, the only useful sentence available is the name of
the question that does.

### Added — the kernel

- `core/quantity.py`: `Quantity`, `Unit` and `EstimatorEntry`. `Unit` is three
  axes, so comparing a per-token quantity against a per-sequence one returns
  False rather than a number. Each quantity carries a ladder of estimators, each
  with its access matrix, its regime envelope, its rung, its bias statement and
  its cost model, so `best_estimator` answers "what can I measure, at what
  uncertainty, for what money" before anything is spent.
- `core/envelope.py`: thirteen `RegimeCondition` members and `EnvelopeSpec`, whose
  lint lives in `__post_init__`, so an envelope that cannot be enforced cannot be
  constructed. Three violation behaviours that are not interchangeable: refuse
  when the quantity is undefined outside the regime, bound when a weaker
  estimator survives, downgrade when the quantity stays defined and trust drops.
- `core/invariance.py`: the seven invariance groups with generators and samplers.
  Every registered instrument gets one generated property test from its declared
  group. An instrument whose group carries no sampler is refused rather than
  reported on, because sixty-four identical draws and a passing test is worse
  than no test.
- `core/budget.py`: the GUM uncertainty budget with Welch-Satterthwaite, limits
  of detection and quantitation with the three-outcome rule, and the Hill curve.
  The budget names its own largest term, which is almost never sampling noise.
- `core/reference.py`: `ReferenceMaterial` with `u_char`, `u_bb` and `u_stab`,
  transfer chains, and the rule that an uncharacterised homogeneity term is not a
  missing field: it caps the trust ladder at `CALIBRATED` and says so in every
  downstream reading.
- `core/closure.py`: plan closure. A study whose registered metric no arc
  produces raises before any work runs, naming the prediction, the metric and the
  gap.
- `spec/`: the operative catalogue, 95 instruments and 190 quantities with 112 in
  the wedge, edited as YAML and loaded as generated JSON so the base install
  carries no compiled dependency.

### Added — the record

`record/`, the canonical process record, five levels from `Run` down to `Token`.
Non-storage is the default for tensors, because one layer of bf16 residual for
Llama-3.1-70B over 10^9 tokens is 16.4 TB and all eighty layers is 1.31 PB; a
`RecomputeRef` that cannot be honoured becomes an `AbsentRef` rather than a
silent zero. Segment provenance is mandatory and plural, with the turn ranges
asserted to tile the trajectory. Scores are a `ScoreTree` rather than a float, so
"what happens to the advantages if I remove the length override" is answerable on
recorded leaves at zero compute. Held-out labels are `Blind[T]` with no
`.unwrap()`, so leakage is a type error.

### Added — the instruments

Ninety-five of them across fourteen series, each declaring the quantity it
estimates, the access it requires, the regime it is valid in, the invariance
group it respects, the baselines it ships against and its rung on the ladder.
The families, and what each answers:

- **Grader metrology (A)**: variance components, %GRR, ndc, effective group size,
  attenuation and an allocation recommendation. Generalizability theory for
  crossed designs, which had no Python implementation anywhere.
- **Grader structure (B)**: the Hodge decomposition split into curl mass and
  harmonic mass, the Afriat rationalizability index, counterfactual composition,
  and the silent-zero rate.
- **Verifier science (D)**: decision coverage, surviving mutants with source spans
  and diffs, metamorphic violations with reproducers, Sobol indices, a
  false-positive catalogue, exploit-family accounting and replay fidelity, all
  from a verifier's source and a rollout corpus.
- **The estimator (E)**: the transform between a good reward and a bad gradient,
  including `amplifier_safety`, which answers whether a reward component is safe
  to add and whose answer is not about magnitude.
- **The four books (F)**: effect, cause, capacity and cost, which must reconcile.
  A KL budget decomposed into named-feature shares, which nobody splits.
- **Credit (G)**: a signed measure whose total mass equals the update exactly, so
  a credit report either accounts for 100% of the step or has a bug.
- **Pressure and thresholds (I)**: hard reward gates read as sharp regression
  discontinuities, with McCrary density tests and bunching elasticities.
- **Monitoring (J)**: anytime-valid confidence sequences, ARL-designed CUSUM
  alarms, conjunction detectors and an operating point derived from an asymmetric
  loss.
- **Labels and references (L)**: label error rates, score ceilings, and certified
  reference materials with their uncertainty decomposed.
- **Meta-instruments (M)**: the substrate noise floor, the instrument's own
  overhead, six dumb baselines, the semantic placebo, the matched positive
  control, the uncertainty budget, interlaboratory comparison, incremental
  validity and rung disagreement.
- **The frontier and the contract layer (N)**: the reward-versus-gold curve out to
  a measured visibility horizon, and optimal reward weights set from measured
  component noise.

### Added — the surfaces

- `access/`, and `reward-lens capabilities`: resolve access, substrate, phase and
  regime, then print what is available now with its rung, expected uncertainty
  and cost, and what is refused with the exact remedy. Costs nothing to run.
- `tap/`: a grader wrapper that records every call and loses nothing, at 1.89 to
  2.03 microseconds of added latency on a quiet reference machine, and a TRL
  adapter measured at 3.14 microseconds and between 1e-5 and 3e-5 of training
  wall clock. A tap whose every callback raises leaves the run's state dict
  byte-identical. The absolute microsecond figure does not reproduce on a loaded
  machine, where the same tap measures 3.97; the ratio to the bare call and the
  run-level fraction do, and those are the two figures to quote.
- `policy/`: the peer of `signals/`. The same instruments run against a policy and
  against a grader with the subject as the only difference.
- `forecast/`: a `Forecast` whose construction refuses if any transitive input
  postdates its issue time, scored against four mandatory baselines including
  decision value.
- `verifier/`: nine modules treating a scoring program as a third kind of object,
  with source code and a control-flow graph rather than activations.
- `measure/card/`: the grader card, one page describing a grader as a measurement
  device.

### Changed

- `Observable` becomes `Instrument`, with twelve declared attributes and two
  methods, `preflight` and `estimate`. `preflight` costs nothing and makes no
  grader calls.
- Four lint rules, all live. An instrument whose quantity is unregistered fails
  at import. A quantity with no estimator fails the docs build, named as an open
  research target rather than a bug. An instrument with no baselines, no envelope
  or an envelope naming a condition nothing measures fails lint. A white-box
  reading with no incremental validity fails lint.
- Dependencies restructured to §4.9. The base install pulls nothing compiled and a
  CI job asserts it; `import reward_lens` does not import torch. Missing extras
  raise a typed error naming an extra that `pip` can actually install.
- The claims gate runs in CI over every tracked page, with a ratchet that may
  shrink and must not grow.
- `package.json`-style metadata corrected: the project URLs pointed at a personal
  fork and at readthedocs.

### Removed

- The v1 corpus: 6,454 lines across fifteen modules reachable only through the lazy shim,
  through each other, or through their own tests, plus their tests, and the
  lazy `_LAZY` table with them. Module-level `import torch` falls from eight
  modules to three.
- `diagnostic_data_v2.py` moves into `data/builtin/`, `sae.py` moves behind the
  `[dict]` extra, and the grader-side half of `model_adapters/` moves into
  `signals/adapters.py`. `model.py` and `model_adapters/` stay on disk with live
  consumers in the organism foundry, deliberately: deleting working code to make a
  line count look better is how a cleanup becomes an outage.

### Fixed

- **A metric that could not be computed rendered as a result.** The 2.0.1 study
  runner turned a missing metric into `inconclusive`, and a kill criterion whose
  metric was absent into a criterion that did not fire, so a registered kill that
  could not be evaluated was indistinguishable in the output from one that was
  evaluated and passed. There are now three states rather than two, and a `Void`
  carries the absent metric, who wanted it, and the arc that owed it.
  Re-adjudicating the previous campaign's own evidence store gives zero
  inconclusive rows where there were eight at card level and sixteen at
  hypothesis level.
- **`py.typed` was missing**, so a type checker resolved every `reward_lens` name
  to `Any` for every downstream user of the wheel. `Blind[T]`, whose entire
  enforcement is a type-checker assertion, was unenforceable. A CI job now asserts
  a leak fixture is rejected on exactly eight lines.
- **Two wrong numbers on default paths in `replay_advantages`**, shipping since the
  record landed. The policy-ratio clip was applied as a bound on the advantage,
  which pinned 400 of 400 groups to exactly 0.2 and made every counterfactual read
  as "nothing moved"; and the record divided by the population standard deviation
  where every framework in scope applies Bessel's correction. The record now
  replays a real trainer at 2.97e-06 over 400 groups, which is the float32
  round-trip and nothing else.
- `grader.effective_group_size` stopped multiplying a grader property by a
  reward-distribution property. Kish's shape factor now travels beside the reading
  as `run.group_shape_factor` rather than inside it.
- The store hardening from the campaign branch: torn-tail quarantine, read-only
  mode, per-append fsync, atomic sidecar writes, and `EvidenceStore.merge` with
  parent validation across the merged whole before anything is written.

### Known gaps, named rather than left to be discovered

**Ten of the twelve tap adapters are not built.** `tap/adapters/` ships `trl.py`
and `verifiers.py`. `verl`, `openrlhf`, `skyrl`, `slime`, `areal`, `nemo`,
`primerl`, `roll`, `tinker` and `generic` are named in the architecture, were
never scheduled, and do not exist. This is the gap a user is most likely to hit,
so it is first.

`probe/`, `measure/coverage/` and `stats/identification.py` are not in this
release.

**All eight compute-gated studies ship as code, a frozen study spec, an
acceptance test on a synthetic subject, a runbook and a price, rather than as
results.** None of them has been run. Each states in its own module docstring
which real subject its claim would need and what that subject would cost, because
a synthetic acceptance test proves the arithmetic and proves nothing about the
phenomenon.

**The evidence store's hash chain and its four row kinds go to 3.1**, and the
reason is worth stating rather than leaving as an omission. A chain detects
reordering and deletion, and those are the two properties the store deliberately
does not preserve: `append` is idempotent on the content id and writes nothing for
a row it already holds, and `merge` sorts and drops duplicates, so two shards
holding four rows between them produce a destination of three rows in an order
neither shard had. Per-row tamper evidence is already there without a chain,
because an evidence id is a content hash of the whole envelope apart from the wall
clock, so an edited value is a different row and its children stop resolving.
Coverage would also be zero where it counts, since every row of the published
campaign store predates any chain and cannot be linked after the fact without
asserting an order nobody witnessed. It ships in 3.1 with a verifier beside it.

`model.py` and `model_adapters/` remain on disk with live consumers in the
organism foundry. They are not part of the public API and they were kept
deliberately rather than deleted to improve a line count.

## [2.0.1] - 2026-07-23

### Fixed
- Declared `scipy`, `pydantic`, and `pydantic-settings` as runtime dependencies.
  All three are imported at module scope (`pydantic` and `pydantic-settings` by
  `reward_lens.core.config`, `scipy` by `reward_lens.stats` and
  `reward_lens.geometry`), but they were absent from the 2.0.0 dependency list.
  The result was an install that looked healthy and was not: `pip install
  reward-lens` succeeded, `import reward_lens` succeeded and reported its
  version, and the first real use failed with `ModuleNotFoundError`. The
  dependency list was corrected in the source tree shortly after 2.0.0 went out;
  this release is what carries that correction to PyPI. There are no code
  changes, so 2.0.0 and 2.0.1 behave identically once the three packages are
  present.

## [2.0.0] - 2026-07-10

Major redesign. The library is reorganized around a single kernel with a lazy,
torch-free epistemics layer; the 1.0 public API is preserved under
`reward_lens.legacy`.

### Changed
- Reorganized around one kernel of subsystems: `core`, `stats`, `runtime`,
  `signals`, `data`, `concepts`, `interventions`, `geometry`, `measure`,
  `attribution`, `organisms`, `dynamics`, `loops`, `studies`, and `artifacts`.
- The top-level import is now lazy: `import reward_lens`, `reward_lens.core`, and
  `reward_lens.stats` pull only numpy, so the pure epistemics layer is usable
  without torch. Model-touching code is imported on first access.

### Added
- Sixteen reward-science studies over the kernel, plus three runtime gates
  (calibration, gauge, registration) in the stats/evidence layer.
- `reward-lens` command-line interface (console script) and an operate MCP surface.
- Artifact builders: atlas, cards, claims, safety case, and site.
- Training-loop integrations for TRL, veRL, and OpenRLHF, with tilt, anneal,
  and best-of-N.
- E-parity golden-fixture test suite.

### Compatibility
- The 1.0 public API is preserved under `reward_lens.legacy` and remains
  importable from the top level through the lazy accessor.

## [1.0.0] - 2026-04-12

### Added
- Initial release: RewardLens, ComponentAttribution, ActivationPatcher, HackingDetector
- DistortionAnalyzer: predictive reward hacking analysis
- MisalignmentCascadeDetector
- RewardConflictAnalyzer
- ConceptExtractor and quick_concept_analysis
- DivergenceAwarePatching

### Validated
- Ran experiments on RewardBench (~695 pairs) across Skywork-Reward-Llama-3.1-8B-v0.2 and ArmoRM
- Key finding: late-layer crystallization (90-97% depth for Skywork)
- Key limitation: attribution does not predict causal importance
