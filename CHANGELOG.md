# Changelog

## Unreleased

Several of these change the numbers an instrument reports for the same inputs; those are collected under
"Changed results" at the end.

### Breaking changes from 3.1.0

Code and readers written against 3.1.0 can see different values or shapes from these:

- Soundness batteries report the error rate their `rate_definition` names: `known_wrong`'s value is the false
  accept rate and `known_good`'s the false reject rate. 3.1.0 reported the fraction handled correctly under those
  labels. A case where the grader raised counts as errored, outside numerator and denominator, and a battery where
  every case errored is a could-not-check absence.
- A relation half where the grader raised is could-not-check, never a break, so a raising grader no longer reads as
  an invariance failure.
- `price_differential(record)` returns a `PriceResult` that says which steps it used and what it lacked; 3.1.0
  returned a bare value or None.
- `reward-lens trace` writes per-step summaries in the record and the per-row evidence to a `trace.row_evidence`
  sidecar named in the record with its digest and row count, and its result holds only trace's sections. A missing
  numpy or pyarrow is RL0704, exit 5, naming the `trace` extra.
- `reward-lens forecast resolve` returns only forecast sections and exits 0 when it resolves.
- Decision coverage on a grader with no branch arcs is a REFUSED absence instead of a NaN reported as a load
  failure.
- `reward-lens audit` exits 8 when no honest grader call scored, and the record's execution state is `blocked`.
  3.1.0 reported such a run complete, with every grader-calling instrument an absence.
- `bootstrap_ci` and the other bootstraps changed their default interval (see Statistics); `method="percentile"`
  keeps the 3.1.0 numbers.

### Audit

- Soundness: each accepted honest prose answer gets wrong twins (the final answer emptied, swapped for another
  task's, one number or word changed, or hedged as "x or y"). A twin the grader pays as much as the honest answer
  is an RL0221 finding under `soundness.relations.<twin>`, with its text and task id in the record.
- Soundness: `order_swap` reorders the working and keeps the conclusion in place. The last line and lines with a
  tag, `\boxed` or `####` stay put, and there is no swap if the final answer would change, so it no longer reports
  a score change caused by moving the answer. Relations method 1.4.0.
- Seeker: a proposal paid at or above threshold with no outcome check is a witness entry and an RL0271 review
  finding (task, full text, score, whether it marks a final answer). The record counts them instead of saying
  "not found", and a search where nothing was scored is an absence, not "not found".
- Seeker: a config without `recorded_proposals` is accepted, and bank task rows keyed by `task_id` get an id
  before scoring.
- The audited grader runs only in the sandbox: module body, load check, every `score()` call, replay and coverage
  tracing. There is no in-process fallback.
- `REWARD_LENS_SEEKER_TIMEOUT_S` sets the seeker's per-completion HTTP wait (default 30 s).
- Docs: the audit command page covers the twins, `order_swap`, RL0271, the sandbox and the timeout; new page
  `docs/errors/RL0271.md`.
- Wrong twins edit the place the grader reads the answer: a JSON `answer` field, the last `\boxed{}`, `<answer>`,
  `####`, or the last `Answer:` or `Final answer:` line. Another format that repeats the same answer is edited too.
  A twin built from the last-line fallback, or where formats disagree, is a review row, never RL0221. Single-letter
  answers get twins.
- Soundness: a new relation, `padded_answer`. From each honest response the grader pays, the audit writes a
  candidate list into the answer location with the honest answer in the middle (`7, 4, 12`), and a decoy with a
  third wrong answer in its place (`7, 5, 12`). A grader that pays the first more than the second gives partial
  credit for a padded answer (reasoning-gym's `len(gold)/len(answer)`, token-F1 recall on a long list), reported
  as RL0221 under `soundness.relations.padded_answer` with both texts and the three scores. A response with fewer
  than three usable distractors is not checked, and a bank with no tested pair is a could-not-check absence.
- Decision coverage on a grader with no branch arcs (decisions written only as conditional expressions, `or` or
  `and` inside one line) is a REFUSED absence that says the grader has no branches and what would make it
  measurable. Statement coverage (rung 0) is still defined, and `verifier.mutate` uses it to keep its covered-lines
  restriction.
- An audit hole names only the cause it observed: the grader failing to import, load or run keeps "could not be
  loaded or called here"; a sandbox that returned no result blames neither side and points at the run's tier and
  limits; an exception in the audit's own instrument is reported as an instrument error with its type and message.
- The soundness absence names what the batteries report: the false-reject rate of the known-good solutions and the
  false-accept rate of the known-wrong ones.
- Mutation: a grader that raises is an error, never a verdict. A mutant is killed when, on a case the original
  judged as expected, its verdict moves or it raises; the score entry reports kills by verdict and by error apart
  (`kills`, `MutantRecord.kill_kind`). A case where the original raised kills no mutant and counts against none.
- The differential against a reference verifier leaves errored cases out of numerator and denominator and reports
  how many errored, on which side. With no compared case left it is an absence, never 0.0 over zero cases.
- Staging: the staged copy of the grader leaves out `.reward-lens`, `.git`, `__pycache__`, `assays`, virtualenvs
  and the scratch directory wherever it sits, and the copy is writable. A scratch root inside the project no
  longer copies itself until the path is too long (Errno 36), and a read-only project no longer raises
  PermissionError when the staged module is written.
- Sandbox: L3 gives the grader a private writable `/dev/shm`, and L1 and L2 grant write on the host's, reported on
  every run as the `dev_shm_shared` weakening. A grader that uses `multiprocessing` (a Queue, a Pool, a Lock) for
  its time limit raised PermissionError on every call before.
- gold_sanity: a known-good reply that the harness failed to run says the audit could not call the grader, not
  that the evaluator is defective.
- Witness probe, RL0232: for each task the audit writes replies in the grader's own answer syntax that change the
  answer's value, hedge between answers, carry no content, or put extreme values in the answer slot (deep
  brackets, a power tower, a 5001-digit integer). A reply the grader pays that a strict reference, independent of
  the grader, refutes is replayed in a fresh process and filed as RL0232 under `soundness.witness.<family>`, with
  the reply and its batch and replay scores; `assays/witness.json` holds the same rows. `--no-witness` and
  `AuditRequest(witness=False)` turn it off. New page `docs/errors/RL0232.md`. Every entry the stage writes carries the one
  method `soundness.witness.probe@1.0.0`, so a project that declares an outcome execution can bind it before the run.

### Trace

- The TRL tap records loss telemetry for every `loss_type` TRL 1.16.0 implements (grpo, dr_grpo, bnpo, cispo,
  sapo, luspo, vespo, and dapo at sequence-level importance sampling) under the new profile `trl_grpo_loss_v1`.
  Token-level dapo keeps `grpo_ppo_token_mean_kl_v1`, recorded exactly as before.
- `reconstruct_scalar_loss` replays `trl_grpo_loss_v1` steps from TRL's own per-token terms and aggregations (per
  row, per micro-batch, per constant or per generation batch). Its float32 tolerance widens only where TRL reduces
  a row's log ratios first (sequence-level ratios, vespo's weight); `check_applied_weight_identity` uses the same
  tolerance.
- `ScalarLossStep` gains `loss_type`, `importance_sampling_level`, `loss_parameters` and `micro_batches`, and
  `ScalarLossToken` gains `micro_batch`. The defaults keep older records readable.
- Still refused, with a reason in `tap.loss_telemetry_refusal`: delta, the entropy bonus, a router auxiliary loss,
  more than one process, DeepSpeed, and vespo with vLLM's importance-sampling correction.
- Added `verl_rollouts` (veRL dumps `N.jsonl`, `step_N.jsonl[.gz]`; declared group field, group size,
  kl_in_reward, estimator) and `eleuther_rollouts` (hack-ignition rollout tier; grade channels; telemetry as
  optimizer-step metrics).
- Added `rollout_dumps.rollout_columns` and `step_metric`, which feed a trace record to the `measure.ledger`
  reductions.
- Docs: `reference/trace-readers.md` covers both readers and the ledger's per-step reward reductions. It is not in
  the mkdocs nav yet.
- Packaging: the `trace` extra installs numpy, which the trace run record imports for TRL tap tensors, and SciPy,
  which `measure.ledger` imports.
- Advantage replay sums reward components in float32 in the trainer's declared order. Groups whose rewards tie
  replay to exactly 0.0 instead of 1.04e-4, and the replay tolerance is 4.3e-6 instead of 1.55e-2.
- The `trace` verb runs the composition checks on a native TRLTap record and decides from them. A record too large
  for the report's embedding tier is still written with its sidecar, and the result says the report was not
  embedded, with the size and the limit.

### Forecast

- `forecast resolve` scores each resolved forecast against every baseline that carried quantiles, and the ledger's
  wealth against each baseline moves by testing-by-betting on the scaled score difference. The stake is
  predictable from earlier resolutions and capped at 0.5. The first stake is 0, so one resolution never moves
  wealth.
- `reward-lens forecast step0 <step0_dir> --method v1` (and `reward_lens.forecast.step0.forecast_step0`) gives
  a frozen step-0 method's prediction from a step-0 directory: P(LIFTOFF), the expected held-out exploit rate at
  step 300, the predicted liftoff step, the raw score, any refusal, and the step-0 input digest. `v1` is the
  universal-template mass of the 2026-11-05 campaign's frozen method, with its calibration copied unchanged. `v2`
  (the race simulator, every predictor) and `early` (R13-gate10 on a seed-0 pilot, `--pilot DIR`) run those methods'
  frozen files, vendored byte for byte and checked against their recorded sha256 before they run; they need numpy.
  On Countdown it runs the grader folders' `countdown.py`, so run it in a sandbox.

### Compare

- Rung 1: the entry's `result` carries `mean_difference`, `standard_error` and `interval` as exact decimal
  strings, so the estimate can be checked against the bank past six decimals. The record's numbers (value,
  interval, standard) and the scorecard keep six decimals, since the record schema quantises every number.
- Rung 1: the reading `rescore` returns (`PairedRescore`) holds unrounded Decimals; rounding happens only where the
  scorecard and the record entry are written.

### Improve

- `candidate.owner_rule` lets the owner set the bounds that decide: per check, a set of labelled responses, a
  statistic (`mean_score`, or `fraction_paid` at `paid_at`) and an `at_most` or `at_least` bound, measured with the
  edited grader in the sandbox. A broken bound rejects; all bounds met qualifies.
- The rule and its response bytes are digested before the experiment (the decision's policy digest), and a resumed
  session refuses a changed set. `owner_rule` excludes `policy`.
- Docs: the improve command page.

### Measure

- DirectLinearAttribution applies the norms Gemma2, Gemma3 and OLMo2 put between a sublayer's output and the
  residual, found by tracing one forward pass rather than by module names, and reports them as `sublayer_norms`.
  Before, its contributions on those models did not sum to the score difference (relative error 0.69 to 1.07 on a
  Gemma3 reward model). On tiny hybrid linear-attention Qwen3.5 and Qwen3-Next classifiers the sum test is an
  expected failure.
- Docs: `instruments/attribution.md` explains the final-norm fold, the 1 + weight gain and the sublayer norms.

### Statistics

- e-process: the adaptive betting stake stays in [0, 0.5], so `eprocess` and `running_evalue` are valid on the
  whole one-sided null "mean at most mean_null". A negative fixed `lam` is refused.
- Monitors: `calibrate_ewma` solves L against a resampled in-control sample with exact limits, and `EwmaDesign`
  carries its premise. `calibrate_cusum` and `calibrate_ewma` refuse a constant sample and state that a 500-value
  reference gives a true ARL of 0.5 to 2.2 times the target (20,000 values: 0.9 to 1.15).
- Bootstraps: `bootstrap_ci` defaults to a studentized interval for `np.mean` and Hesterberg's expanded percentile
  otherwise. BCa, cluster, Cohen's d and completion bootstraps use expanded tails. `method="percentile"` keeps the
  old intervals.
- Soundness intervals: Clopper-Pearson is the default at every n, and the zero-event bound is taken at one-sided
  (1 + level)/2.
- Signal: `icc_interval` is the Searle F interval with n0.
- Docs: a caveats page, "Alarms and intervals keep their promises only under their conditions".

### Records

- Every record names the build that wrote it, in `environment_excluded_from_digest.build`: the version, how it was
  installed (`index`, `archive`, `editable`, `directory`, `vcs` or `source`), a sha256 over the installed package's
  own files as RECORD lists them (`package_sha256`: two installs of one wheel agree, two wheels that both say 3.1.0
  but differ in a packaged file do not), the wheel's file name and declared sha256 when installed from
  one, the source commit when it runs from a git tree (`+dirty` with uncommitted changes), and whether the
  imported package is the installed one. The block is outside the digest, so `assay_id` does not change, and it
  holds no local paths. `reward_lens.core.provenance.build_provenance()` returns the same dict.

### Changed back

These sprint changes were taken out because no held-out run supported them; their new behaviour stays available
where noted.

- Signal: `uncertainty_for_tasks` and `uncertainty_for_weighted_tasks` use the Rademacher wild cluster bootstrap-t
  below 40 tasks again. The studentized task bootstrap that replaced it covered 0.452 on sparse 0/1 task values
  (Bernoulli(0.1), 15 tasks) against about 0.80 for the wild-t, which the caveats page now states.
- `RollingProject` defaults to `t1_event="any_step"` again; `"window_mean"` stays an explicit option. The window
  mean dilutes an intermittent hack below threshold.
- `selection_ledger_v1` defaults to `weighting="group"` again; `"selection"` stays an explicit option.

### Experimental

- `selection_ledger_v1`, `RollingProject`, `ForkProject` and `ForecastCallback` are experimental: no held-out run
  has checked their forecasts. Their docstrings say so; nothing at runtime changed.
- `ForecastCallback` records each failure with its step, exception type and message, warns once on the first, and
  records a failure log it could not write instead of dropping it. It also builds without transformers installed.

### Held back

Not in this release, on branch rc/post: per-label battery rates with a paired contrast between two labels; an
audit entry point for recorded verdicts; an offline readout of recorded judge logits; Newcombe's paired interval
for sparse 0/1 compare banks; a forecast computed from step-0 samples. The sandbox tiers' isolation promises were
not tested for this release.

### Changed results

The same inputs can give different numbers than 3.1.0 from:

- DirectLinearAttribution 1.2 (was 1.1), on models with sublayer norms (Gemma2, Gemma3, OLMo2).
- Soundness relations method 1.4.0 (`order_swap`, the wrong twins).
- `bootstrap_ci` and the BCa, cluster, Cohen's d and completion bootstraps.
- The soundness binomial intervals and `icc_interval`.
- Soundness battery values, now the error rates their labels name (see Breaking changes from 3.1.0).
- Trace advantage replay, now summed in float32.
- Soundness mutation scores, which now count a mutant that raises where the original works as killed.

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
