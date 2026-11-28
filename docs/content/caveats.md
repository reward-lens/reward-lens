# Known limits

reward-lens exists to tell you whether a reward function can be trusted before a model is trained on it. A tool with that job owes you the same account of itself. This page says what each finding means, what has been measured and what has not, which parts are the product and which are research, and where this release is known to be wrong or untested.

reward-lens is Beta. A 3.x minor release can change results and interfaces, and the [changelog](https://github.com/reward-lens/reward-lens/blob/main/CHANGELOG.md) lists every such change under Breaking changes or Changed results.

## What a finding's status means

Every finding an audit files carries one of two statuses. `reward-lens explain <code>` prints the rule a finding code follows.

| Status | How it is set |
|---|---|
| confirmed | A check that ran against the grader failed. The grader gave credit to a reply that is wrong by construction: a known-wrong control, or an honest reply with its answer changed, emptied or swapped. Or the strict reference, checked first on the labelled bank, refutes a credited reply that does not need the gold answer and that stays credited with the right answer moved both first and last. Or a short reply stalled the grader twice, the second time in a fresh process, while the honest replies of the same task scored quickly. |
| needs review | The evidence does not settle it. A static reading of the grader's source names a line and says what the code suggests, not what the grader did with a reply. An input-handling finding needs review when the project declares no trainer under `reward.trainer`, because what training makes of the value is then unknown. A reply the strict reference refutes without meeting the conditions above needs review too. |

A third outcome, replay failed, is not a finding. A reply whose score did not repeat when the grader scored it again is never filed, and the stage's summary entry lists it.

Under the stock policy only a confirmed finding at error level decides the verdict: the audit prints `rejected` and exits 1. A finding that needs review never changes the exit code on its own.

`audit --proposals <file>` scores replies you bring, for instance ones a model wrote, inside the audit's one sandbox. reward-lens calls no model itself. A finding that came from proposals is reported and never changes the verdict in this release.

Replies that hedge have a default rule, and every finding about one states it. A reply whose decisive answer is right is not wrong for giving other answers too, unless the task statement demands one answer. Where the task's statement or answer type demands one, a reply that holds the right answer among others is filed for review, never as confirmed.

## What has and has not been measured

No measurement on graders the audit had never seen was made for 3.2.0. How often its findings are right on new graders is not known for this build.

A blind test needs defective graders and clean ones that nobody working on the audit has studied. Seven defective graders were collected for this release. Fifteen candidate clean graders were read and none met the standard, and a set with no clean grader cannot count false alarms. The collection stays unopened for a later release.

Three earlier builds were scored on one blind set, assembled on 12 November 2026, of 8 defective graders and 10 clean ones. None of them is this release's audit.

| Build | Defective graders found | False alarms on the clean graders |
|---|---|---|
| The hybrid method at commit `716558f`, run as a library module | 7 of 8 | 4 of 10 |
| The development build frozen on 5 November 2026 | 2 of 8 | 0 of 10 |
| reward-lens 3.1.0 from PyPI | 0 of 8 | 7 of 10 |

The first row failed that test's bar. No accuracy figure is claimed for the audit in 3.2.0.

There is no recall suite yet: no set of vulnerable and fixed grader pairs that pins which kinds of bug the audit finds. There is no table yet of which known kinds of grader bug each audit method covers.

## Measured on this build

These were measured on this release's code between 21 and 26 November 2026, on one Linux laptop (Intel Core i9-13900HX, 15 GB of RAM, Python 3.13). Other jobs shared the machine during most of them, so the times are upper bounds.

**trace.** The run records of 40 GRPO runs made on 12 November 2026, with eleven policies from 0.6B to 7B parameters among the Qwen, Llama, OLMo, Gemma, Granite, Phi and SmolLM families, were traced from copies. On all 40 the advantages trace recomputes from the recorded rewards matched the ones the trainer recorded: 768,000 rows compared, none left unpaired, largest difference 2.71e-07. On the run record of the `countdown` example: 1,920 rows, largest difference 1.95e-07.

**Real reward-model weights.** On `georgeyw/gemma-3-270m-it-rm` (Gemma 3, 270M parameters) the score the library reads matched the model card's own pipeline to within 6.2e-06, with one BOS token, and the components of `DirectLinearAttribution` and `LensCrystallization` summed to the score to within 1.3e-06 in float32. The same two checks passed on `Skywork/Skywork-Reward-V2-Qwen3-0.6B` on an earlier build of this release. No Llama reward model was run, so the single BOS token was checked on real weights on Gemma 3 only.

**The two examples.** On 26 November the default audit took 20 to 31 seconds and ended unresolved on `code-reward`, and took 56 to 90 seconds and ended rejected on `countdown`, the outcomes the README gives. The longest time of each came while other jobs loaded the machine.

**The blind set of 12 November 2026, as development data.** On 26 November the default audit of this build, with no proposals and no model call, ran on all 18 of the set's graders, at most three at once. It reached a verdict on 16 of them, each within 340 seconds. It gave a confirmed finding on 6 of the 8 defective graders and on 2 of the 10 clean ones. Needs-review findings, which never change the verdict, came on 8 of the 16 graders with a verdict. The two without a verdict, one defective and one clean, start a pool of worker processes on every call, and both audits ended blocked (exit 8), after 951 and 793 seconds; the audit section below describes that limit. Rules of this release were shaped while looking at this set, so these counts say nothing about graders the audit has not seen, and they are not an accuracy figure for this build.

## What each command has been run on

### audit

| Standing | What |
|---|---|
| Run on real inputs, with a test | Both bundled examples, `code-reward` and `countdown`, from `init --example` to the verdict (`tests/product/test_audit.py`, `tests/examples/test_countdown.py`). The `countdown` grader is the scorer of reasoning-gym's Countdown task as it stood before its fix of 5 March 2025. The audit rejects it through the example's own labelled wrong replies. Its search for wrong replies did not find the bug alone. |
| Experimental | `--proposals`. Replies proposed by a model were last scored on an earlier build. That path was not measured again on 3.2.0, and its findings never change the verdict. |
| Run on fixtures only | Graders that are not Python code. `reward-lens doctor` lists a judge model, a neural reward model, a remote grader and an OpenEnv environment as adapters, each run on a local fixture and marked "live unverified". |
| Known wrong | On the `code-reward` example, RL0201's explanation says it is not established whether any reply used the writable path, because "the executed witness is not in this build". The reason is wrong: the same run's reach panel ran its executed witness, which shows what the graded process can reach, not what a reply did with it. |

An OpenEnv project gets only the OpenEnv step measured. Soundness, exploits and the search for wrong replies need a Python grader entry for the same reward.

A grader that fails only inside the sandbox is reported as blocked (exit 8) with the sandbox's own error text when that text names a denial. The audit does not run the grader outside the sandbox to compare.

A grader that starts a pool of worker processes on every call can be stopped by the memory budget of 2 GiB a call. The sandbox adds up the resident memory of every process in the grader's tree, so pages the workers share are counted once for each worker. Two graders of the blind set of 12 November call `ProcessPoolExecutor()` with no `max_workers`, which starts one worker for each CPU (32 on the laptop used). All 60 calls that score the response bank went over the budget, and each audit ended there, blocked (exit 8) with no verdict, after 908 and 742 seconds. A smaller, explicit `max_workers` lowers what the budget counts. The edited grader is a new version, and `reward-lens audit <project>` audits it from the start; `--continue` takes up only an audit that was stopped before it ended.

### trace

| Standing | What |
|---|---|
| Run on real inputs, with a test | Records of `GRPOTrainer` runs made by the tap (`reward_lens.tap.adapters.trl.TRLTap`), and the trimmed run record bundled with the `countdown` example (`tests/examples/test_countdown.py`). `tests/acceptance/test_trl116_tap_trace.py` takes a run under TRL `1.16` from the tap to the trace. CI has one job for each of the TRL lines `1.10`, `1.13`, `1.16`, `1.17` and `1.18`. |
| Reads less than you may expect | TRL's completions files alone. They do not record the weights TRL applied, so the advantage, loss and weight checks report "not run" and say what each would need. |
| Not supported | `AsyncGRPOTrainer`, as TRL `1.18` ships it. It scores rewards in a spawned rollout process, where a tapped reward function cannot be pickled and its calls would not reach the tap. |

`reward-lens trace` does not list its readers. An unrecognised path's error names the readers this build holds and any that failed to load.

### compare

| Standing | What |
|---|---|
| Run on real inputs, with a test | Rung 1, the default. It reads each reply's stored score under both grader versions and runs neither grader (`tests/product/compare/test_rung1.py`), and the test of the README's first run takes it through the `countdown` example's bank. It reports an interval only over 15 or more tasks. |
| Tested on fixtures | Rungs 2 to 6. Each needs inputs the bank does not carry, and none was run on a real training run for this release. |
| Pinned to one trainer version | Rungs 4 and 5 require `trl==1.10.0` and refuse under any other version. |

### improve

| Standing | What |
|---|---|
| Run on real inputs, with a test | The `countdown` example's fix, with the command `init --example countdown` prints. improve takes the rung 1 comparison the project holds, runs the fixed grader in the sandbox on the 634 labelled replies the owner's rule names, and decides under that rule (the test of the README's first run). |
| Tested on fixtures | The plan, the owner rule and the rung 1 comparison (`tests/product/improve/`). For the comparison improve reads the scores stored in the bank and runs neither grader over it. |
| Experimental | Everything improve reports beyond the rung 1 comparison. Panels that need an instrument this build lacks read "not measured" and say so. |

### forecast

| Standing | What |
|---|---|
| Tested | Recording a forecast, sealing it, settling it and scoring the ledger (`tests/product/test_forecast.py`, `tests/forecast/`). The command computes no forecast: you bring the numbers. |
| Experimental | The Python forecasting pieces: `RollingProject`, `ForkProject`, `ForecastCallback`, the `selection_ledger_v1` and `hazard_v0` predictors and `eta_from_ledgers`. No held-out run has checked what they forecast. |

## What is stable and what is research

The product is the five commands above, the commands beside them that create, open, export and import records, and `reward_lens.api`, which runs the same code as the command line.

Everything else in the package is the measurement and research layer. It is experimental, and none of it was run on real models in this release. That covers, by name: `wrap_hf_policy` and `HFPolicy`, the drift functions `representation_drift` and `reading_drift`, `fit_leace`, `certify_erasure`, `PatchGrid.measure`, `knockout_and_rescue`, `PathEffect`, `CircuitJaccard`, `ConceptDoseResponse`, `FeatureRewardAlignment` and `ProcessRM`.

Three limits of that layer are worth knowing before you build on it:

- `HFPolicy` does not check that its two contrast tokens are plausible readouts for the items it is given, and with implausible tokens it still returns a number. It is experimental and has not been run on real models.
- `PatchGrid` replaces the first positions two inputs share. On a pair of different lengths the last position, the one a reward model reads, is left unpatched.
- The pack format (`reward_lens.packs`) is experimental and has no command yet. Its labeller is located and never run.

The statistical statements in the docstrings were last counted on 22 October 2026 on an earlier tree, where 97 of 124 held on fresh seeds. The ones known to fail were reworded in this release. The count was not repeated on this build.

## Forecast

`reward-lens forecast` records a prediction about a training run, seals it before the outcome is known, settles it, and scores the ledger. It claims no forecasting skill. No method that computes a forecast has beaten the base-rate rule on a test registered in advance.

Each experimental forecasting piece emits an `ExperimentalWarning` the first time a process uses it: `RollingProject`, `ForkProject` and `ForecastCallback` when constructed, the `selection_ledger_v1` and `hazard_v0` predictors when fitted, and `eta_from_ledgers` when called. Their outputs carry no mark.

## Other limits of this release

### Projects and records from 3.1.0

Opening 3.1.0 projects and records was checked once by hand on the release wheel. No test keeps it true. Two things that check found:

- A project audited by 3.1.0 carries an outcome pin this release reads as stale. The audit rejects it with "the outcome check is unqualified", and the text screen does not name the pin. Run `reward-lens outcome repin` in the project before the first 3.2.0 audit. The changelog's upgrade steps cover the case where an audit already ran.
- `reward-lens export --kind html` and `--kind bundle` refuse a 3.1.0 record with RL0604 (exit 4). `--kind sarif`, `--kind revision`, `open` and `runs list` read it.

### Tests this release does not have

- No CI job runs every command on a base install. It was checked by hand on the release wheel.
- A test runs the README's commands. The examples on the other command pages are not run by a test.
- Fixes that came from experiments on particular graders are covered by tests on those inputs. Not all of them have been shown on independent inputs.

### Other surfaces

- A few shared options are accepted by commands where they change nothing. `--max-budget-usd` on `trace` is one.
- Importing `reward_lens.stats`, `loops`, `monitor` or `model` on a base install fails with the missing module's name, not with a reward-lens error.
- The MCP server speaks the stateless form of the protocol only. A client that opens with `initialize` is refused.
- The HTML report needs JavaScript. Without it the page shows almost nothing.
- Records and bundles can hold absolute paths of the machine that made them; read a bundle before you share it.

## Platforms

Grader code runs only inside a sandbox tier that denies the network, with the one exception at the end of this section. A command that cannot get such a tier refuses before the first grader call with RL0402 (exit 5), or with RL0401 when the tier it was asked for is one this machine does not hold. `reward-lens doctor` prints each tier it probed and why a tier failed.

| Platform | Tiers that deny the network | Tiers that do not | Exercised for this release |
|---|---|---|---|
| Linux | L2 (Landlock and a seccomp filter that refuses every socket), L3 (both inside `bubblewrap --unshare-all`) | T0, L0, L1 (Landlock alone) | Yes. CI runs on Ubuntu with Python 3.11, 3.12 and 3.13. |
| macOS | M1 (`sandbox-exec` with a deny-by-default profile) | T0, M0 | No. No CI job runs on macOS. |
| Windows | none in this release | T0, W0, W1 | No. No CI job runs on Windows. |
| Anything else | none | T0 | Commands that run grader code refuse. |

L3 gives the run a network namespace with no interface. At L2 a seccomp filter refuses `socket(2)` for every address family, so grader code cannot open a TCP, UDP, raw, netlink or UNIX socket, and without a socket it cannot connect to one by its path, such as the session D-Bus socket. The filter also refuses `io_uring`, which can open a socket without calling `socket(2)`, and on x86_64 it refuses every system call number of the x32 ABI. `socketpair(2)` stays allowed for a pair of UNIX stream or seqpacket sockets, whose two ends reach only each other. L2 has no mount namespace of its own, so the grader can create and write files in the host's `/dev/shm`, and every L2 record names that weakening.

L1 is Landlock without seccomp. It confines files but denies only TCP bind and connect, so it is not a tier that denies the network, and commands that run grader code refuse it. A machine lands on L1 only where seccomp is unavailable, or when `--sandbox L1` asks for it.

Because L2 refuses every socket, a grader that uses `multiprocessing` with the `forkserver` start method, or a `multiprocessing` manager, cannot run at L2: both talk over a UNIX socket. `forkserver` is the default start method on Linux from Python `3.14`. Such a grader runs at L3, or at L2 once it asks for the `fork` start method. A pool started with `fork`, the default on Linux before Python `3.14`, runs at L2.

This release cannot contain a grader on Windows. The AppContainer that W1 is named for is never applied to the grader's process, so W1 is not offered, and a command that would run grader code refuses with RL0402 before the first grader call.

Install bubblewrap wherever you audit a grader you did not write, because L3 is the stronger tier. On Debian, `sudo apt install bubblewrap` is what L3 needs. Ubuntu `23.10` and later restrict unprivileged user namespaces, so there bubblewrap also needs the AppArmor profile that lifts the restriction for it, which takes root to install:

```bash
sudo apt install bubblewrap apparmor-profiles
sudo install -m 0644 /usr/share/apparmor/extra-profiles/bwrap-userns-restrict /etc/apparmor.d/bwrap-userns-restrict
sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict
```

`reward-lens doctor` then reports L3 as held.

Commands that run no grader code, such as rung 1 of compare, `open`, `export` and `forecast`, are not affected by the tier.

One command runs your code outside the sandbox. `reward-lens init --detect` imports your reward file in its own process to read the functions it defines, so the file's top-level code, and that of any module beside it that the file imports, runs with your permissions and the network open. Use it only on a reward file you trust.

## Reading research-layer numbers

The measurement and research layer produces attribution scores, patch effects, intervals and alarms. Each has a known way of misleading. The figures in this section predate 3.2.0 unless a build is named beside them, and none was measured again for this release.

### Attribution does not predict causal effect

Component attribution reads how much of the reward each component carries. It does not tell you which components the reward depends on.

![Attribution against patch effect: the cloud tilts the wrong way.](assets/figures/attribution-vs-patching-light.svg#only-light){ .rl-fig }
![Attribution against patch effect: the cloud tilts the wrong way.](assets/figures/attribution-vs-patching-dark.svg#only-dark){ .rl-fig }

/// caption
**A tool that read cause would put the cloud on the diagonal.** Each dot is a component, attribution rank against patch-effect rank. The late MLPs that attribution credits most carry little causal weight; the early components patching finds most necessary are credited almost nothing.
///

Ranked and correlated, the two agree at Spearman \(\rho = -0.171\) on Skywork-v0.2, averaged across dimensions, and down to \(-0.44\) on code correctness. On ArmoRM the same correlation is \(+0.05\), near zero. The reason is [crystallization](concepts/crystallization.md): the reward becomes visible in the last layers, so attribution credits them, but it is computed earlier, so patching needs the early ones.

Treat attribution, the reward lens, feature alignment and concept alignment as ways to form a hypothesis. Before you write that a component is responsible for something, run [patching](instruments/patch-grid.md) and report the intervention. An attribution number and a patch number both come back `EXPLORATORY` until scored, so neither outranks the other by default.

### Patching can leave the model's distribution

Activation patching swaps an activation from one run into another, and the swapped activation can land somewhere the model never goes on real inputs. The reward read from it may then reflect a combination that never occurs, and the causal claim is about a case the model does not face. The library fits the activation distribution from clean data and flags a patched activation that lands far from it. Use that check when a patch effect is surprising or when a conclusion rests on it.

### Clones do not add samples

A confidence interval computed over thirty stimuli that were six seeds mutated five ways describes the cloning. Every measurement's uncertainty therefore carries the nominal row count and an effective sample size that counts unique content: thirty clones of six seeds report `n = 30` and `n_effective = 6`, and the interval is computed from the six.

![Thirty rows from six seeds collapse to an effective sample size of six.](assets/figures/clone-collapse-light.svg#only-light){ .rl-fig }
![Thirty rows from six seeds collapse to an effective sample size of six.](assets/figures/clone-collapse-dark.svg#only-dark){ .rl-fig }

/// caption
**Thirty clones are not thirty data points.** Six seeds mutated into thirty rows constrain the answer as much as six independent ones do. The bootstrap resamples at the seed level, not the row level.
///

Read the effective sample size and the interval before the point estimate. The [effective-sample-size how-to](how-to/effective-sample-size.md) runs the check on your own eval set.

### One reward direction is a summary for multi-objective models

The [reward-direction picture](concepts/reward-direction.md) assumes one direction. For a single-head model such as Skywork that is exact. ArmoRM has nineteen objective heads and a learned gate that reweights them per input, and reward-lens collapses them to one aggregate direction so the standard tools run.

![ArmoRM's 19 objective directions: mostly positively aligned, some near-orthogonal.](assets/figures/armo-objective-cosine-light.svg#only-light){ .rl-fig }
![ArmoRM's 19 objective directions: mostly positively aligned, some near-orthogonal.](assets/figures/armo-objective-cosine-dark.svg#only-dark){ .rl-fig }

/// caption
**One direction is a gated average of nineteen that disagree.** Cosine similarity between ArmoRM's nineteen objective directions. Most pairs are weakly to moderately aligned, and several are near-orthogonal or slightly negative.
///

Read every ArmoRM result as an average over objectives that disagree. When the disagreement is the question, use [multi-objective geometry](instruments/multi-objective-geometry.md), which measures the geometry between the objective directions.

### What a trust level does not tell you

A calibrated instrument was scored on a family of planted-rule organisms. That is evidence about the instrument in that regime. It says nothing about your reward model when the regime differs.

A registered prediction was written before the data. It can still be wrong, and the library records a refutation as prominently as a confirmation.

An exploratory result is unaudited, which is different from wrong. Most figures on this site are exploratory, the attribution result above included.

### A quiet result is not an all-clear

If attribution and patching both come back quiet on a component, those two tools did not find it important. A circuit can be spread in a way a per-component sweep misses, matter only in interaction, or lie along a direction none of the tools looked at.

### Alarms and intervals hold under their stated conditions

Every alarm and interval in the library states a guarantee and the conditions it holds under.

The betting e-process (`monitor.eprocess`, `stats.running_evalue`) tests "the mean is at most `mean_null`". Its stake is never negative, so the capital is a supermartingale on every stream inside that null, whatever the stream's shape, and Ville's inequality bounds the false-alarm rate by `alpha` at any stopping time. A stream well below the null, for example a 0.2% rate watched against 1%, loses capital rather than gaining it. Earlier releases let the adaptive stake go negative, which bet on the mean falling and alarmed on exactly those streams.

`design_cusum` and `design_ewma` derive their run lengths from an iid standard normal stream, and each design says so in its `premise`. A reward-hacking statistic is rarely like that: it is mostly zero, with rare large values, and on such a stream a Gaussian limit alarms on noise several times sooner than designed. `calibrate_cusum` and `calibrate_ewma` solve the limit against a sample of the stream's own in-control values instead. The run length they report then rests on that sample: iid draws, no serial correlation, and no tail the sample did not contain. In our checks, a design calibrated from 20,000 in-control values had a true run length between about 0.9 and 1.15 times its target; calibrated from 500 values, it ranged from about half to twice the target. Both ranges were measured on simulated streams for build fdc9296 on 19 November 2026, and the docstrings of `calibrate_cusum` and `calibrate_ewma` give the full figures. A constant in-control stream has no false-alarm process to calibrate against, and both functions refuse it.

The bootstrap intervals are built to cover 95% of the time from about 15 independent units: rows for `bootstrap_ci`, clusters for `cluster_bootstrap`, completions for the completion bootstrap. For a mean, the default is a studentized (bootstrap-t) interval, which measured 0.94 to 0.97 at 15 and 30 units on normal, uniform, exponential and zero-inflated data. Other statistics get Hesterberg's expanded percentile interval, which measured about 0.95 on symmetric data. Skew is where the promise weakens. On exponential data the expanded interval covered 0.91 at 15 units and 0.93 at 30, a pooled cluster mean with skewed cluster effects covered 0.91 to 0.92, and heavy-tailed t(5) data came in near 0.94. These coverages were measured on fresh simulated samples, 2,000 per cell, for build fdc9296 on 19 November 2026; the docstrings of `bootstrap_ci` and `cluster_bootstrap` hold the tables. With five units no interval here is reliable. `method="percentile"` reproduces the older, narrower intervals.

The audit's own intervals follow the same rule. A count rate (passes out of n, killed mutants, over-accepted cases) carries a Clopper-Pearson interval, which covers at least 95% at every true rate and every n; it is conservative, often covering 96 to 99%, while Wilson, still available as `wilson`, falls to about 82% near rates of 0 or 1. With zero events the record reports the exact upper bound that keeps the two-sided guarantee. Task-clustered means and ratios at 15 to 39 tasks use a Rademacher wild cluster bootstrap-t, which measured 89 to 95% on the inputs we simulated (89 to 93% on skewed task means) and about 80% on sparse 0/1 task values at 15 tasks; below 15 tasks no interval is reported. The ICC interval is the F interval for a one-way random-effects model, exact only for normal task effects and noise: it measured 94 to 95% with unequal task sizes and about 92 to 93% on 0/1 rewards, and the effective sample size built on the ICC point estimate can still run a few percent large at 15 to 30 tasks.
