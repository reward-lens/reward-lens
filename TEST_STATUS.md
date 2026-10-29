# Release validation

The release matrix is defined in `release/validation-matrix.json` and executed
by `.github/workflows/ci.yml`. Publication requires a fully successful run for
the exact main commit, including its immutable validated wheel and sdist. A
passing subset or a result from another source tree does not meet that gate.

The four positive profiles cover distinct environments:

- `dev`: the declared development group on CPU, Python 3.11, 3.12, and 3.13.
  It covers contracts, SDK and CLI, audit/reuse, trace, forecast/improve, stores,
  export/import, report/workbench, packaging, and portable fixtures.
- `all_extras`: the declared optional extras and development group on the same
  Python versions, adding offline integration and library regression checks.
- `trl_110`: controlled-intervention learning and compare tests on Python 3.11
  with TRL 1.10.0, which their execution and restoration contracts require.
- `trl_113`: the matched bare/tapped CPU trainer conformance test on Python 3.11
  with TRL 1.13.0. It uses random weights and a local tokenizer.
- `trl_116`, `trl_117`, `trl_118`: the tap suite and the tap-and-trace acceptance
  tests on Python 3.11 with TRL 1.16.0, 1.17.1 and 1.18.1, training the pinned
  tiny Qwen3 model on CPU; `trl_116` adds the PEFT controlled-update test.

All seven profiles are required. Tests are grouped into separate pytest
processes to keep local `conftest` imports and duplicate historical module
basenames from colliding. `REWARD_LENS_EXIT_CHECK=1` enables the unconditional
shipped-asset assertions; `REWARD_LENS_SLOW=1` enables whole-record schema
parity. The earlier API/CLI/error deselections are retired.

The E1 and bank checks require inputs rebuilt by
[`release/public_inputs`](release/public_inputs/README.md). The builder verifies
the pinned public parquet and 401 Inspect archives, checks a one-to-one join
and scorer agreement, and writes a new derived table with its own digest. It
also recreates three campaign banks with their original byte/content hashes.
CI supplies only these derived files to test jobs after checking their receipts,
source identity, and hashes. Missing or inconsistent required inputs fail.
Original checkouts, private caches, and paid providers are not inputs to this
release gate. The all-extras profile also provisions a public tiny-Qwen CPU
model and a GPT-2 tokenizer at immutable revisions through
`release/validation_model`. The model fixture has a 25 MB bound and the tokenizer
fixture a 4 MB bound. Their fifteen files are verified against pinned sizes,
SHA-256 and Git/LFS identities before tests run with network loading disabled.
The same isolated cache also receives the authentic migration subjects: the
117 MB Skywork Llama reward-head shard, the complete 1.19 GB Skywork Qwen3
checkpoint with its tokenizer and config, and the 1 KB Gemma-2 config. Their
eleven files have separate pinned revisions, exact digests, and download bounds.
CI requires the existing real-head, full-model forward, Gemma-2 policy,
family-inventory, and 141-site model-architecture assertions to run. Missing files or a failed load fail CI;
the optional local skip guards do not qualify an absent subject as a release pass.
These external assets stay outside source history, distribution archives, and
release assets, separate from the ten-file public regression-input artifact.
Loading failures for these required fixtures fail rather than skip.

The matrix names 34 retained historical tests outside these profiles. They
import separate, unshipped top-level research projects or need a historical v1
cache. The inventory test requires every test file to be covered by a positive
profile or explicitly classified. Other historical scientific assertions keep
their existing optional archive guards, using explicit
`REWARD_LENS_CAMPAIGN_STORE`, `REWARD_LENS_CAMPAIGN_SPECS`, or
`REWARD_LENS_VERL_SOURCE` inputs. Their skips do not establish scientific
results. Always-on offline product controls remain required.

The TRL 1.10 profile also retains twelve opt-in coding-preparation consumer and
refusal cases, enabled by `REWARD_LENS_CODING_PREPARATION`. They require a separate
byte-pinned Qwen2 checkpoint, prepared coding inputs, protected evaluator controls,
and the declared historical runtime. The bounded CPU compare, state-restoration,
persistence, subject-binding, and tamper controls run without that preparation.
The optional coding cases remain skipped when it is absent. Neither those skips
nor a green CPU matrix qualify the scientific coding CUDA profile, an actual
training update, behavioral repair, or capability retention.

Separate required jobs check source/metadata/lock consistency, the audited
secret baseline, both frontend builds and TypeScript, strict documentation and
local links, distribution contents, a wheel rebuilt from its sdist without
Node, and a clean base installation outside source trees. Dependency checks
run real npm and OSV scans. The frontend advisory gate records the exact
reviewed build-only braces dependency path and configuration that makes its
pattern matcher unreachable; a changed path/configuration or new advisory
fails. The source-map-js advisory is patched in the lockfile.

The generated code-reward example deliberately has defects. A complete offline
audit writes a saved assay and embedded report, keeps honest absences, and exits
2 with an unresolved decision. Reuse must preserve the saved bytes; signed
export/import must verify them and reject tampering. This is product
conformance, not an all-clear reward-system finding.

Version 3.1.0 was published on 2026-10-17 from main commit
`2775965d641ca48cf2745bf9c41e6b5659562306`. The [main CI run](https://github.com/reward-lens/reward-lens/actions/runs/38943117681) validates that source and
its distribution artifacts; the [GitHub release](https://github.com/reward-lens/reward-lens/releases/tag/v3.1.0) records the
published files and their hashes. A clean PyPI installation was verified after
publication. Offline checks do not qualify live providers, a GPU intervention,
forecasting skill, or a new scientific training result.
