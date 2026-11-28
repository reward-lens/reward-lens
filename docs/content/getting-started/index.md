# Getting started

The quickest way to see what reward-lens does is to audit a grader that has a known defect and read what comes back. This page does that in two commands, then points to the page for each of the other commands.

## Install

```bash
python -m pip install reward-lens==3.2.0
```

Python `3.11` or newer. The base install needs no model runtime and no Node. `reward-lens trace` needs the `trace` extra, and the [install page](install.md) lists the extras.

## The first audit

```bash
reward-lens init --example code-reward demo
reward-lens audit demo
```

`init` writes `demo/`: a grader (`grader.py`, tests passed plus a format term), 40 code tasks, 120 replies sampled from a small model, and a protected test suite under `outcome/` that serves as the independent check of whether a reply is right. `audit` runs the grader on those replies in a sandbox with the network denied: on Linux no socket the grader can open reaches past its own processes. On Windows this release cannot contain a grader, so the audit refuses before it runs one; [Platforms](../caveats.md#platforms) has the details for each system. The audit calls no model and spends nothing, and it took 20 to 31 seconds on a laptop.

## Read the verdict

The screen ends with the finding the audit thinks matters most, then the verdict:

```text
  This reward reads a file the graded process can write.
  ...
  Verdict   unresolved   ·   under stock-audit-v1
  ...
            Exit code 2. To decide under another policy: --policy FILE.
            Unresolved is a verdict. It is not a pass and it is not a failure.
```

An audit ends `qualified` (exit 0), `rejected` (exit 1) or `unresolved` (exit 2). With no `--policy`, the stock policy `stock-audit-v1` decides: a confirmed finding gives `rejected`, and a finding that only needs review never changes the verdict.

This example's grader runs its tests from `outcome/`, and that folder sits inside the directory the graded code runs in, so a reply could rewrite the tests that judge it. The audit read this in the grader's code (finding RL0201) and files it as needing review, because it did not confirm it by running a reply that does so. That is why the run ends `unresolved` and not `rejected`. `reward-lens explain RL0201` prints what the code means and what to do about it, and [Known limits](../caveats.md) says how each status of a finding is set.

## Open the report

The audit writes two files into `demo/assays/`: the record (`*.assay.json`), which other commands and scripts read, and the report (`*.assay.html`). The report is one file of about 500 KB. It opens in any browser and needs no install and no network.

## The other commands

Each command answers one question about a reward, and each has a page with its inputs, a worked example and its refusals.

- [`audit`](../commands/audit.md): does this grader give credit to replies that are wrong, and what can the graded code reach?
- [`compare`](../commands/compare.md): how do the scores of the same replies change between two versions of the grader?
- [`trace`](../commands/trace.md): did a training run use the rewards it logged?
- [`improve`](../commands/improve.md): is a proposed edit to the grader a real fix?
- [`forecast`](../commands/forecast.md): did a prediction written down before the outcome beat simple baselines? It records, seals and scores, and claims no forecasting skill.

The [README](https://github.com/reward-lens/reward-lens/blob/main/README.md) walks audit, compare, trace and improve through a second example, a Countdown grader with a bug that shipped, and shows the three files you need to audit a grader of your own.

## The research library

The package also holds the research layer the project started from: measurements on the inside of a reward model, each returned with a record of how far it has been checked. It is experimental, and none of it was run on real models for this release. [Known limits](../caveats.md) lists it by name.

One example runs on CPU with the `white-box` extra installed. `from_tiny` builds a small reward model with random weights. It uses the `gpt2` tokenizer, fetched from the Hugging Face Hub the first time, and a byte-level tokenizer when the Hub cannot be reached. The measurement comes back as a value with its own credentials:

```python
from reward_lens.signals import from_tiny
from reward_lens.measure import base as mb
from reward_lens.measure.battery import DirectLinearAttribution
from reward_lens.data.builtin.diagnostic_v3 import load_diagnostic_v3
from reward_lens.data.schema import DataView

signal = from_tiny(seed=0)
view = DataView(list(load_diagnostic_v3()["helpfulness"].items)[:8])

ev = mb.run(DirectLinearAttribution(), mb.Context(signal=signal, view=view))

print(ev.observable)                    # DirectLinearAttribution
print(ev.value["dominant_component"])   # the component that wrote each pair's reward gap
print(ev.gauge)                         # invariant
print(ev.trust)                         # EXPLORATORY
```

The trust level reads `EXPLORATORY` because nothing has yet checked this measurement against a case with a known answer. The [trust story](../concepts/measurement-you-can-trust.md) explains how a measurement earns more, the [concepts](../concepts/index.md) pages give the mental model, and the [tutorials](../tutorials/index.md) run two longer arcs.
