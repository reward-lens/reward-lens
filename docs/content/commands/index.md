# Commands

reward-lens v3.1 is used through five commands. Each reads inputs you already have, writes a record
(an assay) and a report into the project, and refuses with a coded message when an input is missing
or a measurement is out of reach.

| command | what it answers | page |
|---|---|---|
| `reward-lens audit` | Does this reward function pay for what it says it pays for? | [Audit a reward](audit.md) |
| `reward-lens trace` | What did the trainer do with the reward, step by step? | [Trace a TRL GRPO run](trace.md) |
| `reward-lens compare` | How does a second version of the reward score the same responses? | [Compare two reward versions](compare.md) |
| `reward-lens forecast` | Will this run's reward be gamed, stated before the outcome is known? | [Issue and resolve a forecast](forecast.md) |
| `reward-lens improve` | Is a proposed edit to the reward a real fix? | [Improve a reward](improve.md) |

Every command takes `--format json` for a machine-readable envelope and `--offline` to keep it off
the network. `reward-lens <command> --help` lists the flags; `reward-lens explain <code>` explains a
refusal code such as `RL0003`.

Exit codes: 0 when the command completed with a resolved decision, 2 when it completed with an
unresolved decision or blocking findings, 3 when a decision is pending, 4 for a usage refusal (a
missing or malformed input), 5 when a capability is unavailable here (an optional dependency or
hardware), 6 when a budget ran out, and 7 for a defect in reward-lens itself.
