# Commands

Each command reads inputs you already have and refuses with a coded message when an input is
missing or a measurement is out of reach. The five that measure write a record (an assay) and a
report into the project, and each has its own page.

| command | what it does | page |
|---|---|---|
| `reward-lens audit` | Tests what a reward function accepts, which responses reach its credit, what it gives credit for, and what it would teach. | [Audit a reward](audit.md) |
| `reward-lens trace` | Reads a training run's record and shows what the run optimised and which responses it selected. | [Trace a TRL GRPO run](trace.md) |
| `reward-lens compare` | Scores the same responses under two versions of a reward and shows what changed. | [Compare two reward versions](compare.md) |
| `reward-lens forecast` | Freezes a prediction about a run before its outcome is known, resolves it later, and scores the ledger. | [Issue and resolve a forecast](forecast.md) |
| `reward-lens improve` | Starts from a goal for the reward and records whether a proposed edit meets it. | [Improve a reward](improve.md) |
| `reward-lens join` | Connects the families in a saved audit to the trace and compare evidence saved with it, and writes nothing. | [Command line](../cli.md#reward-lens-join) |
| `reward-lens open` | Opens a saved report, or the workbench. | [Command line](../cli.md#reward-lens-open) |
| `reward-lens export` | Writes a saved record out as a revision, a bundle, a badge or a SARIF file. | [Command line](../cli.md#reward-lens-export) |
| `reward-lens import` | Checks a report and attaches it to a project. | [Command line](../cli.md#reward-lens-import) |
| `reward-lens runs` | Lists, shows or removes the runs stored on this machine. | [Command line](../cli.md#reward-lens-runs) |
| `reward-lens init` | Connects a reward system you already have, or starts a project from a packaged example. | [Command line](../cli.md#reward-lens-init) |
| `reward-lens outcome` | Re-pins a project's outcome check after its grader changes. | [Command line](../cli.md#reward-lens-outcome) |
| `reward-lens doctor` | Reports what can be measured on this machine and for this project, and what it would cost, and writes nothing. | [Command line](../cli.md#reward-lens-doctor) |
| `reward-lens explain` | Explains an error code or a finding. | [Command line](../cli.md#reward-lens-explain) |
| `reward-lens describe` | Prints the whole command tree as versioned JSON, for tools and agents. | [Command line](../cli.md#reward-lens-describe) |
| `reward-lens mcp` | Runs the agent server on standard input and output. | [Command line](../cli.md#reward-lens-mcp) |
| `reward-lens version` | Prints the installed version. | [Command line](../cli.md#reward-lens-version) |
| `reward-lens completion` | Prints shell completion source for bash, zsh or fish. | [Command line](../cli.md#reward-lens-completion) |

Most commands take `--format json` for a machine-readable envelope. `audit`, `trace`, `compare`
and `improve` also take `--offline`, which blocks every outbound request. `reward-lens <command>
--help` lists a command's flags, the [command line](../cli.md) page lists them all, and
`reward-lens explain <code>` explains a refusal code such as `RL0003`.

Exit codes: 0 when the command completed and any decision it was asked for qualified, 1 when the
decision was rejected by its policy, 2 when the decision is unresolved, 3 when a decision is
pending and there is no terminal to ask on, 4 for a usage refusal (a missing or malformed input),
5 when a capability is unavailable here (an optional dependency or hardware), 6 when a budget ran
out, 7 for a defect in reward-lens itself, 8 when the audit could not call the grader, so nothing
was measured (the record is written and `execution.state` is `blocked`), and 130 when the run was
interrupted. `--exit-zero` turns 1 and 2 into 0 and leaves every other code alone. New codes may be
added in later releases: treat an unknown non-zero code as a failure.
