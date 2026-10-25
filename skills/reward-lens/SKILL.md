---
name: reward-lens
description: "when you write or change a reward function, rubric, grader or environment, run `reward-lens audit` on it and report each finding with its code before you hand the grader back."
license: MIT
compatibility: "reward-lens 3.2.0; a local project with the reward-lens CLI, and the optional MCP server for seeker.propose"
allowed-tools:
  - "Bash(reward-lens describe:*)"
  - "Bash(reward-lens explain:*)"
  - "Bash(reward-lens doctor:*)"
---

# reward-lens audit

Use this skill when a request creates or changes a reward function, rubric,
grader, or environment. Audit the grader before you say it is ready.

1. Read what the tool says about itself first. `reward-lens describe` prints
   every command, option and exit code as JSON, and `reward-lens doctor` says
   what this machine can measure. These two and `reward-lens explain` change
   nothing, so this skill allows them without asking.
2. Run `reward-lens audit <project>`. The audit runs the grader's code in a
   sandbox and writes a record into the project, so it is not allowed in
   advance: ask before the first run. Keep the project's own policy and its
   offline and sandbox settings. Do not add `--seeker api`, `--yes`, a paid
   provider or a network route to get an audit to finish. Those spend the
   user's money, and only the user decides that.
3. Read the record the audit names. Report each finding with its code, what it
   says, and the reply that shows it. `reward-lens explain <code>` prints what a
   code means and what resolves it. The default audit includes the witness
   stage, which looks for wrong replies that the grader credits in full
   (RL0232); do not pass `--no-witness` to make an audit come out clean. A check
   that did not run is reported as not run. It is not a pass.
4. Do not hand back a grader with an open finding without saying so. Name the
   repair that would close the finding, or say why it stays open.

If the project runs the reward-lens MCP server, its `seeker.propose` tool
scores one candidate response with the project's own grader and saves the
proposal. It runs the grader, so ask before you call it. Do not invent a
score, use a different grader, or pick a paid or remote actor. If the project
has not supplied the task, the response and its budget conditions, say that
the proposal cannot be made.

Ask for the user's explicit word before any write outside the project and
before any spend.
