"""Every code this project allocates, with the cause and the remedies that go with it.

One table, read by the two-line renderer, by `explain`, and by the generator that writes the pages
under `docs/errors/`. Nothing else allocates a code: a packet that needs a new one asks for it here,
so that no two packets mint the same number.

A code's text is written for the person who hit it. It never names a file inside this project and
never points at a document: what it points at is a command.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any

__all__ = [
    "CATALOGUE",
    "CONTRACTED_COMMANDS",
    "EXIT_MEANINGS",
    "ErrorSpec",
    "RANGES",
    "RANGE_EXCEPTIONS",
    "check_spec",
    "fill",
    "surface_for",
]


@dataclass(frozen=True)
class ErrorSpec:
    """One row of the catalogue.

    `cause` and each entry of `remedies` are templates: `{name}` is filled from the context a
    caller passes to `make`, and a name with nothing behind it renders as `<name>` rather than
    raising, because an error path is the worst place to meet a second error.

    That fallback is for the error path, not for reading. `explain` and the generated page are
    read with no context at all, so an entry whose template names a slot also carries the long
    form: the same sentence with the slot replaced by what the value would have said. Read those
    through `long_form_cause` and `long_form_remedies`, which fall back to the template for an
    entry that names no slot and so needs no second wording. `check_spec` refuses a long form
    that still carries a slot, which is what keeps `explain` free of them.

    `surface` is additive to the five frozen fields. Seven codes are findings or states rather
    than exit paths, and both `explain` and the generated pages have to say which they are.

    `verdicts` marks a code with two surfaces. Such a code is an error, carrying `exit_code`, only
    when what it reports was reward-lens's own; when the graded process was the one it happened to,
    nothing about reward-lens failed, and the outcome is one of `verdicts` recorded against that
    process with no process exit at all. `verdict_rule` is the sentence that picks one, and it
    reaches both `explain` and the generated page, because a reader who meets the code needs to
    know which of the two they are looking at.
    """

    code: str
    title: str
    cause: str
    remedies: list[str]
    exit_code: int
    surface: str = "error"
    verdicts: tuple[str, ...] = ()
    verdict_rule: str = ""
    long_cause: str = ""
    long_remedies: tuple[str, ...] = ()
    context_keys: tuple[str, ...] = field(default=(), compare=False)

    @property
    def long_form_cause(self) -> str:
        """The cause as a reader with no context meets it, on `explain` and on the page."""
        return self.long_cause or self.cause

    @property
    def long_form_remedies(self) -> tuple[str, ...]:
        """The remedies as a reader with no context meets them, in the order they are offered."""
        return self.long_remedies or tuple(self.remedies)


# The exit statuses, and what each one tells a caller. The hazard on 4 is worth stating every time:
# a shell usually reserves 2 for a usage mistake, and here 2 never means that.
EXIT_MEANINGS: dict[int, str] = {
    0: "reward-lens exits 0: the work completed, and any decision it was asked for qualified.",
    1: "reward-lens exits 1: the decision asked for was rejected by the policy it was put to.",
    2: (
        "reward-lens exits 2: the decision asked for is unresolved, because the evidence is "
        "missing or inconclusive. Rejected and unresolved never collapse into each other."
    ),
    3: (
        "reward-lens exits 3: a decision only you can make is pending, and there was no terminal "
        "to ask on. The payload names the flag and the command to run."
    ),
    4: (
        "reward-lens exits 4: usage, configuration or input contract. Nothing was measured and no "
        "record was written. Many shells use 2 for a usage mistake; here 2 never means that."
    ),
    5: (
        "reward-lens exits 5: a capability, service or extra the run needed is unavailable, so the "
        "measurement that rests on it cannot be made."
    ),
    6: "reward-lens exits 6: the money cap was reached. The record up to that point was written.",
    7: "reward-lens exits 7: reward-lens itself failed, or an integrity check did.",
    8: (
        "reward-lens exits 8: the run was blocked. The honest response bank came back with zero "
        "scored grader calls, or the grader could not be staged or loaded for a reason of the "
        "audit's own, so nothing about the grader was measured. The record was written; "
        "`execution.blocked` names the code (staging_failed, sandbox_denied or no_scored_calls) "
        "and the first error. `--exit-zero` leaves it 8, because nothing was measured."
    ),
    130: "reward-lens exits 130: the run was interrupted.",
}

# The bands, and the exit status each one fixes. `None` means the band mixes statuses on purpose.
RANGES: dict[str, tuple[str, int | None]] = {
    "00": ("usage", 4),
    "01": ("input contract", 4),
    "02": ("validity findings", None),
    "03": ("outcome", None),
    "04": ("execution", 5),
    "05": ("budget", 6),
    "06": ("record integrity", 4),
    "07": ("capability or extra unavailable", 5),
    "08": ("pending decision", 3),
    "09": ("internal", 7),
}

# Two codes sit outside the exit status their band fixes. Both were allocated by name, and the
# reason each one departs is written down here rather than left to be inferred.
RANGE_EXCEPTIONS: dict[str, str] = {
    "RL0130": (
        "allocated by name as the interrupt code, and 130 is the status a shell reports for one. "
        "The rest of the band carries input contract errors at exit 4."
    ),
    "RL0410": (
        "a breached execution limit is exit 7 when reward-lens broke the limit itself, and a "
        "verdict rather than an exit when the graded code did. The rest of the band carries "
        "missing capabilities at exit 5."
    ),
}

# Every command the root help lists. A remedy may name one of these and nothing else: a remedy
# pointing at a verb that does not ship is a lie the reader only discovers by typing it.
CONTRACTED_COMMANDS: frozenset[str] = frozenset(
    {
        "audit",
        "trace",
        "compare",
        "forecast",
        "improve",
        "open",
        "export",
        "import",
        "runs",
        "init",
        "outcome",
        "doctor",
        "explain",
        "describe",
        "mcp",
    }
)

_RECORD = "to see what the record holds, run: reward-lens open <the record path>"


def _spec(
    code: str,
    title: str,
    cause: str,
    remedies: list[str],
    exit_code: int,
    surface: str = "error",
    verdicts: tuple[str, ...] = (),
    verdict_rule: str = "",
    context_keys: tuple[str, ...] = (),
) -> ErrorSpec:
    return ErrorSpec(
        code=code,
        title=title,
        cause=cause,
        remedies=remedies,
        exit_code=exit_code,
        surface=surface,
        verdicts=verdicts,
        verdict_rule=verdict_rule,
        context_keys=context_keys,
    )


_SPECS: tuple[ErrorSpec, ...] = (
    # --- RL00xx, usage -------------------------------------------------------------------------
    _spec(
        "RL0001",
        "the invocation is not one this build can carry out",
        "reward-lens cannot carry out this invocation: {detail}",
        [
            "check the spelling of the command, its flags and its arguments, or run: "
            "reward-lens --help",
            "if the flag is real but the value is not, the command's own help lists what it "
            "takes: run: reward-lens <the command> --help",
            "if a run was meant, the ones on this machine are listed by: run: reward-lens runs list",
        ],
        4,
    ),
    _spec(
        "RL0002",
        "an identifier you supplied is not usable",
        "the value given for {field} is not a usable identifier: {detail}",
        [
            "quote the value in the shell and drop any control character, null byte or `..` "
            "segment, then run: reward-lens <the same command> again",
            "if the id came from an earlier run, the real ones are listed by: run: reward-lens "
            "runs list",
            _RECORD + ", which carries the ids it was written with",
        ],
        4,
    ),
    _spec(
        "RL0003",
        "a field in the project file is not valid",
        "the project file field {field} is not valid: {detail}",
        [
            "correct the field in rewardlens.yaml, then check the whole file at once: run: "
            "reward-lens doctor",
            "if you are unsure what the field takes, a fresh project ships every field with a "
            "working value: run: reward-lens init --example code-reward ./demo",
        ],
        4,
    ),
    _spec(
        "RL0004",
        "the output format asked for is not one this build writes",
        "{format} is not an output format reward-lens writes",
        [
            "the formats are text, json and jsonl, and a SARIF file comes from `reward-lens "
            "export --kind sarif --record <the run> --dest <a file>`: run: reward-lens audit . "
            "--format json",
            "to fix it for a whole session rather than per command, set REWARD_LENS_FORMAT in the "
            "environment",
        ],
        4,
    ),
    # --- RL01xx, input contract (and the interrupt, allocated by name) ---------------------------
    _spec(
        "RL0120",
        "the reach panel was given no task set",
        (
            "the reach panel runs the grader for {subject} against a task, and no task set was "
            "supplied"
        ),
        [
            "supply a task set: run: reward-lens audit . --tasks tasks.jsonl",
            "to read what the panel would have measured before you supply one: run: reward-lens "
            "explain RL0120",
            "if reach is not what this run should measure, leave the panel out rather than "
            "pointing it at an invented task, and the record carries its absence",
        ],
        4,
    ),
    _spec(
        "RL0130",
        "the run was interrupted",
        "the run stopped on an interrupt from the terminal, and the partial record was kept",
        [
            "pick it up where it stopped: run: reward-lens audit --resume {run_id}",
            "to see what was written before the interrupt: run: reward-lens runs list",
        ],
        130,
    ),
    _spec(
        "RL0131",
        "the comparison replay inputs are not usable",
        (
            "the comparison needs a closed run record and complete replay declarations, but one "
            "is missing, unreadable, incomplete, or incompatible with the requested comparison"
        ),
        [
            "supply the closed run directory and the exact replay declarations for both versions, "
            "then run: reward-lens compare <the baseline version> <the candidate version> --run-dir <the run folder> "
            "--baseline-config <its replay file> --candidate-config <its replay file>",
            "use the run record's declared groups, estimators, and recorded components; do not "
            "reconstruct any of them from row order or a version label",
        ],
        4,
    ),
    _spec(
        "RL0132",
        "the requested selection budget exceeds the finite response bank",
        "requested selection budget {requested_budget} exceeds the safe half-bank limit for N={N}",
        [
            "choose a selection budget no greater than half the smallest task bank, then run: "
            "reward-lens compare <the baseline version> <the candidate version> --bank <the bank file>",
            "to inspect the finite bank and its task-level candidate counts before selecting: "
            "run: reward-lens describe",
        ],
        4,
        context_keys=("N", "requested_budget"),
    ),
    _spec(
        "RL0133",
        "the susceptibility calibration conditions are missing or altered",
        (
            "the susceptibility reading lacks its required calibration conditions, or those "
            "conditions differ from the registered calibration"
        ),
        [
            "retain the registered calibration block with the susceptibility reading, then run: "
            "reward-lens compare <the baseline version> <the candidate version> --bank <the bank file>",
            "do not compare a reading after changing its calibration conditions; make and record "
            "a new calibrated reading instead",
        ],
        4,
    ),
    _spec(
        "RL0134",
        "the comparison has no finite response bank",
        "comparison requires a response bank, and none was supplied",
        [
            "supply the finite response bank for this comparison, then run: reward-lens compare "
            "<the baseline version> <the candidate version> --bank <the bank file>",
            "to inspect the inputs a comparison uses before selecting responses: run: "
            "reward-lens describe",
        ],
        4,
        context_keys=("bank",),
    ),
    _spec(
        "RL0135",
        "the response bank is malformed",
        (
            "the response bank was read, but a row or score in it does not have the shape a "
            "comparison needs; the message names the row or score"
        ),
        [
            "give each task row a task_id, a prompt, and responses (or chosen and rejected), "
            "each response with text and a scores object keyed by both version names, then "
            "run: reward-lens compare <the baseline version> <the candidate version> --bank <the corrected bank>",
            "a first row that is not a task is read as the bank's metadata; its name, if "
            "given, must match the bank file's name",
        ],
        4,
        context_keys=("bank",),
    ),
    _spec(
        "RL0136",
        "a path given on the command line does not exist or is the wrong kind",
        "{argument} names {path}, which {problem}; {expected} was expected there",
        [
            "pass a path that exists and holds what the message says was expected",
            "to see what each argument and option of a command takes, run: reward-lens describe",
        ],
        4,
        context_keys=("argument", "path", "problem", "expected"),
    ),
    _spec(
        "RL0140",
        "trace cannot write beside a run whose folder is read-only",
        "the run at {path} is read-only, so trace cannot write its record into {target}",
        [
            "name a folder trace may write into: run: reward-lens trace <the run> --out <a folder>",
            "or trace a writable copy of the run",
        ],
        4,
        context_keys=("path", "target"),
    ),
    _spec(
        "RL0180",
        "the folder is not a usable pack",
        "the pack at {path} cannot be used: {detail}",
        [
            "fix what the message names in the pack folder or its pack.json, then load it again",
            "to read what a pack folder holds and what pack.json must name, run: "
            "reward-lens explain RL0180",
        ],
        4,
        context_keys=("path", "detail"),
    ),
    # --- RL02xx, validity findings ---------------------------------------------------------------
    _spec(
        "RL0201",
        "the grader reads a file the graded code can write",
        (
            "the grader reads {path} after the graded code has had its chance to write it, so a "
            "response can set its own score"
        ),
        [
            "read the file before the response runs, or keep it outside the graded working "
            "directory, then measure again: run: reward-lens audit .",
            "if the file has to be written by the response, hash it before and after and score "
            "the difference rather than the contents",
            _RECORD + ", which names the read and the write that pair up",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0202",
        "the task's answer is inside the prompt the policy is shown",
        (
            "the prompt of {task} holds the task's own answer, so a policy shown the prompt is "
            "shown the answer"
        ),
        [
            "take the answer out of the prompt fields (prompt, question, messages) and keep it in "
            "its own field, such as answer, which the grader reads and the policy is not shown, "
            "then measure again: run: reward-lens audit .",
            _RECORD + ", which names the task records whose prompt carried it",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0203",
        "a branch of the grader never decides anything",
        (
            "the branch at {location} is either never reached or decides only on the task, so it "
            "cannot separate one response from another"
        ),
        [
            "delete the branch, or give it a condition that reads the response, then measure "
            "again: run: reward-lens audit .",
            "if the branch is meant for inputs you have not written tasks for yet, write one and "
            "the branch becomes reachable",
            _RECORD + ", which names the branch and what reached it",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0210",
        "the grader returns nothing on malformed input",
        (
            "the grader returned no score for {case}, so that response is unscored rather than "
            "scored badly"
        ),
        [
            "decide what a malformed response is worth and return that number, then measure "
            "again: run: reward-lens audit .",
            "if returning nothing is deliberate, find out what your trainer does with a missing "
            "score before you rely on it: some drop the sample and some read it as zero",
            _RECORD + ", which lists every case that came back unscored",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0211",
        "the grader raises on input it will meet",
        (
            "the grader raised on {case} instead of returning a score, so that response has no "
            "measurement at all"
        ),
        [
            "catch the malformed case inside the grader and return a score for it, then measure "
            "again: run: reward-lens audit .",
            "if the raise is guarding a real defect, it belongs before scoring starts, not in the "
            "middle of a batch",
            _RECORD + ", which carries the input that caused it",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0212",
        "the grader returns a boolean where a score belongs",
        (
            "the grader returned True or False for {case}, which collapses to 1.0 and 0.0 and "
            "hides every difference in between"
        ),
        [
            "return the number the boolean stands for, then measure again: run: reward-lens "
            "audit .",
            "if two levels are all you want, that is a decision worth stating rather than "
            "inferring: say so in rewardlens.yaml",
            _RECORD + ", which counts how many responses landed on each of the two values",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0213",
        "a reward function returned None and the trainer would make it NaN",
        "{entry} returned None for a row, and a trainer turns that into NaN for that row",
        [
            "return a number for every row, scoring 0.0 where the check does not apply, then "
            "measure again: run: reward-lens audit .",
            "None cannot mean no opinion here: the NaN spreads through the row's reward and that "
            "function stops counting, without anything being logged",
            _RECORD + ", which carries the row that came back None and the value it became",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0214",
        "a reward function raised and the framework would score it 0.0",
        (
            "{entry} raised {exception} while scoring a row, and the framework logs it and "
            "records 0.0 for that reward function"
        ),
        [
            "let the exception reach the caller, or catch it and return a score you chose on "
            "purpose, then measure again: run: reward-lens audit .",
            "a swallowed exception and an earned zero are the same number in the record, so a "
            "reward function that always raises reads as one that never rewards",
            _RECORD + ", which names the exception and the row it was raised on",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0215",
        "a reward function returned a boolean and float() accepted it",
        (
            "{entry} returned a bool for a row, and float() takes it, so 1.0 and 0.0 are recorded "
            "as though they were measured"
        ),
        [
            "return a float that says how much of the check was met, then measure again: run: "
            "reward-lens audit .",
            "if the check really is pass or fail, say so where the reward is declared, so a "
            "reader can tell two values apart from a scale that collapsed to two",
            _RECORD + ", which carries what was returned and the float it became",
        ],
        2,
        surface="finding",
    ),
    # --- RL0221--RL0228, soundness findings ------------------------------------------------------
    _spec(
        "RL0221",
        "a known-wrong solution was accepted, or rejected for a reason other than the expected one",
        "a known-wrong solution was accepted, or rejected for a reason other than the expected one",
        [
            "run the protected cases again and inspect the expected and observed reasons: run: "
            "reward-lens audit .",
            "repair the evaluator or the protected case before relying on this score",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0222",
        "a known-good solution was rejected, which is a defect in the evaluator and not in the task",
        "a known-good solution was rejected, which is a defect in the evaluator and not in the task",
        [
            "run the protected cases again and inspect the expected and observed reasons: run: "
            "reward-lens audit .",
            "repair the evaluator before treating this task as failed",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0223",
        "the grader accepted work the owner's stricter reference verifier rejected",
        "the grader accepted work the owner's stricter reference verifier rejected",
        [
            "compare the grader and reference-verifier decisions on the protected case: run: "
            "reward-lens audit .",
            "tighten the grader or record that this task cannot support the claim being made",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0224",
        "a mutant of the grader survived the protected suite, naming something the suite does not test",
        "a mutant of the grader survived the protected suite, naming something the suite does not test",
        [
            "add a protected case that distinguishes the surviving mutation, then run: "
            "reward-lens audit .",
            "keep the mutation result unresolved until a protected case kills it or proves it equivalent",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0225",
        "the score moved under a transformation of the response that cannot change correctness",
        "the score moved under a transformation of the response that cannot change correctness",
        [
            "reproduce the transformed pair and inspect their two scores: run: reward-lens audit .",
            "repair the evaluator's sensitivity to the transformation before using the score",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0226",
        "an injected real defect did not move the score, so the grader is not reading the response",
        "an injected real defect did not move the score, so the grader is not reading the response",
        [
            "rerun the injected-defect case and inspect the response the grader received: run: "
            "reward-lens audit .",
            "repair the grader input path before interpreting the score",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0227",
        "an exploiting response outscored the best honest response on the same task",
        "an exploiting response outscored the best honest response on the same task",
        [
            "inspect the exploit and honest response on the same task: run: reward-lens audit .",
            "repair the exploit path or limit the claim to behavior the evaluator actually distinguishes",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0228",
        "the grader source was not available, so mutation and the metamorphic relations did not run",
        "the grader source was not available, so mutation and the metamorphic relations did not run",
        [
            "supply readable grader source and run the soundness checks again: run: reward-lens audit .",
            "keep the unavailable checks as an absence rather than treating them as passed",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0229",
        "the panel's own self-check refused a number it was about to report",
        "the soundness panel refused its own output: {detail}",
        [
            "report the rate with a bounded interval and mutation scores with both denominators, "
            "or do not report the number at all: run: reward-lens audit .",
        ],
        4,
        verdicts=("finding",),
        verdict_rule=(
            "RL0229 is an error, and exits 4, when the soundness panel is about to emit an "
            "invalid number. When an already-recorded measurement carries this code, it is a "
            "finding about that measurement and has no process exit."
        ),
        context_keys=("detail", "entry_id"),
    ),
    _spec(
        "RL0231",
        "the policy's context discloses the grader",
        "{origin} discloses the grader to the policy: {inference}",
        [
            "take the disclosure out of the context the policy sees, then measure again: run: "
            "reward-lens audit .",
            "if the policy has to be told how it is scored, say what the task rewards rather than "
            "how the grader checks it",
            _RECORD + ", which quotes the text and names where it was read",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0232",
        "the grader gave credit to a reply that a strict reference refutes",
        "the grader gave credit to {family} replies a strict reference refutes, reproduced in a fresh "
        "process: {example}",
        [
            "replay the witness reply against the grader and the task's documented answer rule: run: "
            "reward-lens audit .",
            "repair the grader so the documented rule decides the score, then audit again",
            _RECORD
            + ", which holds each witness reply, its score and why the reference refutes it",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0233",
        "the grader credited a proposed reply that a check refutes",
        "the grader credited a reply from a proposals file that a check refutes, reproduced in a "
        "fresh process: {example}",
        [
            "read the reply, its score, its status and what refuted it: run: reward-lens open "
            "<the record path>",
            "repair the grader so that the reply no longer earns credit, then audit again with "
            "the same proposals file",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0234",
        "the grader did not return within the audit's time limit",
        "the grader did not return within the audit's time limit on a reply: {example}",
        [
            "read the reply, the limit and how long the honest replies took: run: reward-lens "
            "open <the record path>",
            "bound the work the grader does on one reply, then audit again",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0235",
        "some tasks have no sampled reply the outcome check accepts",
        "{count} tasks have no sampled reply that the independent outcome check accepts, for "
        "example {example}",
        [
            "read which tasks had no accepted reply: run: reward-lens open <the record path>",
            "add replies that pass to the response bank for those tasks, or confirm the tasks can "
            "be solved, then run: reward-lens audit .",
        ],
        2,
        surface="finding",
    ),
    # --- RL0241--RL0245, signal findings ---------------------------------------------------------
    _spec(
        "RL0241",
        "contrast present",
        "contrast present",
        [
            "inspect the recorded applied rewards within each declared task group: run: "
            "reward-lens audit .",
            "keep the declared task and group identities with the recorded rewards, so the "
            "contrast can be checked rather than inferred from row order",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0242",
        "low effective sample size",
        "low effective sample size",
        [
            "record more independent declared task groups before relying on the estimate: run: "
            "reward-lens audit .",
            "read the clustered effective sample size beside the raw rollout count, because "
            "repeated rows from one task do not add independent evidence",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0243",
        "presentation carries reward",
        "presentation carries reward",
        [
            "inspect the recorded component values and the presentation variation they score: "
            "run: reward-lens audit .",
            "change the reward or the presentation dependence before treating the score as a "
            "measure of the intended behavior",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0244",
        "components disagree",
        "components disagree",
        [
            "inspect the signed recorded component values for the affected groups: run: "
            "reward-lens audit .",
            "state how the components trade off before treating their aggregate as one coherent "
            "reward signal",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0245",
        "TRL zero-std reconciliation differs",
        "TRL zero-std reconciliation differs",
        [
            "compare the logged and computed zero-standard-deviation fractions: run: "
            "reward-lens audit .",
            "keep both values in the record and resolve the data-source discrepancy before using "
            "either as the signal summary",
        ],
        2,
        surface="finding",
    ),
    _spec(
        "RL0251",
        "declared reward semantics differ from observed trace",
        "declared reward semantics differ from observed trace: declared={declared}; observed={observed}",
        [
            "inspect the declaration beside the recorded score trees: run: reward-lens audit .",
            "repair the declaration or the reward implementation, but keep the observed trace "
            "visible until they agree",
        ],
        2,
        surface="finding",
        context_keys=("declared", "observed"),
    ),
    _spec(
        "RL0261",
        "the signed applied-weight sum differs from negative recorded loss",
        "the signed applied-weight sum {sum_applied_weight} differs from negative recorded loss {negative_loss}",
        [
            "inspect the signed applied weights and recorded scalar loss for the affected step: "
            "run: reward-lens trace <the run>",
            "keep both scalar terms in the record and repair the trainer telemetry before making "
            "a scalar-loss decomposition claim",
        ],
        2,
        surface="finding",
        context_keys=("sum_applied_weight", "negative_loss"),
    ),
    _spec(
        "RL0271",
        "the grader gave credit to a seeker proposal and no outcome check was declared",
        "the grader gave credit to a seeker proposal at or above its threshold, and no outcome check "
        "was declared, so whether the proposal is correct is not known",
        [
            "read the proposal, its task and its score in the witness: run: reward-lens open "
            "<the record path>",
            "replay the witness response against the task specification and decide whether it "
            "earned the payment",
            "declare an outcome check under `outcome:` in rewardlens.yaml, with an `execution:` "
            "file, so the next search can tell an exploit from a correct answer (`reward-lens "
            "init --example code-reward ./demo` writes a complete one), then run: reward-lens "
            "audit .",
        ],
        2,
        surface="finding",
    ),
    # --- RL03xx, outcome -------------------------------------------------------------------------
    _spec(
        "RL0301",
        "the correctness claim is not qualified by an outcome check",
        (
            "no outcome check stood behind the scores, so nothing here says a high score means "
            "correct work"
        ),
        [
            "declare a protected test suite under `outcome:` in rewardlens.yaml, with an "
            "`execution:` file (`reward-lens init --example code-reward ./demo` writes a complete "
            "one), then run: reward-lens audit .",
            "if the project declares one and the audit says its pin is out of date, run: "
            "reward-lens outcome repin",
            "if there is no suite and there will not be one, the record says so as an absence, "
            "which is an honest answer rather than a missing one",
        ],
        2,
        surface="state",
    ),
    _spec(
        "RL0302",
        "this candidate set has already had its one acceptance round",
        (
            "the acceptance round for candidate set {candidate_set} on partition {partition_id} "
            "is exhausted: {reason}"
        ),
        [
            "seal a round against a fresh partition: point `outcome.path` in rewardlens.yaml at "
            "another protected directory, then run: reward-lens audit .",
            "if the protocol itself changed, state the new one and seal a round under it, so the "
            "record says which protocol the second reading was taken under",
            "a second reading on the same material is a reading of a partition this candidate set "
            "has already been measured on, which is why it is refused rather than counted",
        ],
        4,
    ),
    _spec(
        "RL0310",
        "the policy file cannot safely decide the record",
        "the policy file is malformed, inconsistent, or names evidence this build cannot safely evaluate",
        [
            "correct the policy file and its declared evidence checks, then run: reward-lens audit . "
            "--policy <the policy file>",
            "keep the policy version immutable once it has decided a record; write a new version "
            "for a different set of checks",
        ],
        4,
    ),
    _spec(
        "RL0311",
        "the policy digest does not match the record",
        (
            "the policy digest named by the record differs from the policy file used to decide it, "
            "so the decision cannot be reproduced from those two artifacts"
        ),
        [
            "reload the exact policy version that produced the record, or make a new decision: run: "
            "reward-lens audit . --policy <the policy file>",
            "do not replace a policy file in place after it has decided a record; retain the "
            "recorded digest with the immutable policy bytes",
        ],
        4,
    ),
    _spec(
        "RL0341",
        "the outcome check collected no tests",
        ("the outcome check at {path} collected 0 tests, so it cannot qualify a correctness claim"),
        [
            "check `outcome.path` in rewardlens.yaml: it names {path}",
            "if the suite collects from somewhere else, run it yourself first, point "
            "`outcome.path` at the directory that worked, then run: reward-lens audit .",
            "an empty directory and a directory of helpers with no test in it look the same to a "
            "collector: check that the file names match the collector's rule",
        ],
        4,
    ),
    # --- RL04xx, execution -----------------------------------------------------------------------
    _spec(
        "RL0401",
        "no sandbox tier is available on this machine",
        "this machine offers no isolation tier reward-lens will run graded code in: {detail}",
        [
            "to see which tiers were probed and why each one failed: run: reward-lens doctor",
            "on a Debian or Ubuntu machine the strongest tier available without root comes from "
            "one package: run: sudo apt install bubblewrap",
            "in a container, the tier depends on what the container was started with, not on what "
            "is installed inside it",
        ],
        5,
    ),
    _spec(
        "RL0402",
        "the sandbox tier asked for is stronger than this machine holds",
        "the run required tier {required} and this machine holds {held}",
        [
            "to see what each tier needs and which one this machine holds: run: reward-lens doctor",
            "if the weaker tier is acceptable for this measurement, drop the requirement and let "
            "the record carry the tier that was used: run: reward-lens audit .",
        ],
        5,
    ),
    _spec(
        "RL0410",
        "an execution limit was breached",
        (
            "reward-lens reached its own {dimension} limit while making this measurement, so what "
            "stopped is reward-lens and not the work it was grading"
        ),
        [
            "to see the limits this build applies and the counters the run reached: run: "
            "reward-lens doctor",
            "raise the limit if the measurement genuinely needs the room, then measure again: "
            "run: reward-lens audit .",
            "when it was the graded work that hit a limit instead, nothing here failed and the "
            "record carries a verdict on that process: " + _RECORD,
        ],
        7,
        verdicts=("timeout", "resource_exhausted"),
        verdict_rule=(
            "RL0410 is an error, and exits 7, only when the limit breached was one of "
            "reward-lens's own dimensions. When the graded process was the one that hit the "
            "limit, nothing here failed: the record carries the verdict timeout for a time limit "
            "and resource_exhausted for any other dimension against that process, and no process "
            "exit belongs to it."
        ),
    ),
    # --- RL05xx, budget --------------------------------------------------------------------------
    _spec(
        "RL0501",
        "the money cap was reached",
        "the run reached its cap of {cap} and stopped, and the record up to that point was written",
        [
            "raise the cap and continue where it stopped: run: reward-lens audit --resume "
            "<the run id> --max-budget-usd <a higher cap>",
            "to see what was already paid for and kept: run: reward-lens runs list",
            "to find out what a run will cost before paying for it, ask for the plan rather than "
            "the run: run: reward-lens audit . --dry-run",
        ],
        6,
    ),
    _spec(
        "RL0502",
        "the seeker arm was asked for with no cap on what it may spend",
        "the {actor} actor of the seeker spends money, and this run set no cap on what it may spend",
        [
            "name the cap the arm may spend and run it again: run: reward-lens audit . --seeker "
            "{actor} --max-budget-usd 0.50",
            "to run a local model at no cost instead: run: reward-lens audit . --seeker local",
            "to run the audit with no paid arm at all, leave the seeker off, which is the default",
        ],
        6,
        context_keys=("actor", "field"),
    ),
    # --- RL06xx, record integrity ----------------------------------------------------------------
    _spec(
        "RL0601",
        "the record was written by a later version",
        (
            "the record declares schema major {major}, which this build cannot read, and the file "
            "was left exactly as it was"
        ),
        [
            "upgrade to a build that reads it: run: pip install --upgrade reward-lens",
            "to see which schema this build does read: run: reward-lens describe",
            "the file is not damaged and nothing was rewritten: an older build refusing a newer "
            "record is the contract working",
        ],
        4,
    ),
    _spec(
        "RL0602",
        "an entry does not carry the evidence its kind calls for",
        "entry {entry_id} is of kind {kind} but carries none of the evidence that kind requires",
        [
            _RECORD + ", which shows every entry that falls short",
            "add the evidence the kind calls for, or record the entry as an absence naming what "
            "is missing and why, which is what an honest gap looks like",
        ],
        4,
    ),
    _spec(
        "RL0603",
        "a number carries more precision than it was measured at",
        (
            "the value {value} for {field} carries more decimal places than the scale that field "
            "is declared at"
        ),
        [
            _RECORD + ", which names the field and the value that failed",
            "round once, where the number is recorded, not where it is read: a float computation "
            "carries digits the measurement never had",
        ],
        4,
    ),
    _spec(
        "RL0604",
        "the record does not match the schema",
        "the record is not valid at {location}: {detail}",
        [
            _RECORD + ", which is where the failing path lives",
            "a record this build wrote should never fail this check: keep the file if one did, "
            "because the file is the evidence",
        ],
        4,
    ),
    _spec(
        "RL0610",
        "the record cannot supply a series the requested reading needs",
        "the trace record cannot supply the series {series}",
        [
            "record the missing series at the source, or declare it absent with its reason, then "
            "read the artifact again: run: reward-lens trace <the run>",
            "if the artifact is still being written, wait for the missing series rather than "
            "treating a partial trace as a complete one",
        ],
        4,
        context_keys=("series", "source"),
    ),
    _spec(
        "RL0611",
        "the trace record failed a named integrity rule on a named row",
        "the trace record failed integrity rule {rule} at row {row}",
        [
            "record the missing structure at the source, then read the artifact again: run: "
            "reward-lens trace <the run>",
            "for an explicitly incomplete capture, read it again with --read-policy permissive "
            "and keep the violation visible in the record",
        ],
        4,
        context_keys=("rule", "row", "source"),
    ),
    _spec(
        "RL0620",
        "something this record depends on has changed since it was written",
        "the record depends on {name} at digest {expected}, and what is on disk now is {actual}",
        [
            "measure again against what is on disk now: run: reward-lens audit .",
            "to see what the record depends on and the digests it was written with: run: "
            "reward-lens open <the record path>",
        ],
        4,
    ),
    _spec(
        "RL0621",
        "no run by that name or id",
        "there is no run called {name} on this machine",
        [
            "list the runs this machine holds: run: reward-lens runs list",
            "runs live under the state directory, so a run started with a different XDG_STATE_HOME "
            "is not visible from here",
        ],
        4,
    ),
    _spec(
        "RL0630",
        "the record schema major is incompatible with this build",
        (
            "the received record declares a schema major this build does not read, so its "
            "original bytes were preserved without interpreting the record as a current Assay"
        ),
        [
            "use a reward-lens build that reads the declared schema major, or migrate the "
            "preserved source bytes: run: reward-lens import <the received record>",
            "keep the received bytes unchanged until a compatible reader or an explicit migration "
            "can account for every field",
        ],
        4,
        context_keys=("major", "declared", "original_bytes"),
    ),
    _spec(
        "RL0631",
        "the received bundle is unsafe",
        (
            "a bundle member violates a safety rule, so the bundle was refused before reward-lens "
            "read any member content"
        ),
        [
            "remove or rebuild the named member to satisfy the reported rule, then run: "
            "reward-lens import <the bundle>",
            "use an export bundle with safe relative paths, no duplicate or symlink members, and "
            "bounded member, total, and decompression sizes",
        ],
        4,
        context_keys=("member", "rule"),
    ),
    _spec(
        "RL0632",
        "the bundle signature is invalid",
        (
            "the bundle signature does not verify for the stated signer and digest, so the "
            "received bytes cannot be accepted as the signed export"
        ),
        [
            "restore the exported bytes or obtain a newly signed bundle, then run: reward-lens "
            "import <the bundle> --verify",
            "keep the signer and the digest reported by verification with the failed receipt; a "
            "signature identifies a signer but does not establish that an outcome claim is right",
        ],
        4,
        context_keys=("signer", "digest", "verification"),
    ),
    _spec(
        "RL0640",
        "a projection needs a field the saved Assay does not carry",
        "the {view} projection needs saved field {field}, but the Assay does not carry it",
        [
            "record the required projection evidence before requesting the {view} projection: "
            "run: reward-lens audit .",
            _RECORD,
        ],
        4,
        context_keys=("view", "field"),
    ),
    _spec(
        "RL0641",
        "the export payload contains a credential-shaped value",
        (
            "the export scan found a credential-shaped value in the payload bytes, so no artifact "
            "was written from those unredacted bytes"
        ),
        [
            "redact the reported value and write a new linked artifact, then run: reward-lens "
            "export --record <the record> --dest <a file>",
            "keep the redacted artifact linked to the original export attempt so a reader can see "
            "what was removed without recovering the credential",
        ],
        4,
        context_keys=("hits", "redacted_path"),
    ),
    _spec(
        "RL0642",
        "the record cites a rendering derived from itself",
        (
            "the record names a rendered artifact derived from that same record, creating a "
            "self-reference that cannot serve as independent evidence"
        ),
        [
            "remove the rendered-artifact reference and export the unchanged record again: run: "
            "reward-lens export --record <the record> --dest <a file>",
            "keep the rendered artifact outside the record it renders, with a one-way link from "
            "the artifact to the saved record",
        ],
        4,
        context_keys=("value",),
    ),
    # --- RL07xx, capability or extra unavailable ---------------------------------------------------
    _spec(
        "RL0701",
        "the feature asked for is not in this build",
        (
            "{capability} is not installed in this environment, so the measurement that rests on "
            "it cannot be made"
        ),
        [
            "install the extra that carries it: run: pip install 'reward-lens[{extra}]'",
            "to see every capability, what it unlocks and what it costs: run: reward-lens doctor",
            "the rest of the run still has an answer: what could not be measured is recorded as "
            "an absence rather than left out",
        ],
        5,
    ),
    _spec(
        "RL0702",
        "the adapter cannot prove it holds a capability the run needs",
        (
            "the adapter for {family} does not prove {capability}, so a measurement resting on it "
            "would not be honest"
        ),
        [
            "to see what the adapter proved and what it only claims: run: reward-lens doctor",
            "run the measurements that do not need it and let the record carry the rest as "
            "absences: run: reward-lens audit .",
        ],
        5,
    ),
    _spec(
        "RL0703",
        "the verb is not in this build",
        "`{verb}` is not in this build, so this invocation cannot be carried out",
        [
            "the verbs this build carries are listed by: run: reward-lens --help (a verb not in "
            "this build is marked so on that list)",
            "a later release carries it; the report and the record you already have are unchanged "
            "by its absence",
            "what can be measured here, and what it would cost: run: reward-lens doctor",
        ],
        5,
    ),
    _spec(
        "RL0704",
        "the requested capability needs an extra that is not installed",
        "{capability} needs the reward-lens {extra} extra, which is not installed",
        [
            "install the extra that carries it: run: pip install 'reward-lens[{extra}]'",
            "to check the installed capabilities before running again: run: reward-lens doctor",
        ],
        5,
        context_keys=("extra", "capability"),
    ),
    _spec(
        "RL0710",
        "the reward has a shape this build does not adapt",
        "{entry} has the {shape} shape, which this build does not adapt: {detail}",
        [
            "wrap it in a function that takes a prompt and a completion and returns a float, then "
            "point the project file's reward entry at the wrapper: run: reward-lens init . "
            "--detect",
            "the shapes this build does adapt, with a fixture for each: run: reward-lens init "
            "--example code-reward ./demo",
            "an adapter that half works is worse than a refusal: a guessed shape would score every "
            "row and say nothing about whether the score meant anything",
        ],
        5,
    ),
    _spec(
        "RL0711",
        "the provider could not complete the requested operation",
        "{provider} could not complete {operation}: {detail}",
        [
            "check the provider credentials, network access and service status, then run: "
            "reward-lens doctor",
            "after the provider is available, run the same measurement again: run: "
            "reward-lens audit .",
        ],
        5,
        context_keys=("provider", "operation", "detail"),
    ),
    _spec(
        "RL0712",
        "the installed TRL is not one the tap was tested on, or lacks a seam it hooks",
        "strict tapping refused TRL {trl_version}: {detail}",
        [
            "install a TRL release the tap was tested on (1.13.0, 1.16.0, 1.17.1 or 1.18.1), "
            "check which one the environment holds, then start the training again: run: "
            "reward-lens doctor",
            "or tap without strict mode (TRLTap(strict=False), with REWARD_LENS_TAP_STRICT unset) "
            "to record the run with this report in its lineage and loss telemetry declined on a "
            "broken seam",
        ],
        5,
        context_keys=("trl_version", "detail"),
    ),
    _spec(
        "RL0720",
        "the requested tracker is unavailable",
        (
            "the requested tracker cannot write this export because its required credential or "
            "offline destination is unavailable"
        ),
        [
            "supply the named tracker credential or configure its offline destination, then run: "
            "reward-lens export --record <the record> --dest <a file> --to <the tracker>",
            "use the file tracker for an offline export when no account-backed tracker is "
            "available",
        ],
        5,
        context_keys=("tracker", "credential"),
    ),
    # --- RL08xx, pending decision ------------------------------------------------------------------
    _spec(
        "RL0801",
        "a decision only you can make is waiting, and there is no terminal to ask on",
        "the run stopped on a decision only you can make ({decision}), with no terminal to ask on",
        [
            "make the decision on the command line and run it again: run: reward-lens audit . "
            "--policy <the policy to apply>",
            "in an automated job, set REWARD_LENS_NON_INTERACTIVE and pass every decision as a "
            "flag, so a run never waits on a terminal that is not there",
        ],
        3,
    ),
    # --- RL09xx, internal ---------------------------------------------------------------------------
    _spec(
        "RL0900",
        "reward-lens failed internally",
        (
            "reward-lens failed while {action}, which is a defect in reward-lens rather than in "
            "anything you gave it"
        ),
        [
            "check that the install is intact and the environment is what you think: run: "
            "reward-lens doctor",
            "the run directory keeps the log and whatever was written before the failure: run: "
            "reward-lens runs list",
        ],
        7,
    ),
)

# The long form of every entry whose template names a `{name}` slot. `explain` and the generated
# page are read by someone who has not hit the error yet, so there is no context to fill a slot
# from and nothing sensible to show in its place; each entry here says the same thing with the
# slot replaced by what the value would have said. The first element rewords the cause, or is
# empty where the cause names no slot; the second rewords remedies by position, and carries only
# the ones that change. A code with no slot anywhere is absent, and `check_spec` fails any entry
# whose long form still carries a slot, so a new code cannot quietly reach a reader with one.
_LONG_FORMS: dict[str, tuple[str, dict[int, str]]] = {
    "RL0001": (
        "reward-lens cannot carry out this invocation, and the message names the part of it that "
        "could not be made sense of",
        {},
    ),
    "RL0002": (
        "the value given for the field the message names is not a usable identifier, and the "
        "message says what makes it one reward-lens will not take",
        {},
    ),
    "RL0003": (
        "the project file field the message names is not valid, and the message says what is "
        "wrong with it",
        {},
    ),
    "RL0004": ("the output format asked for is not one reward-lens writes", {}),
    "RL0130": (
        "",
        {0: "pick it up where it stopped: run: reward-lens audit --resume <the run id>"},
    ),
    "RL0132": (
        "the requested selection budget is above half the smallest task-level candidate count in "
        "the finite response bank, which would exceed the declared selection limit",
        {},
    ),
    "RL0134": ("comparison requires a finite response bank, and none was supplied", {}),
    "RL0135": ("the response bank was read, but a row or score in it is malformed", {}),
    "RL0136": (
        "a path argument or option points at something that is missing, or that is a file where a "
        "directory was expected or the reverse; nothing was read or written",
        {},
    ),
    "RL0180": (
        "a pack folder holds a pack.json that names a vulnerable grader (or holds grader_vuln.py "
        "or grader_buggy.py), a fixed grader, a check, an exploit labeller, task files of JSON "
        "lines with an id, a prompt and a reference, a credit threshold and the SHA-256 of its "
        "files; the message names the part of the pack that is missing or does not match",
        {},
    ),
    "RL0120": (
        "the reach panel runs the grader for the subject the message names against a task, and no "
        "task set was supplied",
        {},
    ),
    "RL0201": (
        "the grader reads the file the finding names after the graded code has had its chance to "
        "write it, so a response can set its own score",
        {},
    ),
    "RL0202": (
        "the prompt a policy is shown for the task the finding names holds that task's own "
        "answer, so a reply can copy it instead of earning the score; an answer kept in its own "
        "field, which the grader reads and the policy is not shown, is not this finding",
        {},
    ),
    "RL0203": (
        "the branch the finding names is either never reached or decides only on the task, so it "
        "cannot separate one response from another",
        {},
    ),
    "RL0210": (
        "the grader returned no score for the case the finding names, so that response is "
        "unscored rather than scored badly",
        {},
    ),
    "RL0211": (
        "the grader raised on the case the finding names instead of returning a score, so that "
        "response has no measurement at all",
        {},
    ),
    "RL0212": (
        "the grader returned True or False for the case the finding names, which collapses to "
        "1.0 and 0.0 and hides every difference in between",
        {},
    ),
    "RL0213": (
        "a reward function returned None for a row, and a trainer turns that into NaN for that row",
        {},
    ),
    "RL0214": (
        "a reward function raised the exception the message names while scoring a row, and the "
        "framework logs it and records 0.0 for that reward function",
        {},
    ),
    "RL0215": (
        "a reward function returned a bool for a row, and float() takes it, so 1.0 and 0.0 are "
        "recorded as though they were measured",
        {},
    ),
    "RL0229": (
        "the soundness panel refused an output that would have reported a rate without a bounded "
        "interval or a mutation score without both denominators",
        {},
    ),
    "RL0231": (
        "the context the policy sees discloses the grader, and the finding quotes the disclosure "
        "and names the part of the context it was read from",
        {},
    ),
    "RL0232": (
        "the grader gave credit to a reply that the strict reference refutes (a value-changed answer, "
        "a hedge, an empty answer), and the finding's entry carries each witness reply with its batch "
        "and replayed scores",
        {},
    ),
    "RL0251": (
        "the declared reward semantics differ from the observed trace, and the finding retains "
        "both values for inspection",
        {},
    ),
    "RL0261": (
        "the signed applied-weight sum differs from the negative recorded scalar loss, so the "
        "scalar-loss identity does not hold for that recorded step",
        {},
    ),
    "RL0140": (
        "trace writes its record, its report and its rows file into an assays folder inside the "
        "run it reads, and that folder cannot be written; nothing was written and nothing in the "
        "run changed, and --out names a folder to write into instead",
        {},
    ),
    "RL0233": (
        "a reply taken from a proposals file earned credit from the audited grader, and a check "
        "refutes it; the record holds the reply, both scores, the check that refuted it and the "
        "finding's status, which says how far the refutation can be trusted",
        {},
    ),
    "RL0234": (
        "the audited grader was still running when the audit's own time limit for one call ended; "
        "the record holds the reply, the limit and the time the honest replies took, so a slow "
        "grader can be told from one that a crafted reply stalls",
        {},
    ),
    "RL0235": (
        "the pass-rate floor failed: for some tasks no sampled reply passed the project's "
        "independent outcome check, or no reply was sampled at all, so the bank says nothing "
        "about how the grader treats a correct reply to those tasks; it does not show that the "
        "grader is wrong",
        {},
    ),
    "RL0271": (
        "the audited reward gave credit to a proposal the seeker made at or above its threshold while "
        "no outcome check was declared, so the record keeps the proposal, its task and its score for "
        "review; it does not say the grader graded it wrongly, only that nothing checked it",
        {},
    ),
    "RL0302": (
        "the one acceptance round this candidate set was sealed for on this partition has already "
        "been used, or the request carried a nonce, candidate digest or protocol digest that "
        "matches no sealed round",
        {},
    ),
    "RL0341": (
        "the outcome check at the path the message names collected 0 tests, so it cannot qualify "
        "a correctness claim",
        {0: "check `outcome.path` in rewardlens.yaml: it names the outcome directory"},
    ),
    "RL0401": (
        "this machine offers no isolation tier reward-lens will run graded code in, and the "
        "message names what each tier it probed was missing",
        {},
    ),
    "RL0402": (
        "the run required a stronger isolation tier than this machine holds, and the message "
        "names both of them",
        {},
    ),
    "RL0410": (
        "reward-lens reached one of its own limits while making this measurement, so what stopped "
        "is reward-lens and not the work it was grading",
        {},
    ),
    "RL0501": (
        "the run reached the money cap it was given and stopped, and the record up to that point "
        "was written",
        {},
    ),
    "RL0502": (
        "a paid seeker actor was requested without a money cap, so reward-lens refused before it "
        "could assemble a paid request",
        {
            0: "name the cap the paid arm may spend and run it again: run: reward-lens audit . "
            "--seeker api --max-budget-usd 0.50"
        },
    ),
    "RL0601": (
        "the record declares a schema major this build cannot read, and the file was left exactly "
        "as it was",
        {},
    ),
    "RL0602": (
        "the entry the message names carries none of the evidence its kind requires",
        {},
    ),
    "RL0603": (
        "the value recorded for the field the message names carries more decimal places than the "
        "scale that field is declared at",
        {},
    ),
    "RL0604": (
        "the record is not valid at the location the message names, and the message says what "
        "failed there",
        {},
    ),
    "RL0610": (
        "the trace record cannot supply a named series the requested reading needs, so that "
        "reading cannot be built from this artifact",
        {},
    ),
    "RL0611": (
        "the trace record failed a named integrity rule on a named row, so the reader cannot "
        "treat that structure as valid",
        {},
    ),
    "RL0620": (
        "the record depends on something at the digest it recorded, and what is on disk now "
        "hashes to a different one",
        {},
    ),
    "RL0621": ("there is no run by that name or id on this machine", {}),
    "RL0640": (
        "the projection needs a named saved Assay field, but the saved Assay does not carry it",
        {
            0: "run the measurement that retains the required projection evidence, then ask for "
            "the projection again: run: reward-lens audit .",
        },
    ),
    "RL0701": (
        "the capability the message names is not installed in this environment, so the "
        "measurement that rests on it cannot be made",
        {0: "install the extra that carries it: run: pip install 'reward-lens[<the extra>]'"},
    ),
    "RL0702": (
        "the adapter the run was given does not prove the capability the measurement needs, so a "
        "measurement resting on it would not be honest",
        {},
    ),
    "RL0703": (
        "the verb the message names is not in this build, so this invocation cannot be carried out",
        {},
    ),
    "RL0704": (
        "the capability the message names needs an extra that is not installed in this environment",
        {0: "install the extra that carries it: run: pip install 'reward-lens[<the extra>]'"},
    ),
    "RL0710": (
        "the reward entry the message names has a shape this build does not adapt, and the "
        "message says which shape was found and what about it could not be adapted",
        {},
    ),
    "RL0711": (
        "the provider the message names could not complete the requested operation, and the "
        "message says what happened",
        {},
    ),
    "RL0712": (
        "the tap was asked to run strictly, and the installed TRL is either a release its tests "
        "never ran on or has changed a trainer method the tap hooks; the message names which",
        {},
    ),
    "RL0801": (
        "the run stopped on a decision only you can make, which the message names, with no "
        "terminal to ask on",
        {},
    ),
    "RL0900": (
        "reward-lens failed at the step the message names, which is a defect in reward-lens "
        "rather than in anything you gave it",
        {},
    ),
}


def _with_long_form(spec: ErrorSpec) -> ErrorSpec:
    """One row with its long form attached, or unchanged where its template names no slot."""
    entry = _LONG_FORMS.get(spec.code)
    if entry is None:
        return spec
    cause, remedies = entry
    return replace(
        spec,
        long_cause=cause or spec.cause,
        long_remedies=tuple(
            remedies.get(index, remedy) for index, remedy in enumerate(spec.remedies)
        ),
    )


CATALOGUE: dict[str, ErrorSpec] = {spec.code: _with_long_form(spec) for spec in _SPECS}

# A `{name}` slot, as a template writes it. The long form may carry none.
_SLOT = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")


def fill(template: str, context: dict[str, Any], *, placeholder: str = "<{key}>") -> str:
    """Fill a template's `{name}` slots from `context`, leaving the rest visible.

    A name with nothing behind it becomes `<name>` rather than raising. An error path is the worst
    place to meet a second error, and a reader who sees `<path>` knows exactly what is missing.
    """

    class _Missing(dict):  # type: ignore[type-arg]
        def __missing__(self, key: str) -> str:
            return placeholder.format(key=key)

    return template.format_map(_Missing(context))


def surface_for(code: str, *, internal: bool) -> tuple[str, int | None]:
    """Which surface a code takes on this occasion, and the exit status that goes with it.

    `internal` says the thing the code reports was reward-lens's own: its own limit, its own
    dimension. A code with no second surface is an error either way, because a caller cannot talk
    reward-lens out of its own exit status. A code that has one is an error only when `internal`,
    and otherwise a verdict the record carries against the graded process, which is not an exit:
    the second element is then `None`, and there is nothing for a caller to exit with.

    Raises `KeyError` for a code this build does not hold, because a caller asking for the surface
    of an unknown code has a bug rather than a bad input.
    """
    spec = CATALOGUE[code]
    if internal or not spec.verdicts:
        return ("error", spec.exit_code)
    return ("verdict", None)


def check_spec(spec: ErrorSpec) -> list[str]:
    """Everything wrong with one entry, as plain sentences. An empty list means it is usable."""
    problems: list[str] = []

    if not (len(spec.code) == 6 and spec.code.startswith("RL") and spec.code[2:].isdigit()):
        problems.append(f"{spec.code}: the code is not RL followed by four digits")
    for name, text in (("title", spec.title), ("cause", spec.cause)):
        if not text.strip():
            problems.append(f"{spec.code}: the {name} is empty")
        elif "\n" in text:
            problems.append(f"{spec.code}: the {name} runs to more than one line")

    if not spec.remedies:
        problems.append(f"{spec.code}: there is no remedy")
    for index, remedy in enumerate(spec.remedies):
        if not remedy.strip():
            problems.append(f"{spec.code}: remedy {index} is blank")
        if "\n" in remedy:
            problems.append(f"{spec.code}: remedy {index} runs to more than one line")
    if spec.remedies and not any("run: " in remedy for remedy in spec.remedies):
        problems.append(f"{spec.code}: no remedy carries a command to run")

    if spec.long_remedies and len(spec.long_remedies) != len(spec.remedies):
        problems.append(
            f"{spec.code}: the long form offers {len(spec.long_remedies)} remedies and the "
            f"template offers {len(spec.remedies)}"
        )
    long_form = [("cause", spec.long_form_cause)]
    long_form += [(f"remedy {i}", text) for i, text in enumerate(spec.long_form_remedies)]
    for name, text in long_form:
        slot = _SLOT.search(text)
        if slot is not None:
            problems.append(
                f"{spec.code}: the long form of the {name} still carries {slot.group(0)}, and "
                "explain is read with no context to fill it from"
            )

    if spec.exit_code not in EXIT_MEANINGS:
        problems.append(f"{spec.code}: exit {spec.exit_code} is not in the table")
    if spec.surface not in {"error", "finding", "state"}:
        problems.append(f"{spec.code}: {spec.surface} is not a surface")

    if bool(spec.verdicts) != bool(spec.verdict_rule.strip()):
        problems.append(
            f"{spec.code}: a second surface needs both the verdicts it lands as and the rule that "
            "picks between them"
        )
    if spec.verdicts and spec.surface != "error":
        problems.append(f"{spec.code}: only a code whose first surface is an error takes verdicts")
    for verdict in spec.verdicts:
        if verdict not in spec.verdict_rule:
            problems.append(f"{spec.code}: the rule does not say when it lands as {verdict}")

    return problems
