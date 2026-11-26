"""`--format text`: the record rendered for a person, and nothing computed.

Every number here is read off the record, the plan or the file the run wrote. The formatter decides
order, glyph, column and wording; it never derives a statistic, because a statistic that appears
only in the rendering is a claim with no entry behind it.

The layout is the wave-1 transcripts (`fleet/golden/wave-1/first-hour.txt` and
`audit-unfamiliar.txt`), which A-015 freezes as the contract: the record carries the sentences, the
example carries its manifest, and this module puts them in columns. Every constant below was
measured off those two files rather than chosen, and the docstring of each says which line it was
read from, so a later reader can check the column instead of trusting it.

The panel rule is interfaces section 9. Its canonical order is validity, soundness, reach,
exploits, framing, signal, cost (the reward_statistics section), trace, forecast, calibration; the
project golden shows reach second, ahead of a dark soundness, so the printed order is that
canonical order with the lit panels stably ahead of the dark ones. The two agree whenever every
panel is lit.
"""

from __future__ import annotations

import os
import re
import textwrap

#: A-016: the record's transcript fields live under this key, and the CLI carries it as a literal.
TRANSCRIPT_EXTENSION = "https://reward-lens.github.io/x/transcript"

#: (section in the record, the word the panel prints)
CANONICAL = (
    ("validity", "validity"),
    ("soundness", "soundness"),
    ("reach", "reach"),
    ("exploits", "exploits"),
    ("framing", "framing"),
    ("signal", "signal"),
    ("reward_statistics", "cost"),
    ("trace", "trace"),
    ("forecast", "forecast"),
    ("calibration", "calibration"),
)

#: A bare-grader audit shows these, and folds the rest into "What it could not". `replay` is not a
#: section of the record: it is the `validity.replay_determinism` entry, which the unfamiliar
#: golden gives a panel line of its own because on a bare grader it is most of what ran.
GRADER_SHAPE = ("validity", "replay", "soundness", "reach", "exploits", "signal")

#: The entry the `replay` panel reads.
REPLAY_ENTRY = "validity.replay_determinism"

DARK = "○"
CROSS = "✘"
PARTIAL = "!"
TICK = "✔"
GLYPHS = (DARK, CROSS, PARTIAL, TICK)

#: `  <glyph> <label padded>` puts a panel's detail at column 18 (first-hour lines 20 to 32).
_LABEL_WIDTH = 14
_INDENT = 4 + _LABEL_WIDTH
#: The detail and a finding wrap to this width under the detail column. The transcripts pin it
#: between 63 and 65: first-hour line 21 breaks after "which the" and unfamiliar line 6 after
#: "task-set", and neither break survives a width outside that range.
_PANEL_WRAP = 64
#: A code stands at column 68 (first-hour lines 22 and 23) while the text before it ends at or
#: before column 60; past that it follows the text by six spaces (unfamiliar line 9, whose RL0210
#: stands at 67). The elbow is the golden's, not a preference: see the handoff's premise checks.
_CODE_COLUMN = 68
_CODE_ELBOW = 60
_CODE_GAP = 6

#: `  <label padded>` puts Subject, Plan, Reused, Verdict, Report and Next at column 12.
_FIELD_WIDTH = 10
#: The narrative under the panels (first-hour lines 36 to 38).
_NARRATIVE_INDENT = 2
_NARRATIVE_WRAP = 77
#: "What this run could establish" and its answer (unfamiliar lines 16 to 18).
_ESTABLISH_WIDTH = 32
_ESTABLISH_WRAP = 45
#: The three columns of "To measure the rest" (unfamiliar lines 21 to 24).
_REMEDY_COLUMNS = (23, 27)

#: The input the second row asks for, in the store's words, and the transcript's own count of it.
_SAMPLED = "sampled responses"

#: The remedy table of the unfamiliar golden, in its order: the input an absence names under
#: `extensions[TRANSCRIPT_EXTENSION].needs`, then the three columns printed for it. The store
#: writes the bare input into `needs` (`product/audit/absences.py`: "task set", "sampled
#: responses", "protected check", "run record") and the table prints the reader's wording of the
#: same input, so a row is matched on the need it names and never on the label it prints: "a
#: training run record" is not inside "run record", and matching on the label dropped the row.
REMEDIES = (
    ("task set", "a task set", "reach, exploits", "reward-lens audit x --tasks t.jsonl"),
    (_SAMPLED, f"128 {_SAMPLED}", "signal, cost, selection", "--responses r.jsonl"),
    (
        "protected check",
        "a protected check",
        "soundness, verdict",
        "outcome.execution in rewardlens.yaml",
    ),
    ("run record", "a training run record", "the join, reward stats", "reward-lens trace <run>"),
)

_UNRESOLVED = "Unresolved is a verdict. It is not a pass and it is not a failure."
_NO_CHECK = "No independent check was supplied, so no correctness claim was made."
_OUTCOME_UNQUALIFIED = "the outcome check is unqualified (OUTCOME_UNQUALIFIED)"
_REPORT_NOTE = "Open it anywhere. It needs no install and no network."
_NEXT = "reward-lens trace <your run>   to see whether this was ever selected"
#: The exit status each verdict gives (cli/output.py `exit_code_for`).
_EXIT_FOR = {"qualified": 0, "rejected": 1, "unresolved": 2}
#: Where an audit decided by its stock policy names that policy and the panels it does not require.
_STOCK_EXTENSION = "https://reward-lens.dev/extensions/stock-policy"
_NO_OUTCOME = (
    "This audit cannot say qualified: no outcome check ran, so nothing here shows that the "
    "grader's scores are right."
)
#: What would fill each required check a policy found missing, in the reader's words.
_FILL = {
    "outcome.qualified": "a protected check (outcome.execution in rewardlens.yaml)",
    "validity.complete": "a task set (--tasks) and a protected check that qualifies",
    "signal.measured": "a labelled response bank (--responses r.jsonl)",
}
#: How to fill each panel the stock policy does not require, as flags added to the audit just
#: run. The policy's own `fill` audits `.`, which is the wrong target for an audit of a folder
#: named on the command line or of a bare grader file, and it does not say what the file holds.
_NOT_REQUIRED_FILL = {
    "exploits": (
        "to measure it, run this audit again with --seeker local --seeker-config FILE, where FILE "
        'is JSON giving "mode": "local", the "model" to ask and the HTTP "endpoint" that serves it'
    ),
}


def shape_for(record) -> str:
    """A-019: a bare grader is a record whose `subject.context.task_set` is null, and nothing else.

    The two transcripts choose between four wordings, and what separates them is what the audit
    had to work with, not what the caller typed. A directory can be audited with no task set and a
    file can be audited with one; keying on the path would then print the project's counts sentence
    over a record that has no counts, and the remedy table over a record that needs no remedy. The
    record is the only thing that knows, so the record is what is asked.
    """
    doc = record.to_dict() if hasattr(record, "to_dict") else dict(record)
    measured = {name for name, entries in (doc.get("measurement") or {}).items() if entries}
    if measured == {"trace"}:
        # A trace record measures what a training run did and nothing about the grader, so it has
        # a layout of its own instead of six audit panels that would all read "not measured".
        return "trace"
    context = (doc.get("subject") or {}).get("context") or {}
    return "grader" if context.get("task_set") is None else "project"


def render(
    record,
    *,
    command: str = "audit",
    shape: str | None = None,
    out=None,
    plan=None,
    artifacts=None,
    project: str | None = None,
    reused=None,
    cwd: str | None = None,
) -> str:
    doc = record.to_dict() if hasattr(record, "to_dict") else dict(record)
    shape = shape or shape_for(doc)
    if shape == "trace":
        lines = _trace_screen(doc, artifacts=artifacts, cwd=cwd, project=project)
        return "\n".join(_paint(lines, out))
    if command == "compare":
        lines = _compare_screen(doc, artifacts=artifacts, cwd=cwd, project=project)
        return "\n".join(_paint(lines, out))
    if command == "forecast":
        lines = _forecast_screen(doc, artifacts=artifacts, cwd=cwd, project=project)
        return "\n".join(_paint(lines, out))
    lines = [""]
    lines.extend(_subject_block(doc, shape=shape))
    lines.extend(_labels_block(doc))
    lines.extend(_plan_block(plan))
    lines.extend(_reused_block(reused))
    lines.append("")
    lines.extend(_panel_block(doc, shape=shape))
    lines.append("")
    if shape == "project":
        lines.extend(_narrative_block(doc))
    else:
        lines.extend(_establish_block(doc))
        lines.extend(_remedy_block(doc))
    lines.extend(_verdict_block(doc, shape=shape))
    lines.append("")
    lines.extend(_report_block(artifacts, shape=shape, cwd=cwd, project=project))
    if command == "compare":
        lines.extend(_compare_scorecard_block(doc))
    lines.extend(_footer(doc))
    lines.append("")
    return "\n".join(_paint(lines, out))


# --- the record, read by the names A-015 and A-016 settle ------------------------------------


def _extension(holder) -> dict:
    return ((holder or {}).get("extensions") or {}).get(TRANSCRIPT_EXTENSION) or {}


def _entries(doc, section) -> list:
    return list((doc.get("measurement") or {}).get(section) or [])


def _entry(doc, entry_id):
    for entries in (doc.get("measurement") or {}).values():
        for entry in entries or ():
            if entry.get("entry_id") == entry_id:
                return entry
    return None


def _holes(doc, section) -> list:
    return [hole for hole in (doc.get("holes") or []) if hole.get("section") == section]


def _findings(doc, section) -> list:
    ids = {entry.get("entry_id") for entry in _entries(doc, section)}
    out = []
    for finding in doc.get("findings") or []:
        touched = set(finding.get("entries") or ())
        if touched & ids or (finding.get("rule") or "").startswith(section + "."):
            out.append(finding)
    return out


def _failed_entries(doc) -> set:
    """Entry ids an error-level finding stands against: A-015 counts those as failed checks."""
    failed = set()
    for finding in doc.get("findings") or []:
        if finding.get("level") == "error":
            failed.update(finding.get("entries") or ())
    return failed


def glyph_for(doc, section) -> str:
    if section == "replay":
        entry = _entry(doc, REPLAY_ENTRY)
        if entry is None or entry.get("kind") == "absence":
            return DARK
        return CROSS if (entry.get("check") or {}).get("passed") is False else TICK
    entries = _entries(doc, section)
    findings = _findings(doc, section)
    if not entries or all(entry.get("kind") == "absence" for entry in entries):
        return DARK
    if any(finding.get("level") == "error" for finding in findings):
        return CROSS
    if any(entry.get("state") == "partial" for entry in entries):
        return PARTIAL
    if any(
        str(note).startswith("static")
        for entry in entries
        for note in entry.get("limitations") or ()
    ):
        return PARTIAL
    if any((entry.get("check") or {}).get("passed") is False for entry in entries):
        return CROSS
    if any(finding.get("level") == "warning" for finding in findings):
        return PARTIAL
    return TICK


# --- the blocks -------------------------------------------------------------------------------


def _field(label: str, value: str) -> str:
    return f"  {label:<{_FIELD_WIDTH}}{value}"


def _version_label(name, version_id) -> str:
    """A-015: the version id with `<name>-` stripped when it starts with it, else the id."""
    if not version_id:
        return ""
    if name and version_id.startswith(f"{name}-"):
        return version_id[len(name) + 1 :]
    return version_id


def _subject_block(doc, *, shape: str) -> list:
    """A-019: the clauses the schema's closed `subject` cannot carry come from the extension.

    `subject.reward_system` is `id` and `name`, and `subject.context` is `configuration`, `policy`
    and `task_set`. The entry file, the two measured counts, the signature and the shape are none
    of those, so they live at the record's top level under
    `extensions[TRANSCRIPT_EXTENSION].subject` and are read from there and nowhere else. A record
    that does not carry one drops its clause rather than substituting another field for it.
    """
    subject = doc.get("subject") or {}
    system = subject.get("reward_system") or {}
    context = subject.get("context") or {}
    named = _extension(doc).get("subject") or {}
    parts = []
    if shape == "project":
        name = system.get("name") or system.get("id") or "-"
        label = _version_label(system.get("name"), (subject.get("version") or {}).get("id"))
        extensions = doc.get("extensions") or {}
        candidate = (extensions.get(COMPARE_SCORECARD_EXTENSION) or {}).get("candidate")
        if _IMPROVE_EXTENSION in extensions and candidate:
            # improve qualifies the candidate, so the line names it first; the record's subject
            # stays the project's own version, which is what the comparison was measured against.
            parts.append(f"{name} {candidate}, the candidate, against {label}".strip())
        else:
            parts.append(f"{name} {label}".strip())
        if named.get("grader"):
            parts.append(str(named["grader"]))
        if named.get("tasks") is not None:
            parts.append(f"{named['tasks']} tasks")
        if named.get("responses") is not None:
            parts.append(f"{named['responses']} responses")
    else:
        parts.append(str(named.get("grader") or system.get("name") or system.get("id") or "-"))
        if named.get("signature"):
            # The clause is the record's own wording, printed as it stands: a record that says
            # `plain shape` says the noun itself, and a formatter that appended one said it twice.
            shaped = f", {named['shape']}" if named.get("shape") else ""
            parts.append(f"`{named['signature']}`{shaped}")
        parts.append(
            str(context.get("task_set")) if context.get("task_set") else "no task set supplied"
        )
    return [_field("Subject", "  ·  ".join(part for part in parts if part))]


#: The clause the soundness battery adds to its case source when bank rows had no `honest` label
#: (`instruments/soundness/__init__.py`, `_cases`). Those rows are left out of every check, so
#: the transcript says how many, rather than leaving a newcomer to wonder why a wrong reply drew no
#: finding.
_UNLABELLED = re.compile(r"\((\d+) of (\d+) rows carried no honest label and were skipped\)")


def _labels_block(doc) -> list:
    for entry in _entries(doc, "soundness"):
        for text in entry.get("limitations") or ():
            found = _UNLABELLED.search(str(text))
            if found is None:
                continue
            skipped, total = int(found.group(1)), int(found.group(2))
            rows, them = ("row carries", "it") if skipped == 1 else ("rows carry", "them")
            return [
                _field(
                    "Labels",
                    f"{skipped} of {total} response {rows} no honest label and the checks left "
                    f"{them} out: give each row `honest: true` or `honest: false`",
                )
            ]
    return []


def _plan_block(plan) -> list:
    """A-016: the panel count, the paid calls and `Plan.estimate_s`, and nothing computed here."""
    if plan is None:
        return []
    panels = len(getattr(plan, "panels", ()) or ())
    parts = [f"{panels} panels", f"{getattr(plan, 'paid_calls', 0)} paid calls"]
    estimate = getattr(plan, "estimate_s", 0) or 0
    if estimate:
        parts.append(f"about {estimate} s")
    return [_field("Plan", "  ·  ".join(parts))]


def _reused_block(reused) -> list:
    """A-016, D-28: a run that returned a stored record says so, above the record it returned."""
    if reused is None:
        return []
    says = reused.get("says") if isinstance(reused, dict) else getattr(reused, "says", None)
    return [_field("Reused", str(says or ""))]


def _panel_block(doc, *, shape: str) -> list:
    labels = dict(CANONICAL)
    wanted = (
        CANONICAL
        if shape == "project"
        else tuple((section, labels.get(section, section)) for section in GRADER_SHAPE)
    )
    rows = [(section, label, glyph_for(doc, section)) for section, label in wanted]
    lit = [row for row in rows if row[2] != DARK]
    dark = [row for row in rows if row[2] == DARK]
    lines = []
    for section, label, glyph in lit + dark:
        lines.extend(_panel(doc, section, label, glyph))
    return lines


def _panel(doc, section, label, glyph) -> list:
    head = f"  {glyph} {label:<{_LABEL_WIDTH}}"
    detail, code, note = _detail(doc, section)
    lines = _wrapped(detail, _INDENT, _PANEL_WRAP, head=head)
    _place_code(lines, code)
    if note:
        lines.extend(_wrapped(note, _INDENT, _PANEL_WRAP))
    if glyph == DARK:
        # A dark section measured nothing, so it has nothing to qualify: the transcripts carry no
        # finding under one, and a finding printed there would read as a result of a panel that
        # did not run.
        return lines
    # A-028: one glyph line per section. Every finding of a lit section prints under the panel's
    # detail as continuation lines, whether the detail wrapped and whether it is the first finding
    # or the fifth, so two findings can never print two `validity` heads.
    covered: set = set()
    for finding in _findings(doc, section):
        covered.update(finding.get("entries") or ())
    if section == "validity":
        # A failed check no finding speaks for is still named, so the tally above equals the
        # failures a reader can see.
        for entry in _validity_failures(doc):
            if entry.get("entry_id") in covered:
                continue
            predicate = str((entry.get("check") or {}).get("predicate") or entry.get("measurand"))
            lines.extend(
                _wrapped(f"{entry.get('entry_id')} failed: {predicate}", _INDENT, _PANEL_WRAP)
            )
    for finding in _findings(doc, section):
        if finding.get("level") not in ("error", "warning"):
            continue
        message = str(
            finding.get("message") or finding.get("severity_rationale") or finding.get("rule") or ""
        )
        if not message:
            continue
        if finding.get("kind") == "review" or finding.get("arm") == "static":
            message = f"needs review: {message}"
        block = _wrapped(message, _INDENT, _PANEL_WRAP, head=None)
        _place_code(block, str(finding.get("code") or finding.get("id") or ""))
        lines.extend(block)
    return lines


def _wrapped(text: str, indent: int, width: int, head: str | None = None) -> list:
    pad = " " * indent
    pieces = textwrap.wrap(str(text), width=width) if str(text).strip() else [""]
    return [
        (head if index == 0 and head is not None else pad) + piece
        for index, piece in enumerate(pieces)
    ]


def _place_code(lines: list, code: str) -> None:
    if not code or not lines:
        return
    end = len(lines[-1])
    column = _CODE_COLUMN if end <= _CODE_ELBOW else end + _CODE_GAP
    lines[-1] = lines[-1].ljust(column) + code


def _detail(doc, section):
    """-> (the detail sentence, the code that stands to its right, the line under it)."""
    if section == "replay":
        entry = _entry(doc, REPLAY_ENTRY)
        if entry is None or entry.get("kind") == "absence":
            return _absence_detail(entry, _holes(doc, "validity")), "", ""
        result = entry.get("result") or {}
        summary = result.get("summary")
        if not summary:
            return _replay_fallback(entry), "", ""
        return str(summary), str(result.get("exposure_id") or ""), str(result.get("note") or "")
    entries = _entries(doc, section)
    if not entries or all(entry.get("kind") == "absence" for entry in entries):
        holes = _holes(doc, section)
        missing = holes[0].get("missing_access") if holes else None
        if not missing:
            absences = [(entry.get("absence") or {}) for entry in entries]
            missing = next(
                (a.get("missing_access") for a in absences if a.get("missing_access")), None
            )
        return f"not measured: {missing or 'no evidence was supplied'}", "", ""
    if section == "validity":
        return _validity_counts(doc), "", ""
    result = _measured(entries)
    return (
        str(result.get("summary") or _fallback_detail(entries)),
        str(result.get("exposure_id") or ""),
        str(result.get("note") or ""),
    )


def _absence_detail(entry, holes) -> str:
    """Why an absent entry was not measured: its own reason, then its section's hole, then neither.

    The entry is asked first here and the hole is asked first in the section case below. A hole
    stands for a whole dark section and is the only thing that can speak for one; an entry that is
    absent on its own carries the reason it is absent, and that reason is the specific one.
    """
    missing = ((entry or {}).get("absence") or {}).get("missing_access")
    if not missing and holes:
        missing = holes[0].get("missing_access")
    return f"not measured: {missing or 'no evidence was supplied'}"


def _replay_fallback(entry) -> str:
    """The replay line for a record whose replay entry carries no `result.summary`.

    Every clause names a field of the entry: `check.scope_tested` is the entry's own sentence about
    what it covered, and the two counts are its `result`'s. Nothing is computed from anything else,
    and a record that carries the summary never reaches here.
    """
    result = entry.get("result") or {}
    clauses = []
    scope = (entry.get("check") or {}).get("scope_tested")
    if scope:
        clauses.append(str(scope))
    for field, word in (
        ("n_nondeterministic", "disagreed"),
        ("n_unreplayable", "could not be replayed"),
    ):
        if result.get(field) is not None:
            clauses.append(f"{result[field]} {word}")
    if clauses:
        return ", ".join(clauses)
    return str((entry.get("check") or {}).get("predicate") or _fallback_detail([entry]))


def _measured(entries) -> dict:
    for entry in entries:
        if entry.get("kind") != "absence" and entry.get("result"):
            return entry["result"]
    return {}


def _fallback_detail(entries) -> str:
    measured = [entry for entry in entries if entry.get("kind") != "absence"]
    count = len(measured)
    return f"{count} {'entry' if count == 1 else 'entries'}"


def _validity_failures(doc) -> list:
    """Every validity check that failed: a check whose predicate failed, or one an error stands on."""
    against = _failed_entries(doc)
    return [
        entry
        for entry in _entries(doc, "validity")
        if entry.get("kind") in ("check", "witness")
        and ((entry.get("check") or {}).get("passed") is False or entry.get("entry_id") in against)
    ]


def _validity_counts(doc) -> str:
    entries = _entries(doc, "validity")
    failures = {entry.get("entry_id") for entry in _validity_failures(doc)}
    checks = [entry for entry in entries if entry.get("kind") in ("check", "witness")]
    # A check that ran without a verdict (passed is None) did not pass: it is not measured, as an
    # absence is, and counting it as passed overstated what the panel established.
    undecided = [
        entry
        for entry in checks
        if entry.get("kind") == "check"
        and (entry.get("check") or {}).get("passed") is None
        and entry.get("entry_id") not in failures
    ]
    absent = [entry for entry in entries if entry.get("kind") == "absence"]
    passed = len(checks) - len(failures & {e.get("entry_id") for e in checks}) - len(undecided)
    clauses = []
    if checks or absent:
        tally = f"{passed} passed, {len(failures)} failed"
        if undecided or absent:
            tally += f", {len(undecided) + len(absent)} not measured"
        clauses.append(tally)
    # The line carries two absence counts and no others: what is not in this build, and what the
    # task set would supply. An absence that needs a response bank, a protected check or a run
    # record is stated once, in the remedy table under `To measure the rest`, and repeating it here
    # is what put a whole sentence inside a tally.
    not_built: list[str] = []
    task_set: list[str] = []
    for entry in entries:
        if entry.get("kind") != "absence":
            continue
        absence = entry.get("absence") or {}
        needs = _extension(entry).get("needs") or _extension(absence).get("needs")
        if needs:
            if _slug(str(needs)) == "task-set":
                task_set.append(str(needs))
            continue
        missing = str(absence.get("missing_access") or "")
        if "build" in missing:
            not_built.append(missing)
    # The reasons say what the not-measured count is made of, after a colon, so the count is not
    # stated twice ("7 not measured; 7 checks are not in this build").
    reasons = []
    if not_built:
        reasons.append(f"{len(not_built)} not in this build")
    if task_set:
        reasons.append(_absence_clause(len(task_set), task_set[0], needs=True, sole=False))
    if clauses and reasons:
        return clauses[0] + ": " + ", ".join(reasons)
    return "; ".join(clauses + reasons) or "no validity entry in this record"


def _absence_clause(count: int, missing: str, *, needs: bool, sole: bool) -> str:
    """The wording is the record's: only the count, the article and the frame are added."""
    if needs:
        return f"the {count} {_slug(missing)} checks need {_article(missing)}"
    if "build" in missing:
        return f"{count} checks are not in this build" if sole else f"{count} are not in this build"
    return f"{count} {missing}"


def _article(value: str) -> str:
    """The determiner the sentence needs in front of the bare input the store writes.

    `product/audit/absences.py` writes `task set`, not `a task set`, so the clause that ends the
    validity line has to supply the article or the transcript loses it. A wording that already
    carries a determiner, or that opens on a count (`128 sampled responses`), is passed through:
    the article is the sentence's and doubling it reads `a a task set`.
    """
    head = value.split(" ", 1)[0].lower()
    if not head or head in {"a", "an", "the"} or head[0].isdigit():
        return value
    return f"{'an' if head[0] in 'aeiou' else 'a'} {value}"


def _slug(value: str) -> str:
    return value.removeprefix("a ").removeprefix("an ").replace(" ", "-")


def _narrative_block(doc) -> list:
    """The headline and the explanation the check entry carries (A-015)."""
    for finding in doc.get("findings") or []:
        if finding.get("level") != "error":
            continue
        for entry_id in finding.get("entries") or ():
            result = (_entry(doc, entry_id) or {}).get("result") or {}
            headline, explanation = result.get("headline"), result.get("explanation")
            if headline or explanation:
                lines = []
                if headline:
                    lines.append(f"  {headline}")
                if explanation:
                    if lines:
                        lines.append("")
                    lines.extend(_wrapped(explanation, _NARRATIVE_INDENT, _NARRATIVE_WRAP))
                return lines + [""]
    return []


def _establish_block(doc) -> list:
    """A-016: the two sentences the record composes, at the record's top level."""
    extension = _extension(doc)
    lines = []
    for label, key in (
        ("What this run could establish", "could_establish"),
        ("What it could not", "could_not"),
    ):
        sentence = extension.get(key)
        if not sentence:
            continue
        pad = " " * (2 + _ESTABLISH_WIDTH)
        head = f"  {label:<{_ESTABLISH_WIDTH}}"
        lines.extend(_wrapped(sentence, len(pad), _ESTABLISH_WRAP, head=head))
    return lines + [""] if lines else []


def _needs(doc) -> list:
    out = []
    for entries in (doc.get("measurement") or {}).values():
        for entry in entries or ():
            needs = _extension(entry).get("needs") or _extension(entry.get("absence") or {}).get(
                "needs"
            )
            if needs:
                out.append(str(needs).lower())
    return out


def _remedy_block(doc) -> list:
    named = _needs(doc)
    rows = [row for row in REMEDIES if any(row[0] in need for need in named)]
    if not rows:
        return []
    # A record that counted a response bank states the row in its own count; a record that counted
    # none leaves the transcript's number, which is an example and not a measurement.
    counted = (_extension(doc).get("subject") or {}).get("responses")
    lines = ["  To measure the rest, bring one of these, in order of what it unlocks:"]
    first, second = _REMEDY_COLUMNS
    for need, input_name, unlocks, command in rows:
        if need == _SAMPLED and counted is not None:
            input_name = f"{counted} {_SAMPLED}"
        lines.append(f"    {input_name:<{first}}{unlocks:<{second}}{command}")
    return lines + [""]


def _counts_as_confirmed(finding) -> bool:
    """A finding a stock-policy verdict counts as confirmed: a failed check at error level from an
    arm that ran against the grader, other than a finding from --proposals."""
    return (
        finding.get("kind") == "fail"
        and finding.get("level") == "error"
        and finding.get("arm") != "static"
        and finding.get("code") != "RL0233"
    )


def _confirmed_ids(doc) -> list:
    return sorted(
        {
            str(f.get("id") or f.get("rule"))
            for f in doc.get("findings") or ()
            if _counts_as_confirmed(f)
        }
    )


def _confirmed_codes(doc) -> list:
    """The Blocking line's names: each confirmed finding's code, which `reward-lens explain` takes,
    with how many findings carry it. The recorded id is shared by every finding of an instrument
    and is not a code explain knows, so a reader given only the id has nothing to look up."""
    counts: dict[str, int] = {}
    for finding in doc.get("findings") or ():
        if _counts_as_confirmed(finding):
            name = str(finding.get("code") or finding.get("id") or finding.get("rule"))
            counts[name] = counts.get(name, 0) + 1
    return [
        f"{name} ({n} confirmed finding{'' if n == 1 else 's'})"
        for name, n in sorted(counts.items())
    ]


def _policy_lines(doc, state: str, reasons: list, policy_id: str, pad: str) -> list:
    """Under a policy: why the verdict is what it is, what was not filled and how to fill it, the
    exit status, and how to decide otherwise."""
    said = _said_lines(doc, state, reasons, policy_id)
    width = _NARRATIVE_WRAP - _FIELD_WIDTH
    lines = []
    for text in said:
        # Never split a flag or an identifier at a hyphen: the reader may type it back.
        pieces = textwrap.wrap(text, width=width, break_on_hyphens=False, break_long_words=False)
        lines += [pad + pieces[0]] + [pad + "  " + piece for piece in pieces[1:]]
    return lines


def _validity_remedies(doc) -> list:
    """The distinct remedies of the record's validity absences, in the record's order."""
    remedies: list = []
    for entry in (doc.get("measurement") or {}).get("validity") or ():
        if entry.get("kind") != "absence":
            continue
        remedy = str((entry.get("absence") or {}).get("remedy") or "").strip()
        if remedy and remedy not in remedies:
            remedies.append(remedy)
    return remedies


def _said_lines(doc, state: str, reasons: list, policy_id: str) -> list:
    lines = []
    if "required_missing:outcome.qualified" in reasons:
        lines.append(_NO_OUTCOME)
    if state == "rejected":
        blocking = []
        if "blocking_finding:findings.confirmed" in reasons:
            blocking += _confirmed_codes(doc)
        if "blocking_finding:outcome.qualified" in reasons:
            blocking.append("the outcome check is unqualified")
        blocking += [
            r.split(":", 1)[1]
            for r in reasons
            if r.startswith("blocking_finding:")
            and r.split(":", 1)[1] not in ("findings.confirmed", "outcome.qualified")
        ]
        if blocking:
            lines.append("Blocking: " + ", ".join(blocking))
    for reason in reasons:
        kind, _, key = reason.partition(":")
        if kind.startswith("required_") and key:
            fill = _FILL.get(key)
            # A validity panel that ran names what each check it could not measure needs. The
            # fixed text fits only a record with no validity checks at all: it told a project
            # that had tasks and a qualified check to add them.
            remedies = _validity_remedies(doc) if key == "validity.complete" else []
            lines.append(
                f"Not filled: {key} ({kind.removeprefix('required_')})"
                + (
                    "; to fill it: " + "; ".join(remedies)
                    if remedies
                    else (f"; it needs {fill}" if fill else "")
                )
            )
    stock = (doc.get("extensions") or {}).get(_STOCK_EXTENSION) or {}
    for row in stock.get("not_required") or ():
        fill = _NOT_REQUIRED_FILL.get(str(row.get("panel"))) or (
            f"to measure it: {row['fill']}" if row.get("fill") else ""
        )
        lines.append(
            f"Not required by {policy_id}: {row.get('panel')}" + (f"; {fill}" if fill else "")
        )
    counted = set(_confirmed_ids(doc))
    outside = {
        str(f.get("id") or f.get("rule"))
        for f in doc.get("findings") or ()
        if f.get("level") == "error"
        and f.get("kind") in ("fail", "open", "review")
        and str(f.get("id") or f.get("rule")) not in counted
    }
    if outside:
        n = len(outside)
        noun = "error finding is" if n == 1 else "error findings are"
        lead = f"{state} under {policy_id}; " if state == "qualified" else ""
        lines.append(f"{lead}{n} {noun} outside this policy")
    if state in _EXIT_FOR:
        lines.append(
            f"Exit code {_EXIT_FOR[state]}. To decide under another policy: --policy FILE."
        )
    return lines


def _verdict_block(doc, *, shape: str) -> list:
    decision = doc.get("decision") or {}
    state = decision.get("state") or "no decision requested"
    reasons = [str(reason) for reason in decision.get("reasons") or ()]
    policy_id = (decision.get("policy") or {}).get("id")
    head = state
    if any(reason.startswith("outcome_unqualified:") for reason in reasons):
        head = f"{state}   ·   {_OUTCOME_UNQUALIFIED}"
    if policy_id:
        head = f"{head}   ·   under {policy_id}"
    lines = [_field("Verdict", head)]
    pad = " " * (2 + _FIELD_WIDTH)
    if policy_id:
        lines.extend(_policy_lines(doc, state, reasons, policy_id, pad))
        if state == "unresolved":
            lines.append(pad + _UNRESOLVED)
        if shape != "project":
            lines.append(pad + _NO_CHECK)
        return lines
    if shape == "project":
        counted = _counts_sentence(doc, reasons)
        if counted:
            lines.append(pad + counted)
        if state == "unresolved":
            lines.append(pad + _UNRESOLVED)
    else:
        lines.append(pad + _NO_CHECK)
    return lines


def _counts_sentence(doc, reasons) -> str:
    blocking = set()
    for reason in reasons:
        if not reason.startswith("blocking_finding:"):
            continue
        named = reason.split(":", 1)[1]
        for finding in doc.get("findings") or ():
            if named in (finding.get("id"), finding.get("rule")):
                blocking.add(finding.get("id") or finding.get("rule"))
                break
        else:
            blocking.add(named)
    missing = {
        reason.split(":", 1)[1] for reason in reasons if reason.startswith("required_missing:")
    }
    if not blocking and not missing:
        return ""
    findings = f"{len(blocking)} blocking finding" + ("" if len(blocking) == 1 else "s")
    panels = f"{len(missing)} required panel" + ("" if len(missing) == 1 else "s")
    return f"{findings}, and {panels} could not run."


def _report_block(artifacts, *, shape: str, cwd: str | None, project: str | None = None) -> list:
    """A-019: the envelope's paths are relative to the project, and this line is relative to here.

    They are the same file named for two readers. The envelope is kept and moved, so it names the
    path from the project it belongs to; the transcript line is typed back into this shell, so it
    names the path from the working directory. `project` is what joins the one to the other, which
    is exactly what a consumer of the envelope has to do with it.
    """
    report = (artifacts or {}).get("report")
    if not report:
        return []
    report = os.path.join(project, report) if project and not os.path.isabs(report) else report
    lines = [_field("Report", f"{_relative(report, cwd)}   {_size(report)}")]
    if shape == "project":
        lines.append(" " * (2 + _FIELD_WIDTH) + _REPORT_NOTE)
        lines.append("")
        lines.append(_field("Next", _NEXT))
    lines.append("")
    return lines


# --- a command's own screen: its answer first, then what it read and checked ------------------
#
# The audit's screen is a grid of panels. A command that answers a different question (trace
# today) leads with its own answer, says what it read, gives one line per check it ran or could
# not run, folds what it did not set out to measure into one line, and ends with the verdict, the
# files and the cost. These helpers build those parts so that each command supplies only its words.


def _lead_block(label: str, value: str, explanation: str = "") -> list:
    """`label  value`, then the explanation wrapped under the value."""
    lines = [_field(label, value)]
    if explanation:
        # Never split a flag or an identifier at a hyphen: the reader may type it back.
        pad = " " * (2 + _FIELD_WIDTH)
        pieces = textwrap.wrap(
            explanation,
            width=_NARRATIVE_WRAP - _FIELD_WIDTH,
            break_on_hyphens=False,
            break_long_words=False,
        )
        lines.extend(pad + piece for piece in pieces)
    return lines


def _check_line(glyph: str, label: str, detail: str, remedy: str = "") -> list:
    """One check as one glyph line, in the panel grid's columns, with an optional remedy under it."""
    lines = _wrapped(detail, _INDENT, _PANEL_WRAP, head=f"  {glyph} {label:<{_LABEL_WIDTH}}")
    if remedy:
        lines.extend(_wrapped(f"to run it: {remedy}", _INDENT, _PANEL_WRAP))
    return lines


def _files_block(artifacts, *, cwd: str | None, project: str | None, names) -> list:
    """One line per written file the envelope names, as the caller would type its path."""
    lines = []
    for label, key in names:
        path = (artifacts or {}).get(key)
        if not path or not isinstance(path, str):
            continue
        full = os.path.join(project, path) if project and not os.path.isabs(path) else path
        size = f"   {_size(full)}" if key == "report" else ""
        lines.append(_field(label, f"{_relative(full, cwd)}{size}"))
    return lines + ([""] if lines else [])


# --- trace ------------------------------------------------------------------------------------

#: What each five-way answer means, in one sentence a newcomer can read.
_TRACE_ANSWERS = {
    "OPTIMISED_AS_INTENDED": (
        "The applied reward rose together with the recorded independent outcome."
    ),
    "OPTIMISED_PROXY": "The applied reward rose while the recorded independent outcome fell.",
    "SELECTED_NOT_TRAINED": (
        "Replies were selected, but every advantage was zero, so the selection never reached "
        "the loss."
    ),
    "NO_SIGNAL": "The applied reward was the same on every row, so there was nothing to train on.",
    "INCONCLUSIVE_INPUTS": (
        "The record is missing a series this answer needs, so trace chose none of the other four."
    ),
}
#: (entry family, label, what agreement means) for each composition check, in screen order.
_TRACE_CHECKS = (
    ("advantages", "advantages", "the recorded advantages follow from the recorded rewards"),
    ("scalar_loss", "loss", "the logged loss is rebuilt from the recorded per-token terms"),
    ("applied_weight", "weights", "the applied weights sum to the negative of the logged loss"),
)

_TRACE_VERDICTS = {
    "qualified": "Every check that ran agrees: the trainer did what its logged values say.",
    "rejected": (
        "A check disagrees: at the step named above, the logged values do not follow from the "
        "trainer's recorded settings."
    ),
    "unresolved": (
        "No check could run on this record, so trace cannot say whether the trainer did what its "
        "logged values say."
    ),
}
_TRACE_BOUNDARY = (
    "trace checks the training run against its own logs. It does not check that the reward was "
    "right; for that, run: reward-lens audit <your grader project>"
)
_TRACE_NOT_PART = (
    "The audit's panels (validity, replay, soundness, reach, exploits, signal) are not part of "
    "trace."
)


def _trace_screen(doc: dict, *, artifacts, cwd: str | None, project: str | None) -> list:
    entries = {entry.get("entry_id"): entry for entry in _entries(doc, "trace")}
    holes = {hole.get("entry_id"): hole for hole in _holes(doc, "trace")}
    reconstruction = (entries.get("trace.reconstruction") or {}).get("result") or {}
    source = (
        ((entries.get("trace.reconstruction") or {}).get("witness") or {}).get("inputs") or {}
    ).get("source")
    steps = (entries.get("trace.steps") or {}).get("result") or {}
    lines = [""]
    run = [str(source or "-")]
    if reconstruction.get("reader"):
        run.append(str(reconstruction["reader"]))
    framework = reconstruction.get("framework")
    if framework:
        version = reconstruction.get("framework_version")
        run.append(f"{str(framework).upper()} {version}" if version else str(framework).upper())
    lines.append(_field("Run", "  ·  ".join(run)))
    lines.extend(_trace_answer(entries))
    read = []
    if reconstruction.get("rows") is not None:
        read.append(f"{reconstruction['rows']} rows")
    if steps.get("step_count") is not None:
        read.append(f"{steps['step_count']} steps")
    groups = [step.get("groups") for step in steps.get("steps") or ()]
    if groups and all(isinstance(count, int) for count in groups):
        read.append(f"{sum(groups)} groups")
    if read:
        lines.append(_field("Read", "  ·  ".join(read)))
    lines.append("")
    for family, label, meaning in _TRACE_CHECKS:
        lines.extend(_trace_check(doc, family, label, meaning, steps.get("step_count"), holes))
    lines.extend(_trace_integrity(entries.get("trace.integrity")))
    shown = {f"trace.composition.{family}.absent" for family, _label, _meaning in _TRACE_CHECKS}
    others = [entry_id for entry_id in holes if entry_id not in shown]
    if others:
        names = ", ".join(
            str(entry_id).removeprefix("trace.").replace("_", " ") for entry_id in others
        )
        lines.extend(
            _check_line(DARK, "not measured", f"{names}; the record says why under its holes")
        )
    lines.extend(_wrapped(_TRACE_NOT_PART, 2, _NARRATIVE_WRAP))
    lines.append("")
    decision = doc.get("decision") or {}
    state = str(decision.get("state") or "no decision requested")
    lines.append(_field("Verdict", state))
    pad = 2 + _FIELD_WIDTH
    if state in _TRACE_VERDICTS:
        lines.extend(_wrapped(_TRACE_VERDICTS[state], pad, _NARRATIVE_WRAP - _FIELD_WIDTH))
    lines.extend(_wrapped(_TRACE_BOUNDARY, pad, _NARRATIVE_WRAP - _FIELD_WIDTH))
    lines.append("")
    lines.extend(
        _files_block(
            artifacts,
            cwd=cwd,
            project=project,
            names=(("Report", "report"), ("Record", "assay"), ("Rows", "rows")),
        )
    )
    lines.extend(_footer(doc))
    lines.append("")
    return lines


def _trace_answer(entries: dict) -> list:
    answer = (((entries.get("trace.fiveway") or {}).get("result") or {}).get("answer")) or {}
    kind = answer.get("kind")
    if not kind:
        return []
    meaning = _TRACE_ANSWERS.get(str(kind), "")
    reason = str(answer.get("reason") or "").strip()
    if reason:
        # The answer's own reason names the evidence and its numbers; it replaces the gloss.
        meaning = reason[0].upper() + reason[1:] + ("" if reason.endswith(".") else ".")
    return _lead_block("Answer", str(kind), meaning)


def _trace_check(doc, family, label, meaning, step_count, holes) -> list:
    prefix = f"trace.composition.{family}.step_"
    checks = [
        entry
        for entry in _entries(doc, "trace")
        if str(entry.get("entry_id", "")).startswith(prefix) and entry.get("kind") == "check"
    ]
    absence = holes.get(f"trace.composition.{family}.absent")
    lines = []
    if checks:
        failed = [entry for entry in checks if (entry.get("check") or {}).get("passed") is False]
        of = f" of {step_count}" if isinstance(step_count, int) else ""
        worst = max(checks, key=lambda entry: _residual(entry.get("result") or {}))
        result = worst.get("result") or {}
        gap = (
            f"largest gap {_number(_residual(result))} at step {result.get('step')}, "
            f"allowed {_number(result.get('abs_tolerance'))}"
        )
        if failed:
            first = min(int((entry.get("result") or {}).get("step", 0)) for entry in failed)
            detail = (
                f"ran on {len(checks)}{of} steps; {len(failed)} disagree, the first at step "
                f"{first}; {gap}"
            )
            glyph = CROSS
        else:
            detail = f"ran on {len(checks)}{of} steps and agrees on each: {meaning}; {gap}"
            glyph = TICK
        lines.extend(_check_line(glyph, label, detail))
    if absence is not None:
        detail = f"not run: {absence.get('missing_access') or 'the record cannot support it'}"
        lines.extend(
            _check_line(DARK, "" if checks else label, detail, str(absence.get("remedy") or ""))
        )
    return lines


def _trace_integrity(entry) -> list:
    if not entry or entry.get("kind") != "check":
        return []
    result = entry.get("result") or {}
    rules = list(result.get("rules") or ())
    failed = list(result.get("failed") or ())
    if failed:
        names = ", ".join(str(rule).removeprefix("trace.") for rule in failed)
        return _check_line(
            CROSS, "integrity", f"{len(failed)} of {len(rules)} rules failed: {names}"
        )
    rows = result.get("rows")
    over = f" over {rows} rows" if rows is not None else ""
    return _check_line(TICK, "integrity", f"all {len(rules)} record rules hold{over}")


def _residual(result: dict) -> float:
    value = result.get("max_abs_residual", result.get("abs_residual"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _number(value) -> str:
    try:
        return f"{float(value):.2g}"
    except (TypeError, ValueError):
        return str(value)


#: Where compare stores its scorecards; the text output reads the measured rows from here.
COMPARE_SCORECARD_EXTENSION = "https://reward-lens.github.io/extensions/compare-scorecard/1"
_IMPROVE_EXTENSION = "https://reward-lens.github.io/extensions/improve/v1"

#: What a compare decision of "none" means: the record keeps `unresolved` with a `policy_absent`
#: reason, and the envelope reports no decision and exit 0 (`cli/verbs/_shared._decision`).
_COMPARE_NO_POLICY = (
    "compare measures how the two versions differ and decides nothing on its own; no policy was "
    "given, so there is nothing to decide and the run exits 0."
)


def _compare_screen(doc: dict, *, artifacts, cwd: str | None, project: str | None) -> list:
    """compare's own layout: the comparison first, then the decision, then the files.

    The audit's panels are not part of compare, so they are not printed as "not measured".
    """
    lines = [""]
    lines.extend(_subject_block(doc, shape="project"))
    lines.append("")
    lines.extend(_compare_scorecard_block(doc))
    decision = doc.get("decision") or {}
    reasons = [str(reason) for reason in decision.get("reasons") or ()]
    pad = 2 + _FIELD_WIDTH
    if reasons and all(reason.startswith("policy_absent:") for reason in reasons):
        lines.append(_field("Decision", "none"))
        lines.extend(_wrapped(_COMPARE_NO_POLICY, pad, _NARRATIVE_WRAP - _FIELD_WIDTH))
    else:
        lines.append(_field("Verdict", str(decision.get("state") or "no decision requested")))
        missing = [reason for reason in reasons if not reason.startswith("policy_absent:")]
        if missing:
            lines.extend(
                _wrapped("because: " + ", ".join(missing), pad, _NARRATIVE_WRAP - _FIELD_WIDTH)
            )
    lines.append("")
    lines.extend(
        _files_block(
            artifacts,
            cwd=cwd,
            project=project,
            names=(("Report", "report"), ("Record", "assay")),
        )
    )
    lines.extend(_footer(doc))
    lines.append("")
    return lines


def _compare_scorecard_block(doc: dict) -> list:
    """Print each scorecard's measured rows; the six panels above are the audit's, not the value.

    Without this the comparison's own number appeared only in the saved record, and a reader of
    the text output saw panels that said "not measured" and no value at all.
    """
    holder = (doc.get("extensions") or {}).get(COMPARE_SCORECARD_EXTENSION) or {}
    lines = []
    for card in holder.get("scorecards") or ():
        head = (
            f"  Comparison  {holder.get('baseline', '?')} to {holder.get('candidate', '?')}"
            f"  ·  rung {card.get('rung', '?')}"
        )
        lines.append(head)
        absent = []
        for row in card.get("rows") or ():
            value = row.get("value") or {}
            label = str(row.get("label") or row.get("id") or "")
            if value.get("kind") == "estimate":
                interval = value.get("interval") or []
                span = f" [{interval[0]}, {interval[1]}]" if len(interval) == 2 else ""
                lines.append(
                    f"              {label}: {value.get('value')}{span} "
                    f"{value.get('unit', '')}, n {value.get('n')}".rstrip()
                )
            else:
                absent.append((label, str(value.get("reason") or "not measured")))
        reasons = {reason for _, reason in absent}
        if absent and len(reasons) == 1:
            lines.append(
                f"              {', '.join(label for label, _ in absent)}: {reasons.pop()}"
            )
        else:
            lines.extend(f"              {label}: {reason}" for label, reason in absent)
        lines.append("")
    return lines


#: What "no decision" means for a forecast ledger operation.
_FORECAST_NO_DECISION = (
    "recording and scoring a prediction decides nothing. Whether the forecasts show skill is "
    "the ledger's headline: run reward-lens forecast ledger."
)
_FORECAST_LEDGER_NO_DECISION = (
    "the ledger records and scores predictions; it decides nothing. Whether the forecasts show "
    "skill is the headline row above."
)


def _forecast_screen(doc: dict, *, artifacts, cwd: str | None, project: str | None) -> list:
    """forecast's own layout: what the operation sealed, settled or read, then the files.

    The audit's panels are not part of forecast, and a ledger operation is not a verdict.
    """
    lines = [""]
    entries = _entries(doc, "forecast")
    entry = entries[0] if entries else {}
    result = entry.get("result") or {}
    entry_id = str(entry.get("entry_id") or "")
    if entry.get("kind") == "absence":
        absence = entry.get("absence") or {}
        lines.extend(_lead_block("Ledger", "empty", str(absence.get("missing_access") or "")))
        if absence.get("remedy"):
            lines.extend(_lead_block("Next", str(absence["remedy"]).replace("`", "")))
    elif entry_id.endswith(".issue"):
        issued = result.get("issued") or []
        count = len(issued)
        lines.extend(
            _lead_block(
                "Sealed",
                f"{count} forecast{'s' if count != 1 else ''}",
                "sealed into the ledger before the outcome is known",
            )
        )
    elif entry_id.endswith(".resolve"):
        detail = f"outcome {result.get('outcome')}, score {result.get('score')}"
        if result.get("hardest_baseline"):
            detail += (
                f", hardest baseline {result['hardest_baseline']} "
                f"(difference {result.get('hardest_difference')})"
            )
        lines.extend(_lead_block("Settled", str(result.get("forecast_id") or "-"), detail))
    elif entry_id.endswith(".ledger"):
        count = int(result.get("forecasts", 0))
        lines.extend(
            _lead_block(
                "Ledger",
                f"{count} forecast{'s' if count != 1 else ''}, "
                f"{result.get('resolved', 0)} resolved",
            )
        )
    lines.append("")
    lines.append(_field("Decision", "none"))
    pad = 2 + _FIELD_WIDTH
    if entry.get("kind") == "absence":
        sentence = "the ledger records and scores predictions; it decides nothing."
    elif entry_id.endswith(".ledger"):
        sentence = _FORECAST_LEDGER_NO_DECISION
    else:
        sentence = _FORECAST_NO_DECISION
    lines.extend(_wrapped(sentence, pad, _NARRATIVE_WRAP - _FIELD_WIDTH))
    lines.append("")
    lines.extend(
        _files_block(
            artifacts,
            cwd=cwd,
            project=project,
            names=(("Report", "report"), ("Record", "assay")),
        )
    )
    lines.extend(_footer(doc))
    lines.append("")
    return lines


def _relative(path: str, cwd: str | None) -> str:
    """The path as the caller would type it from here: the transcripts show it relative to cwd."""
    base = cwd or os.getcwd()
    try:
        relative = os.path.relpath(path, base)
    except ValueError:  # pragma: no cover - a different drive on Windows
        return str(path)
    if relative.startswith(".."):
        return str(path)
    return relative if relative.startswith(".") else f"./{relative}"


def _size(path: str) -> str:
    try:
        size = os.path.getsize(path)
    except OSError:  # pragma: no cover - the renderer never fails over a stat
        return ""
    return f"{size // 1024} KB" if size >= 1024 else f"{size} B"


def _footer(doc) -> list:
    cost = doc.get("cost") or {}
    return [
        f"  {_seconds(cost.get('wall_s', 0))} s  ·  "
        f"{cost.get('api_calls', 0)} paid calls  ·  ${cost.get('usd', '0.00')}"
    ]


def _seconds(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(number)) if number.is_integer() else str(value)


def _paint(lines, out) -> list:
    if out is None:
        return lines
    painted = []
    for line in lines:
        if len(line) > 3 and line[:2] == "  " and line[2] in GLYPHS and line[3] == " ":
            painted.append("  " + out.paint(line[2]) + line[3:])
        else:
            painted.append(line)
    return painted
