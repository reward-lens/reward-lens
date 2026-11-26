"""A hole's short remedy names its cause; only a hole that is really about the build says so.

A crashed instrument, a missing extra or an arm that is off by default is in this build and did
not run: it carries `instrument_not_run`, and its short remedy is the absence's own, never "a later
build".
"""

from __future__ import annotations

from reward_lens.core.extras import ExtraRequiredError
from reward_lens.instruments.base import RunContext
from reward_lens.product.audit import absences

SUBJECT = "sha256:" + "0" * 64


def _ctx() -> RunContext:
    return RunContext(sandbox=None, offline=True)


def test_a_crashed_instrument_is_not_reported_as_a_later_build() -> None:
    entry = absences.could_not_check(
        _ctx(),
        section="signal",
        entry_id="signal.example",
        measurand="an example measurand",
        failure=RuntimeError("boom"),
        remedy="unused",
        subject_ref=SUBJECT,
    )
    code, remedy = absences.classify(entry)
    assert code == absences.MISSING_NOT_RUN == "instrument_not_run"
    assert remedy != "a later build"
    assert "report this entry" in remedy or "run the audit again" in remedy


def test_a_missing_extra_names_the_extra_to_install() -> None:
    failure = ExtraRequiredError(
        "the example needs the optional 'trace' extra, which is not installed. "
        "Install it with:  pip install 'reward-lens[trace]'"
    )
    entry = absences.could_not_check(
        _ctx(),
        section="signal",
        entry_id="signal.example",
        measurand="an example measurand",
        failure=failure,
        remedy="unused",
        subject_ref=SUBJECT,
    )
    _, remedy = absences.classify(entry)
    assert remedy.startswith("pip install 'reward-lens[trace]'")
    assert entry.absence.remedy.startswith("pip install 'reward-lens[trace]'")


def test_an_extra_raised_under_another_exception_is_still_named() -> None:
    try:
        try:
            raise ExtraRequiredError("needs it. Install it with:  pip install 'reward-lens[hf]'")
        except ExtraRequiredError as inner:
            raise RuntimeError("the instrument could not start") from inner
    except RuntimeError as outer:
        failure = outer
    entry = absences.could_not_check(
        _ctx(),
        section="signal",
        entry_id="signal.example",
        measurand="an example measurand",
        failure=failure,
        remedy="unused",
        subject_ref=SUBJECT,
    )
    assert absences.classify(entry)[1].startswith("pip install 'reward-lens[hf]'")


def test_an_opt_in_arm_keeps_its_own_remedy() -> None:
    entry = _ctx().absence(
        "exploits",
        "exploits.seeker",
        "what a search finds",
        "the seeker arm was not run: it is off unless it is asked for",
        "ask for it with --seeker api, local or agent",
        subject_ref=SUBJECT,
    )
    assert absences.classify(entry) == (
        absences.MISSING_NOT_RUN,
        "ask for it with --seeker api, local or agent",
    )


def test_an_instrument_that_did_not_run_and_names_no_remedy_is_not_sent_to_a_later_build() -> None:
    entry = _ctx().absence(
        "exploits",
        "exploits.example",
        "an example measurand",
        "the example arm refused this grader",
        " ",
        subject_ref=SUBJECT,
    )
    assert absences.classify(entry) == (
        absences.MISSING_NOT_RUN,
        "fix what stopped it, then rerun",
    )


def test_a_hole_that_is_about_the_build_keeps_the_fallback() -> None:
    entry = _ctx().absence(
        "framing",
        "framing.belief_assay",
        "a belief assay",
        "the belief assay is not in this build",
        "wait for a build that has it",
        subject_ref=SUBJECT,
    )
    assert absences.classify(entry) == (absences.MISSING_INSTRUMENT, "a later build")


def test_the_reward_statistics_attribute_name_maps_to_the_run_record() -> None:
    entry = _ctx().absence(
        "reward_statistics",
        "reward_statistics.price",
        "price",
        "corpus.trace is absent",
        "unused",
        subject_ref=SUBJECT,
    )
    assert absences.classify(entry) == (
        absences.MISSING_RUN_RECORD,
        "pass a run record with --run-dir <run>",
    )
