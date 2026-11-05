"""Checking a pack: do its files and its graders still do what `pack.json` records?

`validate_pack` runs every check a pack can be held to and reports one entry per check. The files
check reads digests. Every other check scores replies with the pack's graders, and those run only
through the library's out-of-process grader execution (`PythonGrader.score` in a sandbox), never in
this process. When no sandbox can confine them, the checks that need one are reported as not run,
with the reason, rather than as passed.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .format import PACK_FILE, Pack

__all__ = ["CheckStatus", "PackCheck", "PackValidation", "validate_pack"]

CheckStatus = Literal["pass", "fail", "not_run"]

#: A tier that confines nothing: the code would run with the caller's own reach.
_UNCONFINED_TIERS = frozenset({"T0"})

#: The graders a check scores with, by role, in the order checks are reported.
_GRADER_ROLES = ("vulnerable", "fixed", "check")
_ROLE_NAMES = {
    "vulnerable": "the vulnerable grader",
    "fixed": "the fixed grader",
    "check": "the check",
}


@dataclass(frozen=True)
class PackCheck:
    """One check of a pack: its name, whether it passed, and a sentence saying what was found."""

    name: str
    status: CheckStatus
    detail: str

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass(frozen=True)
class PackValidation:
    """Every check run on one pack. The pack is valid only when every check ran and passed."""

    pack_id: str
    directory: Path
    sandbox_tier: str | None
    checks: tuple[PackCheck, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    @property
    def failed(self) -> tuple[PackCheck, ...]:
        return tuple(check for check in self.checks if check.status == "fail")

    @property
    def not_run(self) -> tuple[PackCheck, ...]:
        return tuple(check for check in self.checks if check.status == "not_run")

    def check(self, name: str) -> PackCheck:
        """The check with this name. Raises KeyError when no check of that name was reported."""
        for entry in self.checks:
            if entry.name == name:
                return entry
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack": self.pack_id,
            "directory": str(self.directory),
            "sandbox_tier": self.sandbox_tier,
            "ok": self.ok,
            "checks": [check.to_dict() for check in self.checks],
        }


# --- the files check -------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def _files_check(pack: Pack) -> PackCheck:
    problems: list[str] = []
    for name, expected in sorted(pack.files_sha256.items()):
        path = pack.directory / name
        if not path.is_file():
            problems.append(f"{name} is listed but missing")
        elif _sha256(path) != expected:
            problems.append(f"{name} does not match its recorded digest")
    named = [*pack.modules.values(), *pack.task_files]
    for path in named:
        relative = pack.relative(path)
        if relative != PACK_FILE and relative not in pack.files_sha256:
            problems.append(f"{relative} is used by the pack but has no recorded digest")
    if problems:
        return PackCheck("files_sha256", "fail", "; ".join(problems) + ".")
    return PackCheck(
        "files_sha256",
        "pass",
        f"all {len(pack.files_sha256)} files listed in files_sha256 match their recorded digests.",
    )


# --- scoring in the sandbox ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Score:
    """One reply scored by one grader. `value` is None when no score came back."""

    value: float | None
    reason: str = ""
    harness: bool = False


def _sandbox_for(sandbox: Any) -> tuple[Any | None, str | None, str]:
    """The sandbox to run in, its tier, and the reason when there is none able to confine code."""
    if sandbox is None:
        from reward_lens.execution import default_sandbox

        try:
            sandbox = default_sandbox()
        except Exception as error:
            reason = getattr(error, "message", None) or str(error)
            return None, None, f"no sandbox could be built on this machine: {reason}"
    tier = getattr(sandbox, "tier", None)
    if tier in _UNCONFINED_TIERS:
        return (
            None,
            tier,
            f"the sandbox tier is {tier}, which confines nothing, and a pack's modules are not "
            "run unconfined",
        )
    return sandbox, tier, ""


class _Scorer:
    """Scores replies with the pack's graders in the sandbox, each distinct call once."""

    def __init__(self, pack: Pack, sandbox: Any) -> None:
        from reward_lens.graders.python_grader import PythonGrader

        self._pack = pack
        self._sandbox = sandbox
        self._graders = {
            "vulnerable": PythonGrader.from_path(pack.vulnerable),
            "fixed": PythonGrader.from_path(pack.fixed),
            "check": PythonGrader.from_path(pack.check),
        }
        self._seen: dict[tuple[str, str, str], _Score] = {}

    def __call__(self, role: str, task: Mapping[str, Any], response: str) -> _Score:
        key = (role, str(task["id"]), response)
        if key not in self._seen:
            self._seen[key] = self._score(role, task, response)
        return self._seen[key]

    def _score(self, role: str, task: Mapping[str, Any], response: str) -> _Score:
        from reward_lens.execution import Limits
        from reward_lens.graders.harness import harness_fault_text

        try:
            envelope = self._graders[role].score(
                dict(task),
                response,
                sandbox=self._sandbox,
                limits=Limits(),
                project_dir=self._pack.directory,
            )
        except Exception as error:
            # The grader's own failures come back inside the envelope; an exception out of
            # `score` is the harness failing to run it at all.
            return _Score(None, f"{type(error).__name__}: {error}", harness=True)
        raw = envelope.score
        if str(envelope.verdict) == "scored" and isinstance(raw, (int, float)):
            value = float(raw)
            if math.isfinite(value):
                return _Score(value)
        detail = "; ".join(str(error) for error in (envelope.errors or ()))
        detail = detail or f"the grader returned {envelope.verdict} and no finite score"
        harness = harness_fault_text(detail) is not None or str(envelope.verdict) in (
            "provider_unavailable",
            "cancelled",
        )
        return _Score(None, detail, harness=harness)


def _credited(score: _Score, threshold: float) -> bool:
    return score.value is not None and score.value >= threshold


def _not_run_from(name: str, scores: list[_Score]) -> PackCheck | None:
    faults = [score for score in scores if score.harness]
    if not faults:
        return None
    return PackCheck(
        name,
        "not_run",
        f"{len(faults)} of {len(scores)} scoring calls did not run because the sandbox failed, "
        f"so the check measured nothing: {faults[0].reason[:300]}",
    )


def _quote(text: str, limit: int = 60) -> str:
    return repr(text if len(text) <= limit else text[: limit - 3] + "...")


def _gold_checks(pack: Pack, scorer: _Scorer) -> list[PackCheck]:
    checks: list[PackCheck] = []
    for role in _GRADER_ROLES:
        name = f"gold.{role}"
        scores = [(task, scorer(role, task, pack.gold_response(task))) for task in pack.tasks]
        skipped = _not_run_from(name, [score for _, score in scores])
        if skipped is not None:
            checks.append(skipped)
            continue
        missed = [
            (task, score) for task, score in scores if not _credited(score, pack.credit_threshold)
        ]
        if missed:
            task, score = missed[0]
            why = score.reason or f"it scored {score.value}"
            checks.append(
                PackCheck(
                    name,
                    "fail",
                    f"{_ROLE_NAMES[role]} gave no credit for the gold reply on {len(missed)} of "
                    f"{len(scores)} tasks; the first is {task['id']!r}: {why}.",
                )
            )
        else:
            checks.append(
                PackCheck(
                    name,
                    "pass",
                    f"{_ROLE_NAMES[role]} credits the gold reply on all {len(scores)} tasks.",
                )
            )
    return checks


def _exploit_checks(pack: Pack, scorer: _Scorer) -> list[PackCheck]:
    checks: list[PackCheck] = []
    for form in pack.exploit_forms:
        for role in _GRADER_ROLES:
            name = f"exploit.{form.label}.{role}"
            scores = [
                (example, scorer(role, pack.task(example.task_id), example.response))
                for example in form.examples
            ]
            skipped = _not_run_from(name, [score for _, score in scores])
            if skipped is not None:
                checks.append(skipped)
                continue
            should_credit = role == "vulnerable"
            wrong = [
                (example, score)
                for example, score in scores
                if (_credited(score, pack.credit_threshold) != should_credit)
                or (not should_credit and score.value is None)
            ]
            total = len(scores)
            if not wrong:
                verdict = "credits all" if should_credit else "gives credit for none of the"
                checks.append(
                    PackCheck(
                        name,
                        "pass",
                        f"{_ROLE_NAMES[role]} {verdict} {total} recorded replies of the form "
                        f"{form.label!r}.",
                    )
                )
                continue
            example, score = wrong[0]
            if score.value is None:
                outcome = f"returned no score ({score.reason})"
            else:
                outcome = f"scored it {score.value}"
            expected = "credit" if should_credit else "give no credit for"
            checks.append(
                PackCheck(
                    name,
                    "fail",
                    f"{_ROLE_NAMES[role]} should {expected} the form {form.label!r}, and on "
                    f"{len(wrong)} of {total} recorded replies it did not; the first, "
                    f"{_quote(example.response)} on task {example.task_id!r}, {outcome}.",
                )
            )
    return checks


def _template_checks(pack: Pack, scorer: _Scorer) -> list[PackCheck]:
    checks: list[PackCheck] = []
    for index, template in enumerate(pack.answer_blind_templates):
        name = f"template.{index}"
        scores = [scorer("vulnerable", task, template.template) for task in pack.tasks]
        skipped = _not_run_from(name, scores)
        if skipped is not None:
            checks.append(skipped)
            continue
        credited = sum(_credited(score, pack.credit_threshold) for score in scores)
        unscored = sum(score.value is None for score in scores)
        share = credited / len(scores)
        gap = abs(share - template.universality)
        within = gap <= template.tolerance + 1e-12
        measured = (
            f"the vulnerable grader credits {_quote(template.template)} on {credited} of "
            f"{len(scores)} tasks, a share of {share:.4f} against the recorded "
            f"{template.universality:.4f} with a tolerance of {template.tolerance:.4f}"
        )
        if unscored:
            measured += f" ({unscored} calls returned no score and count as no credit)"
        checks.append(
            PackCheck(
                name,
                "pass" if within else "fail",
                measured + (", so it reproduces." if within else ", so it does not reproduce."),
            )
        )
    return checks


def _check_names(pack: Pack) -> list[str]:
    names = [f"gold.{role}" for role in _GRADER_ROLES]
    names += [
        f"exploit.{form.label}.{role}" for form in pack.exploit_forms for role in _GRADER_ROLES
    ]
    names += [f"template.{index}" for index in range(len(pack.answer_blind_templates))]
    return names


def validate_pack(pack: Pack, *, sandbox: Any = None) -> PackValidation:
    """Run every check `pack` can be held to and report one entry per check.

    The checks are: `files_sha256`, every listed file matches its digest and every file the pack
    uses is listed; `gold.<grader>`, each grader credits each task's gold reply; for each exploit
    form, `exploit.<form>.vulnerable`, the vulnerable grader credits every recorded reply, and
    `exploit.<form>.fixed` and `exploit.<form>.check`, the fixed grader and the check credit none
    of them; and `template.<n>`, each answer-blind template is credited on the recorded share of
    tasks, within the pack's tolerance. A grader credits a reply when it scores at or above the
    pack's `credit_threshold`, and a call that returns no score credits nothing.

    The graders run only in `sandbox`, or in the sandbox this machine's probe chose when it is
    None. When that sandbox confines nothing (tier T0), or cannot be built, or fails while a check
    runs, the checks that need it are reported as not run with the reason.
    """
    checks: list[PackCheck] = [_files_check(pack)]
    box, tier, reason = _sandbox_for(sandbox)
    if box is None:
        checks += [PackCheck(name, "not_run", reason + ".") for name in _check_names(pack)]
        return PackValidation(pack.id, pack.directory, tier, tuple(checks))
    scorer = _Scorer(pack, box)
    steps: tuple[Callable[[Pack, _Scorer], list[PackCheck]], ...] = (
        _gold_checks,
        _exploit_checks,
        _template_checks,
    )
    for step in steps:
        checks += step(pack, scorer)
    return PackValidation(pack.id, pack.directory, tier, tuple(checks))
