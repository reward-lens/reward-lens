"""The composition checks of a trace, per step, as `contracts.Entry` objects.

A native record carries what the trainer did with each row: the advantage it applied, and for the
steps the tap recorded loss telemetry on, the scalar loss and every signed applied weight. Three
checks replay that from the record and compare, never tune: the advantage replay, the scalar-loss
reconstruction and the applied-weight identity, all from `reward_lens.instruments.composition`.
Each step a check can run on becomes one check entry holding both numbers, the residual and the
tolerance the comparison used. A step a check cannot run on is not a disagreement and not a
missing instrument: it is an absence that names what the record lacks and for which steps.

The instruments import this package, so they are imported here at call time.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from reward_lens import contracts

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .record import TraceRecord

__all__ = ["CHECK_PREFIX", "composition_entries", "steps_text"]

#: Every entry this module writes has an id under this prefix.
CHECK_PREFIX = "trace.composition"

#: 2.0.0: a record that declares no advantage precision no longer fails the advantage replay on
#: gaps inside float32 rounding (those rows are undecided), and an importance ratio that does not
#: match its log probabilities is a disagreement, compared at 8 units of the declared precision's
#: rounding instead of 64.
_VERSION = "2.0.0"

#: The relative tolerance every composition comparison uses; the absolute one is per check.
_RELATIVE = 1e-9

#: The checks, by id suffix: what each measures and what an absence of it leaves unsupported.
_CHECKS: dict[str, tuple[str, str]] = {
    "advantages": (
        "whether the advantages the trainer recorded are the ones its recorded estimator gives "
        "from the recorded rewards of each declared group",
        "advantage_replay",
    ),
    "scalar_loss": (
        "whether the scalar loss the trainer recorded is the one its declared loss gives from the "
        "recorded per-token telemetry",
        "scalar_loss_reconstruction",
    ),
    "applied_weight": (
        "whether the signed applied weights the trainer recorded sum to the negative of the "
        "scalar loss it recorded for the step",
        "applied_weight_identity",
    ),
}

_REMEDY = {
    "advantages": (
        "record each group's estimator and a finite applied reward for every row at the trainer, "
        "for example with the TRL tap, then run the same command again"
    ),
    "scalar_loss": (
        "record the step's scalar-loss telemetry at the trainer (the TRL tap does on every step "
        "it is asked to), then run the same command again"
    ),
    "applied_weight": (
        "record every signed applied weight and the scalar loss for the step at the trainer (the "
        "TRL tap does on every step it records loss telemetry for), then run the same command again"
    ),
}

_INSTRUMENT_ERRORS = (ArithmeticError, KeyError, LookupError, TypeError, ValueError)


def steps_text(steps: Iterable[int]) -> str:
    """`steps 0 to 2, 5`, or `step 4`: a set of step indices as a reader would write it."""
    ordered = sorted(set(int(step) for step in steps))
    if not ordered:
        return "no steps"
    spans: list[list[int]] = []
    for step in ordered:
        if spans and step == spans[-1][1] + 1:
            spans[-1][1] = step
        else:
            spans.append([step, step])
    words = [str(a) if a == b else (f"{a}, {b}" if b == a + 1 else f"{a} to {b}") for a, b in spans]
    return ("step " if len(ordered) == 1 else "steps ") + ", ".join(words)


def _finite(value: Any) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(float(value))


def _number(value: Any) -> float | None:
    return float(value) if _finite(value) else None


class _Builder:
    """The shared fields of every entry for one record, and the two entry shapes."""

    def __init__(
        self,
        record: "TraceRecord",
        provenance: contracts.EntryProvenance,
        depends_on: Sequence[str],
    ) -> None:
        self.record = record
        self.provenance = provenance
        self.depends_on = list(depends_on)
        self.limitations = list(record.limitations)

    def check(
        self,
        name: str,
        step: int,
        *,
        passed: bool,
        result: dict[str, Any],
        predicate: str,
        procedure: str,
        observed: str,
    ) -> contracts.Entry:
        measurand, scope_claim = _CHECKS[name]
        return contracts.Entry(
            entry_id=f"{CHECK_PREFIX}.{name}.step_{int(step)}",
            section="trace",
            kind="check",
            measurand=f"step {int(step)}: {measurand}",
            method=contracts.Method(
                id=f"{CHECK_PREFIX}.{name}",
                version=_VERSION,
                params_digest=contracts.digest(
                    {"check": name, "relative_tolerance": _RELATIVE, "reader": self.record.reader}
                ),
                procedure=procedure,
            ),
            scope="reconstructed_training_pressure",
            subject_ref=self.record.subject_ref,
            depends_on=self.depends_on,
            state="complete",
            provenance=self.provenance,
            limitations=self.limitations,
            result={"check": scope_claim, "step": int(step), **result},
            check=contracts.Check(
                predicate=predicate,
                passed=bool(passed),
                scope_tested=f"step {int(step)}: {observed}",
            ),
        )

    def absence(self, name: str, index: int, steps: Iterable[int], why: str) -> contracts.Entry:
        measurand, claim = _CHECKS[name]
        named = steps_text(steps)
        suffix = "absent" if index == 0 else f"absent_{index + 1}"
        return contracts.absence(
            section="trace",
            entry_id=f"{CHECK_PREFIX}.{name}.{suffix}",
            measurand=f"{named}: {measurand}",
            missing_access=f"{named}: {why}",
            remedy=_REMEDY[name],
            affected_claims=[claim],
            subject_ref=self.record.subject_ref,
            provenance=self.provenance,
            depends_on=self.depends_on,
            state="COULD_NOT_CHECK",
            scope="reconstructed_training_pressure",
            limitations=self.limitations,
        )

    def absences(self, name: str, missing: dict[int, str]) -> list[contracts.Entry]:
        """One absence per distinct reason, naming every step that reason covers."""
        by_reason: dict[str, list[int]] = {}
        for step, why in sorted(missing.items()):
            by_reason.setdefault(why, []).append(step)
        return [
            self.absence(name, index, steps, why)
            for index, (why, steps) in enumerate(by_reason.items())
        ]


def _advantage_entries(
    builder: _Builder, composition: Any, steps: list[int]
) -> list[contracts.Entry]:
    rows = builder.record.rows
    try:
        agreement = composition.recompute_advantages(
            composition.CompositionRecord(trace=builder.record)
        )
    except _INSTRUMENT_ERRORS as error:
        why = f"the advantage replay refused this record: {type(error).__name__}: {error}"
        return builder.absences("advantages", {step: why for step in steps})
    steps_of_group: dict[str, set[int]] = {}
    for row in rows:
        if row.group_id is not None:
            steps_of_group.setdefault(str(row.group_id), set()).add(int(row.step))
    reasons_by_step: dict[int, set[str]] = {}
    for message in agreement.missing:
        words = str(message).split(" ", 2)
        if words[0] == "group" and len(words) == 3 and words[1] in steps_of_group:
            for step in steps_of_group[words[1]]:
                reasons_by_step.setdefault(step, set()).add(f"a group {words[2]}")
        elif words[0] == "row" and len(words) == 3:
            owner = next((row for row in rows if str(row.row_id) == words[1]), None)
            if owner is not None:
                reasons_by_step.setdefault(int(owner.step), set()).add(f"a row {words[2]}")
    undecided = set(getattr(agreement, "undecided", ()))
    entries: list[contracts.Entry] = []
    missing: dict[int, str] = {}
    for step in steps:
        compared = []
        unrecorded = 0
        for index, row in enumerate(rows):
            if int(row.step) != step:
                continue
            expected, got = agreement.reconstructed[index], agreement.recorded[index]
            if not _finite(got):
                unrecorded += 1
            if _finite(expected) and _finite(got) and index not in undecided:
                bound = agreement.tolerances[index] if index < len(agreement.tolerances) else 1e-9
                compared.append((float(expected), float(got), float(bound)))
        if not compared:
            reasons = sorted(reasons_by_step.get(step, ()))
            if unrecorded and not reasons:
                reasons = ["the trainer recorded no advantage for its rows"]
            missing[step] = (
                "the advantage replay could not pair a recorded advantage with a replayed one, "
                "because " + "; ".join(reasons or ["no row of the step has both values"])
            )
            continue
        agreeing = sum(
            math.isclose(expected, got, rel_tol=_RELATIVE, abs_tol=bound)
            for expected, got, bound in compared
        )
        residual = max(abs(expected - got) for expected, got, _ in compared)
        tolerance = max(bound for _, _, bound in compared)
        entries.append(
            builder.check(
                "advantages",
                step,
                passed=agreeing == len(compared),
                result={
                    "rows_compared": len(compared),
                    "rows_agreeing": agreeing,
                    "agreement": agreeing / len(compared),
                    "max_abs_residual": residual,
                    "abs_tolerance": tolerance,
                    "rel_tolerance": _RELATIVE,
                    "rows_unpaired": sum(1 for row in rows if int(row.step) == step)
                    - len(compared),
                },
                predicate=(
                    "every recorded advantage equals its replayed value within the row's tolerance"
                ),
                procedure=(
                    "each declared group's recorded applied rewards are replayed through its recorded "
                    "estimator, and each replayed advantage is compared with the recorded one at "
                    "1e-9, or at the reduced-precision bound the estimator declares; without a "
                    "declared precision, a gap inside float32 rounding leaves the row undecided"
                ),
                observed=(
                    f"{agreeing} of {len(compared)} rows agree, largest residual {residual:.3g} "
                    f"at tolerance {tolerance:.3g}"
                ),
            )
        )
    return entries + builder.absences("advantages", missing)


def _scalar_loss_entries(
    builder: _Builder, composition: Any, steps: list[int]
) -> list[contracts.Entry]:
    try:
        reconstruction = composition.reconstruct_scalar_loss(
            composition.CompositionRecord(trace=builder.record)
        )
    except _INSTRUMENT_ERRORS as error:
        why = f"the scalar-loss reconstruction refused this record: {type(error).__name__}: {error}"
        return builder.absences("scalar_loss", {step: why for step in steps})
    entries: list[contracts.Entry] = []
    missing: dict[int, str] = {}
    record_level = ""
    seen: set[int] = set()
    for one in reconstruction.steps:
        if int(one.step) not in steps:
            record_level = one.reason or "no numerical scalar-loss telemetry was recorded"
            continue
        seen.add(int(one.step))
        observed, rebuilt = _number(one.observed_loss), _number(one.reconstructed_loss)
        if not one.available or one.agreement is None or observed is None or rebuilt is None:
            missing[int(one.step)] = one.reason or "the observed scalar loss was not recorded"
            continue
        residual = abs(rebuilt - observed)
        entries.append(
            builder.check(
                "scalar_loss",
                int(one.step),
                passed=bool(one.agreement),
                result={
                    "observed_loss": observed,
                    "reconstructed_loss": rebuilt,
                    "abs_residual": residual,
                    "abs_tolerance": float(one.tolerance),
                    "rel_tolerance": _RELATIVE,
                    "aggregation_denominator": _number(one.aggregation_denominator),
                    **(
                        {"ratio_disagreement": one.ratio_disagreement}
                        if getattr(one, "ratio_disagreement", "")
                        else {}
                    ),
                },
                predicate="the reconstructed scalar loss equals the recorded one within tolerance",
                procedure=(
                    "the step's declared loss is recomputed from the recorded per-token ratios, "
                    "advantages and masks, and compared with the recorded scalar loss at 1e-9, or "
                    "at the float32 rounding bound when the step declares float32"
                ),
                observed=(
                    f"reconstructed {rebuilt:.9g} against recorded {observed:.9g}, residual "
                    f"{residual:.3g} at tolerance {float(one.tolerance):.3g}"
                    + (
                        f"; {one.ratio_disagreement}"
                        if getattr(one, "ratio_disagreement", "")
                        else ""
                    )
                ),
            )
        )
    for step in steps:
        if step not in seen:
            missing[step] = record_level or "no numerical scalar-loss telemetry was recorded"
    return entries + builder.absences("scalar_loss", missing)


def _applied_weight_entries(
    builder: _Builder, composition: Any, steps: list[int]
) -> list[contracts.Entry]:
    try:
        identities = composition.check_applied_weight_identity(
            composition.CompositionRecord(trace=builder.record)
        )
    except _INSTRUMENT_ERRORS as error:
        why = f"the applied-weight identity refused this record: {type(error).__name__}: {error}"
        return builder.absences("applied_weight", {step: why for step in steps})
    entries: list[contracts.Entry] = []
    missing: dict[int, str] = {}
    seen: set[int] = set()
    for one in identities:
        seen.add(int(one.step))
        total, loss = _number(one.sum_applied_weight), _number(one.negative_loss)
        if not one.available or one.passed is None or total is None or loss is None:
            missing[int(one.step)] = (
                one.reason or "the trainer did not record every signed applied weight"
            )
            continue
        residual = abs(total - loss)
        entries.append(
            builder.check(
                "applied_weight",
                int(one.step),
                passed=bool(one.passed),
                result={
                    "sum_applied_weight": total,
                    "negative_loss": loss,
                    "abs_residual": residual,
                    "abs_tolerance": float(one.tolerance),
                    "rel_tolerance": _RELATIVE,
                },
                predicate=(
                    "the signed applied weights of the step sum to the negative recorded scalar "
                    "loss within tolerance"
                ),
                procedure=(
                    "every recorded signed applied weight of the step is summed and compared with "
                    "the negative of the step's recorded scalar loss at 1e-9, or at the float32 "
                    "rounding bound when the loss telemetry declares float32"
                ),
                observed=(
                    f"sum {total:.9g} against negative loss {loss:.9g}, residual {residual:.3g} "
                    f"at tolerance {float(one.tolerance):.3g}"
                ),
            )
        )
    for step in steps:
        if step not in seen:
            missing[step] = "the trainer did not record every signed applied weight and scalar loss"
    return entries + builder.absences("applied_weight", missing)


def composition_entries(
    record: "TraceRecord",
    *,
    provenance: contracts.EntryProvenance,
    depends_on: Sequence[str],
) -> tuple[contracts.Entry, ...]:
    """Per step, the advantage replay, the scalar-loss reconstruction and the applied-weight identity.

    A record with no rows has no steps to check, and says so once per check.
    """
    from reward_lens.instruments import composition

    builder = _Builder(record, provenance, depends_on)
    steps = sorted({int(row.step) for row in record.rows if row.step is not None})
    if not steps:
        return tuple(
            builder.absence(name, 0, (), "the record holds no rows, so no step can be checked")
            for name in _CHECKS
        )
    return (
        *_advantage_entries(builder, composition, steps),
        *_scalar_loss_entries(builder, composition, steps),
        *_applied_weight_entries(builder, composition, steps),
    )
