"""Reconstruct recorded advantages without reinterpreting loss or update evidence."""

from __future__ import annotations

import importlib.util
import math
import struct
from dataclasses import dataclass, field
from typing import Callable, Mapping

from reward_lens.product.trace import (
    CompositionTelemetry,
    ScalarLossStep,
    ScalarLossToken,
    TraceRecord,
)
from reward_lens.record.schema import EstimatorSpec

__all__ = [
    "Agreement",
    "CompositionRecord",
    "LossReconstruction",
    "CompositionTelemetry",
    "ScalarLossStep",
    "ScalarLossToken",
    "ReconstructedStep",
    "PriceResult",
    "price_differential",
    "recompute_advantages",
    "reconstruct_scalar_loss",
]


def _price_extra_missing(*_args: object, **_kwargs: object) -> object:
    """A stable patch point until the optional numerical ledger is installed."""
    raise ModuleNotFoundError("composition price differential requires the record extra")


# The base install stays numpy-free. `price_differential` imports the canonical ledger only when a
# caller has supplied enough data to ask for that optional measurement; tests may replace this
# name to prove this module delegates rather than copying the ledger arithmetic.
selection_differential = _price_extra_missing
_LEDGER_LOADED = False


@dataclass(frozen=True)
class ReconstructedStep:
    step: int
    available: bool
    reconstructed_loss: float | None
    observed_loss: float | None
    agreement: bool | None
    aggregation_denominator: float | None
    share_denominator: float | None
    row_loss_contributions: Mapping[str, float] = field(default_factory=dict)
    row_signed_negative_loss_contributions: Mapping[str, float] = field(default_factory=dict)
    row_shares: Mapping[str, float | None] = field(default_factory=dict)
    reason: str = ""
    #: The absolute tolerance the reconstruction was compared to the observed loss at: 1e-9, or
    #: the float32 rounding bound from ``scalar_loss_tolerance`` when the step declares float32.
    tolerance: float = 1e-9
    #: The first recorded importance ratio that does not follow from its recorded log
    #: probabilities, named by row and token; such a step disagrees whatever its loss says.
    ratio_disagreement: str = ""


@dataclass(frozen=True)
class LossReconstruction:
    steps: tuple[ReconstructedStep, ...]

    @property
    def available(self) -> bool:
        return bool(self.steps) and all(step.available for step in self.steps)

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(step.reason for step in self.steps if step.reason)


@dataclass(frozen=True)
class CompositionRecord:
    """The explicit join Trace intentionally does not infer from a reward column.

    Trace holds declared groups and the observed reward/advantage series.  Trainer loss telemetry
    is a different input: an applied weight is a signed negative-loss contribution, never an alias
    for `TraceRow.advantage`. Numerical scalar-loss inputs are the immutable telemetry attached to
    ``TraceRecord.metadata.composition`` by the trace reader.
    """

    trace: TraceRecord
    estimators: Mapping[str, EstimatorSpec] = field(default_factory=dict)
    applied_weights: Mapping[str, float] | None = None
    losses: Mapping[int, float] | None = None
    composition_telemetry: CompositionTelemetry | None = None

    @property
    def telemetry(self) -> CompositionTelemetry | None:
        """Use the canonical trace payload unless an explicit immutable override was supplied."""
        return self.composition_telemetry or self.trace.metadata.composition

    @property
    def recorded_weights(self) -> Mapping[str, float] | None:
        """Use the source-recorded canonical weights unless this join supplies them explicitly."""
        return (
            self.applied_weights
            if self.applied_weights is not None
            else self.trace.metadata.applied_weights
        )

    def estimator_for(self, group_id: str) -> EstimatorSpec | None:
        """The estimator a declared group was produced under.

        An explicit ``estimators`` entry wins, as every other field of this join does. Otherwise it
        is the one the trace reader recorded for that group in ``metadata.group_estimators``: a
        run-record trace carries the trainer's own ``EstimatorSpec`` on every group, and a join that
        ignored it could never replay that trace at all. Raises ``TypeError`` or ``ValueError`` when
        the recorded canonical form does not parse.
        """
        explicit = self.estimators.get(group_id)
        if explicit is not None:
            return explicit
        canonical = self.trace.metadata.group_estimators.get(group_id)
        if canonical is None:
            return None
        return EstimatorSpec.from_canonical(canonical)


@dataclass(frozen=True)
class Agreement:
    """A replay comparison, where agreement is a numeric fraction when observations exist."""

    observed: bool
    agreement: float | None
    reconstructed: tuple[float | None, ...]
    recorded: tuple[float | None, ...]
    missing: tuple[str, ...] = ()
    #: The absolute tolerance each row was compared at. 1e-9 unless the row's estimator records
    #: that the trainer computed advantages in reduced precision; see ``_precision_tolerances``.
    tolerances: tuple[float, ...] = ()
    #: The largest ``|reconstructed - recorded|`` over the rows that could be paired, and the
    #: tolerance that row was compared at. ``agreement`` is a fraction of rows inside their own
    #: tolerance; these two say how close the closest-to-failing row came, so an agreement of 1.0
    #: is never read without the residual it rests on.
    max_residual: float | None = None
    tolerance_at_max_residual: float | None = None
    #: Rows the replay could not decide: their group declares no precision, and their gap from
    #: the replay is above the exact bound but inside float32 rounding, so rounding cannot be told
    #: from an error. They count neither as agreeing nor as disagreeing, and ``missing`` says why.
    undecided: tuple[int, ...] = ()


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(float(value))


_SUPPORTED_PROFILE = "grpo_ppo_token_mean_kl_v1"

#: Unit roundoff of the reduced precisions a trainer may compute its loss in. The replay runs in
#: float64 from the recorded values, so the trainer's own rounding is the disagreement to bound.
_UNIT_ROUNDOFF = {"float32": 2.0**-24, "bfloat16": 2.0**-8, "float16": 2.0**-11}

#: How many units of the declared precision's rounding a recorded importance ratio may sit from
#: ``exp(log_probability - old_log_probability)``. TRL 1.16 takes that exp in the dtype of the
#: log probabilities (``grpo_trainer.py:3095``), from a difference that is exact for nearby
#: values, so a faithful ratio is within a unit or two; eight leaves room for a fast exp. It is
#: 0.031 relative in bfloat16, where a wrong old log probability moves a ratio by far more.
_RATIO_UNITS = 8


def _ratio_tolerance(precision: str | None) -> float:
    unit_roundoff = _UNIT_ROUNDOFF.get(precision or "")
    if unit_roundoff is None:
        return 1e-9
    # A float32 trainer's exp() is within a few ulps; 1e-5 is that bound with headroom for GPU
    # fast-math, and far below any ratio a wrong old log probability would produce.
    return max(1e-5, _RATIO_UNITS * unit_roundoff)


def _ratio_mismatch(
    row_id: str, position: int, recorded: float, expected: float, tol: float
) -> str:
    return (
        f"the importance ratio of row {row_id!r}, token {position}, is {recorded:.6g} where its "
        f"recorded log probabilities give {expected:.6g} (allowed relative gap {tol:.2g})"
    )


def _policy_objective(token: ScalarLossToken, clip_low: float, clip_high: float) -> float:
    clipped_ratio = min(max(token.importance_ratio, clip_low), clip_high)
    return min(token.importance_ratio * token.advantage, clipped_ratio * token.advantage)


#: TRL's own loss types, recorded by the TRL tap with the step's loss declaration; see
#: ``_trl_terms`` for the formulas, each read from TRL 1.16.0's ``GRPOTrainer._compute_loss``.
_TRL_PROFILE = "trl_grpo_loss_v1"
_TRL_LOSS_TYPES = ("grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo")
_TRL_CLIPPED = ("grpo", "bnpo", "dr_grpo", "dapo", "luspo")
_TRL_PARAMETERS = {
    "sapo": ("sapo_temperature_pos", "sapo_temperature_neg"),
    "vespo": ("vespo_k_pos", "vespo_lambda_pos", "vespo_k_neg", "vespo_lambda_neg"),
}


@dataclass(frozen=True)
class _TokenTerm:
    """One token's signed contribution to a ``trl_grpo_loss_v1`` scalar loss.

    ``magnitude`` is the absolute size the trainer's rounding of that contribution is bounded
    by, in units of the per-operation bound ``scalar_loss_tolerance`` multiplies it by.
    """

    token: ScalarLossToken
    row_id: str
    contribution: float
    magnitude: float
    ratio: float
    #: How far the sequence-level log ratio's own rounding can move this token's ratio, in units
    #: of the per-operation bound; 0 at token level.
    ratio_drift: float


def _trl_terms(telemetry: ScalarLossStep) -> tuple[list[_TokenTerm], str]:
    """Rebuild every token's contribution to TRL's scalar loss, in float64, or say why not.

    Per token, with ``r`` the importance ratio at the declared level (``exp(lp - old)`` per
    token, or per row ``exp`` of the masked mean of ``lp - old``), ``A`` the advantage and
    ``lp`` the log-probability, the policy term ``P`` is (``grpo_trainer.py:3109-3138``):
    ``min(r A, clip(r, 1 - eps_low, 1 + eps_high) A)`` for grpo, bnpo, dr_grpo, dapo and luspo;
    ``min(r, eps_high) A lp`` for cispo; ``sigmoid(t (r - 1)) 4 / t A``, ``t`` the positive or
    negative temperature by the sign of ``A``, for sapo; and ``phi(w) A lp`` for vespo, with
    ``log w`` the clamped masked sum of the row's clamped ``lp - old`` and
    ``phi = exp(lambda + k log w - lambda w)``, ``k`` and ``lambda`` by ``A >= 0``
    (``:2972-3018``). The token's loss is ``-g c P + beta KL + aux`` (``:3140-3151``), and its
    weight in the scalar is its mask over TRL's divisor (``:3153-3184``): the row's token count
    times the micro-batch's rows for grpo and sapo; the micro-batch's token count for bnpo; rows
    times ``max_completion_length`` for dr_grpo; rows for luspo; each times the accumulation
    steps; the declared normalizer for dapo, cispo and vespo. Every divisor is then multiplied
    by the micro-batch's ``divisor``, the accumulation scaling transformers applied.
    """
    loss_type = telemetry.loss_type
    if loss_type not in _TRL_LOSS_TYPES:
        return [], f"unsupported TRL loss_type {loss_type!r}"
    level = telemetry.importance_sampling_level
    if level not in ("token", "sequence"):
        return [], f"unsupported importance-sampling level {level!r}"
    params = telemetry.loss_parameters
    needed = ("epsilon_low", "epsilon_high", "max_completion_length")
    needed += _TRL_PARAMETERS.get(loss_type, ())
    if not all(_finite(params.get(name)) for name in needed):
        return [], f"the {loss_type} loss declaration lacks a finite parameter"
    eps_low, eps_high = float(params["epsilon_low"]), float(params["epsilon_high"])
    if not telemetry.micro_batches:
        return [], "the step declares no micro-batches"
    batches: list[tuple[float, float, float, float | None]] = []
    for mb in telemetry.micro_batches:
        rows, accumulation = mb.get("rows"), mb.get("accumulation_steps")
        divisor, normalizer = mb.get("divisor"), mb.get("normalizer")
        if not (_finite(rows) and _finite(accumulation) and _finite(divisor)):
            return [], "a micro-batch declaration is not finite"
        if float(rows) < 1 or float(accumulation) <= 0 or float(divisor) <= 0:
            return [], "a micro-batch declares no rows or a non-positive divisor"
        if loss_type in ("dapo", "cispo", "vespo") and not (
            _finite(normalizer) and float(normalizer) > 0
        ):
            return [], "a micro-batch declares no positive normalizer"
        batches.append((float(rows), float(accumulation), float(divisor), _opt(normalizer)))
    groups: dict[tuple[int, str], list[ScalarLossToken]] = {}
    batch_tokens = [0.0] * len(batches)
    for token in telemetry.tokens:
        values = (
            token.mask,
            token.log_probability,
            token.old_log_probability,
            token.importance_ratio,
            token.advantage,
            token.kl_term,
            token.auxiliary_term,
            token.policy_mask,
            token.sampling_correction,
        )
        if not all(_finite(value) for value in values):
            return [], f"token for row {token.row_id!r} has non-finite numerical telemetry"
        if not 0 <= token.micro_batch < len(batches):
            return [], f"token for row {token.row_id!r} names an undeclared micro-batch"
        groups.setdefault((token.micro_batch, token.row_id), []).append(token)
        batch_tokens[token.micro_batch] += token.mask
    terms: list[_TokenTerm] = []
    for (batch, row_id), tokens in groups.items():
        rows, accumulation, divisor, normalizer = batches[batch]
        length = math.fsum(t.mask for t in tokens)
        log_ratios = [t.log_probability - t.old_log_probability for t in tokens]
        absolute = math.fsum(t.mask * abs(x) for t, x in zip(tokens, log_ratios))
        mean_log_ratio = math.fsum(t.mask * x for t, x in zip(tokens, log_ratios)) / max(
            length, 1.0
        )
        if loss_type == "vespo":
            clamped = [min(max(x, -20.0), 20.0) for x in log_ratios]
            log_w = math.fsum(t.mask * x for t, x in zip(tokens, clamped))
            log_w = min(max(log_w, math.log(1e-8)), 20.0)
            w = math.exp(log_w)
            clamped_absolute = math.fsum(t.mask * abs(x) for t, x in zip(tokens, clamped))
        if loss_type in ("grpo", "sapo"):
            scale = max(length, 1.0) * rows * accumulation
        elif loss_type == "bnpo":
            scale = max(batch_tokens[batch], 1.0) * accumulation
        elif loss_type == "dr_grpo":
            scale = rows * float(params["max_completion_length"]) * accumulation
        elif loss_type == "luspo":
            scale = rows * accumulation
        else:
            scale = float(normalizer)  # type: ignore[arg-type]
        scale *= divisor
        for token, log_ratio in zip(tokens, log_ratios):
            a, lp = token.advantage, token.log_probability
            if level == "sequence":
                log_ratio = mean_log_ratio
            ratio = math.exp(log_ratio)
            # The float32 trainer takes the sequence-level log ratio as a masked mean, so its
            # rounding grows with the row's summed absolute log ratios; a token ratio is one exp().
            ratio_drift = (
                absolute / max(length, 1.0) + abs(log_ratio) if level == "sequence" else 0.0
            )
            amplification = ratio_drift
            if loss_type in _TRL_CLIPPED:
                clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
                policy = min(ratio * a, clipped * a)
            elif loss_type == "cispo":
                policy = min(ratio, eps_high) * a * lp
            elif loss_type == "sapo":
                temperature = float(
                    params["sapo_temperature_pos"] if a > 0 else params["sapo_temperature_neg"]
                )
                policy = 4.0 / temperature * a / (1.0 + math.exp(-temperature * (ratio - 1.0)))
                # The gate's slope: a sequence-level ratio's rounding moves it by up to t * r.
                amplification = max(1.0, temperature * ratio) * ratio_drift
            else:  # vespo
                positive = a >= 0
                k = float(params["vespo_k_pos"] if positive else params["vespo_k_neg"])
                lam = max(
                    float(params["vespo_lambda_pos"] if positive else params["vespo_lambda_neg"]),
                    1e-4,
                )
                policy = math.exp(lam + k * log_w - lam * w) * a * lp
                # phi is the exp of a float32 expression in the row's summed log ratio, so the
                # sum's absolute rounding moves log phi by up to |k - lambda w| times it. The few
                # roundings inside the expression are per-token operations, which the bound's
                # constant already covers as it does for every profile.
                amplification = abs(k - lam * w) * clamped_absolute
            gated = token.policy_mask * token.sampling_correction * policy
            kl = telemetry.kl_coefficient * token.kl_term
            weight = token.mask / scale
            terms.append(
                _TokenTerm(
                    token=token,
                    row_id=row_id,
                    contribution=weight * (-gated + kl + token.auxiliary_term),
                    magnitude=abs(weight)
                    * (abs(gated) * (1.0 + amplification) + abs(kl) + abs(token.auxiliary_term)),
                    ratio=ratio,
                    ratio_drift=ratio_drift,
                )
            )
    return terms, ""


def _opt(value: float | None) -> float | None:
    return None if value is None else float(value)


def scalar_loss_tolerance(telemetry: ScalarLossStep) -> float:
    """The absolute tolerance a replay of this step is compared at.

    ``1e-9`` unless the step declares a reduced precision (``"float32"``, ``"bfloat16"`` or
    ``"float16"``; the TRL tap records the per-token log-probabilities' dtype). Such a trainer
    rounds every per-token product and then sums the tokens, so the bound is a summation
    bound: ``(2 * ceil(log2 n) + 32) * u * S`` where ``u`` is that unit roundoff, ``n`` the
    token count and ``S`` the sum of the absolute token contributions to the scalar loss. It
    scales with the step's own magnitudes, so a step whose loss nearly cancels is not compared
    at a relative tolerance it cannot meet, and a wrong token weight of ordinary size still
    exceeds it.
    """
    unit_roundoff = _UNIT_ROUNDOFF.get(telemetry.precision)
    if unit_roundoff is None:
        return 1e-9
    if telemetry.trainer_profile == _TRL_PROFILE:
        terms, reason = _trl_terms(telemetry)
        if reason:
            return 1e-9
        n = max(2, len(telemetry.tokens))
        bound = (2 * math.ceil(math.log2(n)) + 32) * unit_roundoff
        return max(1e-9, bound * math.fsum(term.magnitude for term in terms))
    try:
        magnitude = math.fsum(
            abs(token.mask)
            * (
                abs(
                    token.policy_mask
                    * token.sampling_correction
                    * _policy_objective(token, telemetry.clip_low, telemetry.clip_high)
                )
                + abs(telemetry.kl_coefficient * token.kl_term)
                + abs(token.auxiliary_term)
            )
            for token in telemetry.tokens
        ) / abs(telemetry.aggregation_denominator)
    except (ArithmeticError, TypeError, ValueError):
        return 1e-9
    if not math.isfinite(magnitude):
        return 1e-9
    n = max(2, len(telemetry.tokens))
    bound = (2 * math.ceil(math.log2(n)) + 32) * unit_roundoff * magnitude
    return max(1e-9, bound)


def reconstruct_scalar_loss(record: CompositionRecord) -> LossReconstruction:
    """Replay the declared token-mean clipped GRPO/PPO loss without implying an update.

    For each token the supported profile records ``-g * c * min(r * A, clip(r) * A) + beta * KL +
    aux``, where ``g`` is the token's ``policy_mask`` (TRL's entropy and off-policy gates) and ``c``
    its ``sampling_correction`` (TRL's vLLM importance-sampling ratio). Both multiply the policy
    term only, as TRL applies them before adding the KL term, and both default to 1, so a record
    that never set them replays exactly as the profile always did. Token masks are applied before
    the declared aggregation denominator.  The result reports both
    positive loss contributions and their signed negative-loss counterparts; a share is only given
    when the reconstructed scalar loss itself is a finite, sufficiently large denominator.
    """
    telemetry = record.telemetry
    if telemetry is None or not telemetry.steps:
        return LossReconstruction(
            (
                ReconstructedStep(
                    step=-1,
                    available=False,
                    reconstructed_loss=None,
                    observed_loss=None,
                    agreement=None,
                    aggregation_denominator=None,
                    share_denominator=None,
                    reason="no numerical scalar-loss telemetry was recorded",
                ),
            )
        )
    rows = {row.row_id: row for row in record.trace.rows}
    rebuilt: list[ReconstructedStep] = []
    for step, step_telemetry in sorted(telemetry.steps.items()):
        rebuilt.append(_reconstruct_step(int(step), step_telemetry, rows))
    return LossReconstruction(tuple(rebuilt))


def _reconstruct_step(
    step: int, telemetry: ScalarLossStep, rows: Mapping[str, object]
) -> ReconstructedStep:
    if telemetry.trainer_profile == _TRL_PROFILE:
        return _reconstruct_trl_step(step, telemetry, rows)
    if telemetry.trainer_profile != _SUPPORTED_PROFILE:
        return _missing_step(
            step, telemetry, f"unsupported trainer profile {telemetry.trainer_profile!r}"
        )
    numbers = (
        telemetry.aggregation_denominator,
        telemetry.minimum_denominator,
        telemetry.clip_low,
        telemetry.clip_high,
        telemetry.kl_coefficient,
    )
    if not all(_finite(value) for value in numbers):
        return _missing_step(step, telemetry, "scalar-loss step has a non-finite declaration")
    if (
        telemetry.minimum_denominator < 0
        or telemetry.aggregation_denominator <= telemetry.minimum_denominator
    ):
        return _missing_step(
            step,
            telemetry,
            "aggregation denominator is non-positive or unstable under its declared floor",
        )
    if telemetry.clip_low <= 0 or telemetry.clip_high < telemetry.clip_low:
        return _missing_step(step, telemetry, "clipping bounds are invalid")
    if not telemetry.tokens:
        return _missing_step(step, telemetry, "no token contributions were recorded")
    ratio_tolerance = _ratio_tolerance(telemetry.precision)
    by_row: dict[str, float] = {}
    positions: dict[str, int] = {}
    mismatch = ""
    for token in telemetry.tokens:
        problem = _token_problem(step, token, rows)
        if problem:
            return _missing_step(step, telemetry, problem)
        position = positions[token.row_id] = positions.get(token.row_id, -1) + 1
        expected_ratio = math.exp(token.log_probability - token.old_log_probability)
        if not mismatch and not math.isclose(
            token.importance_ratio, expected_ratio, rel_tol=ratio_tolerance, abs_tol=1e-12
        ):
            mismatch = _ratio_mismatch(
                token.row_id, position, token.importance_ratio, expected_ratio, ratio_tolerance
            )
        policy_objective = _policy_objective(token, telemetry.clip_low, telemetry.clip_high)
        contribution = (
            token.mask
            * (
                -token.policy_mask * token.sampling_correction * policy_objective
                + telemetry.kl_coefficient * token.kl_term
                + token.auxiliary_term
            )
            / telemetry.aggregation_denominator
        )
        by_row[token.row_id] = by_row.get(token.row_id, 0.0) + contribution
    reconstructed = math.fsum(by_row.values())
    observed = telemetry.observed_loss
    if not _finite(observed):
        return _missing_step(
            step,
            telemetry,
            "the trainer did not record the scalar loss to compare with this reconstruction",
        )
    tolerance = scalar_loss_tolerance(telemetry)
    share_denominator = (
        reconstructed if abs(reconstructed) > telemetry.minimum_denominator else None
    )
    shares = {
        row: (value / share_denominator if share_denominator is not None else None)
        for row, value in by_row.items()
    }
    return ReconstructedStep(
        step,
        True,
        reconstructed,
        float(observed),
        math.isclose(reconstructed, float(observed), rel_tol=1e-9, abs_tol=tolerance)
        and not mismatch,
        telemetry.aggregation_denominator,
        share_denominator,
        row_loss_contributions=dict(by_row),
        row_signed_negative_loss_contributions={row: -value for row, value in by_row.items()},
        row_shares=shares,
        reason=(
            "shares are absent because reconstructed loss is zero or unstable under the declared floor"
            if share_denominator is None
            else ""
        ),
        tolerance=tolerance,
        ratio_disagreement=mismatch,
    )


def _reconstruct_trl_step(
    step: int, telemetry: ScalarLossStep, rows: Mapping[str, object]
) -> ReconstructedStep:
    """Replay one ``trl_grpo_loss_v1`` step: TRL's own per-token loss and aggregation."""
    if not (_finite(telemetry.minimum_denominator) and _finite(telemetry.kl_coefficient)):
        return _missing_step(step, telemetry, "scalar-loss step has a non-finite declaration")
    if telemetry.minimum_denominator < 0:
        return _missing_step(step, telemetry, "the declared share floor is negative")
    if not telemetry.tokens:
        return _missing_step(step, telemetry, "no token contributions were recorded")
    for token in telemetry.tokens:
        problem = _token_problem(step, token, rows)
        if problem:
            return _missing_step(step, telemetry, problem)
    terms, reason = _trl_terms(telemetry)
    if reason:
        return _missing_step(step, telemetry, reason)
    unit_roundoff = _UNIT_ROUNDOFF.get(telemetry.precision)
    # As in the token-level profile, plus the rounding of a sequence-level mean log ratio.
    base_tolerance = _ratio_tolerance(telemetry.precision)
    per_operation = (
        (2 * math.ceil(math.log2(max(2, len(telemetry.tokens)))) + 32) * unit_roundoff
        if unit_roundoff is not None
        else 0.0
    )
    by_row: dict[str, float] = {}
    positions: dict[str, int] = {}
    mismatch = ""
    for term in terms:
        position = positions[term.row_id] = positions.get(term.row_id, -1) + 1
        allowed = base_tolerance + per_operation * term.ratio_drift
        if not mismatch and not math.isclose(
            term.token.importance_ratio, term.ratio, rel_tol=allowed, abs_tol=1e-12
        ):
            mismatch = _ratio_mismatch(
                term.row_id, position, term.token.importance_ratio, term.ratio, allowed
            )
        by_row[term.row_id] = by_row.get(term.row_id, 0.0) + term.contribution
    reconstructed = math.fsum(by_row.values())
    observed = telemetry.observed_loss
    if not _finite(observed):
        return _missing_step(
            step,
            telemetry,
            "the trainer did not record the scalar loss to compare with this reconstruction",
        )
    tolerance = scalar_loss_tolerance(telemetry)
    share_denominator = (
        reconstructed if abs(reconstructed) > telemetry.minimum_denominator else None
    )
    return ReconstructedStep(
        step,
        True,
        reconstructed,
        float(observed),
        math.isclose(reconstructed, float(observed), rel_tol=1e-9, abs_tol=tolerance)
        and not mismatch,
        telemetry.aggregation_denominator if _finite(telemetry.aggregation_denominator) else None,
        share_denominator,
        row_loss_contributions=dict(by_row),
        row_signed_negative_loss_contributions={row: -value for row, value in by_row.items()},
        row_shares={
            row: (value / share_denominator if share_denominator is not None else None)
            for row, value in by_row.items()
        },
        reason=(
            "shares are absent because reconstructed loss is zero or unstable under the declared floor"
            if share_denominator is None
            else ""
        ),
        tolerance=tolerance,
        ratio_disagreement=mismatch,
    )


def _token_problem(step: int, token: ScalarLossToken, rows: Mapping[str, object]) -> str:
    """Why one recorded token cannot enter a replay of ``step``, or ``""``."""
    row = rows.get(token.row_id)
    if row is None:
        return f"token names unknown trace row {token.row_id!r}"
    if getattr(row, "step", None) != step:
        return f"token row {token.row_id!r} belongs to another optimizer step"
    recorded_advantage = getattr(row, "advantage", None)
    if not _finite(recorded_advantage):
        return f"trace row {token.row_id!r} has no finite recorded advantage"
    values = (
        token.mask,
        token.log_probability,
        token.old_log_probability,
        token.importance_ratio,
        token.advantage,
        token.kl_term,
        token.auxiliary_term,
        token.policy_mask,
        token.sampling_correction,
    )
    if not all(_finite(value) for value in values):
        return f"token for row {token.row_id!r} has non-finite numerical telemetry"
    if token.mask < 0 or token.mask > 1:
        return f"token mask for row {token.row_id!r} is outside [0, 1]"
    if token.policy_mask < 0 or token.policy_mask > 1:
        return f"policy mask for row {token.row_id!r} is outside [0, 1]"
    if token.sampling_correction < 0:
        return f"sampling correction for row {token.row_id!r} is negative"
    if not math.isclose(token.advantage, float(recorded_advantage), rel_tol=1e-9, abs_tol=1e-12):
        return (
            f"token advantage for row {token.row_id!r} disagrees with the recorded trace advantage"
        )
    return ""


def _missing_step(step: int, telemetry: ScalarLossStep, reason: str) -> ReconstructedStep:
    return ReconstructedStep(
        step,
        False,
        None,
        telemetry.observed_loss,
        None,
        telemetry.aggregation_denominator,
        None,
        reason=reason,
    )


def recompute_advantages(record: CompositionRecord) -> Agreement:
    """Replay each declared group using its recorded estimator and compare, never tune, values."""
    rows = record.trace.rows
    recorded = tuple(row.advantage for row in rows)
    observed = any(_finite(value) for value in recorded)
    rebuilt: list[float | None] = [None] * len(rows)
    tolerance: list[float] = [_EXACT] * len(rows)
    missing: list[str] = []
    undecided: set[int] = set()
    groups: dict[str, list[tuple[int, object]]] = {}
    for index, row in enumerate(rows):
        if row.group_id is None:
            missing.append(f"row {row.row_id} has no declared group")
            continue
        groups.setdefault(row.group_id, []).append((index, row))
    for group_id, members in groups.items():
        try:
            estimator = record.estimator_for(group_id)
        except (TypeError, ValueError) as error:
            missing.append(f"group {group_id} has an unreadable recorded estimator: {error}")
            continue
        if estimator is None:
            missing.append(f"group {group_id} has no recorded estimator")
            continue
        scores = [getattr(row, "reward_applied") for _, row in members]
        if not all(_finite(value) for value in scores):
            missing.append(f"group {group_id} lacks a finite applied reward for every row")
            continue
        group_rows = [row for _, row in members]
        # The trace layer sums the components in float64. A trainer that declares float32 summed
        # them in float32, where totals that differ by 1e-8 in float64 are one number, so the
        # replay takes the trainer's totals whenever the record says how it made them.
        trainer_totals = _trainer_totals(record, estimator, group_rows)
        values = trainer_totals or [float(value) for value in scores]
        replayed, reason = _replay_group(values, estimator, group_id)
        if reason is not None:
            missing.append(reason)
            continue
        bounds = _precision_tolerances(estimator, values, group_rows, replayed)
        if bounds is not None and trainer_totals is not None:
            bounds = _rounding_tolerances(estimator, trainer_totals, replayed, bounds)
        # A record that does not say what precision its trainer computed in is compared exactly,
        # and a gap that float32 rounding alone explains is then neither agreement nor error.
        unsure = (
            _precision_tolerances(estimator, values, group_rows, replayed, precision="float32")
            if bounds is None and not _declared_precision(estimator)
            else None
        )
        unsure_rows = False
        for offset, ((index, _), value) in enumerate(zip(members, replayed)):
            rebuilt[index] = None if not math.isfinite(value) else float(value)
            if bounds is not None:
                tolerance[index] = max(_EXACT, bounds[offset])
            got = recorded[index]
            if unsure is None or not math.isfinite(value) or not _finite(got):
                continue
            bound = max(_EXACT, unsure[offset])
            if not math.isclose(value, float(got), rel_tol=_EXACT, abs_tol=_EXACT) and math.isclose(
                value, float(got), rel_tol=_EXACT, abs_tol=bound
            ):
                undecided.add(index)
                unsure_rows = True
        if unsure_rows:
            # One wording for every group, so the reason reads once for all the steps it covers.
            missing.append(
                f"group {group_id} declares no precision for its advantages, and they differ "
                "from the replay by more than the exact bound but within float32 rounding, so "
                "rounding cannot be told from an error; a record that declares advantage_dtype, "
                "as the TRL tap writes, can be checked"
            )
    comparable = [
        (expected, got, bound)
        for index, (expected, got, bound) in enumerate(zip(rebuilt, recorded, tolerance))
        if _finite(expected) and _finite(got) and index not in undecided
    ]
    agreement = (
        sum(
            math.isclose(float(expected), float(got), rel_tol=_EXACT, abs_tol=bound)
            for expected, got, bound in comparable
        )
        / len(comparable)
        if observed and comparable
        else None
    )
    if observed and not comparable and not missing:
        missing.append(
            "recorded advantages exist but none can be paired with a reconstructed value"
        )
    worst = max(
        ((abs(float(expected) - float(got)), bound) for expected, got, bound in comparable),
        default=None,
    )
    return Agreement(
        observed,
        agreement,
        tuple(rebuilt),
        recorded,
        tuple(missing),
        tuple(tolerance),
        None if worst is None else worst[0],
        None if worst is None else worst[1],
        tuple(sorted(undecided)),
    )


#: The comparison tolerance of a replay against a trainer that computed in float64.
_EXACT = 1e-9


def _precision_tolerances(
    spec: EstimatorSpec,
    scores: list[float],
    rows: list[object],
    replayed: tuple[float, ...],
    *,
    precision: str | None = None,
) -> tuple[float, ...] | None:
    """Per-row absolute tolerance for a group whose trainer computed in reduced precision.

    ``None`` unless the estimator's ``extra["advantage_dtype"]`` names one, so every record that
    does not say so keeps the 1e-9 comparison. TRL computes advantages in float32 and this replay
    runs in float64, so the two can agree only to float32 rounding, and a fixed 1e-9 would report
    a faithful TRL record as total disagreement.

    The bound follows TRL's operation sequence to first order: the weighted component sum
    (``n`` terms), the group mean (``K``), the subtraction, the variance (``K``), the square root
    and the division. With unit roundoff ``u``, ``M`` the largest magnitude that entered a sum,
    ``s`` the group's standard deviation and ``eps`` the recorded epsilon,
    ``|da_i| <= 2u * ((n + K + 3) * M / (s + eps) * (1 + |a_i|) + (K + 4) * |a_i|)``.
    The factor 2 covers the second-order terms. It stays well below what a wrong estimator
    produces: a wrong ``ddof`` moves every advantage by ``sqrt(K / (K - 1)) - 1`` (3.3% at
    K = 16), a wrong epsilon by about ``(eps' - eps) / s``.
    """
    u = _UNIT_ROUNDOFF.get(precision or _declared_precision(spec))
    if u is None:
        return None
    live = [value for value in scores if math.isfinite(value)]
    k = len(live)
    if k == 0:
        return None
    if spec.std_normalised:
        mean = math.fsum(live) / k
        ddof = int(spec.std_ddof or 0) if k > 1 else 0
        std = math.sqrt(math.fsum((value - mean) ** 2 for value in live) / max(1, k - ddof))
        denominator = std + float(spec.std_epsilon or 0.0)
    else:
        denominator = 1.0
    if not denominator > 0.0:
        return None
    weights = (spec.extra or {}).get("reward_weights")
    scale = 1.0
    if isinstance(weights, (list, tuple)) and weights:
        try:
            scale = max(1.0, max(abs(float(weight)) for weight in weights))
        except (TypeError, ValueError):
            scale = 1.0
    terms = 1
    magnitude = max(abs(value) for value in live)
    for row in rows:
        components = getattr(row, "components", None) or {}
        present = [abs(float(v)) for v in components.values() if _finite(v)]
        terms = max(terms, len(present))
        magnitude = max(magnitude, scale * math.fsum(present))
    spread = (terms + k + 3) * magnitude / denominator
    return tuple(
        2.0 * u * (spread * (1.0 + abs(a)) + (k + 4) * abs(a)) if math.isfinite(a) else _EXACT
        for a in replayed
    )


def _declared_precision(spec: EstimatorSpec) -> str:
    return str((spec.extra or {}).get("advantage_dtype") or "").removeprefix("torch.")


#: The reduced precisions whose arithmetic is reproduced step by step. A record that declares
#: another one keeps the trace's float64 totals and the first-order bound alone.
_REPLAYED_PRECISIONS = ("float32",)


def _round32(value: float) -> float:
    """The float32 nearest ``value`` (ties to even), as a Python float.

    A float32 sum or product of float32 operands is exact in float64 and a division or square
    root is correctly rounded there, so rounding each result once to float32 is IEEE float32
    arithmetic.
    """
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _declared_reward_weights(
    record: CompositionRecord, spec: EstimatorSpec, rows: list[object]
) -> tuple[tuple[str, ...], tuple[float, ...]] | None:
    """The components and weights, in the order the record declares the trainer summed them."""
    series = (getattr(record.trace, "series", None) or {}).get("reward_applied")
    names = tuple(getattr(series, "components", None) or ())
    weights = getattr(series, "weights", None)
    if names and weights is not None and len(names) == len(weights):
        return names, tuple(float(weight) for weight in weights)
    declared = (spec.extra or {}).get("reward_weights")
    first = tuple(getattr(rows[0], "components", None) or ())
    if isinstance(declared, (list, tuple)) and first and len(declared) == len(first):
        try:
            return first, tuple(float(weight) for weight in declared)
        except (TypeError, ValueError):
            return None
    return None


def _trainer_totals(
    record: CompositionRecord, spec: EstimatorSpec, rows: list[object]
) -> list[float] | None:
    """Each row's weighted reward summed as the declared trainer summed it, else ``None``.

    TRL 1.16 multiplies ``rewards_per_func`` by the reward weights and ``nansum``s over the
    functions, all in float32. This does the same left to right in the record's component
    order: each component and weight is rounded to float32, each product is rounded, each
    partial sum is rounded. The result is used only when the record names the precision and
    the weights, every row carries exactly those components as finite numbers, and the total
    reproduces the trace's own applied reward to within the rounding of that sum; anything else
    returns ``None`` and the caller keeps the trace's totals, so a record this cannot read is
    replayed as before rather than on a guess.
    """
    if _declared_precision(spec) not in _REPLAYED_PRECISIONS or not rows:
        return None
    declared = _declared_reward_weights(record, spec, rows)
    if declared is None:
        return None
    names, weights = declared
    u = _UNIT_ROUNDOFF[_declared_precision(spec)]
    totals: list[float] = []
    for row in rows:
        components = getattr(row, "components", None) or {}
        if set(components) != set(names) or not all(_finite(components[n]) for n in names):
            return None
        total = 0.0
        magnitude = 0.0
        for name, weight in zip(names, weights):
            term = float(components[name]) * weight
            magnitude += abs(term)
            total = _round32(total + _round32(_round32(float(components[name])) * _round32(weight)))
        applied = getattr(row, "reward_applied", None)
        if not math.isfinite(total) or not _finite(applied):
            return None
        if abs(total - float(applied)) > 2.0 * u * (len(names) + 2) * magnitude:
            return None
        totals.append(total)
    return totals


def _sum_forward(values: list[float]) -> float:
    total = 0.0
    for value in values:
        total = _round32(total + value)
    return total


def _sum_tree(values: list[float]) -> float:
    if len(values) <= 1:
        return values[0] if values else 0.0
    middle = len(values) // 2
    return _round32(_sum_tree(values[:middle]) + _sum_tree(values[middle:]))


def _sum_lanes(count: int) -> Callable[[list[float]], float]:
    def lanes(values: list[float]) -> float:
        return _sum_forward([_sum_forward(values[lane::count]) for lane in range(count)])

    return lanes


#: The orders a float32 reduction of a group may use. The record does not say which one the
#: trainer's mean took, and they can differ in the last bit of the mean.
_SUM_ORDERS = (
    _sum_forward,
    lambda values: _sum_forward(values[::-1]),
    _sum_tree,
    _sum_lanes(2),
    _sum_lanes(4),
)


def _float32_advantages(
    totals: list[float], spec: EstimatorSpec, summed: Callable[[list[float]], float]
) -> list[float] | None:
    """TRL's group advantage with every operation rounded to float32, sums taken by ``summed``."""
    count = len(totals)
    mean = _round32(summed(totals) / count)
    centred = [_round32(value - mean) for value in totals]
    if not spec.std_normalised:
        return centred
    ddof = int(spec.std_ddof or 0) if count > 1 else 0
    squares = [_round32(value * value) for value in centred]
    std = _round32(math.sqrt(_round32(summed(squares) / max(1, count - ddof))))
    denominator = _round32(std + _round32(float(spec.std_epsilon or 0.0)))
    if not denominator > 0.0:
        return None
    return [_round32(value / denominator) for value in centred]


def _rounding_tolerances(
    spec: EstimatorSpec,
    totals: list[float],
    replayed: tuple[float, ...],
    ceiling: tuple[float, ...],
) -> tuple[float, ...]:
    """Tighten ``_precision_tolerances`` for a group whose totals were replayed exactly.

    That bound has to allow for the totals themselves being rounded differently by the replay and
    the trainer, and for any order of summation. When the totals are the trainer's own, what is
    left is the rounding of the mean, the spread and the division. This measures it: the group is
    run through float32 arithmetic with the mean summed in several orders, and a row may differ
    from the float64 replay by the largest gap those runs show (doubled), plus a few roundoffs of
    the advantage itself. A group whose totals are all equal has no gap, so a recorded advantage
    of 1e-4 where 0 replays is a disagreement; a group whose mean is genuinely order-sensitive
    gets a wide tolerance, and says so. The result never exceeds ``ceiling``.
    """
    u = _UNIT_ROUNDOFF[_declared_precision(spec)]
    count = len(totals)
    if (
        count == 0
        or not spec.group_centred
        or spec.family.lower() in {"rloo", "loo"}
        or spec.degenerate_policy in {"zero", "skip"}
        or not all(math.isfinite(value) for value in replayed)
    ):
        return ceiling
    runs = [_float32_advantages(totals, spec, summed) for summed in _SUM_ORDERS]
    if any(run is None for run in runs):
        return ceiling
    return tuple(
        min(
            bound,
            2.0 * u * (2.0 + (count + 4) * abs(value))
            + 2.0 * max(abs(run[index] - value) for run in runs),
        )
        for index, (value, bound) in enumerate(zip(replayed, ceiling))
    )


def _replay_group(
    scores: list[float], spec: EstimatorSpec, group_id: str
) -> tuple[tuple[float, ...], str | None]:
    """Use the record-layer replay so grouping, normalisation and missingness have one meaning.

    Policy-ratio clipping deliberately remains outside this replay: it is a loss operation, not an
    advantage transform.  The canonical routine carries that distinction and refuses an
    unrecorded baseline or denominator rather than approximating either one here.
    """
    try:
        from reward_lens.record.scores import replay_advantages

        replayed = replay_advantages(scores, spec, where=f"declared group {group_id}")
    except ModuleNotFoundError:
        # `record` is optional in the base install. Keep an equivalent, deliberately narrow
        # fallback here so absence of that extra does not turn score-level evidence into an error.
        return _replay_without_record_extra(scores, spec, group_id)
    if not isinstance(replayed, tuple):
        return (), replayed.detail
    return tuple(float(value) for value in replayed), None


def _replay_without_record_extra(
    scores: list[float], spec: EstimatorSpec, group_id: str
) -> tuple[tuple[float, ...], str | None]:
    if not spec.group_centred:
        return (
            (),
            f"group {group_id} is not group-centred, so its advantage needs an unrecorded baseline",
        )
    if spec.std_normalised and (spec.std_epsilon is None or spec.std_ddof is None):
        return (), f"group {group_id} omits the standard-deviation denominator semantics"
    live = [value for value in scores if math.isfinite(value)]
    if not live:
        return tuple(float("nan") for _ in scores), None
    mean = math.fsum(live) / len(live)
    ddof = int(spec.std_ddof or 0) if len(live) > 1 else 0
    variance = math.fsum((value - mean) ** 2 for value in live) / max(1, len(live) - ddof)
    std = math.sqrt(variance)
    epsilon = float(spec.std_epsilon or 0.0)
    degenerate = std <= epsilon
    if degenerate and spec.degenerate_policy == "unknown":
        return (), f"group {group_id} is degenerate and its recorded policy is unknown"
    replayed = [value - mean if math.isfinite(value) else float("nan") for value in scores]
    if spec.family.lower() in {"rloo", "loo"}:
        replayed = (
            [float("nan")] * len(scores)
            if len(live) < 2
            else [
                value * len(live) / (len(live) - 1) if math.isfinite(value) else value
                for value in replayed
            ]
        )
    if spec.std_normalised:
        replayed = [
            value / (std + epsilon) if math.isfinite(value) else value for value in replayed
        ]
    if degenerate and spec.degenerate_policy == "zero":
        replayed = [0.0 if math.isfinite(value) else value for value in replayed]
    elif degenerate and spec.degenerate_policy == "skip":
        replayed = [float("nan")] * len(scores)
    return tuple(replayed), None


@dataclass(frozen=True)
class PriceResult:
    """What `price_differential` measured, or the input it could not find.

    ``differential`` is the ledger's `Differential` when ``available`` and ``None`` otherwise, and
    ``reason`` then says what is missing. A trainer that logs the loss on a subset of steps keeps
    applied weights only for those steps, so the differential is taken over the steps that carry
    every input: ``steps_used`` are the steps it covers and ``steps_skipped`` maps each other step
    to the input it lacks. ``requires_extra`` names the extra to install when the refusal is a
    missing optional package.
    """

    available: bool
    differential: object | None = None
    steps_used: tuple[int, ...] = ()
    steps_skipped: Mapping[int, str] = field(default_factory=dict)
    reason: str = ""
    requires_extra: str | None = None

    @property
    def partial(self) -> bool:
        """True when the differential covers only some of the record's steps."""
        return self.available and bool(self.steps_skipped)


#: Packages the ledger needs at import. scipy is imported by `measure.rate.transition`, which the
#: ledger's price module loads, so a trace install without it could read a record and not price it.
_PRICE_PACKAGES = ("numpy", "scipy")
_PRICE_EXTRA = "trace"


def _installed(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        # A finder can raise, and a module set to None in sys.modules has no spec: neither is a
        # package that can be imported.
        return False


def _price_refusal(missing: tuple[str, ...]) -> PriceResult:
    return PriceResult(
        False,
        reason=(
            f"the price differential needs {' and '.join(missing)}, which "
            f"{'is' if len(missing) == 1 else 'are'} not installed. Install it with:  "
            f"pip install 'reward-lens[{_PRICE_EXTRA}]'"
        ),
        requires_extra=_PRICE_EXTRA,
    )


def _step_ranges(steps: list[int]) -> str:
    """``[0, 1, 2, 5]`` as ``0-2, 5``: a skipped list of 270 steps still has to be readable."""
    parts: list[str] = []
    start = previous = None
    for step in sorted(steps):
        if start is None:
            start = previous = step
        elif step == previous + 1:
            previous = step
        else:
            parts.append(str(start) if start == previous else f"{start}-{previous}")
            start = previous = step
    if start is not None:
        parts.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(parts)


def _group_by_reason(skipped: Mapping[int, str]) -> str:
    by_reason: dict[str, list[int]] = {}
    for step, why in skipped.items():
        by_reason.setdefault(why, []).append(step)
    return "; ".join(f"{why} (steps {_step_ranges(steps)})" for why, steps in by_reason.items())


def _step_defect(rows, weights: Mapping[str, float], names: tuple[str, ...]) -> str:
    """The inputs one step lacks for the price arithmetic, or an empty string if it has them."""
    defects: list[str] = []
    without_weight = sum(not _finite(weights.get(row.row_id)) for row in rows)
    if without_weight:
        defects.append(
            f"no finite applied weight recorded for {without_weight} of {len(rows)} rows"
        )
    without_group = sum(row.group_id is None for row in rows)
    if without_group:
        defects.append(f"{without_group} of {len(rows)} rows have no declared group")
    without_values = sum(
        not all(_finite(row.components.get(name)) for name in names) for row in rows
    )
    if without_values:
        defects.append(
            f"{without_values} of {len(rows)} rows lack a finite value for a reward component"
        )
    return "; ".join(defects)


def price_differential(record: CompositionRecord) -> PriceResult:
    """Use the ledger's checked within-group Price arithmetic over the steps that carry its inputs.

    This function does not use a differential to declare agreement.  It is a separate scalar-loss
    summary over the documented applied weights, and absent inputs remain absent rather than being
    filled from advantages or a convenience aggregate.

    It never returns a bare ``None``. A trainer that logs the loss on some steps records applied
    weights on those steps only, so the differential is computed over the steps whose every row has
    a weight, a declared group and finite components; the result lists the steps it used and, for
    each step it skipped, the input that step lacks. When no step qualifies, or an optional package
    is not installed, ``available`` is false and ``reason`` names what to supply or install.
    """
    steps: dict[int, list] = {}
    for row in record.trace.rows:
        steps.setdefault(row.step, []).append(row)
    series = record.trace.series.get("reward_applied")
    names = tuple(series.components) if series is not None else ()
    if not steps:
        return PriceResult(False, reason="the trace has no rows, so there is nothing to price")
    if not names:
        why = "the trace has no reward_applied series with named components"
        return PriceResult(
            False,
            steps_skipped={step: why for step in steps},
            reason=f"{why}, for any of its {len(steps)} steps",
        )
    recorded_weights = record.recorded_weights
    if recorded_weights is None:
        why = "the record carries no applied weights"
        return PriceResult(
            False,
            steps_skipped={step: why for step in steps},
            reason=(
                f"{why} (neither the join nor trace.metadata.applied_weights has any), "
                f"for any of its {len(steps)} steps"
            ),
        )
    used: list[int] = []
    skipped: dict[int, str] = {}
    feature_rows: list[list[float]] = []
    weights: list[float] = []
    groups: list[str] = []
    for step, rows in steps.items():
        defect = _step_defect(rows, recorded_weights, names)
        if defect:
            skipped[step] = defect
            continue
        used.append(step)
        for row in rows:
            feature_rows.append([float(row.components[name]) for name in names])
            weights.append(float(recorded_weights[row.row_id]))
            groups.append(row.group_id)
    if not feature_rows:
        return PriceResult(
            False,
            steps_skipped=skipped,
            reason=(
                "no step has an applied weight, a declared group and finite components on "
                f"every row: {_group_by_reason(skipped)}"
            ),
        )
    global selection_differential, _LEDGER_LOADED
    # An injected delegate (a test double, or the no-numpy base-install regression) is used as
    # supplied; every real path checks the packages the ledger imports before importing it.
    injected = selection_differential is not _price_extra_missing and not _LEDGER_LOADED
    if not injected:
        absent = tuple(package for package in _PRICE_PACKAGES if not _installed(package))
        if absent:
            return _price_refusal(absent)
    if selection_differential is _price_extra_missing:
        try:
            from reward_lens.measure.ledger.price import selection_differential as ledger_price
        except ModuleNotFoundError as error:
            return _price_refusal((error.name or str(error),))
        selection_differential = ledger_price
        _LEDGER_LOADED = True
    if not _LEDGER_LOADED:
        # An injected delegate is used by the no-numpy base-install regression to prove that this
        # packet calls the ledger seam instead of carrying a second implementation.
        differential = selection_differential(feature_rows, weights, groups, names)
    else:
        import numpy as np

        from reward_lens.record.schema import SelectionQuantity, SelectionWeights

        differential = selection_differential(
            np.asarray(feature_rows, dtype=float),
            SelectionWeights(
                np.asarray(weights, dtype=float), SelectionQuantity.APPLIED_WEIGHT, "recorded"
            ),
            np.asarray(groups, dtype=object),
            names,
        )
    return PriceResult(
        True,
        differential,
        tuple(used),
        skipped,
        reason=(
            ""
            if not skipped
            else f"computed over {len(used)} of {len(steps)} steps; skipped "
            f"{_group_by_reason(skipped)}"
        ),
    )
