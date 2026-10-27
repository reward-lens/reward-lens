"""Composition keeps observed loss evidence separate from gradients and updates."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from reward_lens.instruments import composition
from reward_lens.instruments.base import Instrument, Panel, RunContext
from reward_lens.product.audit import registry
from reward_lens.product.trace import open_trace
from reward_lens.product.trace.record import Series, TraceMetadata, TraceRecord, TraceRow
from reward_lens.record.schema import EstimatorSpec


@dataclass
class Subject:
    source: str = "def score(): return 1"
    grader_path: Path = Path("grader.py")
    entrypoint: str = "score"
    project_dir: Path | None = None
    tasks_path: Path | None = None
    responses_path: Path | None = None
    trainer: str | None = "trl"
    name: str = "composition-fixture"


@dataclass
class Corpus:
    composition_record: Any | None = None
    trace: TraceRecord | None = None
    rollouts: tuple[Any, ...] = ()
    tasks: tuple[dict[str, Any], ...] = ()
    origin: str = "composition fixture"
    n_tasks: int = 0

    def as_list(self) -> list[Any]:
        return list(self.rollouts)

    def __len__(self) -> int:
        return len(self.rollouts)


def context() -> RunContext:
    return RunContext(offline=True)


def trace(
    *, recorded=(1.0, -1.0), applied=(2.0, 0.0), metadata: TraceMetadata | None = None
) -> TraceRecord:
    rows = tuple(
        TraceRow(
            index=index,
            step=0,
            group_id="g-1",
            row_id=f"row-{index}",
            components={"correct": value},
            reward_applied=value,
            advantage=recorded[index],
        )
        for index, value in enumerate(applied)
    )
    return TraceRecord(
        reader="fixture",
        source="fixture",
        run_id="fixture-run",
        rows=rows,
        series={
            "reward_recorded": Series(name="reward_recorded", values=applied),
            "reward_applied": Series(
                name="reward_applied", values=applied, weights=(1.0,), components=("correct",)
            ),
            "advantage": Series(name="advantage", values=recorded),
            "selection": Series(name="selection", present=False),
        },
        components={"correct": Series(name="correct", values=applied)},
        access_level="trainer_log",
        access_statement="fixture trainer log",
        policy="strict",
        complete=True,
        completeness_statement="fixture complete",
        subject_ref="sha256:" + "1" * 64,
        depends_on=("digest:training_semantics",),
        metadata=metadata or TraceMetadata(),
    )


def record(*, telemetry: composition.CompositionTelemetry | None = None, **overrides: Any) -> Any:
    tokens = (
        composition.ScalarLossToken("row-0", 1.0, 0.0, 0.0, 1.0, 1.0, 0.2, 0.1),
        composition.ScalarLossToken("row-1", 1.0, 0.0, 0.0, 1.0, -1.0, 0.2, 0.0),
    )
    telemetry = telemetry or composition.CompositionTelemetry(
        {
            0: composition.ScalarLossStep(
                trainer_profile="grpo_ppo_token_mean_kl_v1",
                aggregation_denominator=2.0,
                minimum_denominator=1e-8,
                clip_low=0.8,
                clip_high=1.2,
                kl_coefficient=0.5,
                observed_loss=0.15,
                tokens=tokens,
            )
        }
    )
    fields: dict[str, Any] = {
        "trace": trace(
            metadata=TraceMetadata(
                composition=telemetry,
                applied_weights={"row-0": -0.075, "row-1": -0.075},
            )
        ),
        "estimators": {
            "g-1": EstimatorSpec(
                family="grpo",
                group_centred=True,
                std_normalised=False,
                degenerate_policy="zero",
            )
        },
    }
    fields.update(overrides)
    return composition.CompositionRecord(**fields)


def test_panel_is_discoverable_and_has_a_real_instrument() -> None:
    assert isinstance(composition.PANEL, Panel)
    assert composition.PANEL.section == "trace"
    assert len(composition.PANEL.instruments) == 1
    assert isinstance(composition.PANEL.instruments[0], Instrument)
    assert "trace" in [panel.section for panel in registry.discover()]


def test_advantages_replay_declared_grouping_and_normalisation_as_numeric_agreement() -> None:
    agreement = composition.recompute_advantages(record())
    assert agreement.observed is True
    assert agreement.agreement == 1.0
    assert agreement.reconstructed == (1.0, -1.0)
    assert agreement.recorded == (1.0, -1.0)


def test_advantage_disagreement_keeps_both_numbers_and_is_not_adjusted() -> None:
    checked = record(trace=trace(recorded=(0.0, 0.0)))
    agreement = composition.recompute_advantages(checked)
    assert agreement.agreement == 0.0
    assert agreement.reconstructed == (1.0, -1.0)
    assert agreement.recorded == (0.0, 0.0)


def test_price_arithmetic_delegates_to_the_existing_ledger_implementation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def supplied(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        return "price-result"

    monkeypatch.setattr(composition.advantages, "selection_differential", supplied)
    result = composition.price_differential(record())
    assert result.available is True
    assert result.differential == "price-result"
    assert result.steps_used == (0,)
    assert result.steps_skipped == {}
    assert calls


def stepped_trace(steps: int = 5, weighted: tuple[int, ...] = (1, 3)) -> TraceRecord:
    """Five steps of one two-row group each; applied weights are kept only for ``weighted``."""
    rows = tuple(
        TraceRow(
            index=2 * step + offset,
            step=step,
            group_id=f"g-{step}",
            row_id=f"s{step}-r{offset}",
            components={"correct": float(offset), "bonus": 0.25 * (step + 1) * (1 - offset)},
            reward_applied=float(offset),
            advantage=1.0 - 2.0 * offset,
        )
        for step in range(steps)
        for offset in (0, 1)
    )
    weights = {
        row.row_id: (0.5 if row.row_id.endswith("r0") else -0.5)
        for row in rows
        if row.step in weighted
    }
    base = trace()
    return replace(
        base,
        rows=rows,
        series={
            **base.series,
            "reward_applied": Series(
                name="reward_applied",
                values=tuple(row.reward_applied for row in rows),
                weights=(1.0, 1.0),
                components=("correct", "bonus"),
            ),
        },
        metadata=TraceMetadata(applied_weights=weights or None),
    )


def test_price_differential_uses_the_steps_that_carry_weights_and_names_the_skipped_ones() -> None:
    pytest.importorskip("scipy")
    import numpy as np

    from reward_lens.measure.ledger.price import selection_differential
    from reward_lens.record.schema import SelectionQuantity, SelectionWeights

    record_ = composition.CompositionRecord(trace=stepped_trace())
    result = composition.price_differential(record_)
    assert result is not None
    assert result.available is True
    assert result.partial is True
    assert result.steps_used == (1, 3)
    assert sorted(result.steps_skipped) == [0, 2, 4]
    assert all("applied weight" in why for why in result.steps_skipped.values())
    assert "computed over 2 of 5 steps" in result.reason
    assert "steps 0, 2, 4" in result.reason
    kept = [row for row in record_.trace.rows if row.step in (1, 3)]
    direct = selection_differential(
        np.asarray([[row.components["correct"], row.components["bonus"]] for row in kept]),
        SelectionWeights(
            np.asarray([record_.recorded_weights[row.row_id] for row in kept]),
            SelectionQuantity.APPLIED_WEIGHT,
            "recorded",
        ),
        np.asarray([row.group_id for row in kept], dtype=object),
        ("correct", "bonus"),
    )
    assert result.differential.n_scored == 4
    assert result.differential.n_groups == 2
    assert result.differential.value == pytest.approx(direct.value)


def test_price_differential_with_no_applied_weights_names_the_missing_input_not_none() -> None:
    result = composition.price_differential(
        composition.CompositionRecord(trace=stepped_trace(weighted=()))
    )
    assert result is not None
    assert result.available is False
    assert result.differential is None
    assert "applied weights" in result.reason
    assert sorted(result.steps_skipped) == [0, 1, 2, 3, 4]
    # A join-supplied weight map replaces the trace's, so weights for other rows price nothing.
    other = composition.CompositionRecord(
        trace=stepped_trace(weighted=(1,)), applied_weights={"s9-r0": 0.1}
    )
    refused = composition.price_differential(other)
    assert refused.available is False
    assert "no finite applied weight recorded for 2 of 2 rows" in refused.reason
    assert "steps 0-4" in refused.reason


@pytest.mark.parametrize("package", ["scipy", "numpy"])
def test_price_differential_without_an_optional_package_refuses_and_names_the_extra(
    monkeypatch: pytest.MonkeyPatch, package: str
) -> None:
    monkeypatch.setitem(sys.modules, package, None)
    result = composition.price_differential(composition.CompositionRecord(trace=stepped_trace()))
    assert result is not None
    assert result.available is False
    assert result.differential is None
    assert result.requires_extra == "trace"
    assert package in result.reason
    assert "pip install 'reward-lens[trace]'" in result.reason


def test_the_trace_extra_lists_every_package_the_price_differential_imports() -> None:
    import tomllib

    root = Path(__file__).resolve().parents[2]
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    names = {entry.split(">")[0].split("=")[0].strip() for entry in extras["trace"]}
    assert {"numpy", "scipy"} <= names
    assert set(composition.advantages._PRICE_PACKAGES) <= names


def test_applied_weight_identity_passes_and_failure_carries_both_disagreeing_numbers() -> None:
    passed = composition.check_applied_weight_identity(record())[0]
    assert passed.available is True
    assert passed.passed is True
    failed = composition.check_applied_weight_identity(record(losses={0: 0.9}))[0]
    assert failed.available is True
    assert failed.passed is False
    assert failed.sum_applied_weight == -0.15
    assert failed.negative_loss == -0.9


def test_identity_failure_emits_rl0261_from_an_instrument_entry() -> None:
    entries = composition.CompositionInstrument().run(
        Subject(), Corpus(record(losses={0: 0.9})), context()
    )
    identity = next(
        entry for entry in entries if entry.entry_id == "trace.composition.applied_weight_identity"
    )
    assert identity.kind == "check"
    assert identity.check.passed is False
    findings = composition.findings_for(identity)
    assert len(findings) == 1
    assert findings[0].code == "RL0261"
    assert identity.result["sum_applied_weight"] == -0.15
    assert identity.result["negative_loss"] == -0.9


def test_missing_numerical_loss_data_only_refuses_scalar_level_and_zero_denominator_is_never_reported() -> (
    None
):
    incomplete = record(telemetry=composition.CompositionTelemetry({}))
    entries = composition.CompositionInstrument().run(Subject(), Corpus(incomplete), context())
    scalar = next(entry for entry in entries if entry.entry_id == "trace.composition.scalar_loss")
    assert scalar.kind == "absence"
    assert scalar.absence.missing_access == "no numerical scalar-loss telemetry was recorded"

    zero = record(
        telemetry=composition.CompositionTelemetry(
            {0: replace(record().trace.metadata.composition.steps[0], aggregation_denominator=0.0)}
        )
    )
    zero_entries = composition.CompositionInstrument().run(Subject(), Corpus(zero), context())
    zero_scalar = next(
        entry for entry in zero_entries if entry.entry_id == "trace.composition.scalar_loss"
    )
    assert "denominator is non-positive or unstable" in zero_scalar.absence.missing_access


def test_controls_keep_loss_gradient_and_optimizer_transform_distinct() -> None:
    loss_control = composition.equal_loss_different_gradient()
    optimizer_control = composition.equal_gradient_different_optimizer()
    assert loss_control.same_loss is True
    assert loss_control.left_loss == loss_control.right_loss == 1.0
    assert loss_control.left_gradient == 2.0
    assert loss_control.right_gradient == -2.0
    assert loss_control.measured_training_gradient is False
    assert loss_control.update_equivalence_claimed is False
    assert optimizer_control.same_gradient is True
    assert optimizer_control.transforms_differ is True
    assert optimizer_control.left_control_delta != optimizer_control.right_control_delta
    assert optimizer_control.measured_training_update is False
    assert optimizer_control.update_equivalence_claimed is False


def test_scalar_loss_reconstruction_records_numeric_terms_and_signed_shares() -> None:
    canonical_trace = record().trace
    entries = composition.CompositionInstrument().run(
        Subject(), Corpus(trace=canonical_trace), context()
    )
    scalar = next(entry for entry in entries if entry.entry_id == "trace.composition.scalar_loss")
    assert scalar.kind == "check"
    assert scalar.check.passed is True
    step = scalar.result["steps"][0]
    assert step["reconstructed_loss"] == pytest.approx(0.15)
    assert step["observed_loss"] == pytest.approx(0.15)
    assert step["aggregation_denominator"] == 2.0
    assert step["row_signed_negative_loss_contributions"] == {
        "row-0": pytest.approx(0.4),
        "row-1": pytest.approx(-0.55),
    }
    assert sum(step["row_shares"].values()) == pytest.approx(1.0)


def test_scalar_loss_mismatch_retains_both_numbers_and_missing_observation_is_scoped_absence() -> (
    None
):
    step = record().trace.metadata.composition.steps[0]
    mismatched = record(
        telemetry=composition.CompositionTelemetry({0: replace(step, observed_loss=0.2)})
    )
    entries = composition.CompositionInstrument().run(Subject(), Corpus(mismatched), context())
    scalar = next(entry for entry in entries if entry.entry_id == "trace.composition.scalar_loss")
    assert scalar.kind == "check"
    assert scalar.check.passed is False
    result = scalar.result["steps"][0]
    assert result["reconstructed_loss"] == pytest.approx(0.15)
    assert result["observed_loss"] == pytest.approx(0.2)

    missing = record(
        telemetry=composition.CompositionTelemetry({0: replace(step, observed_loss=None)})
    )
    absent_entries = composition.CompositionInstrument().run(Subject(), Corpus(missing), context())
    absent = next(
        entry for entry in absent_entries if entry.entry_id == "trace.composition.scalar_loss"
    )
    assert absent.kind == "absence"
    assert "did not record the scalar loss" in absent.absence.missing_access


def test_each_material_loss_input_changes_or_refuses_the_scalar_reconstruction() -> None:
    baseline = composition.reconstruct_scalar_loss(record()).steps[0].reconstructed_loss
    step = record().trace.metadata.composition.steps[0]
    first, second = step.tokens
    variants = (
        replace(step, tokens=(replace(first, mask=0.5), second)),
        replace(
            step,
            tokens=(replace(first, log_probability=math.log(1.5), importance_ratio=1.5), second),
        ),
        replace(
            step,
            clip_high=1.4,
            tokens=(replace(first, log_probability=math.log(1.5), importance_ratio=1.5), second),
        ),
        replace(step, aggregation_denominator=4.0),
        replace(step, kl_coefficient=0.75),
        replace(step, tokens=(replace(first, auxiliary_term=0.3), second)),
    )
    for variant in variants:
        rebuilt = composition.reconstruct_scalar_loss(
            record(telemetry=composition.CompositionTelemetry({0: variant}))
        ).steps[0]
        assert rebuilt.available is True
        assert rebuilt.reconstructed_loss != pytest.approx(baseline)

    # A ratio that does not follow from its log probabilities is a disagreement, never an
    # absence: a check that cannot reject is not a check.
    inconsistent_ratio = replace(step, tokens=(replace(first, importance_ratio=1.5), second))
    disagreed = composition.reconstruct_scalar_loss(
        record(telemetry=composition.CompositionTelemetry({0: inconsistent_ratio}))
    ).steps[0]
    assert disagreed.available is True and disagreed.agreement is False
    assert "row 'row-0', token 0" in disagreed.ratio_disagreement
    assert "log probabilities" in disagreed.ratio_disagreement

    inconsistent_advantage = replace(step, tokens=(replace(first, advantage=0.5), second))
    refused_advantage = composition.reconstruct_scalar_loss(
        record(telemetry=composition.CompositionTelemetry({0: inconsistent_advantage}))
    ).steps[0]
    assert refused_advantage.available is False
    assert "recorded trace advantage" in refused_advantage.reason


def test_instrument_without_trace_join_is_an_honest_absence() -> None:
    entries = composition.CompositionInstrument().run(Subject(), Corpus(), context())
    assert len(entries) == 1
    assert entries[0].kind == "absence"
    assert entries[0].entry_id == "trace.composition.trace_join"


def test_discovered_public_panel_refuses_an_actual_trace_without_the_missing_loss_join() -> None:
    panel = next(panel for panel in registry.discover() if panel is composition.PANEL)
    actual_trace = open_trace(Path("tests/fixtures/grpo_run/short"))
    entries = panel.instruments[0].run(Subject(), Corpus(trace=actual_trace), context())
    advantages = next(
        entry for entry in entries if entry.entry_id == "trace.composition.advantages"
    )
    scalar = next(entry for entry in entries if entry.entry_id == "trace.composition.scalar_loss")
    assert advantages.kind == "absence"
    # The join now reads each group's estimator from the trace's own `group_estimators`, so the
    # refusal names the input this fixture really lacks: its abstaining rows have no finite
    # applied reward. Before, every run-record trace was refused for a missing estimator.
    assert "no recorded estimator" not in advantages.absence.missing_access
    assert "lacks a finite applied reward" in advantages.absence.missing_access
    assert scalar.absence.missing_access == "no numerical scalar-loss telemetry was recorded"


def test_policy_gates_and_sampling_correction_scale_only_the_policy_term() -> None:
    """TRL multiplies its entropy/off-policy gates and the vLLM importance-sampling ratio into the
    policy term before it adds beta * KL; the profile records both factors per token."""
    step = record().trace.metadata.composition.steps[0]
    first, second = step.tokens

    def rebuilt(*tokens: Any, **changes: Any) -> Any:
        variant = replace(step, tokens=tokens, **changes)
        return composition.reconstruct_scalar_loss(
            record(telemetry=composition.CompositionTelemetry({0: variant}))
        ).steps[0]

    # Explicit factors of one are the profile as it always was.
    same = rebuilt(replace(first, policy_mask=1.0, sampling_correction=1.0), second)
    assert same.agreement is True and same.reconstructed_loss == pytest.approx(0.15)
    # Halving the first token's policy term: (-0.5 + 0.5 * 0.2 + 0.1) / 2 = -0.15, was -0.4.
    corrected = rebuilt(replace(first, sampling_correction=0.5), second)
    assert corrected.reconstructed_loss == pytest.approx(0.4)
    assert corrected.agreement is False and corrected.observed_loss == pytest.approx(0.15)
    # Gating the second token leaves its KL term: (0 + 0.5 * 0.2) / 2 = 0.05, was 0.55.
    gated = rebuilt(first, replace(second, policy_mask=0.0))
    assert gated.reconstructed_loss == pytest.approx(-0.35)
    refused_gate = rebuilt(replace(first, policy_mask=1.5), second)
    assert not refused_gate.available and "policy mask" in refused_gate.reason
    refused_correction = rebuilt(replace(first, sampling_correction=-0.1), second)
    assert not refused_correction.available and "sampling correction" in refused_correction.reason


def test_a_float32_step_is_compared_at_its_rounding_bound_and_no_wider() -> None:
    step = record().trace.metadata.composition.steps[0]
    exact = composition.reconstruct_scalar_loss(record()).steps[0]
    assert exact.tolerance == 1e-9

    def rebuilt(**changes: Any) -> Any:
        variant = replace(step, **changes)
        return composition.reconstruct_scalar_loss(
            record(telemetry=composition.CompositionTelemetry({0: variant}))
        ).steps[0]

    rounded = rebuilt(precision="float32", observed_loss=0.15 + 1e-7)
    assert 1e-9 < rounded.tolerance < 1e-5 and rounded.agreement is True
    assert rebuilt(observed_loss=0.15 + 1e-7).agreement is False
    assert rebuilt(precision="float32", observed_loss=0.15 + 1e-3).agreement is False
    float32 = composition.CompositionTelemetry({0: replace(step, precision="float32")})
    identity = composition.check_applied_weight_identity(record(telemetry=float32))[0]
    assert identity.passed is True and identity.tolerance == rounded.tolerance


# A group that a float32 trainer pays one total (1.0) through different component splits. Each row
# is (a, b, c) under the weights below: summed in float64 the four totals differ by about 1e-8,
# summed in float32 (as TRL does, weight by weight, left to right) they are all exactly 1.0.
EQUAL_IN_FLOAT32 = (
    (0.0, 0.4, 0.4000000059604645),
    (0.0, 0.8, 0.30000001192092896),
    (0.05, 0.30000001192092896, 0.4000000059604645),
    (0.05, 0.699999988079071, 0.3),
)
WEIGHTS = (1.0, 0.5, 2.0)


def trl_group(
    splits: tuple[tuple[float, ...], ...],
    recorded: tuple[float, ...],
    *,
    precision: str | None = "float32",
    weights: tuple[float, ...] = WEIGHTS,
) -> Any:
    """A record whose totals are built the way the trace layer builds them: in float64."""
    names = tuple("abcdefgh"[: len(weights)])
    totals = []
    for split in splits:
        total = 0.0
        for weight, value in zip(weights, split):
            total += weight * value
        totals.append(total)
    rows = tuple(
        TraceRow(
            index=index,
            step=0,
            group_id="g-1",
            row_id=f"row-{index}",
            components=dict(zip(names, split)),
            reward_applied=totals[index],
            advantage=recorded[index],
        )
        for index, split in enumerate(splits)
    )
    base = trace(recorded=recorded, applied=tuple(totals))
    series = dict(base.series)
    series["reward_applied"] = Series(
        name="reward_applied", values=tuple(totals), weights=weights, components=names
    )
    extra = {"reward_weights": list(weights)}
    if precision is not None:
        extra["advantage_dtype"] = precision
    return composition.CompositionRecord(
        trace=replace(base, rows=rows, series=series),
        estimators={
            "g-1": EstimatorSpec(
                family="grpo",
                group_centred=True,
                std_normalised=True,
                std_epsilon=1e-4,
                std_ddof=1,
                degenerate_policy="keep",
                extra=extra,
            )
        },
    )


def test_totals_equal_in_the_trainers_float32_arithmetic_replay_as_a_zero_advantage() -> None:
    float64_sums = {
        sum(weight * value for weight, value in zip(WEIGHTS, split)) for split in EQUAL_IN_FLOAT32
    }
    assert len(float64_sums) == 4
    agreement = composition.recompute_advantages(trl_group(EQUAL_IN_FLOAT32, (0.0,) * 4))
    assert agreement.reconstructed == (0.0, 0.0, 0.0, 0.0)
    assert agreement.agreement == 1.0
    assert agreement.max_residual == 0.0
    # The same rows from a record that declares float64 arithmetic keep the float64 totals, so the
    # replay is not forced onto the trainer's rounding when the trainer did not round.
    exact = composition.recompute_advantages(
        trl_group(EQUAL_IN_FLOAT32, (0.0,) * 4, precision=None)
    )
    assert max(abs(value) for value in exact.reconstructed) > 1e-5


def test_a_residual_above_float32_roundoff_is_a_disagreement_below_the_old_bound() -> None:
    # 2e-4 is far above float32 roundoff for a zero advantage and far below the 1.5e-2 that the
    # near-constant group's worst-case bound used to allow.
    recorded = (2e-4, 0.0, 0.0, 0.0)
    agreement = composition.recompute_advantages(trl_group(EQUAL_IN_FLOAT32, recorded))
    assert agreement.agreement == pytest.approx(3 / 4)
    assert agreement.max_residual == pytest.approx(2e-4)
    assert agreement.tolerance_at_max_residual < 1e-6
    assert max(agreement.tolerances) < 1e-6


def test_a_float32_trainers_own_rounding_still_agrees_at_the_tightened_tolerance() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(7)
    f32 = np.float32
    splits = tuple(tuple(float(f32(v)) for v in rng.uniform(0, 1, 3)) for _ in range(8))
    for name, group in (("mixed", splits), ("constant", tuple((0.7, 0.0, 0.0) for _ in range(8)))):
        weights = np.asarray(WEIGHTS, dtype=f32)
        per_func = np.asarray(group, dtype=f32)
        totals = (per_func * weights).sum(axis=1, dtype=f32)
        centred = totals - totals.mean(dtype=f32)
        advantages = centred / (totals.std(ddof=1, dtype=f32) + f32(1e-4))
        agreement = composition.recompute_advantages(
            trl_group(group, tuple(float(v) for v in advantages))
        )
        assert agreement.agreement == 1.0, (name, agreement.max_residual, agreement.tolerances[:1])
        assert agreement.max_residual <= agreement.tolerance_at_max_residual


def test_an_undeclared_precision_gap_inside_float32_rounding_is_undecided_not_a_disagreement() -> (
    None
):
    # The float64 totals of these rows differ by about 1e-8, so the exact replay gives advantages
    # of about 1e-4 where a float32 trainer recorded 0.0. Without a declared precision that gap is
    # rounding or error, and the replay says it cannot tell.
    agreement = composition.recompute_advantages(
        trl_group(EQUAL_IN_FLOAT32, (0.0,) * 4, precision=None)
    )
    assert agreement.undecided
    # A row whose replay is exact still agrees; no row is counted as a disagreement.
    assert agreement.agreement in (None, 1.0)
    assert any("declares no precision" in reason for reason in agreement.missing)


def test_an_undeclared_precision_gap_beyond_float32_rounding_is_still_a_disagreement() -> None:
    agreement = composition.recompute_advantages(
        trl_group(EQUAL_IN_FLOAT32, (0.5, 0.0, 0.0, 0.0), precision=None)
    )
    assert 0 not in agreement.undecided
    assert agreement.agreement == 0.0


def _bfloat16_ratio_step(scale: float) -> Any:
    """The baseline step declared bfloat16, with row-0's recorded ratio `scale` x its exp()."""
    step = record().trace.metadata.composition.steps[0]
    first, second = step.tokens
    logp = math.log(1.1)
    return replace(
        step,
        precision="bfloat16",
        tokens=(replace(first, log_probability=logp, importance_ratio=1.1 * scale), second),
    )


def test_a_bfloat16_ratio_twenty_percent_off_is_a_disagreement() -> None:
    rebuilt = composition.reconstruct_scalar_loss(
        record(telemetry=composition.CompositionTelemetry({0: _bfloat16_ratio_step(1.2)}))
    ).steps[0]
    assert rebuilt.available is True and rebuilt.agreement is False
    assert "allowed relative gap 0.031" in rebuilt.ratio_disagreement


def test_a_bfloat16_ratio_within_two_units_of_rounding_agrees_on_the_ratio() -> None:
    rebuilt = composition.reconstruct_scalar_loss(
        record(
            telemetry=composition.CompositionTelemetry({0: _bfloat16_ratio_step(1 + 2 * 2.0**-8)})
        )
    ).steps[0]
    assert rebuilt.available is True
    assert rebuilt.ratio_disagreement == ""


def test_a_trace_with_a_mismatched_ratio_is_rejected() -> None:
    from reward_lens.product.trace._composition import composition_entries

    canonical = record(
        telemetry=composition.CompositionTelemetry({0: _bfloat16_ratio_step(1.2)})
    ).trace
    first = next(iter(canonical.entries()))
    entries = composition_entries(
        canonical, provenance=first.provenance, depends_on=list(first.depends_on)
    )
    (scalar,) = [e for e in entries if e.entry_id == "trace.composition.scalar_loss.step_0"]
    assert scalar.kind == "check" and scalar.check.passed is False
    assert "row 'row-0', token 0" in scalar.result["ratio_disagreement"]
