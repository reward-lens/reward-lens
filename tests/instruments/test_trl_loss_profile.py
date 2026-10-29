"""``trl_grpo_loss_v1``: the replay of TRL 1.16.0's loss types on hand-written telemetry.

Two rows of one micro-batch: row-0 (advantage +1) has one token with ratio ``exp(0.1)``, inside
the clip; row-1 (advantage -1) has two tokens with ratio ``exp(-0.3)``, below ``1 - 0.2``, so the
clipped losses hold it at 0.8. Each expected loss below is TRL's formula written out by hand.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from reward_lens.instruments import composition
from reward_lens.product.trace.record import TraceMetadata, TraceRecord, TraceRow

PARAMETERS = {
    "epsilon_low": 0.2,
    "epsilon_high": 0.2,
    "max_completion_length": 4.0,
    "sapo_temperature_pos": 1.0,
    "sapo_temperature_neg": 1.05,
    "vespo_k_pos": 2.0,
    "vespo_lambda_pos": 3.0,
    "vespo_k_neg": 3.0,
    "vespo_lambda_neg": 2.0,
}
LP = (-1.0, -2.0, -0.5)  # log-probabilities of row-0's token and row-1's two tokens
R0, R1 = math.exp(0.1), math.exp(-0.3)


def _tokens(level: str = "token") -> tuple[composition.ScalarLossToken, ...]:
    def token(row: str, lp: float, log_ratio: float, advantage: float, ratio: float):
        return composition.ScalarLossToken(row, 1.0, lp, lp - log_ratio, ratio, advantage, 0.0, 0.0)

    return (
        token("row-0", LP[0], 0.1, 1.0, R0),
        token("row-1", LP[1], -0.3, -1.0, R1),
        token("row-1", LP[2], -0.3, -1.0, R1),
    )


def _record(kind: str, observed: float, **changes) -> composition.CompositionRecord:
    step = composition.ScalarLossStep(
        trainer_profile="trl_grpo_loss_v1",
        aggregation_denominator=math.nan,
        minimum_denominator=1e-8,
        clip_low=0.8,
        clip_high=1.2,
        kl_coefficient=0.0,
        observed_loss=observed,
        tokens=_tokens(),
        loss_type=kind,
        loss_parameters=PARAMETERS,
        micro_batches=(
            {"rows": 2.0, "accumulation_steps": 1.0, "divisor": 1.0, "normalizer": 3.0},
        ),
    )
    step = replace(step, **changes)
    rows = tuple(
        TraceRow(index=i, step=0, group_id="g", row_id=f"row-{i}", advantage=a)
        for i, a in enumerate((1.0, -1.0))
    )
    trace = TraceRecord(
        reader="fixture",
        source="fixture",
        run_id="fixture-run",
        rows=rows,
        series={},
        components={},
        access_level="trainer_log",
        access_statement="fixture",
        policy="strict",
        complete=True,
        completeness_statement="fixture",
        subject_ref="sha256:" + "1" * 64,
        depends_on=("digest:training_semantics",),
        metadata=TraceMetadata(composition=composition.CompositionTelemetry({0: step})),
    )
    return composition.CompositionRecord(trace=trace)


def _sapo(ratio: float, advantage: float) -> float:
    t = 1.0 if advantage > 0 else 1.05
    return 4.0 / t * advantage / (1.0 + math.exp(-t * (ratio - 1.0)))


def _vespo(log_w: float, advantage: float) -> float:
    k, lam = (2.0, 3.0) if advantage >= 0 else (3.0, 2.0)
    return math.exp(lam + k * log_w - lam * math.exp(log_w))


CLIPPED = (-R0, 0.8, 0.8)  # per-token loss -min(r A, clip(r) A)
EXPECTED = {
    "grpo": (CLIPPED[0] / 1 + (CLIPPED[1] + CLIPPED[2]) / 2) / 2,
    "bnpo": sum(CLIPPED) / 3,
    "dr_grpo": sum(CLIPPED) / (2 * 4),
    "luspo": sum(CLIPPED) / 2,
    "dapo": sum(CLIPPED) / 3,
    "cispo": (-0.2 * 1.0 * LP[0] + 0.2 * LP[1] + 0.2 * LP[2]) / 3,
    "sapo": (-_sapo(R0, 1.0) / 1 + (-_sapo(R1, -1.0) * 2) / 2) / 2,
    "vespo": (-_vespo(0.1, 1.0) * LP[0] + _vespo(-0.6, -1.0) * LP[1] + _vespo(-0.6, -1.0) * LP[2])
    / 3,
}


@pytest.mark.parametrize("loss_type", sorted(EXPECTED))
def test_each_loss_type_replays_trls_formula(loss_type: str) -> None:
    rebuilt = composition.reconstruct_scalar_loss(_record(loss_type, EXPECTED[loss_type]))
    (step,) = rebuilt.steps
    assert step.available, step.reason
    assert step.agreement is True, (step.reconstructed_loss, EXPECTED[loss_type])


@pytest.mark.parametrize("loss_type", sorted(EXPECTED))
def test_a_loss_off_by_one_percent_fails(loss_type: str) -> None:
    rebuilt = composition.reconstruct_scalar_loss(_record(loss_type, EXPECTED[loss_type] * 1.01))
    assert rebuilt.steps[0].agreement is False


def test_sequence_level_ratios_are_the_rows_mean_log_ratio() -> None:
    seq = tuple(replace(t, importance_ratio=R0 if t.row_id == "row-0" else R1) for t in _tokens())
    # Same per-token log ratios within each row, so the sequence ratio equals the token one and a
    # faithful record agrees.
    rebuilt = composition.reconstruct_scalar_loss(
        _record("grpo", EXPECTED["grpo"], importance_sampling_level="sequence", tokens=seq)
    )
    assert rebuilt.steps[0].agreement is True
    assert rebuilt.steps[0].ratio_disagreement == ""
    # Row 1's log ratios now average -0.4, so its recorded ratio exp(-0.3) is not the row's mean:
    # the step is checked and disagrees, naming the row, rather than being left unchecked.
    skewed = seq[:2] + (replace(seq[2], old_log_probability=seq[2].log_probability + 0.5),)
    rebuilt = composition.reconstruct_scalar_loss(
        _record("grpo", EXPECTED["grpo"], importance_sampling_level="sequence", tokens=skewed)
    )
    assert rebuilt.steps[0].available
    assert rebuilt.steps[0].agreement is False
    assert "importance ratio of row 'row-1'" in rebuilt.steps[0].ratio_disagreement


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"loss_type": "ppo"}, "unsupported TRL loss_type"),
        ({"importance_sampling_level": "row"}, "unsupported importance-sampling level"),
        ({"micro_batches": ()}, "declares no micro-batches"),
        ({"loss_parameters": {"epsilon_low": 0.2}}, "lacks a finite parameter"),
    ],
)
def test_an_incomplete_declaration_is_unavailable_not_guessed(changes, reason) -> None:
    rebuilt = composition.reconstruct_scalar_loss(_record("grpo", EXPECTED["grpo"], **changes))
    assert not rebuilt.steps[0].available
    assert reason in rebuilt.steps[0].reason


def test_a_token_naming_an_undeclared_micro_batch_is_unavailable() -> None:
    tokens = _tokens()[:2] + (replace(_tokens()[2], micro_batch=1),)
    rebuilt = composition.reconstruct_scalar_loss(_record("bnpo", EXPECTED["bnpo"], tokens=tokens))
    assert "undeclared micro-batch" in rebuilt.steps[0].reason
