"""The tap compares its rebuilt loss with the loss TRL returned, and refuses when they differ.

The loss telemetry records per-token terms and weights rebuilt from TRL's own tensors. Those terms
are only worth recording when their aggregate is the loss TRL computed, so every micro-batch
checks that, and a divergence refuses the telemetry instead of recording terms that no longer
describe the trainer. A stub trainer stands in for TRL: no model, no training.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from reward_lens.tap.adapters.trl import TRLTap  # noqa: E402

LOGPS = torch.log(torch.tensor([[0.5, 0.4, 0.3], [0.2, 0.6, 0.7]], dtype=torch.float32))
OLD = LOGPS - 0.1
MASK = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
ADVANTAGES = torch.tensor([1.0, -1.0])


def _trainer() -> SimpleNamespace:
    return SimpleNamespace(
        state=SimpleNamespace(global_step=0),
        args=SimpleNamespace(use_bias_correction_kl=False, steps_per_generation=1),
        model=SimpleNamespace(training=True),
        loss_type="dapo",
        importance_sampling_level="token",
        beta=0.0,
        epsilon_low=0.2,
        epsilon_high=0.2,
        off_policy_mask_threshold=None,
        top_entropy_quantile=1.0,
        use_vllm=False,
        vllm_importance_sampling_correction=False,
        current_gradient_accumulation_steps=1,
        accelerator=SimpleNamespace(num_processes=1),
        max_completion_length=3,
        model_accepts_loss_kwargs=False,
        compute_loss_func=None,
    )


def _trl_dapo_loss() -> float:
    """TRL's token-level dapo loss for the stub batch, written out independently of the tap."""
    ratio = torch.exp(LOGPS - OLD)
    clipped = torch.clamp(ratio, 0.8, 1.2)
    advantages = ADVANTAGES.unsqueeze(1)
    per_token = -torch.min(ratio * advantages, clipped * advantages)
    return float((per_token * MASK).sum() / MASK.sum())


def _record(tap: TRLTap, trainer: SimpleNamespace, loss: float) -> None:
    inputs = {
        tap._loss_key: torch.tensor([0, 1]),
        "completion_mask": MASK,
        "advantages": ADVANTAGES,
        "old_per_token_logps": OLD,
        "num_items_in_batch": MASK.sum(),
    }
    tap._guarded(
        tap._record_loss_call,
        trainer,
        inputs,
        [(LOGPS, torch.zeros_like(LOGPS))],
        torch.tensor(loss),
        inputs["num_items_in_batch"],
    )


def _tap() -> TRLTap:
    tap = TRLTap(run_id="stub", loss_telemetry=True)
    tap._loss_generations = [(0, 2, 0)]
    return tap


def test_a_rebuilt_loss_equal_to_trl_s_records_the_micro_batch() -> None:
    tap, trainer = _tap(), _trainer()
    _record(tap, trainer, _trl_dapo_loss())
    assert tap.adapter_exceptions == 0, tap.adapter_exception_keys
    assert tap.loss_telemetry_refusal == ""
    (micro_batch,) = tap._loss_steps[0].micro_batches
    assert micro_batch["replica_loss"] == pytest.approx(micro_batch["loss"], rel=1e-6)


def test_a_rebuilt_loss_that_differs_from_trl_s_refuses_the_telemetry() -> None:
    tap, trainer = _tap(), _trainer()
    _record(tap, trainer, _trl_dapo_loss() * 1.01)
    assert tap.adapter_exceptions == 0, tap.adapter_exception_keys
    assert "differs from the loss TRL returned" in tap.loss_telemetry_refusal
    assert "step 0" in tap.loss_telemetry_refusal
    # Nothing recorded under the divergence is kept, and later micro-batches are not recorded.
    assert tap._loss_steps == {}
    assert not tap._loss_wanted(trainer, {tap._loss_key: torch.tensor([0, 1])})


def test_a_refusal_survives_a_later_matching_micro_batch() -> None:
    tap, trainer = _tap(), _trainer()
    _record(tap, trainer, _trl_dapo_loss() * 1.01)
    _record(tap, trainer, _trl_dapo_loss())
    assert tap.loss_telemetry_refusal
    assert tap._loss_steps == {}


def test_vespo_under_vllm_importance_sampling_is_refused_before_any_loss_is_rebuilt() -> None:
    """TRL 1.18 masks VESPO's tokens by the vLLM ratio (``token_mask``), which the tap does not
    rebuild. That ratio reaches the batch only with ``use_vllm`` and the correction on, and there
    the tap refuses the telemetry, so a faithful run cannot be called a disagreement."""
    from reward_lens.tap.adapters.trl import _loss_telemetry_refusal

    trainer = _trainer()
    trainer.loss_type = "vespo"
    trainer.get_gamma_weights = lambda **kwargs: None
    assert "vespo" not in _loss_telemetry_refusal(trainer)
    trainer.use_vllm = True
    trainer.vllm_importance_sampling_correction = True
    assert "vespo folds the vLLM importance-sampling ratio" in _loss_telemetry_refusal(trainer)
