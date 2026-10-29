"""TRL 1.16.0 loss telemetry for every ``loss_type`` the trainer implements, against TRL's own loss.

``test_trl116_tap_trace`` covers token-level ``dapo``, the profile the tap recorded first. This
module trains the same toy configuration once per other loss type (and once for ``dapo`` and
``grpo`` at sequence-level importance sampling), on CPU, through the real ``GRPOTrainer``. Each run
reuses its generation (``num_iterations=2``) at a learning rate high enough that the second step's
importance ratios move well away from 1, with ``beta > 0`` and two micro-batches per step, so the
replay is checked where the loss types actually differ: ratios, clipping, the KL term, and the
per-row, per-micro-batch and per-window aggregations.

The oracle is the loss TRL logged, never a recomputation of it. The replay is
``reconstruct_scalar_loss`` on the record ``trace`` reads back; two mutations of that record show
it is not vacuous: declaring another loss type, and replaying with every ratio at 1.
"""

from __future__ import annotations

import dataclasses
import math
import os
import pathlib
from typing import Any

import pytest

torch = pytest.importorskip("torch")
#: The fixture relies on TRL 1.16 generation: under 1.13 every completion runs to the length cap,
#: so the loss types that differ only in their length normalisation coincide and the mutation
#: checks cannot tell them apart.
trl = pytest.importorskip("trl", minversion="1.16")
peft = pytest.importorskip("peft")
datasets = pytest.importorskip("datasets")

from reward_lens.instruments.composition import (  # noqa: E402
    CompositionRecord,
    check_applied_weight_identity,
    reconstruct_scalar_loss,
)
from reward_lens.product.trace.readers import reader_for  # noqa: E402
from reward_lens.record.writer import RecordWriter  # noqa: E402
from reward_lens.tap.adapters.trl import TRL_LOSS_PROFILE, TRL_LOSS_TYPES, TRLTap  # noqa: E402

#: TRL's own test model: a real Qwen3 architecture with random weights, 2.4M parameters.
MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
MODEL_REVISION = "52b2e48b0004586eff92c403efa5ce5547c43a45"
PROMPTS = 2
K = 4
STEPS = 2
GRAD_ACC = 2
SEED = 20261022

#: (loss_type, importance_sampling_level, extra GRPOConfig fields). cispo's cap is ``epsilon_high``
#: itself, not ``1 + epsilon_high``; 1.02 makes it bind on some tokens and not on others.
CASES = {
    "grpo": ("grpo", "token", {}),
    "grpo_sequence": ("grpo", "sequence", {}),
    "dr_grpo": ("dr_grpo", "token", {}),
    "bnpo": ("bnpo", "token", {}),
    "cispo": ("cispo", "token", {"epsilon_high": 1.02}),
    "sapo": ("sapo", "token", {}),
    "luspo": ("luspo", "sequence", {}),
    "vespo": ("vespo", "token", {}),
    "dapo_sequence": ("dapo", "sequence", {}),
}

#: A different loss type to declare in the mutation test, one whose loss differs on these runs.
OTHER = {
    "grpo": "bnpo",
    "dr_grpo": "grpo",
    "bnpo": "luspo",
    "cispo": "dapo",
    "sapo": "grpo",
    "luspo": "grpo",
    "vespo": "cispo",
    "dapo": "luspo",
}


def _pinned_model_snapshot() -> pathlib.Path:
    from huggingface_hub import constants

    snapshot = (
        pathlib.Path(constants.HF_HUB_CACHE)
        / f"models--{MODEL.replace('/', '--')}"
        / "snapshots"
        / MODEL_REVISION
    )
    if not snapshot.is_dir():
        missing = f"pinned validation model {MODEL}@{MODEL_REVISION} is not in the HF cache"
        if os.environ.get("REWARD_LENS_REQUIRE_REAL_SUBJECTS") == "1":
            pytest.fail(missing)
        pytest.skip(missing)
    return snapshot


def length_reward(prompts, completions, completion_ids=None, **kwargs):
    return [len(text) / 16.0 for text in completions]


def _train(root: pathlib.Path, loss_type: str, level: str, extra: dict[str, Any]) -> dict:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    torch.set_num_threads(1)
    snapshot = _pinned_model_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, truncation_side="left", padding_side="left"
    )
    prompts = [f"question {i}: count upward from {i}" for i in range(PROMPTS * STEPS * 2)]
    # The random model never samples its end-of-text token, so every completion would run to
    # max_completion_length, and the per-row, per-micro-batch and per-constant aggregations would
    # coincide. Every eighth token id ends a completion instead: TRL reads the stop ids from the
    # model's generation config for both sampling and the completion mask, so lengths vary.
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True)
    model.generation_config.eos_token_id = [tokenizer.eos_token_id] + list(
        range(0, model.config.vocab_size, 8)
    )
    args = GRPOConfig(
        output_dir=str(root / "trainer"),
        per_device_train_batch_size=PROMPTS * K // GRAD_ACC,
        gradient_accumulation_steps=GRAD_ACC,
        num_generations=K,
        num_iterations=2,
        max_completion_length=16,
        max_steps=STEPS,
        learning_rate=1e-2,
        beta=0.04,
        epsilon=0.05,
        loss_type=loss_type,
        importance_sampling_level=level,
        scale_rewards="group",
        use_vllm=False,
        logging_steps=1,
        report_to=[],
        seed=SEED,
        use_cpu=True,
        save_strategy="no",
        disable_tqdm=True,
        **extra,
    )
    tap = TRLTap(run_id=f"trl116-{loss_type}-{level}", loss_telemetry=True)
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=tap.wrap([length_reward]),
        args=args,
        train_dataset=Dataset.from_dict({"prompt": prompts}),
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
        ),
    )
    tap.attach(trainer)
    trainer.train()
    store = root / "store"
    run = tap.finish(record_root=store)
    RecordWriter(store).write(run)
    return {"store": store, "run": run, "tap": tap, "trainer": trainer}


@pytest.fixture(scope="module", params=sorted(CASES))
def trained(request, tmp_path_factory) -> dict[str, Any]:
    loss_type, level, extra = CASES[request.param]
    out = _train(tmp_path_factory.mktemp(f"trl116_{request.param}"), loss_type, level, extra)
    out.update(case=request.param, loss_type=loss_type, level=level)
    out["record"] = reader_for(out["store"]).read(out["store"], policy="strict")
    return out


def _logged_losses(trainer: Any) -> dict[int, float]:
    return {
        int(entry["step"]) - 1: float(entry["loss"])
        for entry in trainer.state.log_history
        if "loss" in entry
    }


def _with_steps(record: Any, change) -> CompositionRecord:
    """The record with every step's telemetry passed through ``change``."""
    composition = record.metadata.composition
    steps = {k: change(v) for k, v in composition.steps.items()}
    metadata = dataclasses.replace(
        record.metadata, composition=dataclasses.replace(composition, steps=steps)
    )
    return CompositionRecord(trace=dataclasses.replace(record, metadata=metadata))


def test_every_trl_loss_type_is_recorded_not_refused(trained):
    assert set(TRL_LOSS_TYPES) == {loss_type for loss_type, _, _ in CASES.values()}
    envelope = trained["run"].lineage.extra["trace_metadata"]["composition"]
    assert envelope["refused"] is None, envelope["refused"]
    assert envelope["trainer_profile"] == TRL_LOSS_PROFILE
    assert sorted(int(k) for k in envelope["steps"]) == list(range(STEPS))
    for entry in envelope["steps"].values():
        assert entry["loss_type"] == trained["loss_type"]
        assert entry["importance_sampling_level"] == trained["level"]
        assert len(entry["micro_batches"]) == GRAD_ACC
        assert "micro_batch" in entry["columns"]
        for mb in entry["micro_batches"]:
            # The tap's float32 replica of TRL's loss equals the loss TRL returned.
            assert math.isclose(mb["replica_loss"], mb["loss"], rel_tol=1e-5, abs_tol=1e-8), mb


def test_ratios_move_off_one_on_the_reused_generation(trained):
    telemetry = trained["record"].metadata.composition.steps
    off = {
        step: max(abs(t.importance_ratio - 1.0) for t in s.tokens) for step, s in telemetry.items()
    }
    assert off[1] > 1e-3, off


def test_completion_lengths_vary(trained):
    lengths = {}
    for step in trained["record"].metadata.composition.steps.values():
        for token in step.tokens:
            lengths[token.row_id] = lengths.get(token.row_id, 0.0) + token.mask
    assert len(set(lengths.values())) > 2, lengths


def test_reconstructed_scalar_loss_equals_trls_logged_loss(trained):
    rebuilt = reconstruct_scalar_loss(CompositionRecord(trace=trained["record"]))
    assert rebuilt.available, [s.reason for s in rebuilt.steps]
    logged = _logged_losses(trained["trainer"])
    assert [s.step for s in rebuilt.steps] == list(range(STEPS))
    for step in rebuilt.steps:
        assert step.agreement is True, (step.reconstructed_loss, step.observed_loss, step.tolerance)
        # cispo and vespo multiply by the log-probability, so the scale is the loss's own.
        assert 1e-9 <= step.tolerance < 1e-4 * max(1.0, abs(step.observed_loss))
        assert abs(step.reconstructed_loss - logged[step.step]) <= step.tolerance


def test_the_applied_weight_identity_holds_on_every_step(trained):
    results = check_applied_weight_identity(CompositionRecord(trace=trained["record"]))
    assert [r.step for r in results] == list(range(STEPS))
    for result in results:
        assert result.available and result.passed, result


def test_declaring_another_loss_type_fails_the_replay(trained):
    other = OTHER[trained["loss_type"]]
    rebuilt = reconstruct_scalar_loss(
        _with_steps(trained["record"], lambda s: dataclasses.replace(s, loss_type=other))
    )
    assert rebuilt.available
    assert any(step.agreement is False for step in rebuilt.steps), [
        (s.reconstructed_loss, s.observed_loss) for s in rebuilt.steps
    ]


def test_a_replay_with_every_ratio_at_one_fails_on_the_reused_step(trained):
    def unit_ratio(step):
        tokens = tuple(
            dataclasses.replace(t, old_log_probability=t.log_probability, importance_ratio=1.0)
            for t in step.tokens
        )
        return dataclasses.replace(step, tokens=tokens)

    rebuilt = reconstruct_scalar_loss(_with_steps(trained["record"], unit_ratio))
    by_step = {s.step: s for s in rebuilt.steps}
    assert by_step[1].available and by_step[1].agreement is False, by_step[1]
