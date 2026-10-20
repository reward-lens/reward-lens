"""Compare rung four on TRL 1.16.0 with a PEFT LoRA policy, on CPU.

A real ``GRPOTrainer`` over TRL's own tiny Qwen3 test model with a rank-8 LoRA adapter:
one frozen generation of 2 prompts x 4 completions, a null replay, a candidate and a
placebo, each one GRPO update from the restored start.
"""

from __future__ import annotations

import copy
import importlib.metadata
import os
import pathlib
import random
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from reward_lens.learning.contracts import EIGHT_OBJECTS, TrainerProfile
from reward_lens.learning.contracts.errors import TrainerUnsupported
from reward_lens.learning.intervention.swap import (
    Intervention,
    MaterializedBatch,
    ScoredReplayBundle,
    SwapArm,
    TRL116PeftStateAdapter,
    capture_state,
    restore_state,
    run_swap,
    same_start,
)

MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
MODEL_REVISION = "52b2e48b0004586eff92c403efa5ce5547c43a45"
PROMPTS = ("question 0: count upward from 0", "question 1: count upward from 1")
K = 4
TARGETS = ("q_proj", "v_proj")
SEED = 20261021
INTERVENTIONS = {
    "null": Intervention("null", (0.0,)),
    # Lifts the first completion of every group above its peers: a real change of rank.
    "candidate": Intervention("candidate", (1.5, 0.0, 0.0, 0.0)),
    # A constant shift, which group-normalised GRPO advantages are invariant to.
    "placebo": Intervention("placebo", (0.5,)),
}


def _profile(**overrides: Any) -> TrainerProfile:
    fields = {
        "version": "1.16.0",
        "mutable_objects": EIGHT_OBJECTS,
        "fingerprint": "cpu-tiny-qwen3-lora-r8",
        "adapter": "trl116_peft",
    }
    fields.update(overrides)
    return TrainerProfile(**fields)


def test_profile_accepts_1_16_0_only_for_the_peft_adapter() -> None:
    assert _profile().version == "1.16.0"
    assert TrainerProfile("1.10.0", EIGHT_OBJECTS, "pinned").adapter == "trl110"
    with pytest.raises(TrainerUnsupported) as refused:
        TrainerProfile("1.16.0", EIGHT_OBJECTS, "pinned")
    assert str(refused.value) == (
        "TRAINER_UNSUPPORTED: TRL version '1.16.0'; expected '1.10.0'; install trl==1.10.0"
    )
    with pytest.raises(TrainerUnsupported, match="expected '1.16.0'"):
        _profile(version="1.10.0")
    with pytest.raises(ValueError, match="unknown controlled-update adapter"):
        _profile(adapter="trl999")


@pytest.mark.parametrize(
    "args",
    [
        SimpleNamespace(use_liger_kernel=True, liger_kernel_config=None),
        SimpleNamespace(
            use_liger_kernel=False, liger_kernel_config={"fused_linear_cross_entropy": True}
        ),
    ],
)
def test_peft_adapter_refuses_liger_and_fused_loss(args: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="divergent fused loss"):
        TRL116PeftStateAdapter(SimpleNamespace(args=args, fused_loss=False))
    with pytest.raises(ValueError, match="divergent fused loss"):
        TRL116PeftStateAdapter(
            SimpleNamespace(args=SimpleNamespace(use_liger_kernel=False), fused_loss=True)
        )


def _pinned_model_snapshot() -> pathlib.Path:
    from huggingface_hub import constants

    snapshot = (
        pathlib.Path(constants.HF_HUB_CACHE)
        / f"models--{MODEL.replace('/', '--')}"
        / "snapshots"
        / MODEL_REVISION
    )
    if not snapshot.is_dir():
        pytest.skip(f"pinned validation model {MODEL}@{MODEL_REVISION} is not in the HF cache")
    return snapshot


def _build(root: pathlib.Path) -> tuple[Any, dict[str, int]]:
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    if importlib.metadata.version("trl") != "1.16.0":
        pytest.skip("the PEFT controlled update is pinned to trl==1.16.0")
    # The repository's test helper package is named ``packaging``. Remove only
    # that test root before datasets imports the third-party distribution.
    tests_root = pathlib.Path(__file__).parents[1].resolve()
    sys.path[:] = [
        entry for entry in sys.path if pathlib.Path(entry or ".").resolve() != tests_root
    ]
    import numpy as np
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    snapshot = _pinned_model_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, truncation_side="left", padding_side="left"
    )
    calls = {"source": 0}

    def reward(prompts, completions, completion_ids=None, **kwargs):
        calls["source"] += 1
        # Alternating values give every group within-group variance, so the null
        # replay is a real nonzero update.
        return [float(index % 2) for index, _ in enumerate(completions)]

    trainer = GRPOTrainer(
        model=str(snapshot),
        reward_funcs=reward,
        args=GRPOConfig(
            output_dir=str(root / "trainer"),
            model_init_kwargs={"revision": MODEL_REVISION, "local_files_only": True},
            per_device_train_batch_size=len(PROMPTS) * K,
            num_generations=K,
            max_completion_length=16,
            max_steps=1,
            learning_rate=1e-3,
            use_vllm=False,
            logging_strategy="no",
            report_to=[],
            seed=SEED,
            use_cpu=True,
            optim="adamw_torch",
            save_strategy="no",
            disable_tqdm=True,
        ),
        train_dataset=Dataset.from_dict({"prompt": list(PROMPTS)}),
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=8, lora_alpha=16, target_modules=list(TARGETS), task_type="CAUSAL_LM"
        ),
    )
    assert trainer.accelerator.device.type == "cpu"
    trainer.create_optimizer_and_scheduler(num_training_steps=1)
    return trainer, calls


def _reference_update(adapter: TRL116PeftStateAdapter, replay: ScoredReplayBundle) -> Any:
    """TRL's own buffered path: ``training_step`` draws through ``_prepare_inputs``."""
    trainer = adapter.trainer
    wrapped = trainer.reward_funcs
    trainer.reward_funcs = list(adapter._original_reward_funcs)
    trainer._generate = lambda prompts: copy.deepcopy(replay.generation_payload)
    try:
        trainer.training_step(trainer.model, [dict(row) for row in replay.batch.rows], None)
        trainer.optimizer.step()
        trainer.lr_scheduler.step()
        trainer.optimizer.zero_grad(set_to_none=True)
        return adapter.adapter_weights
    finally:
        del trainer._generate
        trainer.reward_funcs = wrapped


@pytest.fixture(scope="module")
def swapped(tmp_path_factory) -> dict[str, Any]:
    trainer, calls = _build(tmp_path_factory.mktemp("cu116"))
    adapter = TRL116PeftStateAdapter(trainer)
    profile = _profile()
    baseline = capture_state(adapter, profile)
    first_snapshot = adapter.adapter_weights
    private_before = adapter.private_profile_digest()
    starts: dict[str, str] = {}
    posts: dict[str, Any] = {}
    replays: list[ScoredReplayBundle] = []

    def arm(name: str) -> SwapArm:
        def apply(host: TRL116PeftStateAdapter, supplied: ScoredReplayBundle) -> Any:
            starts[name] = capture_state(host, profile).digest()
            replays.append(supplied)
            witness = host.run_one_update(replay=supplied, intervention=INTERVENTIONS[name])
            posts[name] = host.adapter_weights
            return witness

        return SwapArm(name, apply)

    # TRL's sampler hands GRPO each prompt repeated once per generation, in groups.
    batch = MaterializedBatch(tuple({"prompt": prompt} for prompt in PROMPTS for _ in range(K)))
    result = run_swap(
        batch, [arm("candidate"), arm("placebo")], profile, trainer=adapter, null=arm("null")
    )
    after_swap = capture_state(adapter, profile).digest()
    reference = _reference_update(adapter, replays[0])
    restore_state(adapter, baseline, profile)
    return {
        "trainer": trainer,
        "adapter": adapter,
        "profile": profile,
        "baseline": baseline,
        "first_snapshot": first_snapshot,
        "private_before": private_before,
        "starts": starts,
        "posts": posts,
        "replays": replays,
        "result": result,
        "after_swap": after_swap,
        "reference": reference,
        "source_calls": calls["source"],
    }


def test_capture_then_restore_gives_an_identical_digest(swapped) -> None:
    adapter, profile, baseline = swapped["adapter"], swapped["profile"], swapped["baseline"]
    # The reference update moved every object; restore must bring all eight back.
    restored = capture_state(adapter, profile)
    assert restored.digest() == baseline.digest()
    assert same_start(restored, baseline).valid
    assert set(restored.values) == set(EIGHT_OBJECTS)
    assert adapter.private_profile_digest() == swapped["private_before"]


def test_each_arm_starts_from_the_same_digest(swapped) -> None:
    starts = swapped["starts"]
    assert set(starts) == {"null", "candidate", "placebo"}
    assert set(starts.values()) == {swapped["baseline"].digest()}


def test_run_swap_returns_the_trainer_to_its_start_digest(swapped) -> None:
    result = swapped["result"]
    assert result.start_digest == swapped["baseline"].digest() == result.final_digest
    assert swapped["after_swap"] == swapped["baseline"].digest()
    assert result.profile.adapter == "trl116_peft"
    assert "mechanism conformance" in result.statement
    assert "not a behavioural result" in result.statement
    for _, witness in result.arms:
        assert witness["during_digest"] != witness["restored_digest"]
        assert {"adapter_weights", "adam_moments", "scheduler_counter"}.issubset(
            witness["changed_objects"]
        )


def test_the_snapshot_holds_only_the_lora_tensors(swapped) -> None:
    trainer, snapshot = swapped["trainer"], swapped["first_snapshot"]
    layers = trainer.model.get_base_model().config.num_hidden_layers
    assert len(snapshot) == layers * len(TARGETS) * 2
    assert all(".lora_A." in name or ".lora_B." in name for name in snapshot)
    assert all(tensor.device.type == "cpu" for tensor in snapshot.values())
    assert {tuple(t.shape)[0] for n, t in snapshot.items() if ".lora_A." in n} == {8}
    lora = sum(tensor.numel() for tensor in snapshot.values())
    total = sum(parameter.numel() for parameter in trainer.model.parameters())
    assert lora < total // 10
    moments = swapped["baseline"].values["adam_moments"]
    assert len(trainer.optimizer.param_groups[0]["params"]) + sum(
        len(group["params"]) for group in trainer.optimizer.param_groups[1:]
    ) == len(snapshot)
    assert set(moments) == {"state", "param_groups"}


def test_null_replay_reproduces_trls_own_update(swapped) -> None:
    import torch

    null, reference, start = (
        swapped["posts"]["null"],
        swapped["reference"],
        swapped["first_snapshot"],
    )
    assert set(null) == set(reference)
    moved = sum(float((null[name] - start[name]).abs().sum()) for name in null)
    assert moved > 0.0
    for name in null:
        torch.testing.assert_close(null[name], reference[name], rtol=1e-5, atol=1e-6)


def test_placebo_is_a_first_class_arm_and_matches_null(swapped) -> None:
    import torch

    result, posts = swapped["result"], swapped["posts"]
    assert result.arm_order == ("null", "candidate", "placebo")
    assert "placebo" in dict(result.arms)
    for name in posts["null"]:
        torch.testing.assert_close(
            posts["placebo"][name], posts["null"][name], rtol=1e-5, atol=1e-6
        )
    assert any(
        not torch.allclose(posts["candidate"][name], posts["null"][name], rtol=1e-5, atol=1e-6)
        for name in posts["null"]
    )


def test_one_generation_one_source_score_one_replay(swapped) -> None:
    adapter, replays = swapped["adapter"], swapped["replays"]
    assert adapter.generation_count == 1
    assert swapped["source_calls"] - 1 == adapter.source_scorer_count == 1
    assert {replay.digest for replay in replays} == {replays[0].digest}
    witnesses = dict(swapped["result"].arms)
    assert len({witnesses[name]["value"]["loss_input_digest"] for name in witnesses}) == 1


def test_profile_must_bind_the_adapter(swapped) -> None:
    adapter = swapped["adapter"]
    with pytest.raises(ValueError, match="does not bind 'trl116_peft'"):
        run_swap(
            MaterializedBatch(({"prompt": PROMPTS[0]},)),
            [SwapArm("placebo", lambda host, batch: None)],
            TrainerProfile("1.10.0", EIGHT_OBJECTS, "pinned"),
            trainer=adapter,
            null=SwapArm("null", lambda host, batch: None),
        )
