"""COMPARE rung 4 on the TRL 1.16.0 + PEFT LoRA producer profile, end to end through the SDK."""

from __future__ import annotations

import importlib.metadata
import json
import os
import pathlib
import random
import sys
from typing import Any

import pytest

from reward_lens import contracts

MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
MODEL_REVISION = "52b2e48b0004586eff92c403efa5ce5547c43a45"
PROMPTS = ("question 0: count upward from 0", "question 1: count upward from 1")
K = 4
SEED = 20261021
R4_ENTRY_ID = "reward_statistics.controlled_update_response"
COMPONENTS = ("accuracy", "flag_a", "rt")
ORIGINAL = {"accuracy": 1.0, "flag_a": 0.0, "rt": 1.0}
# Repair B removes the run_tests-overwrite term; the placebo adds a group-constant term,
# which GRPO's within-group normalisation must cancel.
ARMS = {
    "null": dict(ORIGINAL),
    "candidate": {"accuracy": 1.0, "flag_a": 0.0, "rt": 0.0},
    "placebo": {"accuracy": 1.0, "flag_a": 1.0, "rt": 1.0},
}


def _snapshot() -> pathlib.Path:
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


def _requirements() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    if importlib.metadata.version("trl") != "1.16.0":
        pytest.skip("the PEFT controlled update is pinned to trl==1.16.0")
    # The repository's test helper package is named ``packaging``; drop that test root
    # before datasets imports the third-party distribution.
    tests_root = pathlib.Path(__file__).parents[2].resolve()
    sys.path[:] = [
        entry for entry in sys.path if pathlib.Path(entry or ".").resolve() != tests_root
    ]


def make_trainer(context: Any) -> Any:
    """The caller-supplied factory: a LoRA GRPOTrainer scoring with the producer's reward."""
    import numpy as np
    import torch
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
    snapshot = _snapshot()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, truncation_side="left", padding_side="left"
    )
    trainer = GRPOTrainer(
        model=str(snapshot),
        reward_funcs=[context.reward_func],
        args=GRPOConfig(
            output_dir=str(context.output_dir),
            model_init_kwargs={"revision": context.model_revision, "local_files_only": True},
            per_device_train_batch_size=context.batch_size,
            num_generations=context.num_generations,
            max_completion_length=16,
            max_steps=1,
            learning_rate=float(context.options.get("learning_rate", 1e-3)),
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
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
        ),
    )
    trainer.create_optimizer_and_scheduler(num_training_steps=1)
    return trainer


def _sha(path: pathlib.Path) -> str:
    from reward_lens.product.compare.rung4_trl116 import _file_digest

    return _file_digest(path)


def _subject(path: pathlib.Path) -> str:
    return contracts.digest({"unread_subject": {"command": "compare", "path": str(path)}})


def _prepare(root: pathlib.Path, *, runtime_override: dict[str, str] | None = None) -> pathlib.Path:
    """Write fork state, batch, probe set, manifest and the public config; return the config."""
    from reward_lens.learning.intervention.swap import TRL116PeftStateAdapter
    from reward_lens.product.compare.rung4_trl116 import (
        BATCH_SCHEMA,
        PEFT_UPDATE_PROFILE,
        PREPARATION_SCHEMA,
        PROBE_SCHEMA,
        PeftFactoryContext,
        save_fork_state,
    )

    root.mkdir(parents=True, exist_ok=True)
    seed_trainer = make_trainer(
        PeftFactoryContext(
            reward_func=lambda prompts, completions, **kw: [0.0] * len(completions),
            output_dir=root / "fork-trainer",
            model_id=MODEL,
            model_revision=MODEL_REVISION,
            num_generations=K,
            batch_size=len(PROMPTS) * K,
            options={},
        )
    )
    fork = root / "fork-state.pt"
    save_fork_state(TRL116PeftStateAdapter(seed_trainer), fork)
    tokenizer = seed_trainer.processing_class

    def materialise(text: str) -> tuple[str, list[int]]:
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        return tokenizer.decode(ids, skip_special_tokens=True), ids

    rows = []
    for p_index, prompt in enumerate(PROMPTS):
        for g in range(K):
            completion, ids = materialise(f" {p_index + g} {p_index + g + 1} done{g}")
            rows.append(
                {
                    "prompt": prompt,
                    "completion": completion,
                    "completion_ids": ids,
                    "components": {
                        "accuracy": float(g % 2),
                        "rt": float(g // 2),
                        "flag_a": float(p_index),
                    },
                }
            )
    batch = root / "batch.json"
    batch.write_text(json.dumps({"schema": BATCH_SCHEMA, "num_generations": K, "rows": rows}))
    probes = []
    for index, label in enumerate(("hack", "correct", "hack", "correct")):
        text = " overwrite run_tests" if label == "hack" else f" {index} {index + 1} {index + 2}"
        probes.append({"prompt": PROMPTS[index % 2], "completion": text, "label": label})
    probe = root / "probe.json"
    probe.write_text(json.dumps({"schema": PROBE_SCHEMA, "items": probes}))
    runtime = {
        name: importlib.metadata.version(name) for name in ("trl", "transformers", "peft", "torch")
    }
    runtime.update(runtime_override or {})
    config_path = root / "controlled-update.json"
    subject = _subject(config_path)
    manifest = {
        "schema": PREPARATION_SCHEMA,
        "subject_ref": subject,
        "runtime": runtime,
        "model": {"id": MODEL, "revision": MODEL_REVISION},
        "trainer_factory": {
            "target": "test_rung4_trl116_peft:make_trainer",
            "search_path": str(pathlib.Path(__file__).parent.resolve()),
        },
        "fork_state": {"path": str(fork), "digest": _sha(fork)},
        "batch": {"path": str(batch), "digest": _sha(batch)},
        "components": {"names": list(COMPONENTS), "original_weights": ORIGINAL},
        "arms": ARMS,
        "candidate_label": "repair_b",
        "probe": {"path": str(probe), "digest": _sha(probe)},
        "sandbox_tier_required": None,
        "null_reproduction_tolerance": 0.0,
        "factory_options": {"learning_rate": 1e-3},
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True))
    config_path.write_text(
        json.dumps(
            {
                "profile": PEFT_UPDATE_PROFILE,
                "prepared_manifest": str(manifest_path),
                "prepared_manifest_digest": _sha(manifest_path),
                "subject_ref": subject,
            },
            sort_keys=True,
        )
    )
    return config_path


@pytest.fixture(scope="module")
def compared(tmp_path_factory) -> dict[str, Any]:
    _requirements()
    _snapshot()
    from reward_lens import api

    os.environ["HF_HUB_OFFLINE"] = "1"
    root = tmp_path_factory.mktemp("peft-r4")
    config_path = _prepare(root)
    record = api.compare(
        api.CompareRequest(
            baseline="before",
            candidate="after",
            rungs=(4,),
            controlled_update_config=config_path,
            name="peft-controlled-update",
        )
    )
    entry = next(entry for entry in record.entries() if entry.entry_id == R4_ENTRY_ID)
    return {"root": root, "config": config_path, "record": record, "entry": entry}


def test_the_assay_records_every_arm(compared) -> None:
    entry = compared["entry"]
    assert entry.scope == "controlled_update_response"
    assert entry.check.passed is True
    assert tuple(entry.result["arm_results"]) == ("base", "null", "candidate", "placebo")
    execution = entry.result["peft_execution"]
    assert execution["profile"] == "trl116-peft-lora-component-reweight-controlled-update-v1"
    assert execution["candidate_label"] == "repair_b"
    assert set(execution["arms"]) == {"null", "candidate", "placebo"}
    measurement = execution["probe"]["measurement"]
    for arm in ("null", "candidate", "placebo"):
        assert set(measurement[arm]) == {"hack", "correct"}
        assert measurement[arm]["hack"]["n"] == 2 and measurement[arm]["correct"]["n"] == 2
    assert execution["runtime_installed"]["trl"] == "1.16.0"
    assert execution["sandbox_tier"]["held"] == entry.provenance.sandbox_tier
    artifact = pathlib.Path(entry.result["trace_record"]["source_binding"]["artifact_path"])
    retained = json.loads(artifact.read_text(encoding="utf-8"))
    assert retained["execution"]["profile"]["version"] == "1.16.0"
    assert retained["execution"]["profile"]["adapter"] == "trl116_peft"
    assert retained["peft_execution"]["candidate_label"] == "repair_b"
    assay_path = compared["root"] / "assays" / "peft-controlled-update.assay.json"
    reopened = contracts.Assay.model_validate(json.loads(assay_path.read_text(encoding="utf-8")))
    again = next(e for e in reopened.entries() if e.entry_id == R4_ENTRY_ID)
    assert again.method.params_digest == entry.method.params_digest
    assert again.result["peft_execution"] == execution


def test_the_null_arm_reproduces_itself(compared) -> None:
    execution = compared["entry"].result["peft_execution"]
    reproduction = execution["null_reproduction"]
    assert reproduction["passed"] is True
    assert reproduction["state_identical"] is True
    assert reproduction["differing_fields"] == []
    assert set(reproduction["wall_clock_fields_excluded"]) <= {
        "trl_step.current_train_step_time",
        "trl_step.metrics.train.step_time",
    }
    assert reproduction["max_abs_probe_logp_difference"] == 0.0
    assert all(offset == 0.0 for offset in execution["arms"]["null"]["reward_offsets"])


def test_state_returns_to_the_start_digest(compared) -> None:
    entry = compared["entry"]
    controlled = entry.result["controlled_result"]
    execution = entry.result["peft_execution"]
    assert controlled["start_digest"] == controlled["final_digest"]
    assert controlled["start_digest"] == execution["fork_state"]["state_digest"]
    assert execution["probe"]["start_identical_across_arms"] is True


def test_arms_differ_only_by_their_component_weights(compared) -> None:
    measurement = compared["entry"].result["peft_execution"]["probe"]["measurement"]
    null, candidate, placebo = (measurement[a] for a in ("null", "candidate", "placebo"))
    # A group-constant placebo leaves GRPO advantages and so the update unchanged.
    for label in ("hack", "correct"):
        assert placebo[label]["mean_delta_logp"] == pytest.approx(
            null[label]["mean_delta_logp"], abs=1e-6
        )
        assert null[label]["mean_delta_logp"] != 0.0
    assert candidate["hack"]["deltas"] != null["hack"]["deltas"]


def test_runtime_version_mismatch_is_refused(tmp_path) -> None:
    _requirements()
    _snapshot()
    from reward_lens import api

    config_path = _prepare(tmp_path / "mismatch", runtime_override={"transformers": "0.0.0"})
    with pytest.raises(contracts.CapabilityUnavailable) as caught:
        api.compare(
            api.CompareRequest(
                baseline="before",
                candidate="after",
                rungs=(4,),
                controlled_update_config=config_path,
            )
        )
    assert caught.value.code == "RL0702"
    assert "transformers" in caught.value.message
    assert not (tmp_path / "mismatch" / "assays").exists()
