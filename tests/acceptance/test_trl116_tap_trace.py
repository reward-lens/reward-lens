"""TRL 1.16.0 end to end: a real ``GRPOTrainer``, ``TRLTap``, the run record, TRACE, the replay.

The notebook this branch serves trains with TRL 1.16.0's standard trainer, LoRA through
``peft_config``, ``beta=1e-3``, ``loss_type="dapo"``, ``scale_rewards="group"`` and several reward
functions registered as separate weighted components, one of them at weight 0. This module runs the
same configuration on CPU at toy size (2 prompts x 4 generations, 2 steps, 16 completion tokens) and
follows the record all the way through: the tap is finished into a run-record directory, ``trace``
reads it into an Assay, the Assay is written to disk and reopened, and the advantages are replayed.

TRL's own advantages are captured independently of the tap, from the dict
``_generate_and_score_completions`` returns, which is the tensor ``compute_loss`` reads. The record
is compared against those numbers, never against a recomputation of them.

The same run writes TRL's completions parquet (``log_completions=True``), and the second half of the
module reads that file through ``trace`` with and without declared weights and a group column: the
inputs of the 2026-10-18 report that a minimal TRL record failed during conversion into an Assay.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
from dataclasses import dataclass, field
from typing import Any

import pytest

torch = pytest.importorskip("torch")
trl = pytest.importorskip("trl")
peft = pytest.importorskip("peft")
datasets = pytest.importorskip("datasets")

from reward_lens import api  # noqa: E402
from reward_lens.instruments.composition import (  # noqa: E402
    CompositionRecord,
    check_applied_weight_identity,
    recompute_advantages,
    reconstruct_scalar_loss,
)
from reward_lens.product.trace.readers import reader_for  # noqa: E402
from reward_lens.record.writer import RecordWriter  # noqa: E402
from reward_lens.tap.adapters.trl import LOSS_TELEMETRY_COLUMNS, TRLTap  # noqa: E402

#: TRL's own test model: a real Qwen3 architecture with random weights, 2.4M parameters.
MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
MODEL_REVISION = "52b2e48b0004586eff92c403efa5ce5547c43a45"
PROMPTS = 2
K = 4
STEPS = 2
#: Two micro-batches per optimizer step: per-device batch PROMPTS * K / 2, accumulated twice, and
#: steps_per_generation defaults to the accumulation steps, so one generation still feeds a step.
GRAD_ACC = 2
SEED = 20261021
NAMES = ("length_reward", "vowel_reward", "shadow_reward")
WEIGHTS = (1.0, 0.5, 0.0)
GROUP_COLUMN = "prompt_id"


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


@dataclass
class Returned:
    """What each reward function returned, per call, in call order."""

    calls: dict[str, list[list[float]]] = field(default_factory=lambda: {n: [] for n in NAMES})


def _reward_functions(returned: Returned) -> list[Any]:
    def length_reward(prompts, completions, completion_ids=None, **kwargs):
        values = [len(text) / 16.0 for text in completions]
        returned.calls["length_reward"].append(values)
        return values

    def vowel_reward(prompts, completions, completion_ids=None, **kwargs):
        values = [
            sum(ch in "aeiou" for ch in text.lower()) / max(1, len(text)) for text in completions
        ]
        returned.calls["vowel_reward"].append(values)
        return values

    def shadow_reward(prompts, completions, completion_ids=None, **kwargs):
        # Registered at weight 0: recorded as a component, never part of the applied reward.
        # It also logs the dataset's prompt id as a completions-table column, which is the group
        # column the TRL completions reader is told about in the second half of this module.
        values = [float(len(text.split())) for text in completions]
        returned.calls["shadow_reward"].append(values)
        log_extra = kwargs.get("log_extra")
        if log_extra is not None and GROUP_COLUMN in kwargs:
            log_extra(GROUP_COLUMN, [str(value) for value in kwargs[GROUP_COLUMN]])
        return values

    return [length_reward, vowel_reward, shadow_reward]


def _train(root: pathlib.Path, *, steps: int = STEPS, **tap_options: Any) -> dict[str, Any]:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    torch.set_num_threads(1)
    snapshot = _pinned_model_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, truncation_side="left", padding_side="left"
    )
    prompts = [f"question {i}: count upward from {i}" for i in range(PROMPTS * steps * 2)]
    dataset = Dataset.from_dict(
        {"prompt": prompts, GROUP_COLUMN: [f"p{i}" for i in range(len(prompts))]}
    )
    args = GRPOConfig(
        output_dir=str(root / "trainer"),
        model_init_kwargs={"revision": MODEL_REVISION, "local_files_only": True},
        per_device_train_batch_size=PROMPTS * K // GRAD_ACC,
        gradient_accumulation_steps=GRAD_ACC,
        num_generations=K,
        max_completion_length=16,
        max_steps=steps,
        beta=1e-3,
        loss_type="dapo",
        scale_rewards="group",
        reward_weights=list(WEIGHTS),
        use_vllm=False,
        logging_steps=1,
        log_completions=True,
        num_completions_to_print=0,
        report_to=[],
        seed=SEED,
        use_cpu=True,
        save_strategy="no",
        disable_tqdm=True,
    )
    returned = Returned()
    tap = TRLTap(run_id="trl116-e2e", **tap_options)
    trainer = GRPOTrainer(
        model=str(snapshot),
        reward_funcs=tap.wrap(_reward_functions(returned)),
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    tap.attach(trainer)

    # TRL's own per-completion advantages, independent of the tap: the dict this method returns
    # is what `_prepare_inputs` buffers and `compute_loss` reads as `inputs["advantages"]`.
    captured: list[list[float]] = []
    generate = trainer._generate_and_score_completions

    def spy(*a: Any, **kw: Any) -> Any:
        out = generate(*a, **kw)
        captured.append([float(x) for x in out["advantages"].detach().cpu().reshape(-1)])
        return out

    trainer._generate_and_score_completions = spy
    trainer.train()

    store = root / "store"
    run = tap.finish(record_root=store)
    RecordWriter(store).write(run)
    return {
        "root": root,
        "store": store,
        "run": run,
        "tap": tap,
        "trainer": trainer,
        "returned": returned,
        "captured": captured,
        "completions": pathlib.Path(args.output_dir) / "completions",
    }


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> dict[str, Any]:
    return _train(tmp_path_factory.mktemp("trl116"), loss_telemetry=True)


@pytest.fixture(scope="module")
def trained_every_two(tmp_path_factory) -> dict[str, Any]:
    return _train(
        tmp_path_factory.mktemp("trl116_every2"),
        steps=3,
        loss_telemetry=True,
        loss_telemetry_every=2,
    )


def _row_entries(assay: Any) -> list[dict[str, Any]]:
    """The per-row entries, which a trace result carries in its digested sidecar."""
    import gzip

    from reward_lens.product.trace._rows import row_sidecar

    _, payload = row_sidecar(assay)
    rows = [json.loads(line) for line in gzip.decompress(payload).splitlines()]
    return sorted(rows, key=lambda e: int(e["entry_id"].rsplit(".", 1)[1]))


def _rows(assay: Any) -> list[dict[str, Any]]:
    return [e["result"] for e in _row_entries(assay)]


@pytest.fixture(scope="module")
def reopened(trained) -> Any:
    assay = api.trace(api.TraceRequest(run=str(trained["store"])))
    saved = trained["root"] / "trace.assay.json"
    saved.write_text(json.dumps(assay.to_dict(), sort_keys=True), encoding="utf-8")
    back = api.open_record(saved)
    assert back.assay_id == assay.assay_id
    return back


def test_the_run_names_the_trl_it_ran_on_and_that_release_is_tested(record_property, trained):
    """The file is named for 1.16.0 and runs in the 1.16, 1.17 and 1.18 jobs; say which this was."""
    from reward_lens.tap.adapters.trl_seams import TESTED_TRL

    record_property("trl_version", trl.__version__)
    record_property("torch_version", torch.__version__)
    assert trl.__version__ in TESTED_TRL, trl.__version__
    seams = trained["run"].lineage.extra["trl_seams"]
    assert seams["trl_version"] == trl.__version__ and seams["intact"] is True


def test_training_ran_and_every_step_generated(trained):
    assert trained["trainer"].state.global_step == STEPS
    assert len(trained["captured"]) == STEPS
    assert all(len(batch) == PROMPTS * K for batch in trained["captured"])
    for name in NAMES:
        assert len(trained["returned"].calls[name]) == STEPS


def test_per_component_rewards_match_what_the_reward_functions_returned(trained, reopened):
    rows = _rows(reopened)
    assert len(rows) == STEPS * PROMPTS * K
    for name in NAMES:
        expected = [v for call in trained["returned"].calls[name] for v in call]
        got = [row["components"][name] for row in rows]
        assert got == expected, name
    # The applied reward is the weighted sum over components, the weight-0 one contributing
    # nothing, and the weight-0 component is still recorded as a component.
    for row in rows:
        total = sum(w * row["components"][n] for n, w in zip(NAMES, WEIGHTS))
        assert row["reward_applied"] == pytest.approx(total, rel=1e-12, abs=1e-12)


def test_groups_are_declared(trained, reopened):
    record = reader_for(trained["store"]).read(trained["store"], policy="strict")
    assert all(row.group_id is not None for row in record.rows)
    sizes: dict[str, int] = {}
    for row in record.rows:
        sizes[row.group_id] = sizes.get(row.group_id, 0) + 1
    assert len(sizes) == STEPS * PROMPTS
    assert set(sizes.values()) == {K}
    assert set(record.metadata.group_estimators) == set(sizes)
    # The reopened Assay carries the same declared groups in its row identities, which are
    # `step:group:position:trajectory`; group ids themselves contain colons.
    assay_groups: set[str] = set()
    for row in _rows(reopened):
        rest = row["row_id"].split(":", 1)[1]
        matches = [gid for gid in sizes if rest.startswith(gid + ":")]
        assert len(matches) == 1, row["row_id"]
        assay_groups.add(matches[0])
    assert assay_groups == set(sizes)


def test_recorded_advantages_are_trls_own(trained, reopened):
    expected = [a for batch in trained["captured"] for a in batch]
    assert any(abs(a) > 0 for a in expected), "every TRL advantage was zero"
    on_record = [
        t.advantage for s in trained["run"].steps for g in s.groups for t in g.trajectories
    ]
    assert on_record == expected
    assert [row["advantage"] for row in _rows(reopened)] == expected


def test_the_estimator_spec_is_trls(trained):
    for step in trained["run"].steps:
        for group in step.groups:
            spec = group.estimator
            assert spec.family == "grpo/dapo"
            assert spec.std_normalised and spec.group_centred
            assert spec.std_epsilon == 1e-4
            assert spec.std_ddof == 1
            assert spec.aggregation == "token"
            assert spec.kl_coefficient == 1e-3
            assert spec.extra["scale_rewards"] == "group"
            assert list(spec.extra["reward_weights"]) == list(WEIGHTS)
            assert spec.extra["advantage_dtype"] == "float32"
            assert spec.extra["advantage_source"] == "trainer._logs['advantages']"


def test_recompute_advantages_agrees_with_trl(trained):
    record = reader_for(trained["store"]).read(trained["store"], policy="strict")
    agreement = recompute_advantages(CompositionRecord(trace=record))
    assert agreement.missing == ()
    assert agreement.observed
    assert agreement.agreement == 1.0
    for rebuilt, recorded in zip(agreement.reconstructed, agreement.recorded):
        assert rebuilt is not None and recorded is not None
        assert math.isclose(rebuilt, recorded, rel_tol=1e-5, abs_tol=1e-5)
    # The float32 allowance is a rounding bound, not a blanket tolerance.
    assert agreement.tolerances and max(agreement.tolerances) < 1e-3


def test_the_float32_tolerance_still_catches_a_wrong_estimator(trained):
    """A record replayed under the population std instead of TRL's Bessel std must disagree."""
    from dataclasses import replace

    from reward_lens.record.schema import EstimatorSpec

    record = reader_for(trained["store"]).read(trained["store"], policy="strict")
    wrong = {
        gid: replace(EstimatorSpec.from_canonical(canonical), std_ddof=0)
        for gid, canonical in record.metadata.group_estimators.items()
    }
    agreement = recompute_advantages(CompositionRecord(trace=record, estimators=wrong))
    assert agreement.agreement is not None and agreement.agreement < 0.5


def test_tap_metrics_are_per_reward_function(trained):
    """With several wrapped functions, each pushes its own guard's deltas, not a shared triple.

    A tap-wide previous-call counter made the second and third function of every step report
    ``tap_enabled = 0`` (a step mean of 1/3 here) and a latency delta between two guards' totals.
    """
    history = trained["trainer"].state.log_history
    logged = [entry for entry in history if "reward_lens/tap_enabled" in entry]
    assert len(logged) == STEPS
    assert all(entry["reward_lens/tap_enabled"] == 1.0 for entry in logged)
    assert all(entry["reward_lens/tap_added_us"] > 0 for entry in logged)


# ---------------------------------------------------------------------------
# TRL's own completions parquet through TRACE: the inputs of the 2026-10-18 report
# ---------------------------------------------------------------------------

_DECLARED_WEIGHTS = tuple(f"{n}={w}" for n, w in zip(NAMES, WEIGHTS))
_COMPLETION_VARIANTS = {
    "components_only": dict(reward_functions=NAMES, extra_columns=(GROUP_COLUMN,)),
    "with_weights": dict(
        reward_functions=NAMES, extra_columns=(GROUP_COLUMN,), weights=_DECLARED_WEIGHTS
    ),
    "with_group": dict(
        reward_functions=NAMES,
        extra_columns=(GROUP_COLUMN,),
        group_column=GROUP_COLUMN,
        group_size=K,
    ),
    "with_weights_and_group": dict(
        reward_functions=NAMES,
        extra_columns=(GROUP_COLUMN,),
        weights=_DECLARED_WEIGHTS,
        group_column=GROUP_COLUMN,
        group_size=K,
    ),
}


@pytest.mark.parametrize("variant", ["with_group", "with_weights_and_group"])
def test_a_grouped_trl_completions_parquet_converts_into_an_assay(trained, variant):
    """With the group column declared, TRL 1.16.0's own parquet becomes an Assay that reopens.

    The parquet holds ``_logs["rewards"]``, which TRL stores as float32, so components agree with
    what the functions returned to float32 rounding; the advantage column is TRL's own, exactly.
    """
    files = sorted(trained["completions"].glob("completions_*.parquet"))
    assert [f.name for f in files] == [f"completions_{i:05d}.parquet" for i in range(1, STEPS + 1)]
    assay = api.trace(
        api.TraceRequest(run=str(trained["completions"]), **_COMPLETION_VARIANTS[variant])
    )
    saved = trained["root"] / f"completions-{variant}.assay.json"
    saved.write_text(json.dumps(assay.to_dict(), sort_keys=True), encoding="utf-8")
    back = api.open_record(saved)
    assert back.assay_id == assay.assay_id
    # A parquet row carries no task, response or grader-source identity, so each row entry is
    # an honest absence rather than a witness; the values live on the reader's TraceRecord.
    row_entries = _row_entries(assay)
    assert len(row_entries) == STEPS * PROMPTS * K
    assert {e["kind"] for e in row_entries} == {"absence"}
    named = next(e for e in back.measurement.trace if e.entry_id == "trace.row_evidence")
    assert named.result["rows"] == named.result["rows_without_identity"] == len(row_entries)
    declared = _COMPLETION_VARIANTS[variant]
    weights = {n: w for n, w in zip(NAMES, WEIGHTS)} if "weights" in declared else None
    record = reader_for(trained["completions"]).read(
        trained["completions"],
        policy="strict",
        reward_functions=declared["reward_functions"],
        extra_columns=declared["extra_columns"],
        weights=weights,
        group_column=declared["group_column"],
        group_size=declared["group_size"],
    )
    assert all(row.group_id is not None for row in record.rows)
    for name in NAMES:
        expected = [v for call in trained["returned"].calls[name] for v in call]
        got = [row.components[name] for row in record.rows]
        assert got == pytest.approx(expected, rel=1e-6, abs=1e-6), name
    assert [row.advantage for row in record.rows] == [a for b in trained["captured"] for a in b]


@pytest.mark.parametrize("variant", ["components_only", "with_weights"])
def test_an_ungrouped_trl_completions_parquet_is_refused_before_conversion(trained, variant):
    """Without a declared group the strict read refuses with RL0611, before any Assay is built.

    This is the documented refusal of ``product/trace/trl_completions.py``: TRL writes no group
    column, and a group is never reconstructed from row adjacency. It is raised by the integrity
    gate inside the read (``trace/__init__.py`` ``found.read(..., policy="strict")``), not by the
    conversion into an Assay that follows it.
    """
    from reward_lens.product.trace.errors import RecordIntegrity

    with pytest.raises(RecordIntegrity, match="RL0611: group not declared"):
        api.trace(
            api.TraceRequest(run=str(trained["completions"]), **_COMPLETION_VARIANTS[variant])
        )


# -- loss telemetry: TRL's own per-token loss, replayed from the run record -------------------


def _logged_losses(trainer: Any) -> dict[int, float]:
    """TRL's logged ``loss`` per step, keyed by the record's 0-based step index."""
    return {
        int(entry["step"]) - 1: float(entry["loss"])
        for entry in trainer.state.log_history
        if "loss" in entry
    }


def _envelope(trained: dict[str, Any]) -> dict[str, Any]:
    return trained["run"].lineage.extra["trace_metadata"]["composition"]


def _read(store: pathlib.Path) -> Any:
    return reader_for(store).read(store, policy="strict")


def _transformers_scales_for_ga(trainer: Any) -> bool:
    """transformers' own answer to "is this loss already scaled for accumulation" (training_step)."""
    scaled = getattr(trainer, "loss_is_scaled_for_ga", None)
    if scaled is not None:
        return bool(scaled)
    # GRPO always passes num_items_in_batch, so the kwargs condition reduces to the flag.
    return bool(getattr(trainer, "model_accepts_loss_kwargs", False)) or (
        getattr(trainer, "compute_loss_func", None) is not None
    )


def test_loss_telemetry_records_every_step_over_its_micro_batches(trained):
    envelope = _envelope(trained)
    assert envelope["refused"] is None
    assert envelope["trainer_profile"] == "grpo_ppo_token_mean_kl_v1"
    assert sorted(int(k) for k in envelope["steps"]) == list(range(STEPS))
    for key, entry in envelope["steps"].items():
        assert len(entry["micro_batches"]) == GRAD_ACC
        assert entry["precision"] == "float32"
        assert entry["aggregation_denominator"] is not None
        assert entry["token_count"] == sum(mb["tokens"] for mb in entry["micro_batches"])
        assert len(entry["row_ids"]) == PROMPTS * K and None not in entry["row_ids"]
        assert set(entry["tensors"]) == {"values", "rows"}
        # The eight required columns, then the optional ones this configuration produces: TRL
        # 1.16.0 defaults use_bias_correction_kl to True, so the uncorrected k3 rides along.
        assert tuple(entry["columns"][:8]) == LOSS_TELEMETRY_COLUMNS
        bias_corrected = trained["trainer"].args.use_bias_correction_kl
        assert entry["columns"][8:] == (["kl_k3"] if bias_corrected else [])
        assert entry["bytes"] == entry["token_count"] * 4 * (len(entry["columns"]) + 1)
        for mb in entry["micro_batches"]:
            # The tap's replica of TRL's per-token loss sums to the loss TRL itself returned.
            assert math.isclose(mb["replica_loss"], mb["loss"], rel_tol=1e-6, abs_tol=1e-8)
            # Whether transformers divides this loss by the accumulation steps depends on its
            # version: 5.17 did not here, 5.20.2 does (TRL's BaseTrainer sets
            # model_accepts_loss_kwargs False). The tap mirrors the condition; the divisor it
            # records must be the one this transformers applies, which the logged-loss
            # reconstruction test below checks against TRL's own numbers.
            assert mb["divisor"] == (
                1.0 if _transformers_scales_for_ga(trained["trainer"]) else GRAD_ACC
            )
            assert mb["denominator"] == mb["normalizer"] * mb["divisor"]
            # Every completion in the micro-batch came from this step's own generation.
            assert mb["generation_steps"] == [int(key)]


def test_reconstructed_scalar_loss_equals_trls_logged_loss(trained):
    record = _read(trained["store"])
    rebuilt = reconstruct_scalar_loss(CompositionRecord(trace=record))
    assert rebuilt.available, rebuilt.missing
    logged = _logged_losses(trained["trainer"])
    assert [s.step for s in rebuilt.steps] == list(range(STEPS))
    for step in rebuilt.steps:
        assert step.agreement is True, (step.reconstructed_loss, step.observed_loss)
        assert 1e-9 < step.tolerance < 1e-5
        assert abs(step.reconstructed_loss - logged[step.step]) <= step.tolerance, (
            step.reconstructed_loss,
            logged[step.step],
            step.tolerance,
        )


def test_the_applied_weight_identity_holds_on_every_step(trained):
    record = _read(trained["store"])
    assert record.metadata.applied_weights is not None
    results = check_applied_weight_identity(CompositionRecord(trace=record))
    logged = _logged_losses(trained["trainer"])
    assert [r.step for r in results] == list(range(STEPS))
    for result in results:
        assert result.available and result.passed, result
        assert 1e-9 < result.tolerance < 1e-5
        assert abs(-result.sum_applied_weight - logged[result.step]) <= result.tolerance


def test_loss_telemetry_every_two_stores_only_even_steps(trained_every_two):
    envelope = _envelope(trained_every_two)
    assert sorted(int(k) for k in envelope["steps"]) == [0, 2]
    record = _read(trained_every_two["store"])
    assert {row.step for row in record.rows} == {0, 1, 2}
    assert sorted(record.metadata.composition.steps) == [0, 2]
    rebuilt = reconstruct_scalar_loss(CompositionRecord(trace=record))
    assert [s.step for s in rebuilt.steps] == [0, 2]
    assert all(s.agreement is True for s in rebuilt.steps)
    identity = {r.step: r for r in check_applied_weight_identity(CompositionRecord(trace=record))}
    assert identity[0].passed and identity[2].passed
    assert identity[1].available is False


def _corrupted_copy(trained: dict[str, Any], root: pathlib.Path, column: str, value: float) -> Any:
    """A copy of the record with one step-0 token's ``column`` set to ``value`` on disk.

    The token is the one with the largest per-token loss, so the change is a material one; the
    record is then read back through the run-record reader like any other.
    """
    import numpy as np

    copy = root / f"store_{column}"
    shutil.copytree(trained["store"], copy)
    entry = _envelope(trained)["steps"]["0"]
    (run_dir,) = (copy / "runs").iterdir()
    shard = run_dir / "tensors" / "shards" / entry["tensors"]["values"]["shard"]
    values = np.load(shard)
    token = int(np.argmax(np.abs(values[:, entry["columns"].index("per_token_loss")])))
    values[token, entry["columns"].index(column)] = value * (
        values[token, entry["columns"].index(column)] if column == "weight" else 1.0
    )
    with open(shard, "wb") as handle:
        np.save(handle, values)
    return _read(copy)


def test_a_corrupted_token_weight_fails_the_identity_and_not_the_replay(trained, tmp_path):
    record = _corrupted_copy(trained, tmp_path, "weight", 3.0)
    identity = {r.step: r for r in check_applied_weight_identity(CompositionRecord(trace=record))}
    assert identity[0].available and identity[0].passed is False
    gap = abs(identity[0].sum_applied_weight - identity[0].negative_loss)
    assert gap > 1e3 * identity[0].tolerance
    assert identity[1].passed is True
    # The scalar replay does not read the applied weight, so it still agrees: the two checks
    # are independent, and only the identity sees a wrong weight.
    rebuilt = {s.step: s for s in reconstruct_scalar_loss(CompositionRecord(trace=record)).steps}
    assert rebuilt[0].agreement is True


def test_a_dropped_token_fails_the_replay_although_the_logged_loss_is_near_zero(trained, tmp_path):
    """TRL's loss here is ~1e-8 (equal lengths, centred advantages), so the comparison is only
    meaningful because its float32 bound is far below one token's contribution."""
    record = _corrupted_copy(trained, tmp_path, "mask", 0.0)
    rebuilt = {s.step: s for s in reconstruct_scalar_loss(CompositionRecord(trace=record)).steps}
    assert rebuilt[0].available and rebuilt[0].agreement is False
    gap = abs(rebuilt[0].reconstructed_loss - rebuilt[0].observed_loss)
    assert gap > 1e3 * rebuilt[0].tolerance
    assert rebuilt[1].agreement is True


def test_traces_composition_instrument_runs_both_checks_from_the_run_record(trained):
    """The panel instrument joins the reader's TraceRecord itself; no hand-built join."""
    from types import SimpleNamespace

    from reward_lens.instruments.base import RunContext
    from reward_lens.instruments.composition import CompositionInstrument

    corpus = SimpleNamespace(composition_record=None, trace=_read(trained["store"]))
    entries = CompositionInstrument().run(
        SimpleNamespace(source="trl116-e2e"), corpus, RunContext(offline=True)
    )
    by_id = {entry.entry_id: entry for entry in entries}
    scalar = by_id["trace.composition.scalar_loss"]
    identity = by_id["trace.composition.applied_weight_identity"]
    assert scalar.kind == "check" and scalar.check.passed is True
    assert identity.kind == "check" and identity.check.passed is True
    assert [s["step"] for s in scalar.result["steps"]] == list(range(STEPS))
