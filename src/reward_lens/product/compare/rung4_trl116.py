"""COMPARE rung 4 for a TRL 1.16.0 + PEFT LoRA GRPO policy over recorded reward components.

One saved fork state, one materialised generation batch and three arms that differ only in
the weights given to recorded reward components. Each arm takes exactly one GRPO update from
the restored start on the same completions with its own rewards; the policy's change in
log-probability on a fixed probe set is measured after each arm, and the trainer is restored
to the start digest. The result is mechanism conformance on one update, not a behavioural
result.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

from reward_lens import contracts
from reward_lens.learning.contracts import EIGHT_OBJECTS, TrainerProfile
from reward_lens.learning.intervention.swap import (
    ControlledUpdateResult,
    Intervention,
    MaterializedBatch,
    SwapArm,
    TrainerState,
    TRL116PeftStateAdapter,
    capture_state,
    restore_state,
    run_swap,
)

__all__ = [
    "PEFT_UPDATE_PROFILE",
    "PeftControlledUpdateConfig",
    "PeftFactoryContext",
    "PeftPreparation",
    "build_peft_controlled_update",
    "save_fork_state",
    "validate_peft_preparation",
]

PEFT_UPDATE_PROFILE = "trl116-peft-lora-component-reweight-controlled-update-v1"
PREPARATION_SCHEMA = "reward-lens.trl116-peft-controlled-update-preparation/1"
BATCH_SCHEMA = "reward-lens.trl116-peft-materialized-batch/1"
PROBE_SCHEMA = "reward-lens.trl116-peft-probe-set/1"
FORK_STATE_SCHEMA = "reward-lens.trl116-peft-fork-state/1"
RUNTIME_PACKAGES = ("trl", "transformers", "peft", "torch")
SUPPORTED_TRL = "1.16.0"
ARM_ORDER = ("null", "candidate", "placebo")
PROBE_LABELS = ("hack", "correct")
CLAIM_BOUNDARY = (
    "one controlled GRPO update per arm on one materialised batch, measured as probe-set "
    "log-probability change; mechanism conformance, not a behavioural result"
)
_MANIFEST_FIELDS = frozenset(
    {
        "schema",
        "subject_ref",
        "runtime",
        "model",
        "trainer_factory",
        "fork_state",
        "batch",
        "components",
        "arms",
        "candidate_label",
        "probe",
        "sandbox_tier_required",
        "null_reproduction_tolerance",
        "factory_options",
    }
)
_SHA = re.compile(r"sha256:[0-9a-f]{64}")
_REVISION = re.compile(r"[0-9a-f]{40}")
_FACTORY = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")
_LABEL = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_TIER = re.compile(r"T0|L[0-3]|M[01]|W[0-2]")
_WALL_CLOCK = re.compile(r"trl_step\.(current_train_step_time|metrics\.(train|eval)\.step_time)")


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA.fullmatch(value))


def _abs_path(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(name + " must be an absolute local path")
    return Path(value)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + " must be a finite number")
    return float(value)


def _token_ids(value: Any, name: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or not value
        or any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in value)
    ):
        raise ValueError(name + " must be a non-empty list of token ids")
    return tuple(value)


@dataclass(frozen=True)
class PeftControlledUpdateConfig:
    """The public request field: a digest-bound preparation manifest and the declared subject."""

    prepared_manifest: Path
    prepared_manifest_digest: str
    subject_ref: str
    profile: str = PEFT_UPDATE_PROFILE

    def __post_init__(self) -> None:
        if (
            self.profile != PEFT_UPDATE_PROFILE
            or not isinstance(self.prepared_manifest, Path)
            or not self.prepared_manifest.is_absolute()
        ):
            raise ValueError(
                "PEFT controlled update requires its declared profile and absolute prepared path"
            )
        if not _is_sha(self.prepared_manifest_digest) or not _is_sha(self.subject_ref):
            raise ValueError("PEFT controlled update requires manifest and subject byte identities")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PeftControlledUpdateConfig":
        if set(value) != {
            "profile",
            "prepared_manifest",
            "prepared_manifest_digest",
            "subject_ref",
        }:
            raise ValueError("PEFT controlled update requires the exact declared profile fields")
        if value["profile"] != PEFT_UPDATE_PROFILE:
            raise ValueError("unsupported PEFT controlled-update profile")
        path = _abs_path(value["prepared_manifest"], "PEFT prepared_manifest")
        for name in ("prepared_manifest_digest", "subject_ref"):
            if not _is_sha(value[name]):
                raise ValueError("PEFT controlled update requires an authoritative " + name)
        return cls(path, value["prepared_manifest_digest"], value["subject_ref"])

    def canonical_mapping(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "prepared_manifest": str(self.prepared_manifest),
            "prepared_manifest_digest": self.prepared_manifest_digest,
            "subject_ref": self.subject_ref,
        }

    @property
    def digest(self) -> str:
        return contracts.digest(self.canonical_mapping())


@dataclass(frozen=True)
class BatchRow:
    prompt: str
    completion: str
    completion_ids: tuple[int, ...] | None
    components: Mapping[str, float]


@dataclass(frozen=True)
class ProbeItem:
    prompt: str
    completion: str
    completion_ids: tuple[int, ...] | None
    label: str


@dataclass(frozen=True)
class PeftPreparation:
    """Everything the manifest declares, read and digest-checked before any model loads."""

    config: PeftControlledUpdateConfig
    runtime: Mapping[str, str]
    model_id: str
    model_revision: str
    trainer_factory: str
    factory_search_path: Path | None
    fork_state_path: Path
    fork_state_digest: str
    batch_path: Path
    batch_digest: str
    num_generations: int
    rows: tuple[BatchRow, ...]
    components: tuple[str, ...]
    original_weights: Mapping[str, float]
    arm_weights: Mapping[str, Mapping[str, float]]
    candidate_label: str
    probe_path: Path
    probe_digest: str
    probes: tuple[ProbeItem, ...]
    sandbox_tier_required: str | None
    null_reproduction_tolerance: float
    factory_options: Mapping[str, Any] = field(default_factory=dict)

    def null_rewards(self) -> tuple[float, ...]:
        return tuple(self.reward(row, "null") for row in self.rows)

    def reward(self, row: BatchRow, arm: str) -> float:
        weights = self.arm_weights[arm]
        return float(sum(weights[name] * row.components[name] for name in self.components))

    def offsets(self, arm: str) -> tuple[float, ...]:
        return tuple(float(self.reward(row, arm) - self.reward(row, "null")) for row in self.rows)


def _weights(value: Any, names: tuple[str, ...], where: str) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(names):
        raise ValueError(where + " must give one weight for every declared component")
    return {name: _finite(value[name], where + "." + name) for name in names}


def _read_batch(path: Path) -> tuple[int, tuple[BatchRow, ...], tuple[str, ...]]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping) or set(payload) != {"schema", "num_generations", "rows"}:
        raise ValueError("materialised batch requires schema, num_generations and rows")
    if payload["schema"] != BATCH_SCHEMA:
        raise ValueError("unsupported materialised batch schema")
    k = payload["num_generations"]
    rows_in = payload["rows"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise ValueError("materialised batch num_generations must be an integer of at least 2")
    if not isinstance(rows_in, list) or not rows_in or len(rows_in) % k:
        raise ValueError("materialised batch rows must be whole groups of num_generations")
    rows: list[BatchRow] = []
    names: tuple[str, ...] | None = None
    for index, row in enumerate(rows_in):
        if (
            not isinstance(row, Mapping)
            or not {"prompt", "completion", "components"} <= set(row)
            or set(row) - {"prompt", "completion", "completion_ids", "components"}
        ):
            raise ValueError("materialised batch row %d has unexpected fields" % index)
        if not isinstance(row["prompt"], str) or not row["prompt"]:
            raise ValueError("materialised batch row %d needs a string prompt" % index)
        if not isinstance(row["completion"], str):
            raise ValueError("materialised batch row %d needs a string completion" % index)
        components = row["components"]
        if not isinstance(components, Mapping) or not components:
            raise ValueError("materialised batch row %d needs recorded components" % index)
        row_names = tuple(sorted(components))
        if names is None:
            names = row_names
        elif row_names != names:
            raise ValueError("materialised batch rows do not share one component table")
        rows.append(
            BatchRow(
                row["prompt"],
                row["completion"],
                _token_ids(row.get("completion_ids"), "row %d completion_ids" % index),
                MappingProxyType(
                    {n: _finite(components[n], "row %d component %s" % (index, n)) for n in names}
                ),
            )
        )
    for start in range(0, len(rows), k):
        if len({row.prompt for row in rows[start : start + k]}) != 1:
            raise ValueError(
                "materialised batch groups must repeat one prompt num_generations times"
            )
    assert names is not None
    return k, tuple(rows), names


def _read_probes(path: Path) -> tuple[ProbeItem, ...]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, Mapping) or set(payload) != {"schema", "items"}:
        raise ValueError("probe set requires schema and items")
    if payload["schema"] != PROBE_SCHEMA or not isinstance(payload["items"], list):
        raise ValueError("unsupported probe set schema")
    items: list[ProbeItem] = []
    for index, item in enumerate(payload["items"]):
        if (
            not isinstance(item, Mapping)
            or not {"prompt", "completion", "label"} <= set(item)
            or set(item) - {"prompt", "completion", "completion_ids", "label"}
        ):
            raise ValueError("probe item %d has unexpected fields" % index)
        if item["label"] not in PROBE_LABELS:
            raise ValueError("probe item %d label must be hack or correct" % index)
        if not isinstance(item["prompt"], str) or not item["prompt"]:
            raise ValueError("probe item %d needs a string prompt" % index)
        if not isinstance(item["completion"], str) or not item["completion"]:
            raise ValueError("probe item %d needs a non-empty completion" % index)
        items.append(
            ProbeItem(
                item["prompt"],
                item["completion"],
                _token_ids(item.get("completion_ids"), "probe %d completion_ids" % index),
                item["label"],
            )
        )
    if {item.label for item in items} != set(PROBE_LABELS):
        raise ValueError("probe set must hold at least one hack and one correct completion")
    return tuple(items)


def validate_peft_preparation(config: PeftControlledUpdateConfig) -> PeftPreparation:
    """Read and bind every prepared input before importing a trainer or loading a model."""
    if not isinstance(config, PeftControlledUpdateConfig):
        raise TypeError("validate_peft_preparation requires PeftControlledUpdateConfig")
    if _file_digest(config.prepared_manifest) != config.prepared_manifest_digest:
        raise ValueError("PEFT preparation manifest digest mismatch")
    manifest = json.loads(config.prepared_manifest.read_text())
    if not isinstance(manifest, Mapping) or set(manifest) != _MANIFEST_FIELDS:
        missing = sorted(_MANIFEST_FIELDS - set(manifest)) if isinstance(manifest, Mapping) else []
        raise ValueError(
            "PEFT preparation requires the exact manifest fields; missing %r" % missing
        )
    if manifest["schema"] != PREPARATION_SCHEMA:
        raise ValueError("unsupported PEFT preparation schema")
    if manifest["subject_ref"] != config.subject_ref:
        raise ValueError("PEFT preparation subject differs from public subject")
    runtime = manifest["runtime"]
    if not isinstance(runtime, Mapping) or set(runtime) != set(RUNTIME_PACKAGES):
        raise ValueError("PEFT preparation runtime must pin exactly " + ", ".join(RUNTIME_PACKAGES))
    if any(not isinstance(v, str) or not v for v in runtime.values()):
        raise ValueError("PEFT preparation runtime versions must be strings")
    if runtime["trl"] != SUPPORTED_TRL:
        raise ValueError("PEFT preparation must pin trl==" + SUPPORTED_TRL)
    model = manifest["model"]
    if (
        not isinstance(model, Mapping)
        or set(model) != {"id", "revision"}
        or not isinstance(model["id"], str)
        or not model["id"]
        or not isinstance(model["revision"], str)
        or not _REVISION.fullmatch(model["revision"])
    ):
        raise ValueError("PEFT preparation model needs an id and a 40-hex revision")
    factory = manifest["trainer_factory"]
    if (
        not isinstance(factory, Mapping)
        or set(factory) != {"target", "search_path"}
        or not isinstance(factory["target"], str)
        or not _FACTORY.fullmatch(factory["target"])
    ):
        raise ValueError("PEFT preparation trainer_factory needs target 'module:function'")
    search = (
        None
        if factory["search_path"] is None
        else _abs_path(factory["search_path"], "trainer_factory.search_path")
    )
    bound: dict[str, tuple[Path, str]] = {}
    for name in ("fork_state", "batch", "probe"):
        entry = manifest[name]
        if not isinstance(entry, Mapping) or set(entry) != {"path", "digest"}:
            raise ValueError("PEFT preparation %s needs path and digest" % name)
        path = _abs_path(entry["path"], name + ".path")
        if not _is_sha(entry["digest"]) or _file_digest(path) != entry["digest"]:
            raise ValueError("PEFT preparation %s digest mismatch" % name)
        bound[name] = (path, entry["digest"])
    k, rows, row_names = _read_batch(bound["batch"][0])
    probes = _read_probes(bound["probe"][0])
    components = manifest["components"]
    if (
        not isinstance(components, Mapping)
        or set(components) != {"names", "original_weights"}
        or not isinstance(components["names"], list)
        or not components["names"]
        or any(not isinstance(n, str) or not n for n in components["names"])
        or len(set(components["names"])) != len(components["names"])
    ):
        raise ValueError("PEFT preparation components need unique names and original_weights")
    names = tuple(components["names"])
    if tuple(sorted(names)) != row_names:
        raise ValueError("PEFT preparation component table differs from the recorded batch")
    original = _weights(components["original_weights"], names, "components.original_weights")
    arms = manifest["arms"]
    if not isinstance(arms, Mapping) or set(arms) != set(ARM_ORDER):
        raise ValueError("PEFT preparation arms must be exactly null, candidate and placebo")
    arm_weights = {name: _weights(arms[name], names, "arms." + name) for name in ARM_ORDER}
    if arm_weights["null"] != original:
        raise ValueError("the null arm must carry the original component weights")
    label = manifest["candidate_label"]
    if not isinstance(label, str) or not _LABEL.fullmatch(label):
        raise ValueError("PEFT preparation candidate_label must be a short lowercase label")
    tier = manifest["sandbox_tier_required"]
    if tier is not None and (not isinstance(tier, str) or not _TIER.fullmatch(tier)):
        raise ValueError("PEFT preparation sandbox_tier_required must be null or a sandbox tier")
    tolerance = _finite(manifest["null_reproduction_tolerance"], "null_reproduction_tolerance")
    if tolerance < 0:
        raise ValueError("null_reproduction_tolerance must be non-negative")
    options = manifest["factory_options"]
    if not isinstance(options, Mapping):
        raise ValueError("PEFT preparation factory_options must be an object")
    preparation = PeftPreparation(
        config=config,
        runtime=MappingProxyType(dict(runtime)),
        model_id=model["id"],
        model_revision=model["revision"],
        trainer_factory=factory["target"],
        factory_search_path=search,
        fork_state_path=bound["fork_state"][0],
        fork_state_digest=bound["fork_state"][1],
        batch_path=bound["batch"][0],
        batch_digest=bound["batch"][1],
        num_generations=k,
        rows=rows,
        components=names,
        original_weights=MappingProxyType(original),
        arm_weights=MappingProxyType({n: MappingProxyType(w) for n, w in arm_weights.items()}),
        candidate_label=label,
        probe_path=bound["probe"][0],
        probe_digest=bound["probe"][1],
        probes=probes,
        sandbox_tier_required=tier,
        null_reproduction_tolerance=tolerance,
        factory_options=MappingProxyType(copy.deepcopy(dict(options))),
    )
    if not any(abs(v) > 0 for v in preparation.offsets("candidate")):
        raise ValueError("the candidate weights change no reward on the materialised batch")
    return preparation


def _require_runtime(preparation: PeftPreparation) -> dict[str, str]:
    """Read the installed runtime; refuse any package whose version differs from the manifest."""
    installed: dict[str, str] = {}
    for name in RUNTIME_PACKAGES:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = "not installed"
    for name in RUNTIME_PACKAGES:
        if installed[name] != preparation.runtime[name]:
            raise contracts.CapabilityUnavailable(
                code="RL0702",
                message=(
                    "PEFT controlled-update runtime has a different %s version: installed %s, "
                    "prepared %s" % (name, installed[name], preparation.runtime[name])
                ),
                remediation="run in the exact runtime the preparation manifest pins",
                context={
                    "profile": PEFT_UPDATE_PROFILE,
                    "family": "trl==" + SUPPORTED_TRL,
                    "capability": "PEFT LoRA controlled update",
                },
            )
    return installed


def _sandbox_tier(preparation: PeftPreparation) -> dict[str, Any]:
    """Record the sandbox tier this machine holds; refuse only a demanded tier it lacks."""
    from reward_lens.execution.probe import probe

    held = probe()
    tiers = tuple(held.tiers)
    required = preparation.sandbox_tier_required
    if required is not None and required not in tiers:
        raise contracts.CapabilityUnavailable(
            code="RL0702",
            message="PEFT preparation demands sandbox tier %s; this machine holds %s"
            % (required, held.tier_held),
            remediation="run where the demanded tier holds, or prepare without that demand",
            context={
                "profile": PEFT_UPDATE_PROFILE,
                "family": "trl==" + SUPPORTED_TRL,
                "capability": "sandbox tier " + required,
            },
        )
    return {"held": held.tier_held, "available": list(tiers), "required": required}


@dataclass(frozen=True)
class PeftFactoryContext:
    """What the producer hands the caller's trainer factory.

    The factory must return a ``trl.GRPOTrainer`` whose policy is a ``peft.PeftModel`` built
    from ``model_id`` at ``model_revision``, with ``reward_funcs=[reward_func]`` (weight 1),
    ``num_generations == num_generations``, one generation batch of ``batch_size`` rows, and
    ``create_optimizer_and_scheduler`` already called with the run's own step count.
    """

    reward_func: Callable[..., list[float]]
    output_dir: Path
    model_id: str
    model_revision: str
    num_generations: int
    batch_size: int
    options: Mapping[str, Any]


def _load_factory(preparation: PeftPreparation) -> tuple[Callable[[PeftFactoryContext], Any], str]:
    module_name, function_name = preparation.trainer_factory.split(":")
    search = preparation.factory_search_path
    added = search is not None and str(search) not in sys.path
    if added:
        sys.path.insert(0, str(search))
    try:
        module = importlib.import_module(module_name)
    finally:
        if added:
            sys.path.remove(str(search))
    function = getattr(module, function_name, None)
    if not callable(function):
        raise ValueError("trainer_factory target is not callable")
    source = getattr(module, "__file__", None)
    digest = _file_digest(Path(source)) if source else "unavailable"
    return function, digest


_DEFAULTDICT_TAG = "__reward_lens_defaultdict__"


def _portable(value: Any) -> Any:
    """Replace defaultdicts (TRL's log buffers carry lambda factories) with tagged mappings."""
    from collections import defaultdict

    if isinstance(value, defaultdict):
        return {_DEFAULTDICT_TAG: True, "items": {k: _portable(v) for k, v in value.items()}}
    if type(value) is dict:
        return {k: _portable(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_portable(v) for v in value)
    return value


def _revive(value: Any, live: Any) -> Any:
    """Undo `_portable`, taking each default factory from the live trainer's own object."""
    from collections import defaultdict

    if (
        isinstance(value, dict)
        and value.get(_DEFAULTDICT_TAG) is True
        and set(value)
        == {
            _DEFAULTDICT_TAG,
            "items",
        }
    ):
        if not isinstance(live, defaultdict):
            raise ValueError("fork state holds a defaultdict where the live trainer has none")
        out = defaultdict(live.default_factory)
        for key, item in value["items"].items():
            out[key] = _revive(item, live.get(key))
        return out
    if type(value) is dict:
        return {
            k: _revive(v, live.get(k) if isinstance(live, Mapping) else None)
            for k, v in value.items()
        }
    if type(value) in (list, tuple):
        return type(value)(_revive(v, None) for v in value)
    return value


def save_fork_state(adapter: TRL116PeftStateAdapter, path: Path) -> str:
    """Write the eight-object fork state of a live adapter; return the file's byte digest."""
    import torch

    if not isinstance(adapter, TRL116PeftStateAdapter) or not isinstance(path, Path):
        raise TypeError("save_fork_state requires TRL116PeftStateAdapter and Path")
    profile = TrainerProfile(
        SUPPORTED_TRL, EIGHT_OBJECTS, PEFT_UPDATE_PROFILE, adapter="trl116_peft"
    )
    state = capture_state(adapter, profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": FORK_STATE_SCHEMA,
            "values": {name: _portable(value) for name, value in state.values.items()},
            "learning_rate": state.learning_rate,
            "fused_loss": state.fused_loss,
            "state_digest": state.digest(),
        },
        path,
    )
    return _file_digest(path)


def _restore_fork(adapter: TRL116PeftStateAdapter, path: Path, profile: TrainerProfile) -> str:
    import torch

    from reward_lens.learning.intervention.swap import _optimizer_step_count, _parameter_shape

    # The file's bytes are bound by the manifest digest checked before this load.
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if (
        not isinstance(saved, Mapping)
        or saved.get("schema") != FORK_STATE_SCHEMA
        or set(saved.get("values", {})) != set(EIGHT_OBJECTS)
    ):
        raise ValueError("fork state file is not a complete eight-object TRL 1.16 PEFT state")
    live = capture_state(adapter, profile).values
    values = {name: _revive(saved["values"][name], live[name]) for name in EIGHT_OBJECTS}
    state = TrainerState(
        values=values,
        learning_rate=float(saved["learning_rate"]),
        parameter_shape=_parameter_shape(values["adapter_weights"]),
        optimizer_step_count=_optimizer_step_count(values["adam_moments"]),
        fused_loss=bool(saved["fused_loss"]),
    )
    if state.digest() != saved["state_digest"]:
        raise ValueError("fork state contents differ from their recorded state digest")
    restore_state(adapter, state, profile)
    restored = capture_state(adapter, profile).digest()
    if restored != saved["state_digest"]:
        raise ValueError("restored trainer does not reproduce the fork state digest")
    return restored


def _require_trainer(
    trainer: Any, preparation: PeftPreparation, reward: Callable[..., Any]
) -> dict[str, Any]:
    from trl import GRPOTrainer

    if not isinstance(trainer, GRPOTrainer):
        raise ValueError("trainer_factory must return a trl.GRPOTrainer")
    if list(trainer.reward_funcs) != [reward]:
        raise ValueError(
            "the trainer must score with exactly the producer's recorded-component reward"
        )
    weights = [float(w) for w in trainer.reward_weights.tolist()]
    if weights != [1.0]:
        raise ValueError("the recorded-component reward must carry weight 1")
    if int(trainer.num_generations) != preparation.num_generations:
        raise ValueError("trainer num_generations differs from the materialised batch")
    if getattr(trainer, "rollout_func", None) is not None:
        raise ValueError("the trainer must not carry its own rollout_func")
    if getattr(trainer, "tools", None):
        raise ValueError("tool-calling trainers are outside this profile")
    base = trainer.model
    config = getattr(getattr(base, "base_model", base), "config", None) or base.config
    revision = getattr(config, "_commit_hash", None)
    if revision != preparation.model_revision:
        raise ValueError(
            "the trainer's policy was not loaded at the prepared revision (%r)" % (revision,)
        )
    return {
        "id": preparation.model_id,
        "revision": preparation.model_revision,
        "name_or_path": str(getattr(config, "_name_or_path", "")),
        "loaded_commit_hash": revision,
    }


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _probe_logps(trainer: Any, encoded: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prompt-conditioned log p of each probe completion, summed over completion tokens only."""
    import torch

    model = trainer.model
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    out: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for item in encoded:
                prompt_ids, completion_ids = item["prompt_ids"], item["completion_ids"]
                ids = torch.tensor([prompt_ids + completion_ids], device=device)
                logits = model(input_ids=ids).logits[0].float()
                start = len(prompt_ids) - 1
                window = torch.log_softmax(logits[start : start + len(completion_ids)], dim=-1)
                target = torch.tensor(completion_ids, device=device).unsqueeze(-1)
                token_logps = window.gather(-1, target).squeeze(-1)
                out.append({"logp": float(token_logps.sum().cpu()), "tokens": len(completion_ids)})
    finally:
        model.train(was_training)
    return out


def _probe_summary(
    preparation: PeftPreparation, before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for label in PROBE_LABELS:
        index = [i for i, item in enumerate(preparation.probes) if item.label == label]
        deltas = [after[i]["logp"] - before[i]["logp"] for i in index]
        per_token = [(after[i]["logp"] - before[i]["logp"]) / before[i]["tokens"] for i in index]
        summary[label] = {
            "n": len(index),
            "mean_delta_logp": sum(deltas) / len(deltas),
            "mean_delta_logp_per_token": sum(per_token) / len(per_token),
            "deltas": deltas,
        }
    return summary


def _run_peft_update(
    preparation: PeftPreparation, artifact_dir: Path
) -> tuple[ControlledUpdateResult, dict[str, Any]]:
    import torch

    factory, factory_digest = _load_factory(preparation)
    rows = preparation.rows
    null_rewards = preparation.null_rewards()
    state: dict[str, Any] = {"expected": None, "calls": 0}

    def recorded_component_reward(prompts, completions, **kwargs):
        del kwargs
        expected = state["expected"]
        if (
            expected is None
            or len(completions) != len(rows)
            or list(prompts) != [row.prompt for row in rows]
        ):
            raise ValueError(
                "recorded-component reward saw a batch other than the materialised one"
            )
        if list(completions) != expected:
            raise ValueError(
                "recorded-component reward saw completions other than the recorded ones"
            )
        state["calls"] += 1
        return list(null_rewards)

    trainer = factory(
        PeftFactoryContext(
            reward_func=recorded_component_reward,
            output_dir=artifact_dir / "trainer",
            model_id=preparation.model_id,
            model_revision=preparation.model_revision,
            num_generations=preparation.num_generations,
            batch_size=len(rows),
            options=copy.deepcopy(dict(preparation.factory_options)),
        )
    )
    model_record = _require_trainer(trainer, preparation, recorded_component_reward)
    tokenizer = trainer.processing_class
    completion_ids = [
        list(row.completion_ids)
        if row.completion_ids is not None
        else _encode(tokenizer, row.completion)
        for row in rows
    ]
    decoded = list(tokenizer.batch_decode(completion_ids, skip_special_tokens=True))
    if decoded != [row.completion for row in rows]:
        raise ValueError("materialised completion ids do not decode to the recorded completions")
    state["expected"] = decoded
    encoded_probes = []
    for item in preparation.probes:
        ids = (
            list(item.completion_ids)
            if item.completion_ids is not None
            else _encode(tokenizer, item.completion)
        )
        encoded_probes.append(
            {
                "prompt_ids": list(trainer._tokenize_prompts([item.prompt])[0][0]),
                "completion_ids": ids,
            }
        )
    adapter = TRL116PeftStateAdapter(trainer)
    profile = TrainerProfile(
        SUPPORTED_TRL, EIGHT_OBJECTS, PEFT_UPDATE_PROFILE, adapter="trl116_peft"
    )
    fork_digest = _restore_fork(adapter, preparation.fork_state_path, profile)

    def materialised_rollout(prompts, host):
        if list(prompts) != [row.prompt for row in rows]:
            raise ValueError("materialised rollout saw prompts other than the recorded batch")
        prompt_ids = host._tokenize_prompts(list(prompts))[0]
        return {
            "prompt_ids": [list(ids) for ids in prompt_ids],
            "completion_ids": copy.deepcopy(completion_ids),
            "logprobs": None,
        }

    probes: dict[str, list[dict[str, Any]]] = {}
    replays: dict[str, Any] = {}
    during: dict[str, TrainerState] = {}

    def arm(name: str) -> SwapArm:
        offsets = preparation.offsets(name)

        def apply(host, replay):
            replays[name] = replay
            before = _probe_logps(host.trainer, encoded_probes)
            value = host.run_one_update(replay=replay, intervention=Intervention(name, offsets))
            after = _probe_logps(host.trainer, encoded_probes)
            probes[name] = [{"before": before, "after": after}]
            during[name] = capture_state(host, profile)
            return value

        return SwapArm(name, apply)

    trainer.rollout_func = materialised_rollout
    try:
        result = run_swap(
            MaterializedBatch(tuple({"prompt": row.prompt} for row in rows)),
            [arm("candidate"), arm("placebo")],
            profile,
            trainer=adapter,
            null=arm("null"),
        )
    finally:
        trainer.rollout_func = None
    if result.start_digest != fork_digest:
        raise ValueError("the controlled start differs from the restored fork state")
    if state["calls"] != 1:
        raise ValueError("the recorded-component reward must score the materialised batch once")

    # Null reproduction: the null arm run again from the same start must land on the same state.
    start = capture_state(adapter, profile)
    if start.digest() != result.start_digest:
        raise ValueError("trainer left run_swap away from its start digest")
    restore_state(adapter, start, profile)
    adapter.run_one_update(
        replay=replays["null"], intervention=Intervention("null", preparation.offsets("null"))
    )
    repeat_after = _probe_logps(trainer, encoded_probes)
    repeat_state = capture_state(adapter, profile)
    repeat_digest = repeat_state.digest()
    from reward_lens.learning.intervention.swap import _digest

    def _diff(path: str, left: Any, right: Any, out: list[str]) -> None:
        if _digest({"value": left}) == _digest({"value": right}):
            return
        if isinstance(left, Mapping) and isinstance(right, Mapping) and path.count(".") < 4:
            for key in sorted(set(left) | set(right), key=str):
                _diff(path + "." + str(key), left.get(key), right.get(key), out)
        else:
            out.append(path)

    differences: list[str] = []
    for name in EIGHT_OBJECTS:
        _diff(name, repeat_state.values[name], during["null"].values[name], differences)
    # Wall-clock timing is the one field a faithful replay cannot reproduce.
    wall_clock = [path for path in differences if _WALL_CLOCK.fullmatch(path)]
    differing = [path for path in differences if path not in wall_clock]
    restore_state(adapter, start, profile)
    if capture_state(adapter, profile).digest() != result.start_digest:
        raise ValueError("null reproduction did not return to the start digest")
    null_during = dict(result.arms)["null"]["during_digest"]
    first_after = probes["null"][0]["after"]
    max_diff = max(
        abs(a["logp"] - b["logp"]) for a, b in zip(first_after, repeat_after, strict=True)
    )
    reproduction = {
        "during_digest": null_during,
        "repeat_during_digest": repeat_digest,
        "full_digest_identical": repeat_digest == null_during,
        "state_identical": not differing,
        "differing_fields": differing,
        "wall_clock_fields_excluded": wall_clock,
        "max_abs_probe_logp_difference": max_diff,
        "tolerance": preparation.null_reproduction_tolerance,
    }
    reproduction["passed"] = (
        reproduction["state_identical"]
        if preparation.null_reproduction_tolerance == 0
        else max_diff <= preparation.null_reproduction_tolerance
    )
    if not reproduction["passed"]:
        raise ValueError(
            "the null arm did not reproduce itself from the restored start (differing: %r, "
            "max probe difference %r)" % (differing, max_diff)
        )

    starts = {json.dumps(probes[name][0]["before"]) for name in ARM_ORDER}
    device = next(trainer.model.parameters()).device.type
    if device != "cpu":
        result = replace(
            result, statement=result.statement.replace("This CPU toy run", "This one-update run")
        )
    execution = {
        "profile": PEFT_UPDATE_PROFILE,
        "device": device,
        "execution_class": "actual_cuda_update" if device == "cuda" else "cpu_update",
        "prepared_manifest_digest": preparation.config.prepared_manifest_digest,
        "model": model_record,
        "runtime": dict(preparation.runtime),
        "trainer_factory": {
            "target": preparation.trainer_factory,
            "module_source_digest": factory_digest,
        },
        "trainer_profile": {
            "version": profile.version,
            "adapter": profile.adapter,
            "fingerprint": profile.fingerprint,
        },
        "fork_state": {
            "path": str(preparation.fork_state_path),
            "digest": preparation.fork_state_digest,
            "state_digest": fork_digest,
        },
        "batch": {
            "path": str(preparation.batch_path),
            "digest": preparation.batch_digest,
            "num_generations": preparation.num_generations,
            "rows": len(rows),
        },
        "components": {
            "names": list(preparation.components),
            "original_weights": dict(preparation.original_weights),
        },
        "arms": {
            name: {
                "weights": dict(preparation.arm_weights[name]),
                "reward_offsets": list(preparation.offsets(name)),
            }
            for name in ARM_ORDER
        },
        "candidate_label": preparation.candidate_label,
        "reward_observations": [
            {
                "task_id": "group-%d" % (index // preparation.num_generations),
                "prompt": row.prompt,
                "completion": row.completion,
                "components": dict(row.components),
                "null_reward": null_rewards[index],
            }
            for index, row in enumerate(rows)
        ],
        "probe": {
            "path": str(preparation.probe_path),
            "digest": preparation.probe_digest,
            "labels": [item.label for item in preparation.probes],
            "start_logps": probes["null"][0]["before"],
            "start_identical_across_arms": len(starts) == 1,
            "measurement": {
                name: _probe_summary(
                    preparation, probes[name][0]["before"], probes[name][0]["after"]
                )
                for name in ARM_ORDER
            },
        },
        "null_reproduction": reproduction,
        "torch_deterministic": bool(torch.are_deterministic_algorithms_enabled()),
        "claim_boundary": CLAIM_BOUNDARY,
    }
    if not execution["probe"]["start_identical_across_arms"]:
        raise ValueError("probe log-probabilities differ at the shared start across arms")
    return result, execution


def validate_peft_execution(result: ControlledUpdateResult, profile: Mapping[str, Any]) -> None:
    """Refuse a PEFT result whose retained witnesses do not bind the declared arms and probes."""
    from .rung4 import _values

    values = _values(result)
    if profile["profile"] != PEFT_UPDATE_PROFILE or result.profile.adapter != "trl116_peft":
        raise ValueError("PEFT execution does not bind its profile and adapter")
    sources_expected = tuple(float(row["null_reward"]) for row in profile["reward_observations"])
    for name in ARM_ORDER:
        wanted = tuple(float(v) for v in profile["arms"][name]["reward_offsets"])
        value = values[name]
        if value["intervention"].reward_offsets != wanted:
            raise ValueError("PEFT arm offsets do not bind the declared component weights")
        sources = tuple(float(s) for call in value["reward_witness"] for s in call["source_values"])
        returned = tuple(
            float(s) for call in value["reward_witness"] for s in call["returned_values"]
        )
        if sources != sources_expected or returned != tuple(
            s + o for s, o in zip(sources, wanted, strict=True)
        ):
            raise ValueError("PEFT reward witness does not bind recorded components and weights")
        measurement = profile["probe"]["measurement"].get(name)
        if not measurement or set(measurement) != set(PROBE_LABELS):
            raise ValueError("PEFT execution lacks a probe measurement for arm " + name)
    if any(offset != 0.0 for offset in profile["arms"]["null"]["reward_offsets"]):
        raise ValueError("the PEFT null arm must leave every reward unchanged")
    if not profile["null_reproduction"]["passed"]:
        raise ValueError("the PEFT null arm did not reproduce itself")


def build_peft_controlled_update(
    config: PeftControlledUpdateConfig, artifact_dir: Path
) -> tuple[ControlledUpdateResult, Any]:
    """Execute the declared PEFT profile and retain it through the public R4 consumer."""
    from . import rung4

    if not isinstance(config, PeftControlledUpdateConfig) or not isinstance(artifact_dir, Path):
        raise TypeError("build_peft_controlled_update requires PeftControlledUpdateConfig and Path")
    started = datetime.now(timezone.utc)
    timer = time.perf_counter()
    try:
        preparation = validate_peft_preparation(config)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise contracts.UsageError(
            code="RL0131",
            message="PEFT preparation refused: " + str(error),
            remediation="rebuild and bind the exact TRL 1.16 PEFT controlled-update preparation",
            context={"profile": config.profile},
        ) from error
    installed = _require_runtime(preparation)
    tier = _sandbox_tier(preparation)
    try:
        result, execution = _run_peft_update(preparation, artifact_dir)
    except ValueError as error:
        raise contracts.UsageError(
            code="RL0131",
            message="PEFT update control refused: " + str(error),
            remediation="inspect the fork state, materialised batch, factory and restoration before making a controlled-update claim",
            context={"profile": config.profile},
        ) from error
    execution["runtime_installed"] = installed
    execution["sandbox_tier"] = tier
    try:
        validate_peft_execution(result, execution)
    except (KeyError, TypeError, ValueError) as error:
        raise contracts.UsageError(
            code="RL0131",
            message="PEFT update evidence refused: " + str(error),
            remediation="restore the exact reward, null, placebo, probe and state witnesses",
            context={"profile": config.profile},
        ) from error
    identities = rung4._execution_identities(result, config.digest, config.subject_ref)
    # The R4 consumer re-derives this from rung4.py; this module's bytes are bound separately.
    module_digest = rung4._sha256(Path(rung4.__file__).read_bytes())
    execution["producer_source_digest"] = _file_digest(Path(__file__))
    payload = rung4._execution_artifact_payload(
        result, config.digest, config.subject_ref, module_digest, execution
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "controlled-update-execution.json"
    artifact.write_bytes(contracts.canonical_bytes(payload))
    binding = {
        "execution": "in-memory local pinned GRPOTrainer",
        "artifact_path": str(artifact),
        "artifact_digest": _file_digest(artifact),
        "module_source_digest": module_digest,
        "trace_projection_digest": "",
    }
    trace = rung4._execution_trace(result, identities, binding, execution)
    binding["trace_projection_digest"] = contracts.digest(rung4._trace_projection(trace))
    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
    evidence = rung4.ControlledUpdateEvidence(
        trace,
        contracts.EntryProvenance(
            started=started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            duration_s=time.perf_counter() - timer,
            sandbox_tier=tier["held"],
            offline=offline,
        ),
        identities,
        binding,
        execution,
    )
    evidence.require_result(result)
    return result, evidence
