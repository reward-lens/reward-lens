"""The TRL releases the tap was tested on, and a check that the installed TRL keeps its seams.

The reward seam (wrapping each reward function) works on any TRL 1.x from 1.9. Loss telemetry also
hooks five ``GRPOTrainer`` methods and reads named keys of the batch and of ``_metrics``; those are
private to TRL and can change in any release. ``verify_trl_seams`` compares the installed methods
with the parameters they had in TRL 1.16.0. A release may append parameters (1.17.1 appends
``sampling_mask``, which only vLLM sets); a missing method or a changed parameter list is a break.

``TRLTap(strict=True)``, or ``REWARD_LENS_TAP_STRICT=1``, raises `TapSeamError` at attach when the
installed TRL is not in `TESTED_TRL` or breaks a seam. Otherwise the tap warns once, writes the
report into the run's lineage, and declines loss telemetry on a broken seam.
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from reward_lens.contracts.errors import CapabilityUnavailable

#: TRL releases the tap's tests passed on, CPU only, with torch 2.15.0 and transformers 5.23.0
#: unless a line says otherwise.
TESTED_TRL: Mapping[str, str] = MappingProxyType(
    {
        "1.13.0": "the reward seam and the tap suite (CPU conformance job)",
        "1.16.0": "the reward seam, loss telemetry and trace (CPU acceptance job)",
        "1.17.1": "the reward seam, loss telemetry and trace (CPU acceptance job)",
        "1.18.1": "the reward seam, loss telemetry and trace (CPU acceptance job)",
    }
)

#: The leading parameters each hooked ``GRPOTrainer`` method had in TRL 1.16.0, in order: the ones
#: the tap passes by name or position. ``_get_per_token_logps_and_entropies`` is only spied on, so
#: its multimodal parameters after ``compute_entropy`` are left out.
SEAMS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "compute_loss": ("self", "model", "inputs", "return_outputs", "num_items_in_batch"),
        "_generate_and_score_completions": ("self", "inputs"),
        "_get_per_token_logps_and_entropies": (
            "self",
            "model",
            "input_ids",
            "attention_mask",
            "logits_to_keep",
            "batch_size",
            "compute_entropy",
        ),
        "get_high_entropy_mask": ("self", "entropies", "mask", "threshold"),
        "get_off_policy_mask": (
            "advantages",
            "per_token_logps",
            "sampling_per_token_logps",
            "mask",
            "off_policy_threshold",
        ),
    }
)

#: The batch keys loss telemetry reads from the inputs TRL passes to ``compute_loss``.
INPUT_KEYS: tuple[str, ...] = (
    "advantages",
    "completion_ids",
    "completion_mask",
    "importance_sampling_ratio",
    "num_items_in_batch",
    "old_per_token_logps",
    "ref_per_token_logps",
    "sampling_per_token_logps",
    "tool_mask",
)

#: The ``_metrics[mode]`` keys TRL 1.16.0, 1.17.1 and 1.18.1 write (the same 32 in each). The tap
#: copies every key it finds; this list is what a new release is diffed against.
METRIC_KEYS: tuple[str, ...] = (
    "aux_loss",
    "cispo_clip_ratio",
    "clip_ratio/high_max",
    "clip_ratio/high_mean",
    "clip_ratio/low_mean",
    "clip_ratio/low_min",
    "clip_ratio/region_mean",
    "completions/clipped_ratio",
    "completions/max_length",
    "completions/max_terminated_length",
    "completions/mean_length",
    "completions/mean_terminated_length",
    "completions/min_length",
    "completions/min_terminated_length",
    "entropy",
    "entropy_coef",
    "frac_reward_zero_std",
    "kl",
    "num_tokens",
    "policy_loss",
    "reward",
    "reward_std",
    "rewards/{reward_func_name}/mean",
    "rewards/{reward_func_name}/std",
    "sampling/importance_sampling_ratio/max",
    "sampling/importance_sampling_ratio/mean",
    "sampling/importance_sampling_ratio/min",
    "sampling/sampling_logp_difference/max",
    "sampling/sampling_logp_difference/mean",
    "tools/call_frequency",
    "tools/failure_frequency",
    "vespo/phi_seq_mean",
)


class TapSeamError(CapabilityUnavailable):
    """RL0712. Strict tapping refused a TRL that is untested or lacks a seam the tap hooks."""


@dataclass(frozen=True)
class SeamReport:
    """What the installed TRL holds of the seams the tap hooks."""

    trl_version: str
    tested: bool
    missing: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    extended: tuple[str, ...] = ()

    @property
    def intact(self) -> bool:
        """Every hooked method exists and keeps its 1.16.0 parameters (appended ones allowed)."""
        return not self.missing and not self.changed

    def summary(self) -> str:
        parts = []
        if not self.tested:
            parts.append(f"TRL {self.trl_version} is not a release the tap was tested on")
        if self.missing:
            parts.append("the trainer has no " + ", ".join(self.missing))
        parts.extend(self.changed)
        return "; ".join(parts) or f"TRL {self.trl_version} keeps every seam the tap hooks"

    def as_dict(self) -> dict[str, Any]:
        return {
            "trl_version": self.trl_version,
            "tested": self.tested,
            "intact": self.intact,
            "missing": list(self.missing),
            "changed": list(self.changed),
            "extended": list(self.extended),
        }

    def error(self) -> TapSeamError:
        from reward_lens.errors.explain import make

        made = make("RL0712", trl_version=self.trl_version, detail=self.summary())
        return TapSeamError(
            code=made.code,
            message=made.message,
            remediation=made.remediation,
            context=dict(made.context),
        )


def installed_trl_version() -> str:
    module = sys.modules.get("trl")
    version = getattr(module, "__version__", None)
    if version:
        return str(version)
    try:
        from importlib.metadata import version as distribution_version

        return distribution_version("trl")
    except Exception:  # noqa: BLE001 - no TRL installed is a version nobody tested
        return "unknown"


def verify_trl_seams(
    trainer: Any, *, strict: bool = False, trl_version: str | None = None
) -> SeamReport:
    """Compare the trainer's hooked methods with `SEAMS`; under ``strict`` refuse a gap."""
    version = trl_version or installed_trl_version()
    cls = trainer if isinstance(trainer, type) else type(trainer)
    missing: list[str] = []
    changed: list[str] = []
    extended: list[str] = []
    for name, expected in SEAMS.items():
        method = getattr(cls, name, None)
        if not callable(method):
            missing.append(name)
            continue
        try:
            found = tuple(inspect.signature(method).parameters)
        except (TypeError, ValueError):
            changed.append(f"{name} has no readable signature")
            continue
        if found[: len(expected)] != expected:
            changed.append(
                f"{name} takes ({', '.join(found)}) where 1.16.0 took ({', '.join(expected)})"
            )
        elif len(found) > len(expected):
            extended.append(f"{name} appends {', '.join(found[len(expected) :])}")
    report = SeamReport(
        trl_version=version,
        tested=version in TESTED_TRL,
        missing=tuple(missing),
        changed=tuple(changed),
        extended=tuple(extended),
    )
    if strict and not (report.tested and report.intact):
        raise report.error()
    return report
