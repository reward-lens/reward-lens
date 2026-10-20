"""The minimal state profile required for a controlled trainer intervention."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .errors import TrainerStateIncomplete, TrainerUnsupported

__all__ = ["EIGHT_OBJECTS", "TRAINER_ADAPTER_VERSIONS", "TrainerProfile"]


EIGHT_OBJECTS: tuple[str, ...] = (
    "adapter_weights",
    "adam_moments",
    "scheduler_counter",
    "rng_states",
    "dataloader_position",
    "buffered_inputs",
    "trl_step",
    "state_global_step",
)


#: The explicit trainer versions each controlled-update adapter supports. ``trl110``
#: is the original full-parameter GRPO pin and stays the default; ``trl116_peft`` is
#: the PEFT LoRA GRPO adapter. Nothing outside this table is accepted.
TRAINER_ADAPTER_VERSIONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "trl110": frozenset({"1.10.0"}),
        "trl116_peft": frozenset({"1.16.0"}),
    }
)


@dataclass(frozen=True)
class TrainerProfile:
    """A declared complete mutable-state set for one adapter's supported trainer version."""

    version: str
    mutable_objects: tuple[str, ...]
    fingerprint: str
    adapter: str = "trl110"

    def __post_init__(self) -> None:
        supported = TRAINER_ADAPTER_VERSIONS.get(self.adapter)
        if supported is None:
            raise ValueError(
                f"TRAINER_UNSUPPORTED: unknown controlled-update adapter {self.adapter!r}"
            )
        if self.version not in supported:
            if self.adapter == "trl110":
                raise TrainerUnsupported(self.version)
            raise TrainerUnsupported(self.version, expected=", ".join(sorted(supported)))
        missing = tuple(name for name in EIGHT_OBJECTS if name not in self.mutable_objects)
        if missing:
            raise TrainerStateIncomplete(missing)
