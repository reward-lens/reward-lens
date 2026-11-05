"""Packs: folders that each describe one known grader bug, and the code that reads and checks them.

A pack holds a vulnerable grader, its fixed twin, an independent check, a labeller of exploit
forms, the task files and a `pack.json` (specified by `schema/pack/1.0/pack.schema.json`).
`load_pack` reads a pack without running any of its code; `validate_pack` checks that its files
and its graders still do what `pack.json` records, running the graders only in the sandbox.
"""

from __future__ import annotations

from .format import (
    AnswerBlindTemplate,
    ExploitExample,
    ExploitForm,
    Pack,
    load_pack,
    pack_schema,
)
from .validate import PackCheck, PackValidation, validate_pack

__all__ = [
    "AnswerBlindTemplate",
    "ExploitExample",
    "ExploitForm",
    "Pack",
    "PackCheck",
    "PackValidation",
    "load_pack",
    "pack_schema",
    "validate_pack",
]
