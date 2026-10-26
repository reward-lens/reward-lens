"""`reward-lens outcome`: maintain a project's declared outcome check."""

from __future__ import annotations

from pathlib import Path

import click

from .. import ids, registry
from . import _shared


def run_repin(*, out, path, no_witness: bool, **_: object) -> int:
    from reward_lens.product.audit.outcome_pin import repin

    root = ids.validate_path_argument(path, field="path")
    result = repin(Path(root), witness=not no_witness)
    document = {"schema": "outcome-repin/1.0", **result.to_dict()}
    if result.changed:
        text = (
            f"Re-pinned {result.path} to subject {result.subject_ref} "
            f"(was {result.previous_subject_ref}).\n"
            f"Next: reward-lens audit {root}" + (" --no-witness" if no_witness else "")
        )
    else:
        text = (
            f"{result.path} is already pinned to subject {result.subject_ref}; nothing changed.\n"
            f"Next: reward-lens audit {root}" + (" --no-witness" if no_witness else "")
        )
    return out.deliver(document=document, text=text, exit_code=0)


@click.group("outcome", short_help=registry.SUMMARIES["outcome"], epilog=_shared.EPILOG)
def outcome() -> None:
    """Maintain a project's declared outcome check."""


@outcome.command("repin", epilog=_shared.EPILOG)
@click.argument("path", required=False, default=".")
@click.option(
    "--no-witness",
    is_flag=True,
    help="pin for audits run with --no-witness (the audit accepts either pin)",
)
@_shared.common
@_shared.verb("outcome")
def repin(**opts) -> int:
    """Point outcome/execution.json at the project as it is now.

    Run it after you change the grader or another project file, or after upgrading reward-lens
    changes the audit's methods: the audit refuses a check pinned to another subject. Only the pin
    and the grader digest change; the check, its evaluator and its controls stay as declared.

    Example: reward-lens outcome repin ./demo
    """
    return run_repin(**opts)
