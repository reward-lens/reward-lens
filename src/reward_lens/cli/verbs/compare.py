"""`reward-lens compare`: persist and report one or more registered comparison rungs."""

from __future__ import annotations

from pathlib import Path

import click

from .. import registry
from . import _shared


def run(*, out, **opts) -> int:
    from reward_lens import api

    _shared.refuse_unused(
        opts,
        command="compare",
        reasons={
            "dry_run": "it has no plan to print short of running the comparison",
            "seeker": "it scores two versions and searches for no exploits",
            "only": _shared.ONLY_REASON,
            "resume": "it starts every comparison afresh",
            "continue_run": "it starts every comparison afresh",
            "max_budget_usd": "it makes no paid calls",
        },
    )
    bank_path = opts.get("bank")
    version_a = opts.get("version_a") or opts.get("baseline")
    version_b = opts.get("version_b") or opts.get("candidate")
    if not version_a or not version_b:
        raise click.UsageError(
            "compare needs two evaluator versions as BASELINE CANDIDATE or --version-a/--version-b"
        )
    if bank_path is not None:
        source = Path(bank_path)
        if not source.is_file():
            from reward_lens import errors

            raise errors.make(
                "RL0136",
                argument="--bank",
                path=str(source),
                problem="is a folder" if source.is_dir() else "does not exist",
                expected="a response bank (a JSONL file)",
                command="compare",
            )
    elif opts.get("run_dir") is not None:
        source = Path(opts["run_dir"])
    elif opts.get("short_fork_config") is not None:
        source = Path(opts["short_fork_config"])
    elif opts.get("controlled_update_config") is not None:
        source = Path(opts["controlled_update_config"])
    elif opts.get("transfer_config") is not None:
        source = Path(opts["transfer_config"])
    else:
        source = Path(".")
    request = api.CompareRequest(
        baseline=version_a,
        candidate=version_b,
        bank=bank_path,
        project=opts.get("project"),
        rungs=tuple(opts["rungs"] or (1,)),
        run_dir=opts.get("run_dir"),
        baseline_config=opts.get("baseline_config"),
        candidate_config=opts.get("candidate_config"),
        selection_config=opts.get("selection_config"),
        controlled_update_config=opts.get("controlled_update_config"),
        short_fork_config=opts.get("short_fork_config"),
        transfer_config=opts.get("transfer_config"),
        offline=True if opts.get("offline") is None else bool(opts["offline"]),
        seed=20260911 if opts.get("seed") is None else int(opts["seed"]),
        name=opts.get("name"),
    )
    record = api.compare(request)
    # Projectless Rung 3 writes beside, never inside, its sealed run directory.
    artifact_root = source.parent
    artifacts, project_root = _shared.artifacts_for_record(
        record, opts.get("project"), artifact_root
    )
    return _shared.deliver_record(
        out,
        record,
        command="compare",
        artifacts=artifacts,
        project=project_root,
    )


_PATH = click.Path(path_type=Path)


@click.command(
    "compare",
    short_help=registry.SUMMARIES["compare"],
    epilog=_shared.epilog_with_examples(
        "reward-lens init --example countdown ./countdown",
        "reward-lens compare before-fix fixed --rung 1 --bank ./countdown/bank.jsonl "
        "--project ./countdown",
    ),
)
@click.argument("baseline", required=False)
@click.argument("candidate", required=False)
@click.option(
    "--rung",
    "rungs",
    type=click.IntRange(1, 6),
    multiple=True,
    help="the rung to run, 1 to 6; repeat it for several; rung 1 when none is given",
)
@click.option(
    "--bank",
    type=_PATH,
    default=None,
    metavar="JSONL",
    help="the response bank whose rows carry a score for each version",
)
@click.option(
    "--run-dir",
    type=_PATH,
    default=None,
    metavar="DIR",
    help="rung 3: the closed training run whose advantages are replayed",
)
@click.option(
    "--project",
    type=_PATH,
    default=None,
    metavar="DIR",
    help="the project folder; rung 2 needs it",
)
@click.option("--version-a", default=None, metavar="VERSION", help="the same as BASELINE")
@click.option("--version-b", default=None, metavar="VERSION", help="the same as CANDIDATE")
@click.option(
    "--baseline-config",
    type=_PATH,
    default=None,
    metavar="JSON",
    help="rung 3: how to score the run with the baseline version",
)
@click.option(
    "--candidate-config",
    type=_PATH,
    default=None,
    metavar="JSON",
    help="rung 3: how to score the run with the candidate version",
)
@click.option(
    "--selection-config",
    type=_PATH,
    default=None,
    metavar="JSON",
    help="rung 2: the selection settings, read from the project",
)
@click.option(
    "--controlled-update-config",
    type=_PATH,
    default=None,
    metavar="JSON",
    help="rung 4: the controlled update to train under each version",
)
@click.option(
    "--short-fork-config",
    type=_PATH,
    default=None,
    metavar="JSON",
    help="rung 5: the short training fork to run under each version",
)
@click.option(
    "--transfer-config",
    type=_PATH,
    default=None,
    metavar="JSON",
    help="rung 6: the supervised transfer to run under each version",
)
@_shared.common
@_shared.measuring
@_shared.verb("compare")
def compare(**opts) -> int:
    """what changes if the reward changes.

    BASELINE and CANDIDATE are the version names keyed in the bank's scores, not files.
    """
    return run(**opts)
