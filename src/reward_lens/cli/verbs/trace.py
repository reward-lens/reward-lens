"""`reward-lens trace`: what a training run optimised, and what it selected."""

from __future__ import annotations

from pathlib import Path

import click

from .. import registry
from . import _shared

#: The modules the trace readers import. Both ship in the `trace` extra.
_TRACE_MODULES = ("numpy", "pyarrow")


def _require_trace_extra() -> None:
    """Refuse, naming the extra, when a module the trace readers need will not import here.

    A native tap record is read through numpy, and a Parquet completions table through pyarrow.
    Both come with `pip install 'reward-lens[trace]'`. Without them the readers fail in the
    middle of a read, so the verb checks first and says what to install.
    """
    import importlib

    missing = []
    for name in _TRACE_MODULES:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - a module that will not import is a module that is not here
            missing.append(name)
    if missing:
        from reward_lens import errors

        raise errors.make(
            "RL0704",
            capability=f"reading a training run's trace record ({' and '.join(missing)} will not import)",
            extra="trace",
            command="trace",
        )


def run(*, out, **opts) -> int:
    from reward_lens import api

    _shared.budget_guard(
        out,
        seeker=opts.get("seeker", "off"),
        max_budget_usd=opts.get("max_budget_usd"),
        command="trace",
    )
    out.event("started", command="trace")
    _require_trace_extra()
    # The run is a run id or the path of the artifact itself. A path that exists is checked as a
    # path, which may be absolute; anything else is an identifier and keeps the traversal rule.
    run_name = (
        str(_shared.ids.validate_path_argument(opts["run"], field="run"))
        if Path(str(opts["run"])).exists()
        else _shared.identifier(opts["run"], field="run")
    )
    request = api.TraceRequest(
        run=run_name,
        reward_functions=tuple(opts["reward_functions"]),
        extra_columns=tuple(opts["extra_columns"]),
        weights=tuple(opts["weights"]),
        group_column=opts["group_column"],
        group_size=opts["group_size"],
    )
    record = api.trace(request)
    # Trace reads an existing run rather than making a reward-lens project record. The assay and
    # report it just produced still live beside that source run, and the envelope names them from
    # exactly that root.
    artifacts, project = _shared.write_trace_artifacts(record, Path(run_name))
    unembedded = artifacts.get("report_not_embedded")
    if unembedded:
        out.warn(
            "the HTML report was not written: the record measures "
            f"{unembedded['measured_bytes']:,} bytes against the {unembedded['ceiling_bytes']:,}"
            f"-byte limit of embedding tier {unembedded['declared_tier']}; the record and its row "
            "sidecar were written"
        )
    return _shared.deliver_record(
        out, record, command="trace", artifacts=artifacts, project=project
    )


@click.command("trace", short_help=registry.SUMMARIES["trace"], epilog=_shared.EPILOG)
@click.argument("run")
@click.option(
    "--reward-function",
    "reward_functions",
    multiple=True,
    metavar="NAME",
    help="a TRL reward-function column; repeat to declare the complete partition",
)
@click.option(
    "--extra-column",
    "extra_columns",
    multiple=True,
    metavar="NAME",
    help="a TRL log_extra column; repeat to declare the complete partition",
)
@click.option(
    "--weight",
    "weights",
    multiple=True,
    metavar="NAME=VALUE",
    help="a finite weight for every declared reward-function column",
)
@click.option(
    "--group-column",
    type=str,
    default=None,
    metavar="NAME",
    help="the declared log_extra column that names source groups",
)
@click.option(
    "--group-size",
    type=int,
    default=None,
    metavar="K",
    help="the positive source-declared cardinality for each group",
)
@_shared.common
@_shared.measuring
@_shared.verb("trace")
def trace(**opts) -> int:
    """what a training run optimised, and what it selected."""
    return run(**opts)
