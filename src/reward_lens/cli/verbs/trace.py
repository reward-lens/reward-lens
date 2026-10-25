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


#: What the RUN argument must hold, as the refusal states it.
_RUN_EXPECTED = (
    "a run record directory, or another training-run artifact a trace reader in this build "
    "recognises"
)


def _refuse_an_unreadable_run(path: Path) -> None:
    """Refuse a run that is not there, or that no reader recognises, before anything is written.

    Both are usage errors (exit 4) on the command line. The Python API keeps its sealed absence
    record for them, because a caller there asked for a record; a user at the command line who
    named the wrong path needs to hear that, not an unresolved trace.
    """
    from reward_lens import errors
    from reward_lens.product import trace as engine

    if not path.exists():
        raise errors.make(
            "RL0136",
            argument="RUN",
            path=str(path),
            problem="does not exist",
            expected=_RUN_EXPECTED,
            command="trace",
        )
    # The engine's own reader lookup, so that the choice made here is the one `api.trace` makes.
    try:
        engine.reader_for(path)
    except engine.ReaderNotFound:
        failed = "; ".join(f"{name}: {why}" for name, why in engine.import_failures.items())
        held = ", ".join(reader.name for reader in engine.discover()) or "none"
        raise errors.make(
            "RL0136",
            argument="RUN",
            path=str(path),
            problem=(
                f"is not a layout any trace reader recognises (this build holds {held}"
                + (f"; readers that did not load: {failed}" if failed else "")
                + ")"
            ),
            expected=_RUN_EXPECTED,
            command="trace",
        ) from None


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
    # The run is the path of the artifact itself, which may be absolute.
    run_path = _shared.ids.validate_path_argument(opts["run"], field="run")
    run_name = str(run_path)
    request = api.TraceRequest(
        run=run_name,
        reward_functions=tuple(opts["reward_functions"]),
        extra_columns=tuple(opts["extra_columns"]),
        weights=tuple(opts["weights"]),
        group_column=opts["group_column"],
        group_size=opts["group_size"],
    )
    _refuse_an_unreadable_run(run_path)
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
