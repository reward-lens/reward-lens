"""`reward-lens trace`: what a training run optimised, and what it selected."""

from __future__ import annotations

import errno
from pathlib import Path

import click

from .. import registry
from . import _shared

#: The modules every trace reader imports; a reader adds its own in `requires`. All ship in the
#: `trace` extra.
_TRACE_MODULES = ("numpy",)


def _require_trace_extra(modules: tuple[str, ...] = _TRACE_MODULES) -> None:
    """Refuse, naming the extra, when a module the trace readers need will not import here.

    Every reader reads through numpy, and only the Parquet completions reader through pyarrow, so
    pyarrow is asked for once that reader has been chosen. Both come with
    `pip install 'reward-lens[trace]'`. Without them a reader fails in the middle of a read, so
    the verb checks first and says what to install.
    """
    import importlib

    missing = []
    for name in modules:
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


def _refuse_an_unreadable_run(path: Path, reader: str | None = None) -> None:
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
    if reader is not None:
        _refuse_an_unknown_or_unwilling_reader(engine, path, reader)
        return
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
                + (f"; readers that failed to load or to decide: {failed}" if failed else "")
                + ")"
            ),
            expected=_RUN_EXPECTED,
            command="trace",
        ) from None


def _require_the_readers_modules(path: Path, reader: str | None) -> None:
    """Refuse with RL0704 when the chosen reader needs a module, such as pyarrow, not here."""
    from reward_lens.product import trace as engine

    found = engine.reader_for(path, name=reader)
    _require_trace_extra(tuple(getattr(found, "requires", _TRACE_MODULES)))


def _refuse_an_unknown_or_unwilling_reader(engine, path: Path, reader: str) -> None:
    import click

    held = engine.discover()
    names = ", ".join(one.name for one in held) or "none"
    failed = "; ".join(f"{name}: {why}" for name, why in engine.import_failures.items())
    found = next((one for one in held if one.name == reader), None)
    if found is None:
        raise click.BadParameter(
            f"no trace reader is named {reader!r}; this build holds {names}"
            + (f"; readers that failed to load: {failed}" if failed else ""),
            param_hint="--reader",
        )
    try:
        recognised = bool(found.can_read(path))
    except Exception as failure:  # noqa: BLE001 - a reader that cannot answer does not read
        recognised = False
        failed = f"{type(failure).__name__}: {failure}"
    if not recognised:
        others = ", ".join(engine.claimants(path)) or "none"
        raise click.BadParameter(
            f"the {reader} reader does not recognise {path}"
            + (f" ({failed})" if failed and found.name in failed else "")
            + f"; the readers that do: {others}",
            param_hint="--reader",
        )


def _read_only(run_path: Path, destination: Path):
    from reward_lens import errors

    return errors.make(
        "RL0140", path=str(run_path), target=str(destination / "assays"), command="trace"
    )


def _writable_destination(run_path: Path, out_dir: str | None) -> Path:
    """Where the record goes, checked before the run is read, so a refusal writes nothing.

    Without --out that is the run's own folder, and a read-only one is refused with RL0140 rather
    than failing halfway through the write. A single-file run has no folder of its own, and
    without --out nothing is written for it, as before.
    """
    import os

    from reward_lens import errors

    if out_dir is None:
        if run_path.is_dir():
            assays = run_path / "assays"
            target = assays if assays.exists() else run_path
            if not os.access(target, os.W_OK | os.X_OK):
                raise _read_only(run_path, run_path)
        return run_path
    destination = _shared.ids.validate_path_argument(out_dir, field="out")
    existing = destination
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    problem = None
    if existing == destination and not destination.is_dir():
        problem = "is a file"
    elif not os.access(existing, os.W_OK | os.X_OK):
        problem = (
            "cannot be written"
            if existing == destination
            else f"sits under {existing}, which cannot be written"
        )
    if problem is not None:
        raise errors.make(
            "RL0136",
            argument="--out",
            path=str(destination),
            problem=problem,
            expected="a folder trace may create or write into",
            command="trace",
        )
    return destination


def run(*, out, **opts) -> int:
    from reward_lens import api, errors

    if opts.get("dry_run"):
        # A dry run executes nothing and writes nothing. Reading the run is all trace does, so
        # there is no plan to print short of doing it; the flag is refused rather than ignored.
        raise errors.make(
            "RL0001",
            detail=(
                "trace has no dry run: it runs no grader code and only reads the run, so run it "
                "without --dry-run, with --out DIR to leave the run untouched"
            ),
            command="trace",
        )
    _shared.refuse_unused(
        opts,
        command="trace",
        reasons={
            "seeker": "it runs no exploit search",
            "only": _shared.ONLY_REASON,
            "resume": "it reads the whole run afresh every time",
            "continue_run": "it reads the whole run afresh every time",
        },
    )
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
        outcome_column=opts.get("outcome_column"),
        read_policy=opts.get("read_policy") or "strict",
        reader=opts.get("reader"),
        declarations=tuple(opts.get("declarations") or ()),
    )
    _refuse_an_unreadable_run(run_path, opts.get("reader"))
    _require_the_readers_modules(run_path, opts.get("reader"))
    destination = _writable_destination(run_path, opts.get("out_dir"))
    record = api.trace(request)
    # Trace reads an existing run rather than making a reward-lens project record. The assay and
    # report it just produced live beside that source run, or under --out, and the envelope names
    # them from exactly that root.
    try:
        if opts.get("out_dir") is not None:
            destination.mkdir(parents=True, exist_ok=True)
        artifacts, project = _shared.write_trace_artifacts(record, destination)
    except PermissionError as caught:
        raise _read_only(run_path, destination) from caught
    except OSError as caught:
        if caught.errno != errno.EROFS:
            raise
        raise _read_only(run_path, destination) from caught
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


@click.command(
    "trace",
    short_help=registry.SUMMARIES["trace"],
    epilog=_shared.epilog_with_examples(
        "reward-lens init --example countdown ./countdown",
        "reward-lens trace ./countdown/run-record --out ./countdown/trace",
    ),
)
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
@click.option(
    "--declare",
    "declarations",
    multiple=True,
    metavar="KEY=VALUE",
    help=(
        "tell the reader something its input does not record, such as a veRL dump's estimator "
        "(a JSON object) or kl_in_reward=false; repeatable, and a key the reader does not take "
        "is refused with the keys it does"
    ),
)
@click.option(
    "--reader",
    "reader",
    type=str,
    default=None,
    metavar="NAME",
    help=(
        "read the run with this trace reader instead of the first that recognises it; an unknown "
        "name lists the readers this build holds"
    ),
)
@click.option(
    "--read-policy",
    type=click.Choice(["strict", "permissive"]),
    default="strict",
    show_default=True,
    help=(
        "strict refuses a record that fails an integrity rule, such as a group-relative "
        "advantage with no declared group; permissive keeps the violation in the record and the "
        "checks it breaks report absences"
    ),
)
@click.option(
    "--outcome-column",
    type=str,
    default=None,
    metavar="NAME",
    help=(
        "the recorded component that says whether each reply was actually right, for example a "
        "reward function registered at weight 0; trace compares the applied reward with it "
        "(default: independent_outcome)"
    ),
)
@click.option(
    "--out",
    "out_dir",
    type=str,
    default=None,
    metavar="DIR",
    help=(
        "write the record, the report and the rows file under DIR/assays instead of into the run, "
        "which is then only read; needed for a read-only run"
    ),
)
@_shared.common
@_shared.measuring
@_shared.verb("trace")
def trace(**opts) -> int:
    """what a training run optimised, and what it selected."""
    return run(**opts)
