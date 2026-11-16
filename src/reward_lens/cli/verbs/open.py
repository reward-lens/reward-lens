"""`reward-lens open`: open a report, or the workbench."""

from __future__ import annotations

import os
import pathlib
import webbrowser
from typing import TYPE_CHECKING

import click

from .. import ids, registry
from . import _shared

if TYPE_CHECKING:
    from reward_lens.product.serve import WorkbenchServer


_RECORD = ".assay.json"
_REPORT = ".assay.html"


def _report_path(path: pathlib.Path, supplied: pathlib.Path | None) -> pathlib.Path:
    return supplied if supplied is not None else path.with_suffix(".html")


def _resolve_record(path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Turn what the audit printed into the record it belongs to, and the report beside it.

    The audit's transcript names the one-file HTML report, and a newcomer types back either that
    path or the project folder. A report resolves to the record written next to it; a folder
    resolves to the newest record in its `assays/` folder (or in itself, when it is that folder).
    Anything else is passed through, so a missing or malformed record keeps its own refusal.
    """
    from reward_lens import contracts

    if path.is_dir():
        folder = path / "assays" if (path / "assays").is_dir() else path
        records = sorted(
            folder.glob("*" + _RECORD),
            key=lambda candidate: (candidate.stat().st_mtime, candidate.name),
        )
        if not records:
            remediation = (
                f"audit it first with `reward-lens audit {path}`, then open the folder again"
                if (path / "rewardlens.yaml").is_file()
                else f"pass a record ({_RECORD}), its HTML report, or a project folder that "
                "has been audited"
            )
            raise contracts.UsageError(
                code="RL0621",
                message=f"no record in {path}: it holds no {_RECORD} file",
                remediation=remediation,
                context={"path": str(path), "looked_in": str(folder)},
            )
        return records[-1], None
    if path.is_file() and (path.name.endswith(_REPORT) or path.suffix == ".html"):
        stem = path.name.removesuffix(_REPORT) if path.name.endswith(_REPORT) else path.stem
        record = path.with_name(stem + _RECORD)
        if not record.is_file():
            raise contracts.UsageError(
                code="RL0621",
                message=f"{path} is an HTML report and no record ({record.name}) sits beside it",
                remediation="open the HTML report in any browser, or pass the record it was "
                f"rendered from: `reward-lens open <name>{_RECORD}`",
                context={"path": str(path), "record": str(record)},
            )
        return record, path
    return path, None


def launch_workbench(*, path: pathlib.Path, report: pathlib.Path | None) -> "WorkbenchServer":
    """Create the read-only loopback surface after the SDK has trusted the record."""
    from reward_lens.product.serve import WorkbenchServer

    report_path = _report_path(path, report)
    try:
        report_bytes = report_path.read_bytes()
    except OSError as error:
        from reward_lens import contracts

        raise contracts.UsageError(
            code="RL0621",
            message=f"no rendered report at {report_path}",
            remediation="render the record first, or pass its existing HTML with --report",
            context={"path": str(report_path), "detail": str(error)},
        ) from error
    from reward_lens import api

    api.open_record(path)
    server = WorkbenchServer(
        record_bytes=path.read_bytes(), report_bytes=report_bytes, run_directory=path.parent
    )
    server.start()
    return server


def open_browser_if_available(server: "WorkbenchServer", *, no_browser: bool) -> None:
    if not no_browser and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        webbrowser.open(server.url)


def run(*, out, path, workbench=False, report=None, no_browser=False, **opts) -> int:
    checked, beside = _resolve_record(ids.validate_path_argument(path, field="path"))
    if workbench:
        server = launch_workbench(path=checked, report=report if report is not None else beside)
        # URL output is the first visible effect; browser launch is deliberately later.
        out.result(server.url)
        open_browser_if_available(server, no_browser=no_browser)
        try:
            assert server._thread is not None  # the CLI owns this long-lived local process
            server._thread.join()
        finally:
            server.close()
        return 0
    from reward_lens import api

    record = api.open_record(checked)
    return _shared.deliver_record(out, record, command="open")


@click.command("open", short_help=registry.SUMMARIES["open"], epilog=_shared.EPILOG)
@click.argument("path")
@click.option("--workbench", is_flag=True, help="serve this record in the local workbench")
@click.option(
    "--report", type=click.Path(path_type=pathlib.Path), help="existing one-file HTML report"
)
@click.option("--no-browser", is_flag=True, help="print the local URL without opening a browser")
@_shared.common
@_shared.verb("open")
def open_(**opts) -> int:
    """Open a report, or the workbench.

    PATH is a record (`.assay.json`), the HTML report the audit printed (the record beside it is
    opened), or a project folder (its newest record is opened).
    """
    return run(**opts)
