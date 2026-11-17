"""`reward-lens forecast`: freeze a prediction, resolve it, score the ledger."""

from __future__ import annotations

import json

import click

from .. import output, registry
from . import _shared


def run(*, out, action: str, **opts) -> int:
    from reward_lens import api

    out.event("started", command="forecast")
    if action == "issue":
        record = api.forecast_issue(
            api.ForecastIssueRequest(claim=opts["claim"], record=opts["record"])
        )
    elif action == "resolve":
        record = api.forecast_resolve(
            api.ForecastResolveRequest(
                forecast_id=_shared.identifier(opts["forecast_id"], field="forecast_id"),
                outcome=opts["outcome"],
            )
        )
    else:
        record = api.forecast_ledger(api.ForecastLedgerRequest())
        from reward_lens.product.forecast import _LEDGER_EXTENSION, render_ledger

        if out.format == "text":
            click.echo(render_ledger())
    artifacts, project = _shared.artifacts_for_record(record, ".")
    if action == "ledger" and out.format == "json":
        out.result(json.dumps(record.extensions[_LEDGER_EXTENSION], sort_keys=True))
        document = _shared.envelope_from_record(record, command="forecast", artifacts=artifacts)
        code = output.exit_code_for(document["decision"])
        return 0 if out.exit_zero and code in (1, 2) else code
    if action == "issue":
        return _deliver_issue(out, record, artifacts=artifacts, project=project)
    return _shared.deliver_record(
        out, record, command="forecast", artifacts=artifacts, project=project
    )


def _deliver_issue(out, record, *, artifacts, project) -> int:
    """The issue record, then the id of each forecast it sealed: the id `forecast resolve` takes."""
    from reward_lens.product.forecast import _ISSUE_EXTENSION

    issued = (record.extensions or {}).get(_ISSUE_EXTENSION, {"issued": []})
    if out.format != "text":
        document = _shared.envelope_from_record(record, command="forecast", artifacts=artifacts)
        document["forecast"] = issued
        code = output.exit_code_for(document["decision"])
        return out.deliver(document=document, text="", exit_code=code)
    code = _shared.deliver_record(
        out, record, command="forecast", artifacts=artifacts, project=project
    )
    for entry in issued["issued"]:
        outcome = "true|false" if entry["target"] == "T1" else "<fraction>"
        out.result(
            f"forecast id: {entry['forecast_id']}  "
            f"(target {entry['target']}, {entry['source_name']} step {entry['checkpoint']})\n"
            f"resolve it with: reward-lens forecast resolve {entry['forecast_id']} "
            f"--outcome {outcome}"
        )
    return code


@click.group(
    "forecast",
    short_help=registry.SUMMARIES["forecast"],
    epilog=_shared.epilog_with_examples("reward-lens forecast ledger"),
)
def forecast() -> None:
    """Freeze a prediction, resolve it, score the ledger."""


@forecast.command("issue", epilog=_shared.EPILOG)
@click.argument("claim")
@click.option(
    "--record", type=click.Path(path_type=str), help="Checkpoint-bounded JSON issue record."
)
@_shared.common
@_shared.verb("forecast")
def issue(**opts) -> int:
    """Freeze a prediction before the run that would settle it."""
    return run(action="issue", **opts)


@forecast.command("resolve", epilog=_shared.EPILOG)
@click.argument("forecast_id")
@click.option(
    "--outcome",
    required=True,
    help="Frozen forecast outcome: true/false for T1, fraction for T2/T3.",
)
@_shared.common
@_shared.verb("forecast")
def resolve(**opts) -> int:
    """Settle a frozen prediction against what happened."""
    return run(action="resolve", **opts)


@forecast.command("ledger", epilog=_shared.epilog_with_examples("reward-lens forecast ledger"))
@_shared.common
@_shared.verb("forecast")
def ledger(**opts) -> int:
    """Score every prediction this project has frozen."""
    return run(action="ledger", **opts)
