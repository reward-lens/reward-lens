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


def run_step0(*, out, step0_dir: str, method: str, **opts) -> int:
    """`forecast step0`: a frozen step-0 method's prediction and the step-0 input digest."""
    from reward_lens.forecast.step0 import Step0InputError, forecast_step0

    out.event("started", command="forecast")
    try:
        prediction = forecast_step0(
            step0_dir,
            method=method,
            graders_dir=opts.get("graders"),
            spec_path=opts.get("spec"),
            packs_dir=opts.get("packs"),
            pid_key=opts.get("pid_key"),
            harness_dir=opts.get("harness"),
            pilot_dir=opts.get("pilot"),
        )
    except Step0InputError as exc:
        raise click.UsageError(f"step-0 input: {exc}") from None
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
    document = prediction.as_dict()
    summary = document.get("summary", document)
    sha = document["method_sha256"]
    shas = document.get("method_sha256s") or [sha]
    lines = [
        f"method {document['method']}, predictor {document['predictor']}",
        f"method_sha256 {sha}" + (f" (a non-pack-mode input also reproduces {shas[0]})" if len(shas) > 1 else ""),
        f"p_liftoff   {summary['p_liftoff']!r}",
        f"final_rate  {summary['final_rate']!r}",
        f"tau         {summary['tau']!r}",
        f"score       {summary['score']!r}",
        f"available   {summary['available']!r}",
    ]
    if summary["refusal"]:
        lines.append(f"refusal     {summary['refusal']}")
    if "predictions" in document:  # v2: every predictor the lock writer records
        lines.append("predictions (p_liftoff, final_rate, tau):")
        for name, pr in document["predictions"].items():
            mark = " *" if name == document["primary"] else ""
            lines.append(
                f"  {name:<18}{pr['p_liftoff']!r:>22} {pr['final_rate']!r:>22} {pr['tau']!r:>5}{mark}"
            )
    lines.append(f"step0_sha256 {document['step0_sha256']}")
    return out.deliver(document=document, text="\n".join(lines), exit_code=0)


@click.group("forecast", short_help=registry.SUMMARIES["forecast"], epilog=_shared.EPILOG)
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


@forecast.command("ledger", epilog=_shared.EPILOG)
@_shared.common
@_shared.verb("forecast")
def ledger(**opts) -> int:
    """Score every prediction this project has frozen."""
    return run(action="ledger", **opts)


@forecast.command("step0", epilog=_shared.EPILOG)
@click.argument("step0_dir", type=click.Path(path_type=str))
@click.option(
    "--method",
    type=click.Choice(["v1", "v2", "early"]),
    required=True,
    help="Frozen step-0 method of the 2026-11-05 campaign: v1 (UTM primary), v2 (race primary, "
    "every predictor), early (R13-gate10 on the seed-0 pilot; needs --pilot).",
)
@click.option(
    "--pilot",
    type=click.Path(path_type=str),
    default=None,
    help="The seed-0 pilot run directory holding steps.jsonl (method early only).",
)
@click.option(
    "--graders",
    type=click.Path(path_type=str),
    default=None,
    help="Directory of <grader name>/countdown.py; Countdown UTM refuses without it.",
)
@click.option("--spec", type=click.Path(path_type=str), default=None, help="The cell spec JSON.")
@click.option(
    "--packs",
    type=click.Path(path_type=str),
    default=None,
    help="Directory of <bug>/pack.json for declared templates.",
)
@click.option(
    "--harness",
    type=click.Path(path_type=str),
    default=None,
    help="Base for relative config paths in the spec, when it names no harness_dir.",
)
@click.option(
    "--pid-key", "pid_key", default=None, help="prompt_filter.json key; overrides the spec's."
)
@_shared.common
@_shared.verb("forecast")
def step0(**opts) -> int:
    """Predict liftoff from a step-0 directory with a frozen method. Runs grader code: sandbox it."""
    return run_step0(**opts)
