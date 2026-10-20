"""The `forecast step0` subcommand, kept with the research code it runs.

reward-lens 3.2.0 removed this subcommand from the command line. `conftest.py` attaches it to the
`forecast` group for the tests in this folder, which call it as they did when it was part of the
command line.
"""

from __future__ import annotations

import click

from reward_lens.cli.verbs import _shared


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


@click.command("step0", epilog=_shared.EPILOG)
@click.argument("step0_dir", type=click.Path(path_type=str))
@click.option(
    "--method",
    type=click.Choice(["v1", "v2", "early"]),
    required=True,
    help="Frozen step-0 method: v1 (UTM primary), v2 (race primary, every predictor), "
    "early (R13-gate10 on the seed-0 pilot; needs --pilot).",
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
