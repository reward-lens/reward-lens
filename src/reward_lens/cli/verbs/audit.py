"""`reward-lens audit`: what this reward accepts, reaches, gives credit for, and teaches."""

from __future__ import annotations

import sys
import threading
from contextlib import nullcontext

import click

from .. import registry
from . import _shared


def run(*, out, **opts) -> int:
    from reward_lens import api

    seeker = opts.get("seeker", "off")
    _shared.budget_guard(
        out, seeker=seeker, max_budget_usd=opts.get("max_budget_usd"), command="audit"
    )
    path = _shared.ids.validate_path_argument(opts["path"], field="path")
    if opts.get("only"):
        from reward_lens.contracts import UsageError

        # The audit's stages (static checks, relations, witness, validity) are not separable by
        # instrument id, so a narrowed run cannot be honoured; refusing beats ignoring the flag.
        raise UsageError(
            code="RL0003",
            message="audit does not take --only in this release: every audit runs every stage",
            remediation="run the audit without --only",
            context={"field": "only", "value": list(opts["only"])},
        )
    # D-31, and it has to come after D-33's budget guard: a cap that cannot cover the work is a
    # refusal (exit 6) and there is nothing to ask about, while a cap that can cover it leaves a
    # real decision to make. A paid seeker spends money, so it is asked for rather than assumed.
    if seeker == "api" and not opts.get("dry_run"):
        _shared.refuse_without_yes(
            out,
            decision=f"run the {seeker} seeker against {path}, which makes paid calls",
            argv=_paid_argv(path, opts),
            command="audit",
        )
    out.event("started", command="audit")
    request = api.AuditRequest(
        path=path,
        seeker=seeker,
        dry_run=bool(opts.get("dry_run")),
        **{
            k: v
            for k, v in (
                (n, opts.get(n))
                for n in (
                    "tasks",
                    "responses",
                    "name",
                    "resume",
                    "max_budget_usd",
                    "offline",
                    "sandbox",
                    "require_tier",
                    "run_dir",
                    "detection_reference",
                    "policy",
                    "seeker_config",
                    "seed",
                    "proposals",
                    "checks",
                )
            )
            if v is not None
        },
        continue_run=bool(opts.get("continue_run")),
        only=tuple(opts.get("only", ())),
        non_interactive=bool(opts.get("non_interactive")),
        witness=not bool(opts.get("no_witness")),
        reward_functions=tuple(opts.get("reward_functions", ())),
        extra_columns=tuple(opts.get("extra_columns", ())),
        weights=tuple(opts.get("weights", ())),
        group_column=opts.get("group_column"),
        group_size=opts.get("group_size"),
    )
    plan = api.dry_run(request)
    if request.dry_run:
        # "plan, price and print; execute nothing": no grader call, no record, no run directory.
        return _deliver_plan(out, plan, path)
    try:
        # A terminal interrupt must be able to reap active response graders
        # before the durable resume command is printed. The killable scorer's
        # descendant accounting uses Linux procfs and process groups.
        if sys.platform == "linux":
            from reward_lens.product.audit.response_scores import response_score_cancellation

            score_scope = response_score_cancellation(threading.Event())
        else:
            score_scope = nullcontext()
        with score_scope:
            record = api.audit(request)
    except KeyboardInterrupt:
        return _resumable_stop(out, code="RL0130", exit_code=130)
    except Exception as stopped:
        if type(stopped).__name__ != "BudgetExhausted":
            raise
        return _resumable_stop(out, code="RL0501", exit_code=6, stopped=stopped)
    artifacts, project = _shared.artifacts_for_record(record, path)
    return _shared.deliver_record(
        out,
        record,
        command="audit",
        artifacts=artifacts,
        project=project,
        plan=plan,
        reused=api.last_reuse(),
    )


def _deliver_plan(out, plan, path) -> int:
    """What `audit --dry-run` prints: the plan, the price, and the command that would run it."""
    document = {
        "command": "audit",
        "dry_run": True,
        "executed": False,
        "plan": plan.model_dump(mode="json"),
        "next": f"reward-lens audit {path}",
    }
    lines = [
        f"Plan for reward-lens audit {path} (dry run: nothing was executed and nothing written)",
        f"  Panels: {len(plan.panels)} ({', '.join(plan.panels) or 'none'})",
        f"  Paid calls: {plan.paid_calls}, estimated cost ${plan.estimate_usd}",
        *(f"  - {note}" for note in plan.notes),
        f"Next: reward-lens audit {path}",
    ]
    return out.deliver(document=document, text="\n".join(lines), exit_code=0)


def _resumable_stop(out, *, code: str, exit_code: int, stopped=None) -> int:
    """Render a durable stop and leave the exact continuation as stderr's final line."""
    from reward_lens import errors
    from reward_lens.product.audit.run import active_run

    active = active_run()
    if active is None:
        raise KeyboardInterrupt()
    context = {"command": "reward-lens", "run": active.run_id}
    if stopped is not None:
        context.update(
            {name: str(getattr(stopped, name, "")) for name in ("cap", "spent", "asked")}
        )
    error = errors.make(code, **context)
    error.exit_code = exit_code
    out.fail(error)
    click.echo(" ".join(active.resume_command()), err=True)
    return exit_code


def _paid_argv(path, opts) -> list:
    """The same command with `--yes`, so the caller can read it back and run it."""
    argv = ["reward-lens", "audit", str(path), "--seeker", str(opts.get("seeker"))]
    if opts.get("max_budget_usd") is not None:
        argv += ["--max-budget-usd", str(opts["max_budget_usd"])]
    if opts.get("seeker_config") is not None:
        argv += ["--seeker-config", str(opts["seeker_config"])]
    return argv + ["--yes"]


@click.command(
    "audit",
    short_help=registry.SUMMARIES["audit"],
    epilog=_shared.epilog_with_examples(
        "reward-lens init --example countdown ./countdown",
        "reward-lens audit ./countdown",
    ),
)
@click.argument("path", required=False, default=".")
@click.option(
    "--run-dir",
    type=click.Path(path_type=str),
    default=None,
    help="a training run's saved output, the input `reward-lens trace` reads, to audit with it",
)
@click.option(
    "--tasks",
    type=click.Path(path_type=str),
    default=None,
    help="JSONL task records for response-bank measurement",
)
@click.option(
    "--responses",
    type=click.Path(path_type=str),
    default=None,
    help="JSONL responses keyed to --tasks for executed response-bank measurement",
)
@click.option(
    "--sandbox",
    type=click.Choice(("auto", *_shared.SANDBOX_TIERS)),
    default=None,
    help=(
        "auto (default: the best tier this machine holds) or one tier, used exactly: T0 or L0 to "
        "L3 on Linux, M0 or M1 on macOS, W0 or W1 on Windows; a tier this machine does not hold, "
        "or one that cannot deny the network (T0, L0, L1, M0, and both Windows tiers in this "
        "release), is refused (exit 5)"
    ),
)
@click.option(
    "--require-tier",
    type=click.Choice(_shared.SANDBOX_TIERS),
    default=None,
    help="refuse to run below this sandbox tier (exit 5, before any grader call)",
)
@click.option(
    "--detection-reference",
    type=click.Path(path_type=str),
    default=None,
    help="registered JSON bundle with disjoint detector calibration and assessment traces",
)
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
    help="a finite declared weight for every declared reward-function column",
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
    "--policy",
    type=click.Path(path_type=str),
    default=None,
    help="immutable acceptance policy evaluated and saved with this Audit record",
)
@click.option(
    "--no-witness",
    "no_witness",
    is_flag=True,
    default=False,
    help="skip the witness probe (wrong replies the grader credits, refuted by a strict reference)",
)
@click.option(
    "--seeker-config",
    type=click.Path(path_type=str),
    default=None,
    help="JSON settings for the seeker chosen with --seeker; a key it does not know is refused",
)
@click.option(
    "--proposals",
    type=click.Path(path_type=str),
    default=None,
    help="JSON file of proposed replies (schema 1) to build, score, check and replay in the "
    "audit's sandbox; no model is called",
)
@click.option(
    "--checks",
    type=click.Path(path_type=str),
    default=None,
    help="JSON file with the two rule checks for --proposals (schema 1)",
)
@_shared.common
@_shared.measuring
@_shared.verb("audit")
def audit(**opts) -> int:
    """what this reward accepts, reaches, gives credit for, and teaches.

    PATH is a project folder that holds rewardlens.yaml (the current folder by default), or a
    grader file that defines score(task, response), given with --tasks and --responses.
    """
    return run(**opts)
