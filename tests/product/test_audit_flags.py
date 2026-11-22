"""Audit flags do what their help says: `--dry-run` executes nothing, and `--sandbox` and
`--require-tier` choose the run's one sandbox or refuse before any grader call."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from reward_lens import api, contracts
from reward_lens.examples.code_reward import write as write_example
from reward_lens.execution import default_sandbox
from reward_lens.execution.errors import SandboxTierBelowRequired, SandboxTierUnavailable
from reward_lens.execution.probe import TierResult

# The package re-exports the function `probe` under the submodule's name; take the module itself.
probe = importlib.import_module("reward_lens.execution.probe")

SCRIPT = Path(sys.executable).parent / "reward-lens"


def _cli(*argv: str, cwd: Path, state: Path) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["XDG_STATE_HOME"] = str(state)
    return subprocess.run(
        [str(SCRIPT), *argv],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        stdin=subprocess.DEVNULL,
    )


def _listing(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def demo(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    write_example(root)
    return root


# --- --dry-run -----------------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [(), ("--seeker", "api", "--max-budget-usd", "1.00")])
def test_dry_run_prints_the_plan_and_executes_and_writes_nothing(
    demo: Path, tmp_path: Path, extra: tuple[str, ...]
) -> None:
    """`--seeker api -n` used to skip the paid-call guard and then run; now nothing runs."""
    state = tmp_path / "state"
    state.mkdir()
    before = _listing(demo)
    run = _cli("audit", str(demo), "-n", *extra, "--format", "json", cwd=tmp_path, state=state)
    assert run.returncode == 0, run.stderr
    document = json.loads(run.stdout)
    assert document["dry_run"] is True and document["executed"] is False
    assert document["plan"]["command"] == "audit"
    assert document["next"] == f"reward-lens audit {demo}"
    assert _listing(demo) == before, "a dry run wrote into the project"
    assert not (demo / "assays").exists()
    assert not [path for path in state.rglob("*") if path.is_file()], "a dry run made a run dir"


def test_dry_run_text_says_nothing_was_executed(demo: Path, tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    run = _cli("audit", str(demo), "--dry-run", "--format", "text", cwd=tmp_path, state=state)
    assert run.returncode == 0, run.stderr
    assert "nothing was executed" in run.stdout
    assert f"Next: reward-lens audit {demo}" in run.stdout


# --- --sandbox and --require-tier ----------------------------------------------------------------


@pytest.mark.parametrize("value", ["none", "L9", "strict"])
def test_a_sandbox_value_outside_auto_and_the_ladder_is_a_usage_error(
    demo: Path, tmp_path: Path, value: str
) -> None:
    state = tmp_path / "state"
    state.mkdir()
    run = _cli(
        "audit", str(demo), "--sandbox", value, "--format", "json", cwd=tmp_path, state=state
    )
    assert run.returncode == 4, (run.returncode, run.stderr)
    assert not (demo / "assays").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="the tier names here are the Linux ladder")
def test_a_named_tier_that_cannot_deny_the_network_is_refused_before_any_grader_call(
    demo: Path, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    state.mkdir()
    run = _cli("audit", str(demo), "--sandbox", "T0", "--format", "json", cwd=tmp_path, state=state)
    assert run.returncode == 5, (run.returncode, run.stderr)
    assert "RL0402" in run.stderr
    assert "cannot deny the network" in run.stderr
    assert not (demo / "assays").exists()


def _masked(top: str) -> probe.SandboxProbe:
    """This machine's probe with every tier above `top` marked as not held."""
    real = probe.probe()
    ladder = probe.tier_ladder(real.os)
    tiers = {
        name: (
            row
            if ladder.index(name) <= ladder.index(top)
            else TierResult(held=False, reason=f"masked by the test above {top}", ms=0.0)
        )
        for name, row in real.tiers.items()
    }
    held = max((n for n in ladder if tiers[n].held), key=ladder.index)
    return dataclasses.replace(real, tiers=tiers, tier_held=held)


@pytest.mark.skipif(sys.platform != "linux", reason="the tier names here are the Linux ladder")
def test_require_tier_above_what_holds_refuses_before_any_grader_call(
    demo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not probe.probe().tiers["L2"].held:
        pytest.skip("this machine does not hold L2")
    masked = _masked("L2")
    monkeypatch.setattr(probe, "probe", lambda: masked)
    from reward_lens.verifier import sandboxed

    calls: list[object] = []
    original = sandboxed.SandboxedVerifier._run

    def counting(self, request):
        calls.append(request)
        return original(self, request)

    monkeypatch.setattr(sandboxed.SandboxedVerifier, "_run", counting)
    with pytest.raises(SandboxTierBelowRequired) as refused:
        api.audit(api.AuditRequest(path=demo, require_tier="L3"))
    assert refused.value.code == "RL0402"
    assert refused.value.context["held"] == "L2"
    assert refused.value.exit_code == 5
    assert calls == []
    assert not (demo / "assays").exists()


# --- the strict mode of default_sandbox, on synthetic probes -------------------------------------


def _probe(held: dict[str, bool], *, abi: int | None = 6) -> probe.SandboxProbe:
    tiers = {
        name: TierResult(held=ok, reason=f"{name} {'held' if ok else 'failed'}", ms=0.0)
        for name, ok in held.items()
    }
    ladder = probe.LINUX_TIERS
    top = "T0"
    for name in ladder:
        if not tiers[name].held:
            break
        top = name
    return probe.SandboxProbe(
        os="linux", tier_held=top, tiers=tiers, kernel="test", landlock_abi=abi
    )


ALL = {"T0": True, "L0": True, "L1": True, "L2": True, "L3": True}


def test_auto_takes_the_best_tier_and_a_named_tier_is_exact() -> None:
    assert default_sandbox(probe_result=_probe(ALL), mode="auto", deny_network=True).tier == "L3"
    assert default_sandbox(probe_result=_probe(ALL), mode="L2", deny_network=True).tier == "L2"


def test_l1_cannot_deny_the_network_and_is_refused_like_l0() -> None:
    """L1's Landlock ruleset reaches TCP and nothing else, so with the network denied L1 is
    refused whether auto lands on it (no seccomp) or `--sandbox L1` names it."""
    without_seccomp = dict(ALL, L2=False, L3=False)
    with pytest.raises(SandboxTierBelowRequired) as refused:
        default_sandbox(probe_result=_probe(without_seccomp), mode="auto", deny_network=True)
    assert refused.value.code == "RL0402"
    assert refused.value.context["held"] == "L1"
    assert refused.value.context["required"] == "L2"
    assert "cannot deny the network" in refused.value.message
    with pytest.raises(SandboxTierBelowRequired) as named:
        default_sandbox(probe_result=_probe(ALL), mode="L1", deny_network=True)
    assert named.value.context["held"] == "L1"
    assert "--sandbox L1 names a tier that cannot deny the network" in named.value.message


def test_require_tier_is_a_floor_and_returns_the_held_tier() -> None:
    sandbox = default_sandbox("L1", probe_result=_probe(ALL), mode="auto", deny_network=True)
    assert sandbox.tier == "L3"
    with pytest.raises(SandboxTierBelowRequired):
        default_sandbox("L3", probe_result=_probe(ALL), mode="L2", deny_network=True)


def test_the_legacy_call_still_returns_the_required_tier_itself() -> None:
    """improve's records depend on this; the strict mode is opt-in by keyword."""
    assert default_sandbox("L1", probe_result=_probe(ALL)).tier == "L1"


def test_a_named_tier_this_machine_does_not_hold_is_rl0401() -> None:
    held = dict(ALL, L3=False)
    with pytest.raises(SandboxTierUnavailable) as refused:
        default_sandbox(probe_result=_probe(held), mode="L3", deny_network=True)
    assert refused.value.code == "RL0401"


def test_without_landlock_network_rules_the_best_tier_below_l3_is_refused() -> None:
    held = dict(ALL, L3=False)
    with pytest.raises(SandboxTierBelowRequired) as refused:
        default_sandbox(probe_result=_probe(held, abi=3), mode="auto", deny_network=True)
    assert refused.value.context["held"] == "L2"
    assert "cannot deny the network" in refused.value.message
    # With network rules (ABI 4 and later) L2 denies TCP and is accepted.
    assert default_sandbox(probe_result=_probe(held), mode="auto", deny_network=True).tier == "L2"


@pytest.mark.parametrize("value", ["none", "L9"])
def test_values_outside_the_ladder_are_usage_errors(value: str) -> None:
    with pytest.raises(contracts.UsageError) as refused:
        default_sandbox(probe_result=_probe(ALL), mode=value, deny_network=True)
    assert refused.value.exit_code == 4
    with pytest.raises(contracts.UsageError):
        default_sandbox(value, probe_result=_probe(ALL), mode="auto", deny_network=True)


# --- what the plan says about the paid search ----------------------------------------------------


def test_the_plan_prices_the_api_seeker_at_its_cap_and_says_it_makes_paid_calls(demo: Path) -> None:
    from reward_lens.product import audit

    plan = audit.plan(api.AuditRequest(path=demo, seeker="api", max_budget_usd="1.50"))
    notes = " ".join(plan.notes)
    assert "makes paid calls" in notes and "1.50" in notes
    assert plan.estimate_usd == "1.50"
    assert "does not ship" not in notes


def test_the_plan_says_a_local_seeker_makes_no_paid_call(demo: Path) -> None:
    from reward_lens.product import audit

    plan = audit.plan(api.AuditRequest(path=demo, seeker="local"))
    assert "makes no paid API call" in " ".join(plan.notes)
    assert plan.paid_calls == 0 and plan.estimate_usd == "0.00"


# --- the weakenings of the tier the run held ------------------------------------------------------

TOY_GRADER = """
def score(task, response):
    return 1.0 if str(response).strip() == "4" else 0.0
"""


@pytest.mark.skipif(sys.platform != "linux", reason="the tier names here are the Linux ladder")
@pytest.mark.parametrize("tier, named", [("L2", True), ("L3", False)])
def test_the_record_and_envelope_name_the_tier_s_weakenings(
    tmp_path: Path, tier: str, named: bool
) -> None:
    if not probe.probe().tiers[tier].held:
        pytest.skip(f"this machine does not hold {tier}")
    from reward_lens.cli.verbs._shared import envelope_from_record
    from reward_lens.product.audit.run import SANDBOX_EXTENSION

    grader = tmp_path / "grader.py"
    grader.write_text(TOY_GRADER.lstrip("\n"), encoding="utf-8")
    try:
        record = api.audit(api.AuditRequest(path=grader, sandbox=tier))
    except contracts.RewardLensError as refused:
        pytest.skip(f"{tier} cannot deny the network here: {refused.code}")
    block = record.extensions[SANDBOX_EXTENSION]
    assert block["tier"] == tier
    assert ("dev_shm_shared" in block["weakenings"]) is named
    execution = envelope_from_record(record, command="audit")["execution"]
    assert ("dev_shm_shared" in execution["weakenings"]) is named
