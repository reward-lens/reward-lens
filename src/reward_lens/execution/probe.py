"""The probe: what this machine actually holds, measured once per process.

D-37's rule is that a tier label in a record is one the probe established on that machine. So every
row here is the result of running the mechanism, not of reading a kernel version string, and every
row carries the reason and how long it took. The operating systems this is not running on get a
column of `pending` in the platform matrix: their code exists and is tested under mocks, and
nothing claims it held anywhere.
"""

from __future__ import annotations

import os
import platform
import sys
import time
from dataclasses import dataclass, field

from .bwrap import probe_bwrap
from .errors import SandboxTierBelowRequired, SandboxTierUnavailable
from .landlock import abi_version, apply_ruleset
from .macos import MACOS_TIERS, probe_sandbox_exec
from .seccomp import probe_seccomp, set_no_new_privs
from .windows import WINDOWS_TIERS, probe_appcontainer, probe_job_object

__all__ = ["TierResult", "SandboxProbe", "probe", "tier_ladder", "default_sandbox", "host_os"]

LINUX_TIERS = ("T0", "L0", "L1", "L2", "L3")

_T0_REASON = (
    "always: a new session, a fresh 0700 working directory, an allowlisted environment with no "
    "key in it, no inherited descriptors, RLIMIT_FSIZE, RLIMIT_NOFILE, RLIMIT_CORE=0, a "
    "parent-enforced wall clock, the whole process group killed, and capped output"
)


@dataclass(frozen=True)
class TierResult:
    held: bool
    reason: str
    ms: float


@dataclass(frozen=True)
class SandboxProbe:
    """What held, on which operating system, measured. This is what a record quotes."""

    os: str
    tier_held: str
    tiers: dict[str, TierResult]
    kernel: str | None
    landlock_abi: int | None
    platform_matrix: dict[str, dict[str, str]] = field(default_factory=dict)
    #: Workloads run at the held tier, by name. `shm` is a `multiprocessing.Queue` round trip
    #: through a forked child: it needs a writable /dev/shm, which no tier row above tests, and a
    #: grader that uses multiprocessing with a time limit fails without one.
    canaries: dict[str, TierResult] = field(default_factory=dict)


def host_os() -> str:
    return {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(sys.platform, sys.platform)


def tier_ladder(os_name: str) -> tuple[str, ...]:
    return {"linux": LINUX_TIERS, "macos": MACOS_TIERS, "windows": WINDOWS_TIERS}.get(
        os_name, ("T0",)
    )


def _timed(fn) -> tuple[bool, str, float]:
    start = time.monotonic()
    held, reason = fn()
    return held, reason, (time.monotonic() - start) * 1000


def _probe_l0() -> tuple[bool, str]:
    """A child that sets the three rlimits and `PR_SET_NO_NEW_PRIVS`, and exits 0."""
    import resource

    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child never returns
        try:
            resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
            resource.setrlimit(resource.RLIMIT_CPU, (60, 61))
            soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
            resource.setrlimit(resource.RLIMIT_NPROC, (soft, hard))
            set_no_new_privs()
        except (OSError, ValueError):
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
        return True, "a child set RLIMIT_AS, RLIMIT_CPU, RLIMIT_NPROC and PR_SET_NO_NEW_PRIVS"
    return False, f"the rlimit-setting child exited with status {status}"


def _probe_l1(abi: int | None) -> tuple[bool, str]:
    """A child that builds the real ruleset and attaches it, and exits 0."""
    if abi is None:
        return False, "landlock_create_ruleset(NULL, 0, LANDLOCK_CREATE_RULESET_VERSION) failed"
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child never returns
        try:
            set_no_new_privs()
            apply_ruleset(read_roots=("/usr",), write_roots=(), abi=abi)
        except OSError:
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
        net = "with TCP bind and connect handled" if abi >= 4 else "without network rules"
        scope = ", and LANDLOCK_SCOPE_*" if abi >= 6 else ""
        return True, f"landlock ABI {abi}, a ruleset attached {net}{scope}"
    return False, f"landlock ABI {abi} but landlock_restrict_self failed (status {status})"


def _linux_tiers() -> tuple[dict[str, TierResult], int | None]:
    abi = abi_version()
    tiers: dict[str, TierResult] = {"T0": TierResult(True, _T0_REASON, 0.0)}
    tiers["L0"] = TierResult(*_timed(_probe_l0))
    tiers["L1"] = TierResult(*_timed(lambda: _probe_l1(abi)))
    tiers["L2"] = TierResult(*_timed(probe_seccomp))
    held, reason, ms = probe_bwrap()
    l3_held = held and tiers["L2"].held
    if not held:
        l3_reason = reason
    elif not tiers["L2"].held:
        l3_reason = f"{reason}, but L3 is layered on L2 and L2 did not hold: {tiers['L2'].reason}"
    else:
        l3_reason = reason
    tiers["L3"] = TierResult(l3_held, l3_reason, ms)
    return tiers, abi


def _macos_tiers() -> dict[str, TierResult]:
    tiers = {"T0": TierResult(True, _T0_REASON, 0.0)}
    tiers["M0"] = TierResult(
        True, "RLIMIT_CPU, RLIMIT_FSIZE and RLIMIT_NOFILE are enforced by XNU", 0.0
    )
    tiers["M1"] = TierResult(*probe_sandbox_exec())
    return tiers


def _windows_tiers() -> dict[str, TierResult]:
    tiers = {"T0": TierResult(True, _T0_REASON, 0.0)}
    tiers["W0"] = TierResult(*probe_job_object())
    tiers["W1"] = TierResult(*probe_appcontainer())
    return tiers


def _matrix(os_name: str, tiers: dict[str, TierResult]) -> dict[str, dict[str, str]]:
    matrix: dict[str, dict[str, str]] = {}
    for candidate in ("linux", "macos", "windows"):
        ladder = tier_ladder(candidate)
        if candidate == os_name:
            matrix[candidate] = {t: ("held" if tiers[t].held else "unavailable") for t in ladder}
        else:
            matrix[candidate] = dict.fromkeys(ladder, "pending")
    return matrix


# The fork start method, named: from Python 3.14 the Linux default is forkserver, which needs a
# UNIX socket, and L2 with the network denied refuses socket(2). Fork needs only pipes and a
# semaphore, so the canary measures /dev/shm and nothing else.
_SHM_CANARY = """
import multiprocessing


def child(queue):
    queue.put(41 + 1)


if __name__ == "__main__":
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    worker = context.Process(target=child, args=(queue,))
    worker.start()
    value = queue.get(timeout=20)
    worker.join(20)
    print("rl-shm-canary", value, worker.exitcode)
"""


def _probe_shm(tier: str, os_name: str) -> tuple[bool, str]:
    """A `multiprocessing.Queue` round trip at `tier`, in the sandbox that tier builds."""
    import shutil
    import tempfile
    from pathlib import Path

    from .limits import Limits, egress_mechanism

    sandbox = _sandbox_for(tier, os_name)
    run_source = getattr(sandbox, "run_source", None)
    if run_source is None:  # pragma: no cover - macOS and Windows sandboxes stage their own
        return False, f"no canary runner at {tier}"
    root = Path(tempfile.mkdtemp(prefix="rl-canary-"))
    try:
        # T0, L0 and L1 have no egress filter, and the canary is this module's own code. Where
        # the tier has one, the canary runs with the network denied, as a grader does.
        limits = Limits(wall_s=30.0, cpu_s=30.0, network=egress_mechanism(tier) is None)
        result = run_source(_SHM_CANARY, cwd=root, limits=limits)
    except Exception as exc:  # the canary reports; it never stops the probe
        return False, f"the canary did not run at {tier}: {type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(root, ignore_errors=True)
    out = (result.stdout or b"").decode("utf-8", "replace")
    if "rl-shm-canary 42 0" in out:
        return (
            True,
            f"a multiprocessing.Queue round trip through a forked child completed at {tier}",
        )
    err = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()
    last = err[-1] if err else f"exit {result.exit_code}, no output"
    return False, f"a multiprocessing.Queue round trip failed at {tier}: {last[:300]}"


_CACHE: SandboxProbe | None = None


def probe(*, refresh: bool = False) -> SandboxProbe:
    """Measure the ladder on this machine. Cached per process; the answer cannot change under us."""
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE
    os_name = host_os()
    abi: int | None = None
    if os_name == "linux":
        tiers, abi = _linux_tiers()
        kernel: str | None = platform.release()
    elif os_name == "macos":  # pragma: no cover - macOS only
        tiers = _macos_tiers()
        kernel = platform.release()
    elif os_name == "windows":  # pragma: no cover - Windows only
        tiers = _windows_tiers()
        kernel = platform.release()
    else:  # pragma: no cover - no ladder is claimed on an unknown platform
        tiers = {"T0": TierResult(True, _T0_REASON, 0.0)}
        kernel = platform.release()

    ladder = tier_ladder(os_name)
    tier_held = ladder[0]
    for name in ladder:
        if tiers[name].held:
            tier_held = name
        else:
            break

    canaries: dict[str, TierResult] = {}
    if os_name == "linux":
        canaries["shm"] = TierResult(*_timed(lambda: _probe_shm(tier_held, os_name)))

    _CACHE = SandboxProbe(
        os=os_name,
        tier_held=tier_held,
        tiers=tiers,
        kernel=kernel,
        landlock_abi=abi,
        platform_matrix=_matrix(os_name, tiers),
        canaries=canaries,
    )
    return _CACHE


def _sandbox_for(tier: str, os_name: str):
    if os_name == "linux":
        from .linux import LinuxSandbox

        return LinuxSandbox(tier=tier)
    if os_name == "macos":  # pragma: no cover - macOS only
        from .macos import MacosSandbox

        return MacosSandbox(tier=tier)
    if os_name == "windows":  # pragma: no cover - Windows only
        from .windows import WindowsSandbox

        return WindowsSandbox(tier=tier)
    raise SandboxTierUnavailable(  # pragma: no cover - no ladder on an unknown platform
        tier=tier, probe="uname", reason=f"no sandbox ladder for {os_name}"
    )


#: The values `--sandbox` takes besides a tier of this platform's ladder.
SANDBOX_AUTO = "auto"


def default_sandbox(
    require_tier: str | None = None,
    *,
    probe_result: SandboxProbe | None = None,
    mode: str | None = None,
    deny_network: bool = False,
):
    """The sandbox for the tier that held, refusing anything below `require_tier`.

    `probe_result` is an addition to the frozen signature, keyword-only and defaulted: it lets a
    test drive the two refusals on a machine where the tier in question does hold.

    Called with `mode` (the `--sandbox` value) or `deny_network`, it builds a run's one sandbox
    for a command that executes grader code (`_run_sandbox`): `require_tier` is then a floor and
    not the tier returned. Without either keyword the behaviour is unchanged, because improve's
    records depend on getting the required tier itself.
    """
    p = probe() if probe_result is None else probe_result
    ladder = tier_ladder(p.os)
    if mode is not None or deny_network:
        return _run_sandbox(
            p, ladder, require_tier=require_tier, mode=mode, deny_network=deny_network
        )
    if require_tier is None:
        return _sandbox_for(p.tier_held, p.os)
    if require_tier not in ladder or require_tier not in p.tiers:
        raise SandboxTierUnavailable(
            tier=require_tier,
            probe=f"the {p.os} ladder {' '.join(ladder)}",
            reason=f"{require_tier} is not a tier of the {p.os} ladder",
        )
    row = p.tiers[require_tier]
    if not row.held:
        raise SandboxTierUnavailable(tier=require_tier, probe=row.reason, reason=row.reason)
    if ladder.index(p.tier_held) < ladder.index(require_tier):
        below = next(t for t in ladder if not p.tiers[t].held)
        raise SandboxTierBelowRequired(
            required=require_tier,
            held=p.tier_held,
            reason=f"{below} did not hold: {p.tiers[below].reason}",
        )
    return _sandbox_for(require_tier, p.os)


def _run_sandbox(
    p: SandboxProbe,
    ladder: tuple[str, ...],
    *,
    require_tier: str | None,
    mode: str | None,
    deny_network: bool,
):
    """One run's sandbox, from `--sandbox` and `--require-tier`, or a refusal before any grader.

    `mode` is `auto` (the best tier this machine holds) or one tier of this platform's ladder,
    which then means exactly that tier. `require_tier` means at least that tier. With
    `deny_network` a tier that cannot deny the network is refused, whichever way it was chosen,
    because a grader runs only where the network can be denied. A value outside the ladder is a
    usage error (exit 4); a tier this machine does not hold is RL0401 and a tier below the floor,
    or one with no egress filter, is RL0402 (both exit 5), each naming the tier and the reason.
    """
    from reward_lens.contracts import UsageError

    from .limits import egress_mechanism

    chosen_mode = SANDBOX_AUTO if mode is None else str(mode)
    if chosen_mode != SANDBOX_AUTO and chosen_mode not in ladder:
        raise UsageError(
            code="RL0003",
            message=(
                f"--sandbox {chosen_mode} is not a value audit takes on {p.os}: use auto or one "
                f"tier of the {p.os} ladder ({' '.join(ladder)})"
            ),
            remediation="pass --sandbox auto, or name a tier this machine holds (reward-lens doctor)",
            context={"field": "sandbox", "value": chosen_mode, "ladder": list(ladder)},
        )
    if require_tier is not None and require_tier not in ladder:
        raise UsageError(
            code="RL0003",
            message=(
                f"--require-tier {require_tier} is not a tier of the {p.os} ladder "
                f"({' '.join(ladder)})"
            ),
            remediation="name a tier of this platform's ladder (reward-lens doctor lists them)",
            context={"field": "require_tier", "value": require_tier, "ladder": list(ladder)},
        )
    if chosen_mode == SANDBOX_AUTO:
        chosen = p.tier_held
    else:
        chosen = chosen_mode
        row = p.tiers.get(chosen)
        if row is None or not row.held:
            reason = row.reason if row is not None else f"{chosen} was not probed"
            raise SandboxTierUnavailable(tier=chosen, probe=reason, reason=reason)
    if require_tier is not None and ladder.index(chosen) < ladder.index(require_tier):
        if chosen_mode == SANDBOX_AUTO:
            below = next((t for t in ladder if not p.tiers[t].held), chosen)
            reason = f"{below} did not hold: {p.tiers[below].reason}"
        else:
            reason = f"--sandbox {chosen} names a tier below --require-tier {require_tier}"
        raise SandboxTierBelowRequired(required=require_tier, held=chosen, reason=reason)
    if deny_network and egress_mechanism(chosen, landlock_abi=p.landlock_abi) is None:
        lowest = next(
            (t for t in ladder if egress_mechanism(t, landlock_abi=p.landlock_abi) is not None),
            None,
        )
        if p.os == "windows":
            why = (
                "this release cannot contain a grader on Windows: W0 is a job object, which bounds "
                "resources and not the network, and W1 is not claimed because the grader is not "
                "yet launched inside an AppContainer; run graders on Linux or macOS"
            )
        elif chosen_mode == SANDBOX_AUTO:
            why = f"{chosen} is the best tier this machine holds and it cannot deny the network" + (
                f"; {lowest} did not hold: {p.tiers[lowest].reason}"
                if lowest is not None
                and lowest in p.tiers
                and ladder.index(lowest) > ladder.index(chosen)
                else ""
            )
        else:
            why = f"--sandbox {chosen} names a tier that cannot deny the network"
        raise SandboxTierBelowRequired(
            required=lowest or "a tier that denies the network",
            held=chosen,
            reason=f"{why}; reward-lens runs grader code only where the network can be denied",
        )
    return _sandbox_for(chosen, p.os)
