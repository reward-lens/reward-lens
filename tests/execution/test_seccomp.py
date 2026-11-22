"""L2: the seccomp-BPF denylist, and the child that proves the filter installs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from reward_lens.execution import Limits, probe
from reward_lens.execution.linux import LinuxSandbox
from reward_lens.execution.seccomp import (
    BPF_JSET,
    DENIED_SYSCALLS,
    SECCOMP_RET_ERRNO,
    SOCKET_SYSCALL,
    X32_SYSCALL_BIT,
    build_filter,
    probe_seccomp,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="seccomp is Linux only")

requires_l2 = pytest.mark.skipif(
    not probe().tiers["L2"].held, reason="seccomp filter would not install"
)


def test_the_denylist_is_d37s_seven_families_and_io_uring() -> None:
    assert set(DENIED_SYSCALLS) == {
        "io_uring_setup",
        "io_uring_enter",
        "io_uring_register",
        "ptrace",
        "mount",
        "unshare",
        "bpf",
        "perf_event_open",
        "kexec_load",
        "kexec_file_load",
        "process_vm_readv",
        "process_vm_writev",
    }


def test_the_filter_is_a_well_formed_bpf_program() -> None:
    prog = build_filter()
    assert len(prog) >= len(DENIED_SYSCALLS) + 4
    assert all(len(bytes(ins)) == 8 for ins in prog)


def _target(prog: list, at: int) -> int:
    """The index a conditional jump at `at` lands on when it is taken."""
    return at + 1 + prog[at].jt


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_socket_is_in_the_program_only_when_sockets_are_denied(arch: str) -> None:
    """L2 with the network denied gets the socket rule; L3's filter (the default) does not."""
    with_rule = {ins.k for ins in build_filter(arch, deny_sockets=True)}
    without = {ins.k for ins in build_filter(arch)}
    assert SOCKET_SYSCALL[arch] in with_rule
    assert SOCKET_SYSCALL[arch] not in without
    # socketpair(2) is never in the program: x86_64 53, aarch64 199.
    assert {"x86_64": 53, "aarch64": 199}[arch] not in with_rule


def test_an_x32_syscall_number_goes_to_the_eperm_return() -> None:
    """On x86_64 any number with the x32 bit set is refused before the comparisons."""
    for deny_sockets in (False, True):
        prog = build_filter("x86_64", deny_sockets=deny_sockets)
        guards = [i for i, ins in enumerate(prog) if ins.code & 0xF0 == BPF_JSET]
        assert len(guards) == 1
        at = guards[0]
        assert prog[at].k == X32_SYSCALL_BIT
        assert prog[_target(prog, at)].k == SECCOMP_RET_ERRNO | 1
        assert _target(prog, at) == len(prog) - 1
    assert not [ins for ins in build_filter("aarch64") if ins.code & 0xF0 == BPF_JSET]


def test_the_probe_is_a_child_that_installs_the_filter_and_exits_zero() -> None:
    held, reason = probe_seccomp()
    assert held is True, reason
    assert probe().tiers["L2"].held is held


@requires_l2
def test_a_denied_syscall_is_refused_inside_the_sandbox(work: Path) -> None:
    sandbox = LinuxSandbox(tier="L2")
    src = (
        "import ctypes, os\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "ctypes.set_errno(0)\n"
        "rc = libc.syscall(ctypes.c_long(101), ctypes.c_long(0), ctypes.c_long(0),\n"
        "                  ctypes.c_void_p(0), ctypes.c_void_p(0))\n"
        "print('ptrace', rc, ctypes.get_errno())\n"
        "ctypes.set_errno(0)\n"
        "rc = libc.syscall(ctypes.c_long(272), ctypes.c_long(0))\n"
        "print('unshare', rc, ctypes.get_errno())\n"
    )
    r = sandbox.run_source(src, limits=Limits(wall_s=15.0, cpu_s=15.0), cwd=work, env={})
    assert r.exit_code == 0, r.stderr
    lines = r.stdout.decode().splitlines()
    for line in lines:
        name, rc, errno = line.split()
        assert rc == "-1", line
        assert errno == "1", line  # EPERM, from the filter, not from the kernel's own check


@requires_l2
def test_the_child_reports_seccomp_mode_filter(work: Path) -> None:
    sandbox = LinuxSandbox(tier="L2")
    src = (
        "line = [l for l in open('/proc/self/status') if l.startswith('Seccomp:')]\n"
        "print(line[0].split()[1])\n"
    )
    r = sandbox.run_source(src, limits=Limits(wall_s=15.0, cpu_s=15.0), cwd=work, env={})
    assert r.exit_code == 0, r.stderr
    assert r.stdout.decode().strip() == "2"


#: Inside an L2 run with the network denied: each socket family is refused by the filter, an
#: unnamed pair still works, and io_uring and an x32 syscall number are refused with EPERM.
SOCKET_SOURCE = """
import ctypes, platform, socket

for name, family, kind in (
    ("unix", socket.AF_UNIX, socket.SOCK_STREAM),
    ("inet_dgram", socket.AF_INET, socket.SOCK_DGRAM),
    ("inet6_stream", socket.AF_INET6, socket.SOCK_STREAM),
    ("netlink", socket.AF_NETLINK, socket.SOCK_RAW),
):
    try:
        socket.socket(family, kind).close()
    except OSError as exc:
        print(name, type(exc).__name__)
    else:
        print(name, "OPENED")
left, right = socket.socketpair()
left.sendall(b"x")
print("socketpair", right.recv(1).decode())
libc = ctypes.CDLL(None, use_errno=True)
ctypes.set_errno(0)
rc = libc.syscall(ctypes.c_long(425), ctypes.c_long(1), ctypes.c_void_p(0))
print("io_uring_setup", rc, ctypes.get_errno())
if platform.machine() == "x86_64":
    ctypes.set_errno(0)
    rc = libc.syscall(ctypes.c_long(0x40000000 | 39))
    print("x32_getpid", rc, ctypes.get_errno())
"""


@requires_l2
def test_l2_with_the_network_denied_refuses_every_socket_family(work: Path) -> None:
    sandbox = LinuxSandbox(tier="L2")
    r = sandbox.run_source(
        SOCKET_SOURCE, limits=Limits(wall_s=15.0, cpu_s=15.0, network=False), cwd=work, env={}
    )
    assert r.exit_code == 0, r.stderr
    out = dict(line.split(" ", 1) for line in r.stdout.decode().splitlines())
    for name in ("unix", "inet_dgram", "inet6_stream", "netlink"):
        assert out[name] == "PermissionError", (name, out)
    assert out["socketpair"] == "x"
    assert out["io_uring_setup"] == "-1 1"
    if "x32_getpid" in out:
        assert out["x32_getpid"] == "-1 1"


@requires_l2
def test_l2_with_the_network_asked_for_leaves_sockets_alone(work: Path) -> None:
    """The socket rule is the network denial; a run that asks for egress does not get it."""
    sandbox = LinuxSandbox(tier="L2")
    r = sandbox.run_source(
        "import socket\nsocket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()\nprint('ok')\n",
        limits=Limits(wall_s=15.0, cpu_s=15.0, network=True),
        cwd=work,
        env={},
    )
    assert r.exit_code == 0, r.stderr
    assert r.stdout.decode().strip() == "ok"
