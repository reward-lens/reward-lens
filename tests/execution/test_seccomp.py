"""L2: the seccomp-BPF denylist, and the child that proves the filter installs."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

from reward_lens.execution import Limits, probe
from reward_lens.execution.linux import LinuxSandbox
from reward_lens.execution.seccomp import (
    AUDIT_ARCH_AARCH64,
    AUDIT_ARCH_X86_64,
    BPF_JSET,
    DENIED_SYSCALLS,
    SECCOMP_RET_ALLOW,
    SECCOMP_RET_ERRNO,
    SECCOMP_RET_KILL_PROCESS,
    SOCKET_SYSCALL,
    SOCKETPAIR_SYSCALL,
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
    # socketpair(2) is looked at only when sockets are denied: x86_64 53, aarch64 199.
    assert SOCKETPAIR_SYSCALL[arch] == {"x86_64": 53, "aarch64": 199}[arch]
    assert SOCKETPAIR_SYSCALL[arch] in with_rule
    assert SOCKETPAIR_SYSCALL[arch] not in without


_ARCH_WORD = {"x86_64": AUDIT_ARCH_X86_64, "aarch64": AUDIT_ARCH_AARCH64}
AF_UNIX, AF_INET, AF_TIPC = 1, 2, 30
SOCK_STREAM, SOCK_DGRAM, SOCK_RAW, SOCK_SEQPACKET = 1, 2, 3, 5
SOCK_NONBLOCK, SOCK_CLOEXEC = 0o4000, 0o2000000


def _verdict(arch: str, nr: int, *args: int, arch_word: int | None = None) -> int:
    """Run the program the way the kernel does on one `seccomp_data`, and return its action."""
    prog = build_filter(arch, deny_sockets=True)
    word = _ARCH_WORD[arch] if arch_word is None else arch_word
    padded = (list(args) + [0] * 6)[:6]
    data = struct.pack("<iIQ6Q", nr, word, 0, *padded)
    acc, pc = 0, 0
    while True:
        ins = prog[pc]
        kind = ins.code & 0x07
        if kind == 0x06:  # BPF_RET
            return ins.k
        if kind == 0x00:  # BPF_LD | BPF_W | BPF_ABS, the only load the program uses
            assert ins.code == 0x20
            acc = struct.unpack_from("<I", data, ins.k)[0]
        elif kind == 0x04:  # BPF_ALU | BPF_AND | BPF_K, the only arithmetic it uses
            assert ins.code == 0x54
            acc &= ins.k
        else:
            assert kind == 0x05 and ins.code & 0xF0 in (0x10, 0x40)  # BPF_JEQ, BPF_JSET
            taken = acc == ins.k if ins.code & 0xF0 == 0x10 else bool(acc & ins.k)
            pc += 1 + (ins.jt if taken else ins.jf)
            continue
        pc += 1


EPERM_RET = SECCOMP_RET_ERRNO | 1


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_only_an_af_unix_stream_or_seqpacket_pair_passes_the_socket_rule(arch: str) -> None:
    """A datagram pair can sendto a named socket outside the run, AF_UNIX makes SOCK_RAW a
    datagram socket, and AF_TIPC pairs take a destination: all three are refused, on both tables."""
    pair = SOCKETPAIR_SYSCALL[arch]
    flags = SOCK_NONBLOCK | SOCK_CLOEXEC
    for kind in (SOCK_STREAM, SOCK_SEQPACKET, SOCK_STREAM | flags, SOCK_SEQPACKET | SOCK_CLOEXEC):
        assert _verdict(arch, pair, AF_UNIX, kind, 0) == SECCOMP_RET_ALLOW, kind
    for family, kind in (
        (AF_UNIX, SOCK_DGRAM),
        (AF_UNIX, SOCK_DGRAM | flags),
        (AF_UNIX, SOCK_RAW),
        (AF_TIPC, SOCK_SEQPACKET),
        (AF_TIPC, SOCK_STREAM),
        (AF_INET, SOCK_STREAM),
    ):
        assert _verdict(arch, pair, family, kind, 0) == EPERM_RET, (family, kind)
    # The kernel reads the family as an int, the argument's low word, and so does the filter.
    assert _verdict(arch, pair, AF_UNIX | 1 << 32, SOCK_STREAM, 0) == SECCOMP_RET_ALLOW
    assert _verdict(arch, pair, 1 << 8 | AF_UNIX, SOCK_STREAM, 0) == EPERM_RET
    assert _verdict(arch, SOCKET_SYSCALL[arch], AF_UNIX, SOCK_STREAM, 0) == EPERM_RET
    for name, numbers in DENIED_SYSCALLS.items():
        assert _verdict(arch, numbers[arch]) == EPERM_RET, name
    other = {"x86_64": 39, "aarch64": 172}[arch]  # getpid
    assert _verdict(arch, other) == SECCOMP_RET_ALLOW
    wrong = AUDIT_ARCH_AARCH64 if arch == "x86_64" else AUDIT_ARCH_X86_64
    assert _verdict(arch, other, arch_word=wrong) == SECCOMP_RET_KILL_PROCESS


def test_every_x32_number_is_refused_whatever_it_would_have_matched() -> None:
    pair = SOCKETPAIR_SYSCALL["x86_64"]
    for nr in (39, 41, pair, 425, 512, 547):
        assert _verdict("x86_64", X32_SYSCALL_BIT | nr, AF_UNIX, SOCK_STREAM) == EPERM_RET, nr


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


#: Inside an L2 run with the network denied: each socket family is refused by the filter, a
#: stream or seqpacket pair still works, a datagram pair (and AF_UNIX's SOCK_RAW, which is one) is
#: refused, and io_uring and an x32 syscall number are refused with EPERM.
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
left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_NONBLOCK)
left.send(b"y")
print("seqpacket_pair", right.recv(1).decode())
for name, kind in (("dgram_pair", socket.SOCK_DGRAM), ("raw_pair", socket.SOCK_RAW)):
    try:
        socket.socketpair(socket.AF_UNIX, kind)
    except OSError as exc:
        print(name, type(exc).__name__)
    else:
        print(name, "OPENED")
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
    assert out["seqpacket_pair"] == "y"
    assert out["dgram_pair"] == "PermissionError", out
    assert out["raw_pair"] == "PermissionError", out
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
