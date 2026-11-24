"""A hand-built seccomp-BPF denylist, installed through `prctl` with ctypes.

The Python bindings are not options: `pyseccomp` is from 2021 and `python-prctl` from 2020. The
program is small enough to write out: check the architecture, then compare the syscall number
against the denylist, returning EPERM for those and allowing everything else. A foreign
architecture is killed rather than allowed, because a filter written for the wrong syscall table is
worse than no filter at all. On x86_64 a syscall number with the x32 bit set is refused too: x32
calls arrive under the x86_64 audit architecture with numbers of their own, so without that check
the comparisons below would not see them.

With `deny_sockets` the program also refuses socket(2) for every address family. That is what
denies the network at L2: a grader that cannot create a socket cannot send on one, whatever the
protocol. socketpair(2) stays allowed for an AF_UNIX stream or seqpacket pair only, because neither
kind can be given a destination, so each end reaches only the other; `multiprocessing.Pipe` and
asyncio's self-pipe are built on such a pair. A datagram pair is refused: either end can `sendto`
any named datagram socket the run can see, /dev/log among them. io_uring is on the shared denylist
because its ring can open and connect sockets without calling socket(2).
"""

from __future__ import annotations

import ctypes
import os
import platform
import socket

__all__ = [
    "DENIED_SYSCALLS",
    "build_filter",
    "install_filter",
    "probe_seccomp",
    "SyscallTableUnknown",
]

PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000
EPERM = 1

BPF_LD = 0x00
BPF_W = 0x00
BPF_ABS = 0x20
BPF_ALU = 0x04
BPF_AND = 0x50
BPF_JMP = 0x05
BPF_JEQ = 0x10
BPF_JSET = 0x40
BPF_K = 0x00
BPF_RET = 0x06

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7

#: `seccomp_data` is {nr: s32, arch: u32, instruction_pointer: u64, args[6]: u64}. Both
#: architectures here are little-endian, so an argument's low word, which is all an `int` argument
#: of the kernel reads, sits at the argument's own offset.
_OFF_NR = 0
_OFF_ARCH = 4
_OFF_ARG0 = 16
_OFF_ARG1 = 24

#: The syscalls every filtering tier refuses, per architecture: the nine of D-37's denylist
#: (`kexec*` and `process_vm_*` are two numbers each) and the three io_uring calls, since a ring
#: can open and connect a socket without socket(2). The generic table aarch64 uses gives io_uring
#: the same numbers as x86_64.
DENIED_SYSCALLS: dict[str, dict[str, int]] = {
    "ptrace": {"x86_64": 101, "aarch64": 117},
    "mount": {"x86_64": 165, "aarch64": 40},
    "unshare": {"x86_64": 272, "aarch64": 97},
    "bpf": {"x86_64": 321, "aarch64": 280},
    "perf_event_open": {"x86_64": 298, "aarch64": 241},
    "kexec_load": {"x86_64": 246, "aarch64": 104},
    "kexec_file_load": {"x86_64": 320, "aarch64": 294},
    "process_vm_readv": {"x86_64": 310, "aarch64": 270},
    "process_vm_writev": {"x86_64": 311, "aarch64": 271},
    "io_uring_setup": {"x86_64": 425, "aarch64": 425},
    "io_uring_enter": {"x86_64": 426, "aarch64": 426},
    "io_uring_register": {"x86_64": 427, "aarch64": 427},
}

#: socket(2), refused for every address family when the run's network is denied (L2). Neither
#: architecture here has socketcall(2): the i386 and arm compat tables, where it lives, are killed
#: by the architecture check.
SOCKET_SYSCALL: dict[str, int] = {"x86_64": 41, "aarch64": 198}

#: socketpair(2). When the network is denied it is allowed only for an AF_UNIX pair of type
#: SOCK_STREAM or SOCK_SEQPACKET (after the SOCK_NONBLOCK and SOCK_CLOEXEC flags are masked off).
#: Everything else is refused: a datagram pair can `sendto` a named socket, AF_UNIX turns SOCK_RAW
#: into a datagram socket, and AF_TIPC implements socketpair with sockets that take a destination.
SOCKETPAIR_SYSCALL: dict[str, int] = {"x86_64": 53, "aarch64": 199}
_AF_UNIX = 1
_SOCK_TYPE_MASK = 0xF
_SOCK_STREAM = 1
_SOCK_SEQPACKET = 5

#: The bit that marks an x32 syscall number under AUDIT_ARCH_X86_64 (`__X32_SYSCALL_BIT`).
X32_SYSCALL_BIT = 0x40000000

_AUDIT_ARCH = {"x86_64": AUDIT_ARCH_X86_64, "aarch64": AUDIT_ARCH_AARCH64}


class SyscallTableUnknown(OSError):
    """This architecture's syscall numbers are not written down here, so no filter is claimed."""


class SockFilter(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(SockFilter))]


#: One instruction before assembly: (code, k, where a true test jumps, where a false one jumps).
#: A jump target is a label, or None for the next instruction.
_Op = tuple[int, int, str | None, str | None]


def _assemble(items: list[_Op | str]) -> list[SockFilter]:
    """Turn instructions and label strings into the program, with each label resolved to the
    forward offset classic BPF jumps take."""
    labels: dict[str, int] = {}
    ops: list[_Op] = []
    for item in items:
        if isinstance(item, str):
            labels[item] = len(ops)
        else:
            ops.append(item)

    def offset(at: int, target: str | None) -> int:
        if target is None:
            return 0
        step = labels[target] - at - 1
        if not 0 <= step <= 0xFF:
            raise ValueError(f"jump from {at} to {target} does not fit a classic BPF offset")
        return step

    return [
        SockFilter(code=code, jt=offset(at, jt), jf=offset(at, jf), k=k & 0xFFFFFFFF)
        for at, (code, k, jt, jf) in enumerate(ops)
    ]


def machine() -> str:
    return platform.machine()


def build_filter(arch: str | None = None, *, deny_sockets: bool = False) -> list[SockFilter]:
    """The BPF program: architecture guard, the x32 guard on x86_64, then one comparison per
    denied syscall. With `deny_sockets`, socket(2) is among them and socketpair(2) passes only for
    an AF_UNIX stream or seqpacket pair."""
    arch = machine() if arch is None else arch
    if arch not in _AUDIT_ARCH:
        raise SyscallTableUnknown(f"no seccomp syscall table written down for {arch}")
    numbers = [DENIED_SYSCALLS[name][arch] for name in sorted(DENIED_SYSCALLS)]
    if deny_sockets:
        numbers.append(SOCKET_SYSCALL[arch])
    load = BPF_LD | BPF_W | BPF_ABS
    jeq = BPF_JMP | BPF_JEQ | BPF_K
    items: list[_Op | str] = [
        (load, _OFF_ARCH, None, None),
        (jeq, _AUDIT_ARCH[arch], "known", None),
        (BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS, None, None),
        "known",
        (load, _OFF_NR, None, None),
    ]
    if arch == "x86_64":
        # Any number with the x32 bit set is refused before the comparisons.
        items.append((BPF_JMP | BPF_JSET | BPF_K, X32_SYSCALL_BIT, "deny", None))
    items += [(jeq, nr, "deny", None) for nr in numbers]
    if deny_sockets:
        items += [
            (jeq, SOCKETPAIR_SYSCALL[arch], None, "allow"),
            (load, _OFF_ARG0, None, None),
            (jeq, _AF_UNIX, None, "deny"),
            (load, _OFF_ARG1, None, None),
            (BPF_ALU | BPF_AND | BPF_K, _SOCK_TYPE_MASK, None, None),
            (jeq, _SOCK_STREAM, "allow", None),
            (jeq, _SOCK_SEQPACKET, "allow", "deny"),
        ]
    items += [
        "allow",
        (BPF_RET | BPF_K, SECCOMP_RET_ALLOW, None, None),
        "deny",
        (BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM, None, None),
    ]
    return _assemble(items)


def install_filter(arch: str | None = None, *, deny_sockets: bool = False) -> None:
    """Attach the filter to the calling process. `PR_SET_NO_NEW_PRIVS` must already be set."""
    prog = build_filter(arch, deny_sockets=deny_sockets)
    array = (SockFilter * len(prog))(*prog)
    fprog = SockFprog(len=len(prog), filter=array)
    libc = ctypes.CDLL(None, use_errno=True)
    ctypes.set_errno(0)
    rc = libc.prctl(
        ctypes.c_int(PR_SET_SECCOMP),
        ctypes.c_ulong(SECCOMP_MODE_FILTER),
        ctypes.byref(fprog),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
    )
    if rc != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER) failed")


def set_no_new_privs() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    ctypes.set_errno(0)
    rc = libc.prctl(
        ctypes.c_int(PR_SET_NO_NEW_PRIVS),
        ctypes.c_ulong(1),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
    )
    if rc != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")


def probe_seccomp() -> tuple[bool, str]:
    """Fork a child that installs the filter an L2 run with the network denied uses, checks that
    socket(2) and a datagram socketpair(2) are refused and a stream socketpair is not, and exits 0.
    Nothing is assumed from the kernel name."""
    if platform.system() != "Linux":
        return False, "seccomp is a Linux mechanism"
    try:
        build_filter(deny_sockets=True)
    except SyscallTableUnknown as exc:
        return False, str(exc)
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child never returns to the test runner
        try:
            set_no_new_privs()
            install_filter(deny_sockets=True)
        except OSError:
            os._exit(1)
        try:
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM).close()
        except PermissionError:
            pass
        except OSError:
            os._exit(3)
        else:
            os._exit(2)
        try:
            left, right = socket.socketpair()
            left.close()
            right.close()
        except OSError:
            os._exit(4)
        try:
            socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        except PermissionError:
            pass
        except OSError:
            os._exit(6)
        else:
            os._exit(5)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else None
    if code == 0:
        return True, (
            f"a child installed the {len(DENIED_SYSCALLS)}-syscall filter with socket(2) refused, "
            "saw socket(AF_INET) and a datagram socketpair(AF_UNIX) fail with EPERM and a stream "
            "socketpair(AF_UNIX) succeed, and exited 0"
        )
    if code in (2, 5):
        call = "socket(AF_INET)" if code == 2 else "a datagram socketpair(AF_UNIX)"
        return False, f"the filter installed but {call} still succeeded in the child"
    if code in (3, 4, 6):
        call = {
            3: "socket(AF_INET) failed without EPERM",
            4: "a stream socketpair(AF_UNIX) failed",
            6: "a datagram socketpair(AF_UNIX) failed without EPERM",
        }[code]
        return False, f"the filter installed but {call} in the child"
    return False, f"the filter-installing child exited with status {status}"
