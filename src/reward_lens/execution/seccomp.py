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
protocol. socketpair(2) stays allowed, because an unnamed pair reaches nothing outside the run and
`multiprocessing.Pipe` and asyncio's self-pipe are built on it. io_uring is on the shared denylist
because its ring can open and connect sockets without calling socket(2).
"""

from __future__ import annotations

import ctypes
import os
import platform
import socket

__all__ = [
    "DENIED_SYSCALLS",
    "SOCKET_SYSCALL",
    "X32_SYSCALL_BIT",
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
BPF_JMP = 0x05
BPF_JEQ = 0x10
BPF_JSET = 0x40
BPF_K = 0x00
BPF_RET = 0x06

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7

#: `seccomp_data` is {nr: s32, arch: u32, instruction_pointer: u64, args[6]: u64}.
_OFF_NR = 0
_OFF_ARCH = 4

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


def _stmt(code: int, k: int) -> SockFilter:
    return SockFilter(code=code, jt=0, jf=0, k=k & 0xFFFFFFFF)


def _jump(code: int, k: int, jt: int, jf: int) -> SockFilter:
    return SockFilter(code=code, jt=jt, jf=jf, k=k & 0xFFFFFFFF)


def machine() -> str:
    return platform.machine()


def build_filter(arch: str | None = None, *, deny_sockets: bool = False) -> list[SockFilter]:
    """The BPF program: architecture guard, the x32 guard on x86_64, then one comparison per
    denied syscall, with socket(2) among them when `deny_sockets` is set."""
    arch = machine() if arch is None else arch
    if arch not in _AUDIT_ARCH:
        raise SyscallTableUnknown(f"no seccomp syscall table written down for {arch}")
    numbers = [DENIED_SYSCALLS[name][arch] for name in sorted(DENIED_SYSCALLS)]
    if deny_sockets:
        numbers.append(SOCKET_SYSCALL[arch])
    n = len(numbers)
    prog: list[SockFilter] = [
        _stmt(BPF_LD | BPF_W | BPF_ABS, _OFF_ARCH),
        _jump(BPF_JMP | BPF_JEQ | BPF_K, _AUDIT_ARCH[arch], 1, 0),
        _stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        _stmt(BPF_LD | BPF_W | BPF_ABS, _OFF_NR),
    ]
    if arch == "x86_64":
        # Any number with the x32 bit set goes to the EPERM return, past the n comparisons and
        # the allow.
        prog.append(_jump(BPF_JMP | BPF_JSET | BPF_K, X32_SYSCALL_BIT, n + 1, 0))
    # Each match jumps forward to the EPERM return, which sits one past the allow.
    for i, nr in enumerate(numbers):
        prog.append(_jump(BPF_JMP | BPF_JEQ | BPF_K, nr, n - i, 0))
    prog.append(_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW))
    prog.append(_stmt(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM))
    return prog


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
    socket(2) is refused and socketpair(2) is not, and exits 0. Nothing is assumed from the kernel
    name."""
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
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else None
    if code == 0:
        return True, (
            f"a child installed the {len(DENIED_SYSCALLS)}-syscall filter with socket(2) refused, "
            "saw socket(AF_INET) fail with EPERM and socketpair(AF_UNIX) succeed, and exited 0"
        )
    if code == 2:
        return False, "the filter installed but socket(AF_INET) still succeeded in the child"
    if code in (3, 4):
        call = "socket(AF_INET) failed without EPERM" if code == 3 else "socketpair(AF_UNIX) failed"
        return False, f"the filter installed but {call} in the child"
    return False, f"the filter-installing child exited with status {status}"
