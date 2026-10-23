"""Where a piece of source is written before it is run.

This lives on its own so that `run_python` needs nothing from a sandbox but `Sandbox.run`. The
staging is the same for every tier and every operating system: a fresh 0700 directory under the
caller's working directory, one file in it, and that directory as the run's own cwd, so the
grader's writes land where the write budget is measured.
"""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

__all__ = ["stage_source", "grader_tmp", "run_with_tmp"]


def stage_source(source: str, *, cwd: Path, name: str = "main.py") -> tuple[Path, Path]:
    """Write `source` into a fresh 0700 scratch directory under `cwd`.

    Returns the scratch directory and the file, in that order: the directory is what a run uses as
    its working directory, and the file is what goes on the interpreter's argv.
    """
    scratch = Path(tempfile.mkdtemp(prefix="rl-", dir=str(Path(cwd))))
    os.chmod(scratch, stat.S_IRWXU)
    main = scratch / name
    main.write_text(source, encoding="utf-8")
    return scratch, main


def grader_tmp(scratch: Path | str) -> Path:
    """A private, writable temporary directory for a grader, made inside its staging scratch.

    At L1 and L2 a grader may write only inside the sandbox's write set, which is its working
    directory plus any root the caller names. The working directory holds the staged project and
    may be read-only, and the scratch above it is not in the set, so a grader that calls
    `tempfile.mkdtemp()` (a code grader writing the reply to a file, a test harness) found no
    usable temporary directory. L3 hid this behind bubblewrap's private /tmp, which is why the
    failure showed only when the audit itself ran inside another sandbox and dropped to L2.
    """
    tmp = Path(scratch) / "tmp"
    tmp.mkdir(mode=stat.S_IRWXU, exist_ok=True)
    os.chmod(tmp, stat.S_IRWXU)
    return tmp


def run_with_tmp(sandbox, argv, *, limits, cwd, env: dict, tmp: Path, stdin: bytes | None = None):
    """`sandbox.run` with `tmp` as TMPDIR, TEMP, TMP and HOME and as an extra write root.

    A sandbox whose `run` takes no `write_roots` (an out-of-tree plugin written to the one-method
    protocol before it had the parameter) is called without it.
    """
    import inspect

    env = dict(env, TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp), HOME=str(tmp))
    try:
        params = inspect.signature(sandbox.run).parameters
        takes = "write_roots" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        takes = False
    if takes:
        return sandbox.run(
            argv, limits=limits, cwd=cwd, env=env, stdin=stdin, write_roots=[str(tmp)]
        )
    return sandbox.run(argv, limits=limits, cwd=cwd, env=env, stdin=stdin)
