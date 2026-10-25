#!/usr/bin/env python3
"""Run every test path in a release profile without cross-suite conftest collisions."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections import defaultdict


def groups(matrix: pathlib.Path, profile: str) -> list[list[str]]:
    data = json.loads(matrix.read_text())
    suites = data["profiles"][profile]["suites"]
    grouped: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for name in suites:
        if name in seen:
            raise ValueError(f"duplicate release suite: {name}")
        seen.add(name)
        path = pathlib.Path(name)
        if not path.exists():
            raise FileNotFoundError(name)
        if name in {"tests/conftest.py", "tests/w2_3_typing"}:
            # Import/typing closure inputs, not standalone pytest test modules.
            # The latter has no test_*.py; its files are read by typing tests.
            continue
        if path.is_dir():
            if name == "tests/port":
                # Two port subtrees contain the same test module basename.
                # pytest's import mode collides if they are collected together.
                for child in sorted(path.iterdir()):
                    if child.is_dir() and list(child.rglob("test_*.py")):
                        grouped[str(child)].append(str(child))
                for child in sorted(path.glob("test_*.py")):
                    grouped[name].append(str(child))
            else:
                grouped[name].append(name)
        elif path.name.startswith("test_") and path.suffix == ".py":
            grouped[str(path.parent)].append(name)
        else:
            raise ValueError(f"not a runnable test suite: {name}")
    return [sorted(paths) for _, paths in sorted(grouped.items())]


def timeout_plugin_is_installed() -> bool:
    return importlib.util.find_spec("pytest_timeout") is not None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    parser.add_argument(
        "--matrix", type=pathlib.Path, default=pathlib.Path("release/validation-matrix.json")
    )
    parser.add_argument("--list", action="store_true", help="validate and list commands only")
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="run every group and list the failed ones at the end; the default stops at the first",
    )
    parser.add_argument(
        "--basetemp",
        type=pathlib.Path,
        help=(
            "a directory for pytest's base temp and TMPDIR, one subfolder per group. Keep it "
            "short: socket paths under it must stay below the 108-byte limit. The default is a "
            "fresh directory under the system temp"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="seconds one test may run before pytest-timeout stops it (0 turns it off)",
    )
    args = parser.parse_args()
    suites = groups(args.matrix, args.profile)
    limit = []
    if args.timeout and timeout_plugin_is_installed():
        limit = [f"--timeout={args.timeout}"]
    elif args.timeout and not args.list:
        print("NOTE pytest-timeout is not installed: tests run with no time limit", flush=True)
    environment = os.environ.copy()
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONINSPECT",
        "PYTHONUSERBASE",
        "PYTEST_ADDOPTS",
    ):
        environment.pop(name, None)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["REWARD_LENS_EXIT_CHECK"] = "1"
    environment["REWARD_LENS_SLOW"] = "1"
    failed: list[tuple[int, list[str]]] = []
    with contextlib.ExitStack() as stack:
        if args.basetemp is None:
            scratch = pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rlm-")))
        else:
            scratch = args.basetemp.resolve()
            if not args.list:
                (scratch / "tmp").mkdir(parents=True, exist_ok=True)
        environment["TMPDIR"] = str(scratch if args.basetemp is None else scratch / "tmp")
        for index, suite in enumerate(suites, start=1):
            command = [sys.executable, "-m", "pytest", "-q", "-ra", *limit]
            if args.basetemp is not None:
                command.append(f"--basetemp={scratch / f'g{index:02d}'}")
            command.extend(suite)
            print("RUN", " ".join(command), flush=True)
            if args.list:
                continue
            result = subprocess.run(command, env=environment)
            if result.returncode:
                failed.append((result.returncode, suite))
                if not args.keep_going:
                    break
    if failed:
        for code, suite in failed:
            print(f"FAILED (exit {code}) {' '.join(suite)}", flush=True)
        ran = "every group ran" if args.keep_going else "stopped at the first failure"
        print(f"release matrix {args.profile}: {len(failed)} of {len(suites)} groups failed; {ran}")
        return 1
    print(f"release matrix {args.profile}: {len(suites)} isolated pytest groups completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
