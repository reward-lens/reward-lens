#!/usr/bin/env python3
"""Run on this checkout every check of the CI and publish workflows that a laptop can run.

The preflight mirrors the commands of .github/workflows/ci.yml and .github/workflows/publish.yml.
Each check names the job and step it mirrors and reads the command lines it runs from the workflow
file itself, so a workflow edit the preflight does not follow makes that check fail instead of
passing quietly. Checks run one after the other and a failure never stops the next one. The run
ends with one table; the full output of every command is in the log folder it names. Checks that
only a CI runner can do are in the table too, as "left to CI", with the reason.

    python scripts/release_preflight.py --list
    python scripts/release_preflight.py --base origin/main
    python scripts/release_preflight.py --python dev=.venv/bin/python
    python scripts/release_preflight.py --all --network --python dev=.venv/bin/python

Fast checks run by default. Slow checks (the test profiles, the archives, the frontend and the
docs builds) run with --all or when named with --only. A check that needs the network runs only
with --network. Tools are found in the bin folder of each --python interpreter, then on PATH; a
missing tool makes its check "not run", never a crash.

The preflight never uploads, publishes or tags anything. It writes only to its log folder and to
the build output a check needs (the frontend bundles, docs/_site, frontend/node_modules).

Standard library only, Python 3.11 or newer.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CI = ".github/workflows/ci.yml"
PUBLISH = ".github/workflows/publish.yml"
MATRIX = "release/validation-matrix.json"
SIZE_LIMIT = 10_000_000

PASS, FAIL, NOT_RUN, LEFT = "pass", "fail", "not run", "left to CI"
FAST, SLOW, CI_ONLY = "fast", "slow", "ci"

# Variables a check never needs and must never pass on to a command or its log.
DROPPED_ENV = (
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "PYTHONINSPECT",
    "PYTEST_ADDOPTS",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
)

# ---------------------------------------------------------------------------------------------
# Privacy rules. A home folder is reported unless its user part is one of these placeholders.
HOME_PATTERNS = (
    re.compile(r"/home/([A-Za-z0-9._-]+)/"),
    re.compile(r"/Users/([A-Za-z0-9._-]+)/"),
    re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}([A-Za-z0-9._-]+)\\"),
)
HOME_ALLOW = {
    "user": "the usual documentation placeholder",
    "username": "documentation placeholder",
    "you": "documentation placeholder",
    "yourname": "documentation placeholder",
    "me": "documentation placeholder",
    "name": "documentation placeholder",
    "example": "documentation placeholder",
    "runner": "the home folder of a GitHub-hosted runner, as CI logs and docs show it",
    "Shared": "a macOS system folder, not a person",
}
EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)
EMAIL_GREP = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
# Addresses on these domains never reach anyone.
EMAIL_ALLOWED_DOMAINS = {
    "example.com": "reserved for documentation (RFC 2606)",
    "example.org": "reserved for documentation (RFC 2606)",
    "example.net": "reserved for documentation (RFC 2606)",
}
EMAIL_ALLOWED_SUFFIXES = {
    ".example": "reserved top-level domain (RFC 2606)",
    ".invalid": "reserved top-level domain (RFC 2606)",
    ".test": "reserved top-level domain (RFC 2606)",
}
# A match ending in one of these is an asset name such as icon@2x.png, not an address.
FILE_SUFFIXES = {"png", "jpg", "jpeg", "gif", "svg", "webp", "js", "mjs", "ts", "css", "py", "json"}

TRAILERS = (
    ("a Co-Authored-By trailer", re.compile(r"^\s*co-authored-by\s*:", re.I)),
    ("a Signed-off-by trailer", re.compile(r"^\s*signed-off-by\s*:", re.I)),
    ("a '-by:' trailer", re.compile(r"^\s*[A-Za-z]+(?:-[A-Za-z]+)*-by\s*:", re.I)),
    ("a 'Generated with' line", re.compile(r"^\W*generated with\b", re.I)),
    ("a session link", re.compile(r"https?://\S*session|^\s*[A-Za-z-]*session\s*:", re.I)),
)


class NotRun(Exception):
    """The check could not run here; the message says why."""


class Failed(Exception):
    """The check ran and failed; the message is one line of detail."""


class LeftToCI(Exception):
    """Only a CI runner can do this; the message says why."""


# ---------------------------------------------------------------------------------------------
# A small reader for the two workflow files. They use a fixed layout: jobs at two spaces, job
# keys at four, steps at six, step keys at eight. It reads that layout and nothing more general.


@dataclasses.dataclass
class Step:
    name: str
    run: str


@dataclasses.dataclass
class Job:
    id: str
    body: list[str]
    steps: list[Step]

    def step(self, name: str) -> Step | None:
        return next((step for step in self.steps if step.name == name), None)

    def python_versions(self) -> list[str]:
        for line in self.body:
            match = re.match(r"\s+python-version:\s*\[(.*)\]\s*$", line)
            if match:
                return [v.strip().strip("'\"") for v in match.group(1).split(",") if v.strip()]
        return []

    def display_names(self) -> list[str]:
        versions = self.python_versions()
        return [f"{self.id} ({v})" for v in versions] if versions else [self.id]

    def needs(self) -> list[str]:
        for line in self.body:
            match = re.match(r"    needs:\s*(.*)$", line)
            if match:
                value = match.group(1).strip()
                return [n.strip() for n in value.strip("[]").split(",") if n.strip()]
        return []

    def env(self) -> dict[str, str]:
        values: dict[str, str] = {}
        inside = False
        for line in self.body:
            if re.fullmatch(r"    env:\s*", line):
                inside = True
            elif inside and re.match(r"      [A-Z_]+:", line):
                key, value = line.strip().split(":", 1)
                values[key] = value.strip()
            elif inside and line.strip():
                inside = False
        return values


def _step_from(chunk: list[str]) -> Step:
    lines = ["        " + chunk[0][8:], *chunk[1:]]
    name, uses, run = "", "", ""
    for index, line in enumerate(lines):
        match = re.match(r"        (name|uses|run):\s*(.*)$", line)
        if not match:
            continue
        key, value = match.groups()
        if key == "name":
            name = value.strip()
        elif key == "uses":
            uses = value.split("@")[0].strip()
        elif value.strip() in ("|", "|-", ">"):
            block = []
            for follow in lines[index + 1 :]:
                if follow.strip() and len(follow) - len(follow.lstrip()) <= 8:
                    break
                block.append(follow)
            run = textwrap.dedent("\n".join(block)).strip("\n")
        else:
            run = value.strip()
    return Step(name=name or f"uses {uses}", run=run)


def parse_workflow(text: str) -> dict[str, Job]:
    """Return the jobs of a workflow file, by job id, in file order."""
    lines = text.splitlines()
    if "jobs:" not in lines:
        return {}
    jobs: dict[str, Job] = {}
    current: Job | None = None
    for line in lines[lines.index("jobs:") + 1 :]:
        match = re.fullmatch(r"  ([A-Za-z0-9_-]+):\s*", line)
        if match:
            current = jobs[match.group(1)] = Job(match.group(1), [], [])
        elif current is not None:
            current.body.append(line)
    for job in jobs.values():
        chunks: list[list[str]] = []
        for line in job.body:
            if line.startswith("      - "):
                chunks.append([line])
            elif chunks and (not line.strip() or line.startswith("        ")):
                chunks[-1].append(line)
        job.steps = [_step_from(chunk) for chunk in chunks]
    return jobs


def logical_lines(run: str) -> list[str]:
    """The shell lines of a run block, with backslash continuations joined and spaces trimmed."""
    out: list[str] = []
    pending = ""
    for raw in run.splitlines():
        line = raw.strip()
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        out.append((pending + line).strip())
        pending = ""
    if pending:
        out.append(pending.strip())
    return [line for line in out if line]


def heredoc(run: str, index: int = 0) -> str:
    """The body of the INDEX-th `python - <<'PY'` block of a run block."""
    lines = run.splitlines()
    found = -1
    for start, line in enumerate(lines):
        if line.strip() == "python - <<'PY'":
            found += 1
            if found == index:
                body = []
                for follow in lines[start + 1 :]:
                    if follow.strip() == "PY":
                        return textwrap.dedent("\n".join(body)) + "\n"
                    body.append(follow)
    raise KeyError("no such python heredoc")


def load_workflows(root: Path) -> dict[str, dict[str, Job]]:
    out = {}
    for name in (CI, PUBLISH):
        path = root / name
        out[name] = parse_workflow(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return out


# ---------------------------------------------------------------------------------------------
# Running commands.


@dataclasses.dataclass
class Completed:
    returncode: int
    output: str


def run_command(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    log: Path | None = None,
    stdin: str | None = None,
    timeout: float | None = None,
) -> Completed:
    """Run one command. With LOG, its output goes there as it comes and is also returned.

    A missing program raises FileNotFoundError; the caller turns that into "not run".
    """
    if log is None:
        try:
            proc = subprocess.run(
                argv, cwd=cwd, env=env, input=stdin, capture_output=True, text=True,
                errors="replace", timeout=timeout,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return Completed(124, f"timed out after {timeout} s")
        return Completed(proc.returncode, proc.stdout + proc.stderr)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as stream:
        stream.write(f"$ {shlex.join(argv)}\n".encode())
        stream.flush()
        start = stream.tell()
        try:
            proc = subprocess.run(
                argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                input=None if stdin is None else stdin.encode(), timeout=timeout,
            )  # fmt: skip
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 124
        stream.flush()
    output = log.read_bytes()[start:].decode("utf-8", "replace")
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"[exit {code}]\n\n")
    return Completed(code, output)


def last_useful_line(output: str) -> str:
    for line in reversed(output.splitlines()):
        text = line.strip()
        if text and not set(text) <= set("=-_~^*#.+| ") and not text.startswith("[exit "):
            return text[:240]
    return "no output"


def module_available(python: str, module: str) -> bool:
    probe = f"import importlib.util, sys; sys.exit(importlib.util.find_spec({module!r}) is None)"
    try:
        return (
            subprocess.run([python, "-c", probe], capture_output=True, timeout=60).returncode == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


@dataclasses.dataclass
class Context:
    root: Path
    base: str
    log_dir: Path
    pythons: dict[str, str] = dataclasses.field(default_factory=dict)
    network: bool = False
    private: Path | None = None
    inputs: Path | None = None
    model_home: Path | None = None
    workflows: dict[str, dict[str, Job]] = dataclasses.field(default_factory=dict)
    state: dict[str, object] = dataclasses.field(default_factory=dict)
    current: str = "preflight"
    lines: dict[str, str] = dataclasses.field(default_factory=dict)

    @property
    def log(self) -> Path:
        return self.log_dir / f"{self.current}.log"

    def note(self, text: str) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(text.rstrip("\n") + "\n")

    def scratch(self, name: str) -> Path:
        path = self.log_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def environment(self, extra: dict[str, str] | None = None, path: list[str] = ()) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in DROPPED_ENV}
        if path:
            env["PATH"] = os.pathsep.join([*path, env.get("PATH", "")])
        env.update(extra or {})
        return env

    def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        path: list[str] = (),
        cwd: Path | None = None,
        stdin: str | None = None,
        label: str | None = None,
    ) -> str:
        """Run one command of this check; raise Failed naming it when it exits non-zero."""
        try:
            result = run_command(
                [str(a) for a in argv],
                cwd=cwd or self.root,
                env=self.environment(env, path),
                log=self.log,
                stdin=stdin,
            )
        except FileNotFoundError:
            raise NotRun(f"{Path(str(argv[0])).name} is not installed") from None
        if result.returncode:
            shown = label or self.show(argv)
            raise Failed(f"`{shown}` exited {result.returncode}: {last_useful_line(result.output)}")
        return result.output

    def show(self, argv: list[str]) -> str:
        parts = []
        for index, arg in enumerate(str(a) for a in argv):
            if index == 0 or arg in self.pythons.values() or arg == sys.executable:
                arg = Path(arg).name if os.sep in arg else arg
            parts.append(arg.replace(str(self.log_dir), "<log>").replace(str(self.root) + "/", ""))
        shown = shlex.join(parts)
        # The table keeps one line: a long command is cut; the log holds it whole.
        return shown if len(shown) <= 80 else shlex.join(parts[:4]) + " ..."

    def git(self, *args: str, ok: tuple[int, ...] = (0,)) -> str:
        try:
            proc = subprocess.run(
                ["git", *args], cwd=self.root, capture_output=True, text=True, errors="replace"
            )
        except FileNotFoundError:
            raise NotRun("git is not installed") from None
        if proc.returncode not in ok:
            raise Failed(f"`git {' '.join(args)}` exited {proc.returncode}: "
                         f"{last_useful_line(proc.stderr or proc.stdout)}")  # fmt: skip
        return proc.stdout

    def base_sha(self) -> str:
        sha = self.git("rev-parse", "--verify", "--quiet", f"{self.base}^{{commit}}", ok=(0, 1))
        if not sha.strip():
            raise Failed(f"--base {self.base} does not name a commit in this checkout")
        return sha.strip()

    def line(self, prefix: str) -> str:
        return self.lines[prefix]

    def tokens(self, prefix: str, replace: dict[str, list[str] | str] | None = None) -> list[str]:
        """The workflow line that starts with PREFIX, split like the shell, with tokens replaced."""
        out: list[str] = []
        for token in shlex.split(self.line(prefix)):
            value = (replace or {}).get(token, token)
            out.extend(value if isinstance(value, list) else [value])
        return out

    def tool(self, name: str, module: str | None = None, prefer: tuple[str, ...] = ()) -> list:
        argv = find_tool(self, name, module, prefer)
        if argv is None:
            raise NotRun(f"{name} is not installed")
        return argv

    def python(self, profile: str) -> str:
        if profile not in self.pythons:
            raise NotRun(f"no interpreter given: pass --python {profile}=PATH")
        return self.pythons[profile]

    def version(self) -> str:
        data = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))
        return data["project"]["version"]


def find_tool(
    ctx: Context, name: str, module: str | None = None, prefer: tuple[str, ...] = ()
) -> list[str] | None:
    """The argv that starts NAME: the bin folder of a --python interpreter, PATH, or `-m MODULE`."""
    pythons = [ctx.pythons[p] for p in prefer if p in ctx.pythons] + list(ctx.pythons.values())
    for python in pythons:
        candidate = Path(python).parent / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return [str(candidate)]
    found = shutil.which(name)
    if found:
        return [found]
    if module:
        for python in [*pythons, sys.executable]:
            if module_available(python, module):
                return [python, "-m", module]
    return None


def tool_dirs(argv: list[str]) -> list[str]:
    return [str(Path(argv[0]).parent)] if os.sep in argv[0] else []


# ---------------------------------------------------------------------------------------------
# The registry.


@dataclasses.dataclass
class Check:
    name: str
    kind: str
    workflow: str | None
    jobs: tuple[str, ...]
    step: str
    summary: str
    func: Callable[[Context], str]
    mirrors: tuple[str, ...] = ()
    network: bool = False

    def where(self) -> str:
        if self.workflow is None:
            return "no CI counterpart"
        jobs = ", ".join(self.jobs)
        return f"{Path(self.workflow).name} {jobs}" + (f": {self.step}" if self.step else "")


def resolve_mirrors(workflows: dict[str, dict[str, Job]], check: Check) -> dict[str, str]:
    """Map each mirrored prefix to its full workflow line; raise Failed when the workflow moved."""
    if check.workflow is None:
        return {}
    jobs = workflows.get(check.workflow, {})
    found: dict[str, str] = {}
    for job_id in check.jobs:
        job = jobs.get(job_id)
        if job is None:
            raise Failed(f"workflow drift: {check.workflow} has no job {job_id}")
        if not check.step:
            continue
        step = job.step(check.step)
        if step is None:
            raise Failed(f"workflow drift: job {job_id} has no step '{check.step}'")
        lines = logical_lines(step.run)
        for prefix in check.mirrors:
            match = next((line for line in lines if line.startswith(prefix)), None)
            if match is None:
                raise Failed(
                    f"workflow drift: job {job_id} step '{check.step}' no longer runs "
                    f"`{prefix}...`; update the preflight"
                )
            found[prefix] = match
    return found


SOURCE_STEP = "Metadata, lock, static source, and tracked-file closure"
DEV_SUITES_STEP = "Run every development suite in isolated pytest processes"
VERSIONS_STEP = (
    "Verify immutable release ancestry, optional exact tag, and all version declarations"
)
IDENTITY_STEP = "Check current main and both exact all-green CI identities"
IMAGE_STEP = "Check exact pinned publisher image and frozen metadata without credentials"


def check_diff(ctx: Context) -> str:
    base = ctx.base_sha()
    ctx.run(ctx.tokens("git diff --check", {"$base": base}))
    return f"no whitespace errors in {ctx.base}..HEAD"


def check_source_closure(ctx: Context) -> str:
    step = ctx.workflows[CI]["source-quality"].step(SOURCE_STEP)
    try:
        code = heredoc(step.run)
    except KeyError:
        raise Failed("workflow drift: the source-quality heredoc is gone") from None
    ctx.run([sys.executable, "-"], stdin=code, label="python - <<'PY' (source-quality heredoc)")
    return "versions agree; no tracked symlink or file over 10 MB"


def check_uv_lock(ctx: Context) -> str:
    argv = ctx.tool("uv", prefer=("dev",)) + ctx.tokens("uv lock --check")[1:]
    if not ctx.network:
        argv.append("--offline")
    try:
        ctx.run(argv)
    except Failed as error:
        text = str(error).lower()
        if not ctx.network and ("offline" in text or "network" in text or "cache" in text):
            raise NotRun("needs --network: uv could not check the lock from its cache") from None
        raise
    return "uv.lock matches pyproject.toml" + ("" if ctx.network else " (checked offline)")


def _pinned(ctx: Context, package: str) -> str | None:
    step = ctx.workflows[CI]["source-quality"].step(SOURCE_STEP)
    match = re.search(rf"\b{re.escape(package)}==([0-9][^\s']*)", step.run if step else "")
    return match.group(1) if match else None


def _ruff(ctx: Context, prefix: str, what: str) -> str:
    ruff = ctx.tool("ruff", module="ruff", prefer=("dev",))
    ctx.run(ruff + ctx.tokens(prefix)[1:])
    version = run_command([*ruff, "--version"], cwd=ctx.root, env=ctx.environment())
    local = version.output.split()[-1] if version.output.split() else "unknown"
    pin = _pinned(ctx, "ruff")
    note = f"; local ruff {local}, CI pins {pin}" if pin and local != pin else ""
    return what + note


def check_ruff(ctx: Context) -> str:
    return _ruff(ctx, "ruff check ", "ruff check: clean over CI's paths")


def check_ruff_format(ctx: Context) -> str:
    return _ruff(ctx, "ruff format --check ", "ruff format: clean over CI's paths")


def check_compileall(ctx: Context) -> str:
    env = {"PYTHONPYCACHEPREFIX": str(ctx.scratch("pycache"))}
    for prefix in ("python -m compileall -q -x", "python -m compileall -q scripts"):
        ctx.run(ctx.tokens(prefix, {"python": sys.executable}), env=env)
    version = "%d.%d" % sys.version_info[:2]
    return f"both compileall lines pass on Python {version}; CI uses 3.11"


def check_matrix_json(ctx: Context) -> str:
    argv = ctx.tokens("python -m json.tool", {"python": sys.executable})
    ctx.run(argv[: argv.index(">")] if ">" in argv else argv)
    return f"{MATRIX} is valid JSON"


def check_secrets(ctx: Context) -> str:
    hook = ctx.tool("detect-secrets-hook", prefer=("dev",))
    ctx.run(ctx.tokens("python scripts/check_release_secrets.py", {"python": sys.executable}),
            path=tool_dirs(hook))  # fmt: skip
    return "every tracked file matches .secrets.baseline"


def check_set_version(ctx: Context) -> str:
    ctx.run([sys.executable, "scripts/set_version.py", "--check"])
    return "every version place agrees; older versions only where the keep list allows"


def check_publish_versions(ctx: Context) -> str:
    step = ctx.workflows[PUBLISH]["validate"].step(VERSIONS_STEP)
    try:
        code = heredoc(step.run)
    except KeyError:
        raise Failed("workflow drift: the version heredoc of publish.yml is gone") from None
    ctx.run([sys.executable, "-"], stdin=code, label="python - <<'PY' (publish.yml versions)")
    return "the version declarations publish.yml checks all match"


def _load_script(ctx: Context, name: str):
    path = ctx.root / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"preflight_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise Failed(f"cannot load scripts/{name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_publish_jobs(ctx: Context) -> str:
    verifier = _load_script(ctx, "verify_publish_ci.py")
    expected = {name for job in ctx.workflows[CI].values() for name in job.display_names()}
    named = set(verifier.JOB_NAMES)
    problems = []
    if named - expected:
        problems.append(f"not jobs of ci.yml: {', '.join(sorted(named - expected))}")
    if expected - named:
        problems.append(f"missing from the publisher's list: {', '.join(sorted(expected - named))}")
    if verifier.WORKFLOW_PATH != CI:
        problems.append(f"it checks {verifier.WORKFLOW_PATH}, not {CI}")
    if problems:
        raise Failed("scripts/verify_publish_ci.py " + "; ".join(problems))
    return f"verify_publish_ci.py expects exactly the {len(named)} jobs ci.yml runs"


def check_release_gate(ctx: Context) -> str:
    jobs = ctx.workflows[CI]
    missing = sorted(set(jobs) - {"release-ready"} - set(jobs["release-ready"].needs()))
    if missing:
        raise Failed(f"release-ready does not wait for: {', '.join(missing)}")
    return f"release-ready waits for all {len(jobs) - 1} other jobs"


def check_bubblewrap(ctx: Context) -> str:
    bwrap = ctx.tool("bwrap")
    try:
        ctx.run(bwrap + ctx.tokens("bwrap --unshare-all")[1:])
    except Failed as error:
        raise Failed(
            f"{error}; CI loads an AppArmor profile with sudo here, which the preflight never does"
        ) from None
    return "bwrap can create the sandbox the L3 tier uses"


def check_claims(ctx: Context) -> str:
    python = ctx.python("dev")
    entry = Path(python).parent / "reward-lens-commons"
    if not entry.is_file():
        raise NotRun(f"reward-lens-commons is not installed next to {python}")
    ctx.run(ctx.tokens(".venv/bin/reward-lens-commons claims", {
        ".venv/bin/reward-lens-commons": str(entry)}))  # fmt: skip
    return "documentation claims are within the evidence ratchet"


def _pytest(ctx: Context, path: str) -> str:
    python = ctx.python("dev")
    basetemp = ctx.scratch(f"bt-{ctx.current}")
    output = ctx.run(
        [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={basetemp}", path],
        env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"},
    )
    return f"{path}: {last_useful_line(output)}"


def check_inventory(ctx: Context) -> str:
    return _pytest(ctx, "tests/packaging/test_dev_group_closure.py")


def check_release_identity(ctx: Context) -> str:
    return _pytest(ctx, "tests/packaging/test_release_identity.py")


# --- history ---------------------------------------------------------------------------------


def default_branch(ctx: Context) -> str:
    ref = ctx.git("symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD", ok=(0, 1, 128))
    return ref.strip().split("/", 1)[-1] if ref.strip() else "main"


def _mask_address(address: str) -> str:
    """Keep the first character and the domain, so a log names an identity without printing it."""
    local, at, domain = address.partition("@")
    return f"{local[:1]}***{at}{domain}" if at else f"{address[:1]}***"


def check_history(ctx: Context) -> str:
    base = ctx.base_sha()
    problems: list[str] = []
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base, "HEAD"], cwd=ctx.root, capture_output=True
    )
    if ancestor.returncode != 0:
        problems.append(f"{ctx.base} is not an ancestor of HEAD")
    raw = ctx.git("log", "--format=%H%x00%P%x00%an%x00%ae%x00%cn%x00%ce%x00%B%x1e", f"{base}..HEAD")
    commits = [entry.strip("\n").split("\0") for entry in raw.split("\x1e") if entry.strip()]
    identities: dict[tuple[str, str], list[str]] = {}
    for sha, parents, an, ae, cn, ce, body in commits:
        short = sha[:10]
        if len(parents.split()) > 1:
            problems.append(f"merge commit {short}")
        for identity in {(an, ae), (cn, ce)}:
            identities.setdefault(identity, []).append(short)
        for line in body.splitlines():
            for label, pattern in TRAILERS:
                if pattern.search(line):
                    problems.append(f"{short} carries {label}")
                    break
    if len(identities) > 1:
        listed = "; ".join(
            f"{n} <{_mask_address(e)}> on {len(s)}" for (n, e), s in sorted(identities.items())
        )
        problems.append(f"{len(identities)} identities: {listed}")
    branch = ctx.git("symbolic-ref", "--quiet", "--short", "HEAD", ok=(0, 1, 128)).strip()
    if branch and branch == default_branch(ctx):
        problems.append(f"HEAD is the default branch {branch}; release from a branch")
    for problem in problems:
        ctx.note(problem)
    if problems:
        more = f" (and {len(problems) - 1} more in the log)" if len(problems) > 1 else ""
        raise Failed(problems[0] + more)
    return f"{len(commits)} commits, one identity, no merge commit, no trailer"


# --- privacy ---------------------------------------------------------------------------------


def added_lines(ctx: Context, base: str):
    """Yield (path, line number, text) for every line BASE..HEAD adds."""
    diff = ctx.git("diff", "--no-color", "--no-ext-diff", "--unified=0", base, "HEAD")
    path, number, in_hunk = "", 0, False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
        elif not in_hunk and line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else line[4:]
        elif line.startswith("@@"):
            match = re.match(r"@@ -\S+ \+(\d+)", line)
            number, in_hunk = (int(match.group(1)) if match else 0), True
        elif in_hunk and line.startswith("+"):
            yield path, number, line[1:]
            number += 1


def email_allowed(address: str, known: set[str]) -> bool:
    lowered = address.lower()
    local, _, domain = lowered.partition("@")
    if lowered in known or "noreply" in local or "noreply" in domain:
        return True
    if domain in EMAIL_ALLOWED_DOMAINS or any(domain.endswith(s) for s in EMAIL_ALLOWED_SUFFIXES):
        return True
    return domain.rsplit(".", 1)[-1] in FILE_SUFFIXES


def private_patterns(ctx: Context) -> list[re.Pattern]:
    if ctx.private is None:
        return []
    patterns = []
    for number, line in enumerate(ctx.private.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            patterns.append(re.compile(line.strip()))
        except re.error:
            raise Failed(f"line {number} of the --private file is not a valid expression") from None
    return patterns


def check_privacy(ctx: Context) -> str:
    base = ctx.base_sha()
    patterns = private_patterns(ctx)
    known = {
        a.lower()
        for a in ctx.git("grep", "-I", "-h", "-o", "-E", EMAIL_GREP, base, "--", ok=(0, 1)).split()
    }
    findings: dict[str, list[str]] = {"home path": [], "e-mail address": [], "file": []}
    private: dict[str, int] = {}

    def scan(where: str, file: str, text: str) -> None:
        for pattern in HOME_PATTERNS:
            for match in pattern.finditer(text):
                if match.group(1) not in HOME_ALLOW:
                    findings["home path"].append(where)
        for match in EMAIL.finditer(text):
            if not email_allowed(match.group(0), known):
                findings["e-mail address"].append(where)
        for pattern in patterns:
            hits = len(pattern.findall(text))
            if hits:
                private[file] = private.get(file, 0) + hits

    for path, number, text in added_lines(ctx, base):
        scan(f"{path}:{number}", path, text)
    tree = ctx.git("ls-tree", "-r", "-l", "-z", "HEAD")
    names = 0
    for entry in filter(None, tree.split("\0")):
        meta, _, path = entry.partition("\t")
        names += 1
        scan(f"{path} (file name)", path, "/" + path)
        size = meta.split()[-1]
        if "__pycache__" in path.split("/") or path.endswith(".pyc"):
            findings["file"].append(f"{path} (compiled Python)")
        elif size.isdigit() and int(size) > SIZE_LIMIT:
            findings["file"].append(f"{path} (over 10 MB)")
    problems = []
    for kind, places in findings.items():
        for place in places:
            ctx.note(f"{kind}: {place}")
        if places:
            problems.append(f"{kind} in {len(places)} places (first: {places[0]})")
    if private:
        count = sum(private.values())
        files = ", ".join(sorted(private))
        ctx.note(f"private patterns matched {count} times in: {files}")
        problems.append(f"private patterns matched {count} times in {len(private)} files: {files}")
    if problems:
        raise Failed("; ".join(problems))
    return f"added lines of {ctx.base}..HEAD and {names} tracked names are clean"


# --- slow checks -----------------------------------------------------------------------------


def _ids(ctx: Context) -> dict[str, str]:
    """Stand-ins for the run identity CI gives the public-input seal; any value binds the same."""
    head = ctx.git("rev-parse", "HEAD").strip()
    return {"GITHUB_REPOSITORY": "local/preflight", "GITHUB_SHA": head, "GITHUB_RUN_ID": "0"}


def check_public_inputs(ctx: Context) -> str:
    python = ctx.python("dev")
    builder = "release/public_inputs/build_inputs.py"
    raw = ctx.scratch("public-inputs-raw")
    out = ctx.log_dir / "validated-inputs"
    for sub in (raw / "e1", raw / "rb2", out / "e1", out / "campaign"):
        sub.mkdir(parents=True, exist_ok=True)
    metadata = raw / "eval-metadata.json"
    with metadata.open("w") as stdout, ctx.log.open("a") as stderr:
        code = subprocess.run([python, builder, "eval-metadata"], cwd=ctx.root, stdout=stdout,
                              stderr=stderr, env=ctx.environment()).returncode  # fmt: skip
    if code:
        raise Failed(f"`python {builder} eval-metadata` exited {code}: see the log")
    ctx.run([python, builder, "fetch-e1", metadata, raw / "e1"])
    ctx.run([python, builder, "fetch-rb2", raw / "rb2"])
    sources = json.loads((ctx.root / "release/public_inputs/sources.json").read_text())
    rb2 = raw / "rb2" / sources["campaign"]["rewardbench2"]["path"]
    ctx.run([python, builder, "build-e1", raw / "e1/data/train-00000-of-00001.parquet",
             raw / "e1/eval_logs", out / "e1", "--eval-metadata", metadata])  # fmt: skip
    ctx.run([python, builder, "build-campaign", out / "campaign", "--rb2-parquet", rb2])
    (out / "campaign/rb2-full.jsonl").unlink(missing_ok=True)
    ctx.run([python, "scripts/verify_public_inputs.py", "--seal", out], env=_ids(ctx))
    ctx.state["inputs"] = out
    return f"derived and sealed in {out}"


@dataclasses.dataclass
class Profile:
    name: str
    job: Job | None
    step: Step | None
    line: str


def matrix_profiles(root: Path, workflows: dict[str, dict[str, Job]]) -> list[Profile]:
    try:
        data = json.loads((root / MATRIX).read_text(encoding="utf-8"))
        names = list(data["profiles"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
    profiles = []
    for name in names:
        hit = Profile(name, None, None, "")
        pattern = re.compile(rf"scripts/run_release_matrix\.py {re.escape(name)}(\s|$)")
        for job in workflows.get(CI, {}).values():
            for step in job.steps:
                line = next((x for x in logical_lines(step.run) if pattern.search(x)), None)
                if line and hit.job is None:
                    hit = Profile(name, job, step, line)
        profiles.append(hit)
    return profiles


def _assignments(tokens: list[str]) -> dict[str, str]:
    env = {}
    for token in tokens:
        match = re.fullmatch(r"([A-Z_][A-Z0-9_]*)=(.*)", token)
        if not match:
            break
        if "$" not in match.group(2):
            env[match.group(1)] = match.group(2)
    return env


def _job_lines(job: Job) -> list[str]:
    return [line for step in job.steps for line in logical_lines(step.run)]


def _provision(ctx: Context, job: Job, python: str) -> Path:
    if ctx.model_home is not None:
        return ctx.model_home
    if not ctx.network:
        raise NotRun(
            "needs --model-home DIR with the pinned models, or --network to provision them"
        )
    home = ctx.scratch("validation-model")
    step = next(s for s in job.steps if "provision_model.py" in s.run)
    lines = logical_lines(step.run)
    commands: list[list[str]] = []
    index = 0
    while index < len(lines):
        loop = re.fullmatch(r"for fixture in (.+); do", lines[index])
        if loop:
            end = lines.index("done", index)
            for fixture in loop.group(1).split():
                for body in lines[index + 1 : end]:
                    commands.append(shlex.split(body.replace("$fixture", fixture)))
            index = end
        elif "provision_model.py" in lines[index]:
            commands.append(shlex.split(lines[index]))
        index += 1
    for argv in commands:
        ctx.run([python if a == ".venv/bin/python" else a.replace("$model_home", str(home))
                 for a in argv])  # fmt: skip
    return home


def make_matrix_check(profile: Profile) -> Callable[[Context], str]:
    def check(ctx: Context) -> str:
        if profile.job is None:
            raise Failed(f"no job in ci.yml runs the {profile.name} profile")
        python = ctx.python(profile.name)
        job, lines = profile.job, _job_lines(profile.job)
        env = {"PYTHONNOUSERSITE": "1"}
        for line in lines:
            if line.startswith("export "):
                env.update(_assignments(shlex.split(line)[1:]))
        env.update(_assignments(shlex.split(profile.line)))
        if any("verify_public_inputs.py --verify" in line for line in lines):
            source = ctx.inputs or ctx.state.get("inputs")
            if source is None:
                raise NotRun("needs --inputs DIR (validated public inputs) or the public-inputs "
                             "check with --network")  # fmt: skip
            copy = ctx.log_dir / f"inputs-{profile.name}"
            shutil.rmtree(copy, ignore_errors=True)
            shutil.copytree(source, copy)
            env_file = ctx.log_dir / f"inputs-{profile.name}.env"
            env_file.write_text("")
            ids = _ids(ctx)
            ctx.run([python, "scripts/verify_public_inputs.py", "--seal", copy], env=ids)
            ctx.run([python, "scripts/verify_public_inputs.py", "--verify", copy,
                     "--github-env", env_file], env=ids)  # fmt: skip
            for entry in env_file.read_text().splitlines():
                key, _, value = entry.partition("=")
                env[key] = value
        if any("provision_model.py" in line for line in lines):
            home = _provision(ctx, job, python)
            for line in lines:
                match = re.fullmatch(r'echo "([A-Z_]+)=([^"]*)" >> "\$GITHUB_ENV"', line)
                if match:
                    env[match.group(1)] = match.group(2).replace("$model_home", str(home))
        if any(line.startswith("npm ci --prefix frontend") for line in lines):
            if not (ctx.root / "frontend/node_modules").is_dir():
                if not ctx.network:
                    raise NotRun("needs frontend/node_modules (npm ci --prefix frontend) "
                                 "or --network")  # fmt: skip
                npm = ctx.tool("npm")
                ctx.run(npm + ["ci", "--prefix", "frontend"], path=tool_dirs(npm))
        uv = find_tool(ctx, "uv", prefer=(profile.name,))
        if uv:
            ctx.run(uv + ["pip", "check", "--python", python])
        node = find_tool(ctx, "node")
        basetemp = ctx.scratch(f"bt-{profile.name}")
        output = ctx.run(
            [python, "scripts/run_release_matrix.py", profile.name, "--keep-going",
             "--basetemp", basetemp],
            env=env, path=tool_dirs(node) if node else [],
        )  # fmt: skip
        probe = run_command([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                            cwd=ctx.root, env=ctx.environment())  # fmt: skip
        ran = probe.output.strip() or "?"
        others = [v for v in job.python_versions() if v != ran]
        note = f"; CI also runs Python {', '.join(others)}" if others else ""
        return f"Python {ran}: {last_useful_line(output)}{note}"

    return check


def check_pip_audit(ctx: Context) -> str:
    python = ctx.python("all_extras")
    audit = ctx.tool("pip-audit", module="pip_audit", prefer=("all_extras",))
    site = ctx.run([python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"])
    tokens = ctx.tokens("pip-audit --vulnerability-service", {"$site": site.strip()})
    ctx.run(audit + tokens[1:])
    return "no known vulnerability in the all-extras environment"


BUNDLES = ("src/reward_lens/render/report/assets", "src/reward_lens/product/serve/assets")


def check_frontend(ctx: Context) -> str:
    npm, node = ctx.tool("npm"), ctx.tool("node")
    if ctx.git("status", "--porcelain", "--", *BUNDLES).strip():
        raise NotRun("the bundle folders have uncommitted changes the build would overwrite")
    for prefix in ("npm ci", "npm run typecheck", "npm run build:report", "npm run build:workbench",
                   "node check-audit.mjs"):  # fmt: skip
        tool = node if prefix.startswith("node") else npm
        ctx.run(tool + ctx.tokens(prefix)[1:], cwd=ctx.root / "frontend", path=tool_dirs(tool))
    ctx.state["frontend"] = True
    return "both frontends build, typecheck and pass the audit gate"


def check_bundles(ctx: Context) -> str:
    if not ctx.state.get("frontend"):
        raise NotRun("needs the frontend check to pass first in this run")
    ctx.run(ctx.tokens("git diff --exit-code --"))
    return "rebuilt bundles match the committed ones"


def check_docs(ctx: Context) -> str:
    mkdocs = ctx.tool("mkdocs", module="mkdocs", prefer=("docs",))
    python = ctx.pythons.get("docs") or (
        str(Path(mkdocs[0]).parent / "python") if len(mkdocs) == 1 else mkdocs[0]
    )
    if not Path(python).is_file():
        python = sys.executable
    ctx.run(mkdocs + ctx.tokens("mkdocs build --strict")[1:])
    ctx.run(ctx.tokens("python scripts/verify_release_docs.py", {"python": python}))
    return "strict docs build and local links pass"


def _package_python(ctx: Context, module: str) -> str:
    python = ctx.pythons.get("package", sys.executable)
    if not module_available(python, module):
        raise NotRun(f"{module} is not installed in {python}")
    return python


def _dist(ctx: Context) -> Path:
    dist = ctx.state.get("dist")
    if dist is None:
        raise NotRun("needs the archives of the package check, which did not pass in this run")
    return dist


def check_package(ctx: Context) -> str:
    python = _package_python(ctx, "build")
    twine = _package_python(ctx, "twine")
    dist = ctx.log_dir / "dist"
    shutil.rmtree(dist, ignore_errors=True)
    ctx.run(ctx.tokens("python -m build --sdist", {"python": python, "dist": str(dist)}))
    archives = sorted(str(p) for p in dist.iterdir())
    ctx.run([twine, "-m", "twine", "check", *archives])
    ctx.run([python, "scripts/verify_release_archives.py", dist])
    ctx.state["dist"] = dist
    return f"built and checked {len(archives)} archives in {dist}"


def check_sdist_rebuild(ctx: Context) -> str:
    dist, version = _dist(ctx), ctx.version()
    python = _package_python(ctx, "hatchling")
    scratch = ctx.scratch("sdist-rebuild")
    with tarfile.open(dist / f"reward_lens-{version}.tar.gz") as archive:
        try:
            archive.extractall(scratch, filter="data")
        except TypeError:
            archive.extractall(scratch)
    pybin = str(Path(python).parent)
    ctx.run([python, "-m", "build", "--wheel", "--no-isolation", "--outdir", scratch / "rebuilt",
             scratch / f"reward_lens-{version}"], env={"PATH": pybin})  # fmt: skip
    twine = _package_python(ctx, "twine")
    ctx.run([twine, "-m", "twine", "check", *sorted((scratch / "rebuilt").glob("*.whl"))])
    return "the sdist builds a wheel with no Node on PATH"


def check_install(ctx: Context) -> str:
    dist, version = _dist(ctx), ctx.version()
    python = ctx.pythons.get("package", sys.executable)
    wheel = dist / f"reward_lens-{version}-py3-none-any.whl"
    ctx.run([python, "scripts/verify_release_install.py", "--wheel", wheel,
             "--work-dir", ctx.log_dir / "clean-install"])  # fmt: skip
    return "the base wheel installs and runs outside the checkout"


def check_publisher_image(ctx: Context) -> str:
    dist, version = _dist(ctx), ctx.version()
    docker = ctx.tool("docker")
    env = ctx.workflows[PUBLISH]["validate"].env()
    tag, digest = env.get("PUBLISHER_IMAGE_TAG"), env.get("PUBLISHER_IMAGE_DIGEST")
    if not tag or not digest:
        raise Failed("workflow drift: publish.yml validate no longer pins the publisher image")
    ctx.run(docker + ["pull", tag])
    digests = ctx.run(docker + ["image", "inspect", "--format", "{{json .RepoDigests}}", tag])
    if digest not in json.loads(digests.strip().splitlines()[-1]):
        raise Failed("publisher commit-tag image digest changed")
    ctx.run(docker + ["run", "--rm", "--network", "none", "--read-only", "--mount",
                      f"type=bind,src={dist},dst=/artifacts,readonly", "--entrypoint", "python",
                      digest, "-m", "twine", "check",
                      f"/artifacts/reward_lens-{version}-py3-none-any.whl",
                      f"/artifacts/reward_lens-{version}.tar.gz"])  # fmt: skip
    return "twine check passes inside the pinned publisher image, network off"


def check_pypi_version(ctx: Context) -> str:
    step = ctx.workflows[PUBLISH]["validate"].step("Refuse an existing or ambiguous PyPI version")
    try:
        code = heredoc(step.run)
    except KeyError:
        raise Failed("workflow drift: the PyPI lookup heredoc of publish.yml is gone") from None
    ctx.run([sys.executable, "-"], stdin=code, label="python - <<'PY' (PyPI version lookup)")
    return f"reward-lens {ctx.version()} is not on PyPI yet"


def left(reason: str) -> Callable[[Context], str]:
    def check(ctx: Context) -> str:
        raise LeftToCI(reason)

    return check


TRL_JOBS = tuple(f"trl-{n}-conformance" for n in ("110", "113", "116", "117", "118"))


def build_registry(root: Path, workflows: dict[str, dict[str, Job]] | None = None) -> list[Check]:
    workflows = load_workflows(root) if workflows is None else workflows
    sq = ("source-quality",)
    checks = [
        Check(
            "diff-check",
            FAST,
            CI,
            sq,
            SOURCE_STEP,
            "git diff --check between --base and HEAD",
            check_diff,
            ("git diff --check",),
        ),
        Check(
            "source-closure",
            FAST,
            CI,
            sq,
            SOURCE_STEP,
            "the step's Python block: versions, symlinks, files over 10 MB",
            check_source_closure,
            ("python - <<'PY'",),
        ),
        Check(
            "uv-lock",
            FAST,
            CI,
            sq,
            SOURCE_STEP,
            "uv lock --check",
            check_uv_lock,
            ("uv lock --check",),
        ),
        Check(
            "ruff-check",
            FAST,
            CI,
            sq,
            SOURCE_STEP,
            "ruff check over CI's paths",
            check_ruff,
            ("ruff check ",),
        ),
        Check(
            "ruff-format",
            FAST,
            CI,
            sq,
            SOURCE_STEP,
            "ruff format --check over CI's paths",
            check_ruff_format,
            ("ruff format --check ",),
        ),
        Check(
            "compileall",
            FAST,
            CI,
            sq,
            SOURCE_STEP,
            "both compileall lines",
            check_compileall,
            ("python -m compileall -q -x", "python -m compileall -q scripts"),
        ),
        Check(
            "matrix-json",
            FAST,
            CI,
            sq,
            SOURCE_STEP,
            "the validation matrix parses",
            check_matrix_json,
            ("python -m json.tool",),
        ),
        Check(
            "secrets",
            FAST,
            CI,
            ("secrets",),
            "Scan every tracked file against an explicitly audited baseline",
            "detect-secrets against .secrets.baseline",
            check_secrets,
            ("python scripts/check_release_secrets.py",),
        ),
        Check(
            "set-version",
            FAST,
            PUBLISH,
            ("validate",),
            VERSIONS_STEP,
            "scripts/set_version.py --check: every version place and the keep list",
            check_set_version,
        ),
        Check(
            "publish-versions",
            FAST,
            PUBLISH,
            ("validate",),
            VERSIONS_STEP,
            "the step's Python block of version declarations",
            check_publish_versions,
            ("python - <<'PY'",),
        ),
        Check(
            "publish-ci-jobs",
            FAST,
            PUBLISH,
            ("validate",),
            IDENTITY_STEP,
            "scripts/verify_publish_ci.py expects exactly ci.yml's jobs",
            check_publish_jobs,
            ("python scripts/verify_publish_ci.py",),
        ),
        Check(
            "release-gate",
            FAST,
            CI,
            ("release-ready",),
            "",
            "release-ready waits for every other job",
            check_release_gate,
        ),
        Check(
            "bubblewrap",
            FAST,
            CI,
            ("cpu-dev", "cpu-all-extras"),
            "Prove Linux L3 bubblewrap tier is available",
            "bwrap can create a sandbox",
            check_bubblewrap,
            ("bwrap --unshare-all",),
        ),
        Check(
            "claims",
            FAST,
            CI,
            ("cpu-dev",),
            "Check documentation claims against evidence ratchet",
            "documentation claims against the evidence ratchet (--python dev)",
            check_claims,
            (".venv/bin/reward-lens-commons claims",),
        ),
        Check(
            "inventory",
            FAST,
            CI,
            ("cpu-dev",),
            DEV_SUITES_STEP,
            "tests/packaging/test_dev_group_closure.py (--python dev)",
            check_inventory,
        ),
        Check(
            "release-identity",
            FAST,
            CI,
            ("cpu-dev",),
            DEV_SUITES_STEP,
            "tests/packaging/test_release_identity.py (--python dev)",
            check_release_identity,
        ),
        Check(
            "history",
            FAST,
            None,
            (),
            "",
            "base..HEAD: ancestry, no merge, one identity, no trailer, not the default branch",
            check_history,
        ),
        Check(
            "privacy",
            FAST,
            None,
            (),
            "",
            "added lines and tracked names: home paths, addresses, compiled files, size",
            check_privacy,
        ),
        Check(
            "pypi-version",
            FAST,
            PUBLISH,
            ("validate",),
            "Refuse an existing or ambiguous PyPI version",
            "the release version is not on PyPI yet",
            check_pypi_version,
            ("python - <<'PY'",),
            network=True,
        ),
        Check(
            "public-inputs",
            SLOW,
            CI,
            ("public-inputs",),
            "Derive regression inputs from pinned public data",
            "derive and seal the public regression inputs (--python dev)",
            check_public_inputs,
            (
                'python "$builder" fetch-e1',
                'python "$builder" build-campaign',
                "python scripts/verify_public_inputs.py --seal validated-inputs",
            ),
            network=True,
        ),
    ]
    for profile in matrix_profiles(root, workflows):
        checks.append(
            Check(f"matrix-{profile.name.replace('_', '-')}", SLOW, CI,
                  (profile.job.id,) if profile.job else (),
                  profile.step.name if profile.step else "",
                  f"run_release_matrix.py {profile.name} --keep-going (--python {profile.name})",
                  make_matrix_check(profile))
        )  # fmt: skip
    checks += [
        Check("pip-audit", SLOW, CI, ("cpu-all-extras",), "Audit installed Python dependency set",
              "pip-audit over the all-extras environment (--python all_extras)", check_pip_audit,
              ("pip-audit --vulnerability-service",), network=True),
        Check("frontend", SLOW, CI, ("frontend",),
              "Build, typecheck, test both frontends, and audit npm dependencies",
              "npm ci, typecheck, both builds, the audit gate", check_frontend,
              ("npm ci", "npm run typecheck", "npm run build:report", "npm run build:workbench",
               "node check-audit.mjs"), network=True),
        Check("frontend-bundles", SLOW, CI, ("frontend",),
              "Rebuilt bundles match reviewed source artifacts",
              "rebuilt bundles equal the committed ones", check_bundles,
              ("git diff --exit-code --",)),
        Check("docs", SLOW, CI, ("docs",), "Strict documentation build and local link checks",
              "mkdocs build --strict and the link check", check_docs,
              ("mkdocs build --strict", "python scripts/verify_release_docs.py")),
        Check("package", SLOW, CI, ("package",), "Build and inspect canonical distributions",
              "wheel and sdist, twine check, verify_release_archives.py", check_package,
              ("python -m build --sdist", "python -m twine check",
               "python scripts/verify_release_archives.py"), network=True),
        Check("sdist-rebuild", SLOW, CI, ("package",),
              "Build a wheel from the sdist with no Node on PATH",
              "the sdist builds a wheel with no Node", check_sdist_rebuild,
              ("PATH=\"$pybin\" python -m build --wheel --no-isolation",)),
        Check("install", SLOW, CI, ("package",), "Verify clean base wheel outside all checkouts",
              "verify_release_install.py on the built wheel", check_install,
              ("python scripts/verify_release_install.py --wheel",), network=True),
        Check("publisher-image", SLOW, PUBLISH, ("validate",), IMAGE_STEP,
              "twine check inside the pinned publisher image, network off", check_publisher_image,
              ("docker pull", "docker run --rm --network none --read-only"), network=True),
    ]  # fmt: skip
    checks += [
        Check("ci-artifact-binding", CI_ONLY, CI, ("package",),
              "Bind archive bytes to source and this CI run", "manifest of the archives",
              left("the manifest binds the archives to the repository, commit and run id of a CI "
                   "run, which exist only on the runner")),
        Check("ci-release-freeze", CI_ONLY, CI, ("release-ready",),
              "Freeze only the exact package-validated bytes", "freeze the validated archives",
              left("it takes the package job's archives from the same CI run; that handover "
                   "between jobs exists only inside a run on main")),
        Check("ci-sandbox-setup", CI_ONLY, CI, ("cpu-dev", "cpu-all-extras"),
              "Prove Linux L3 bubblewrap tier is available", "install bubblewrap with sudo",
              left("it installs packages and an AppArmor profile with sudo on a throwaway runner; "
                   "the bubblewrap check only probes bwrap")),
        Check("ci-fresh-install", CI_ONLY, CI, ("cpu-dev", "cpu-all-extras", *TRL_JOBS), "",
              "a fresh resolution per Python version",
              left("each test job resolves and installs a fresh environment per Python version on "
                   "a clean runner; the matrix checks use the interpreters given with --python and "
                   "run uv pip check on them")),
        Check("ci-run-identity", CI_ONLY, PUBLISH, ("validate",), IDENTITY_STEP,
              "two all-green CI runs on main",
              left("it reads two CI runs on main from the GitHub API; the publish-ci-jobs check "
                   "covers the job list it expects")),
        Check("ci-release-ancestry", CI_ONLY, PUBLISH, ("validate",), VERSIONS_STEP,
              "release commit on main and the exact tag",
              left("it needs the release commit on main and the tag on GitHub; the publish-versions "
                   "check runs the version half")),
        Check("ci-release-artifact", CI_ONLY, PUBLISH, ("validate",),
              "Verify artifact byte hashes and source binding", "the frozen release artifact",
              left("it downloads the frozen archives of a CI run on main and checks their hashes")),
        Check("ci-oidc-token", CI_ONLY, PUBLISH, ("preflight",),
              "Mint and discard a short-lived PyPI token, with no upload", "PyPI OIDC exchange",
              left("trusted publishing's OIDC token exchange works only inside GitHub Actions")),
        Check("ci-upload", CI_ONLY, PUBLISH, ("upload",),
              "Publish only those two checked bytes through Trusted Publishing",
              "trusted publishing with attestations",
              left("the upload and its attestations go through trusted publishing only; the "
                   "preflight never uploads")),
    ]  # fmt: skip
    return checks


# ---------------------------------------------------------------------------------------------
# Running the registry and reporting.


@dataclasses.dataclass
class Row:
    check: Check
    result: str
    detail: str
    seconds: float
    log: str | None = None


def run_checks(ctx: Context, checks: list[Check], skipped: dict[str, str]) -> list[Row]:
    rows = []
    active = [c for c in checks if c.name not in skipped]
    for check in checks:
        if check.name in skipped:
            rows.append(Row(check, NOT_RUN, skipped[check.name], 0.0))
            continue
        ctx.current = check.name
        position = active.index(check) + 1
        print(f"[{position}/{len(active)}] {check.name}", file=sys.stderr, flush=True)
        start = time.monotonic()
        try:
            ctx.lines = resolve_mirrors(ctx.workflows, check)
            if check.network and not ctx.network:
                raise NotRun("needs --network")
            result, detail = PASS, check.func(ctx)
        except NotRun as reason:
            result, detail = NOT_RUN, str(reason)
        except LeftToCI as reason:
            result, detail = LEFT, str(reason)
        except Failed as reason:
            result, detail = FAIL, str(reason)
        except Exception as error:  # a broken check must not stop the others
            result, detail = FAIL, f"internal error: {type(error).__name__}: {error}"
        log = ctx.log_dir / f"{check.name}.log"
        rows.append(
            Row(
                check, result, detail, time.monotonic() - start, str(log) if log.is_file() else None
            )
        )
    return rows


def render_table(rows: list[Row], log_dir: Path) -> str:
    width = max([len("check")] + [len(r.check.name) for r in rows])
    lines = [f"{'check':<{width}}  {'result':<10}  {'seconds':>7}  detail"]
    for row in rows:
        detail = " ".join(row.detail.split())
        if len(detail) > 160:
            detail = detail[:157] + "..."
        lines.append(f"{row.check.name:<{width}}  {row.result:<10}  {row.seconds:>7.1f}  {detail}")
    counts = {r: sum(1 for row in rows if row.result == r) for r in (PASS, FAIL, NOT_RUN, LEFT)}
    lines.append("")
    lines.append(
        f"{counts[PASS]} passed, {counts[FAIL]} failed, {counts[NOT_RUN]} not run, "
        f"{counts[LEFT]} left to CI. Full output: {log_dir}"
    )
    return "\n".join(lines)


def describe(check: Check, workflows: dict[str, dict[str, Job]]) -> dict:
    try:
        lines = list(resolve_mirrors(workflows, check).values())
    except Failed as error:
        lines = [str(error)]
    return {
        "name": check.name,
        "kind": check.kind,
        "workflow": check.workflow,
        "jobs": list(check.jobs),
        "step": check.step or None,
        "summary": check.summary,
        "network": check.network,
        "runs": lines,
    }


def render_list(checks: list[Check], workflows: dict[str, dict[str, Job]], fmt: str) -> str:
    if fmt == "json":
        return json.dumps({"checks": [describe(c, workflows) for c in checks]}, indent=2)
    out = []
    for kind, title in ((FAST, "Fast checks"), (SLOW, "Slow checks"), (CI_ONLY, "Left to CI")):
        out.append(f"{title}:")
        for check in (c for c in checks if c.kind == kind):
            flag = " [needs --network]" if check.network else ""
            out.append(f"  {check.name}{flag}: {check.summary}")
            out.append(f"      mirrors {check.where()}")
            if kind == CI_ONLY:
                try:
                    check.func(None)  # type: ignore[arg-type]
                except LeftToCI as reason:
                    out.append(f"      reason: {reason}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def parse_args(argv: list[str] | None, names: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="release_preflight.py",
        description="Run the CI and publish workflow checks that can run on this machine.",
    )
    parser.add_argument(
        "--base",
        default="origin/main",
        help="the commit the release branch starts from (default origin/main)",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="NAME",
        help="run only this check (repeatable); a slow check named here runs",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        metavar="NAME",
        help="do not run this check (repeatable)",
    )
    parser.add_argument("--list", action="store_true", help="print every check and exit")
    parser.add_argument("--all", action="store_true", help="run the slow checks too")
    parser.add_argument(
        "--python",
        action="append",
        default=[],
        metavar="PROFILE=PATH",
        help="the interpreter for a profile: a matrix profile such as dev or "
        "all_extras, or docs, or package (repeatable)",
    )
    parser.add_argument(
        "--network", action="store_true", help="allow checks that download or query an index"
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument(
        "--log-dir", type=Path, help="where full output goes (default a new folder in the temp dir)"
    )
    parser.add_argument(
        "--private",
        type=Path,
        metavar="FILE",
        help="one regular expression per line that must not appear; matches are "
        "reported by count and file only",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        metavar="DIR",
        help="a folder of validated public inputs for the test profiles",
    )
    parser.add_argument(
        "--model-home",
        type=Path,
        metavar="DIR",
        help="an HF_HOME holding the pinned validation models",
    )
    args = parser.parse_args(argv)  # fmt: skip
    unknown = sorted(set(args.only + args.skip) - set(names))
    if unknown:
        parser.error(f"no such check: {', '.join(unknown)} (see --list)")
    pythons = {}
    for item in args.python:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            parser.error(f"--python takes PROFILE=PATH, not {item!r}")
        path = Path(value).expanduser()
        if not path.is_file():
            parser.error(f"--python {key}: no interpreter at {value}")
        pythons[key] = str(path.absolute())
    args.pythons = pythons
    if args.private is not None and not args.private.is_file():
        parser.error(f"--private: no file at {args.private}")
    return args


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    root = (root or ROOT).resolve()
    workflows = load_workflows(root)
    checks = build_registry(root, workflows)
    args = parse_args(argv, [c.name for c in checks])
    if args.list:
        print(render_list(checks, workflows, args.format), end="")
        return 0
    skipped: dict[str, str] = {}
    for check in checks:
        if args.only and check.name not in args.only:
            skipped[check.name] = "not selected with --only"
        elif check.name in args.skip:
            skipped[check.name] = "skipped with --skip"
        elif check.kind == SLOW and not args.all and not args.only:
            skipped[check.name] = "slow check: use --all or --only " + check.name
    log_dir = args.log_dir or Path(tempfile.mkdtemp(prefix="reward-lens-preflight-"))
    log_dir = log_dir.absolute()
    log_dir.mkdir(parents=True, exist_ok=True)
    ctx = Context(
        root=root,
        base=args.base,
        log_dir=log_dir,
        pythons=args.pythons,
        network=args.network,
        private=args.private,
        inputs=args.inputs,
        model_home=args.model_home,
        workflows=workflows,
    )
    rows = run_checks(ctx, checks, skipped)
    failed = any(row.result == FAIL for row in rows)
    code = 1 if failed else 0
    if args.format == "json":
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True).stdout.strip()  # fmt: skip
        report = {
            "head": head or None,
            "base": args.base,
            "log_dir": str(log_dir),
            "exit_code": code,
            "checks": [
                {**describe(row.check, workflows), "result": row.result, "detail": row.detail,
                 "seconds": round(row.seconds, 2), "log": row.log}
                for row in rows
            ],
        }  # fmt: skip
        print(json.dumps(report, indent=2))
    else:
        print(render_table(rows, log_dir))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
