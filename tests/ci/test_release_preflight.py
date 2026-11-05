"""The release preflight covers every workflow job and keeps going past a failing check."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "release_preflight.py"
SPEC = importlib.util.spec_from_file_location("release_preflight_under_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
preflight = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = preflight
SPEC.loader.exec_module(preflight)

WORKFLOWS = preflight.load_workflows(ROOT)
REGISTRY = preflight.build_registry(ROOT, WORKFLOWS)


def _workflow_job_ids(name: str) -> list[str]:
    """Job ids read straight from the file, independently of the preflight's own reader."""
    text = (ROOT / name).read_text(encoding="utf-8")
    body = text.split("\njobs:\n", 1)[1]
    return re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", body, flags=re.M)


@pytest.mark.parametrize("workflow", [preflight.CI, preflight.PUBLISH])
def test_every_workflow_job_has_a_check_or_a_left_to_ci_entry(workflow: str) -> None:
    jobs = _workflow_job_ids(workflow)
    text = (ROOT / workflow).read_text(encoding="utf-8")
    assert jobs and len(jobs) == text.count("runs-on:")
    assert list(WORKFLOWS[workflow]) == jobs
    named = {job for check in REGISTRY if check.workflow == workflow for job in check.jobs}
    missing = [job for job in jobs if job not in named]
    assert not missing, f"add a preflight check or a left-to-CI entry for: {missing}"


def test_every_check_names_a_real_job_step_and_line() -> None:
    names = [check.name for check in REGISTRY]
    assert len(names) == len(set(names))
    for check in REGISTRY:
        assert check.kind in (preflight.FAST, preflight.SLOW, preflight.CI_ONLY), check.name
        if check.workflow is None:
            assert check.name in ("history", "privacy")
            continue
        assert check.jobs, check.name
        lines = preflight.resolve_mirrors(WORKFLOWS, check)
        assert set(lines) == set(check.mirrors), check.name


def test_left_to_ci_entries_give_a_reason() -> None:
    entries = [check for check in REGISTRY if check.kind == preflight.CI_ONLY]
    assert {job for check in entries for job in check.jobs} >= {"release-ready", "upload"}
    for check in entries:
        with pytest.raises(preflight.LeftToCI) as reason:
            check.func(None)
        assert len(str(reason.value)) > 30, check.name


def test_every_matrix_profile_has_a_check_with_its_ci_job() -> None:
    profiles = json.loads((ROOT / preflight.MATRIX).read_text(encoding="utf-8"))["profiles"]
    by_name = {check.name: check for check in REGISTRY}
    for profile in profiles:
        check = by_name[f"matrix-{profile.replace('_', '-')}"]
        assert check.kind == preflight.SLOW and len(check.jobs) == 1, profile


def _plain_env() -> dict[str, str]:
    keep = ("PATH", "HOME", "LANG", "SYSTEMROOT", "TMPDIR")
    return {key: os.environ[key] for key in keep if key in os.environ}


def test_list_runs_on_a_plain_checkout(tmp_path: Path) -> None:
    text = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--list"],
        cwd=tmp_path, env=_plain_env(), capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    for check in REGISTRY:
        assert f"  {check.name}" in text
    listed = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--list", "--format", "json"],
        cwd=tmp_path, env=_plain_env(), capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    data = json.loads(listed)
    assert [entry["name"] for entry in data["checks"]] == [check.name for check in REGISTRY]


# --- stubbed commands ------------------------------------------------------------------------


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch):
    """Replace the runner: record each command, fail the ones a test names, find every tool."""
    state = {"calls": [], "fail": [], "missing": set()}

    def fake_run(argv, *, cwd, env=None, log=None, stdin=None, timeout=None):
        state["calls"].append((list(argv), dict(env or {})))
        joined = " ".join(argv)
        for needle in state["fail"]:
            if needle in joined:
                return preflight.Completed(1, "line one\nFound 1 error.\n\n")
        return preflight.Completed(0, "ok\n")

    def fake_find(ctx, name, module=None, prefer=()):
        return None if name in state["missing"] else [f"/stub/bin/{name}"]

    monkeypatch.setattr(preflight, "run_command", fake_run)
    monkeypatch.setattr(preflight, "find_tool", fake_find)
    return state


def _run_json(capsys, *argv: str, root: Path = ROOT) -> tuple[int, dict]:
    code = preflight.main([*argv, "--format", "json"], root=root)
    return code, json.loads(capsys.readouterr().out)


def _rows(report: dict) -> dict[str, dict]:
    return {entry["name"]: entry for entry in report["checks"]}


def test_a_failing_check_does_not_stop_the_later_ones(stub, capsys, tmp_path: Path) -> None:
    stub["fail"].append("ruff check")
    args = ["--only", "ruff-check", "--only", "ruff-format", "--only", "compileall"]
    code, report = _run_json(capsys, *args, "--log-dir", str(tmp_path / "log"))
    rows = _rows(report)
    assert code == 1 and report["exit_code"] == 1
    assert rows["ruff-check"]["result"] == "fail"
    assert "`ruff check src/" in rows["ruff-check"]["detail"]
    assert rows["ruff-check"]["detail"].endswith("exited 1: Found 1 error.")
    assert rows["ruff-format"]["result"] == "pass"
    assert rows["compileall"]["result"] == "pass"
    assert len(report["checks"]) == len(REGISTRY)
    assert {row["result"] for name, row in rows.items() if name not in args} <= {
        "not run",
        "left to CI",
    }


def test_text_table_names_the_failing_command(stub, capsys, tmp_path: Path) -> None:
    stub["fail"].append("set_version.py")
    code = preflight.main(["--only", "set-version", "--log-dir", str(tmp_path)])
    table = capsys.readouterr().out
    assert code == 1
    line = next(row for row in table.splitlines() if row.startswith("set-version "))
    assert " fail " in line and "set_version.py --check" in line and "Found 1 error." in line
    assert f"Full output: {tmp_path}" in table


def test_a_missing_tool_is_not_run(stub, capsys, tmp_path: Path) -> None:
    stub["missing"].add("detect-secrets-hook")
    code, report = _run_json(capsys, "--only", "secrets", "--log-dir", str(tmp_path))
    row = _rows(report)["secrets"]
    assert code == 0
    assert (row["result"], row["detail"]) == ("not run", "detect-secrets-hook is not installed")


def test_a_network_check_needs_the_network_flag(stub, capsys, tmp_path: Path) -> None:
    code, report = _run_json(capsys, "--only", "pypi-version", "--log-dir", str(tmp_path))
    row = _rows(report)["pypi-version"]
    assert code == 0 and (row["result"], row["detail"]) == ("not run", "needs --network")
    assert stub["calls"] == []


def test_slow_checks_wait_for_all_or_only(stub, capsys, tmp_path: Path) -> None:
    code, report = _run_json(capsys, "--only", "matrix-json", "--log-dir", str(tmp_path))
    rows = _rows(report)
    assert rows["matrix-json"]["result"] == "pass"
    assert rows["matrix-dev"]["detail"] == "not selected with --only"
    _, report = _run_json(capsys, "--skip", "history", "--skip", "privacy", "--log-dir",
                          str(tmp_path))  # fmt: skip
    assert _rows(report)["matrix-dev"]["detail"].startswith("slow check: use --all")


def test_a_profile_without_an_interpreter_is_not_run(stub, capsys, tmp_path: Path) -> None:
    _, report = _run_json(capsys, "--only", "matrix-trl-110", "--log-dir", str(tmp_path))
    row = _rows(report)["matrix-trl-110"]
    assert row["result"] == "not run" and "--python trl_110=PATH" in row["detail"]


def test_a_profile_runs_with_its_ci_job_environment(stub, capsys, tmp_path: Path) -> None:
    models = tmp_path / "models"
    args = ["--only", "matrix-trl-116", "--python", f"trl_116={sys.executable}"]
    code, report = _run_json(
        capsys, *args, "--model-home", str(models), "--log-dir", str(tmp_path / "log")
    )
    assert code == 0, report
    argv, env = next(c for c in stub["calls"] if "scripts/run_release_matrix.py" in c[0])
    assert argv[1:4] == ["scripts/run_release_matrix.py", "trl_116", "--keep-going"]
    assert env["HF_HOME"] == str(models) and env["HF_HUB_CACHE"] == str(models / "hub")
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "REWARD_LENS_REQUIRE_REAL_SUBJECTS"):
        assert env[name] == "1"
    assert "HF_TOKEN" not in env and "PYTHONPATH" not in env


# --- history and privacy on a small repository -----------------------------------------------

ADA = ("Ada Example", "ada@example.com")


def _git(repo: Path, *args: str, who: tuple[str, str] = ADA, committer=None) -> str:
    committer = committer or who
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": who[0],
        "GIT_AUTHOR_EMAIL": who[1],
        "GIT_COMMITTER_NAME": committer[0],
        "GIT_COMMITTER_EMAIL": committer[1],
    }
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str, **identity) -> str:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", "--", *files)
    _git(repo, "commit", "-q", "-m", message, **identity)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    empty = tmp_path / "gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "trunk")
    base = _commit(path, {"README.md": "write to the maintainers\n"}, "Start")
    _git(path, "checkout", "-q", "-b", "feature")
    return path, base


def _outcome(func, repo: Path, base: str, **options) -> tuple[str, str]:
    ctx = preflight.Context(root=repo, base=base, log_dir=repo.parent / "log", **options)
    ctx.current = func.__name__
    try:
        return "pass", func(ctx)
    except preflight.Failed as error:
        return "fail", str(error)


def test_clean_history_passes(repo) -> None:
    path, base = repo
    _commit(path, {"a.txt": "one\n"}, "Add a")
    _commit(path, {"b.txt": "two\n"}, "Add b\n\nThe index is regenerated with the new list.")
    assert _outcome(preflight.check_history, path, base)[0] == "pass"


def test_a_merge_commit_fails(repo) -> None:
    path, base = repo
    _git(path, "checkout", "-q", "-b", "side", base)
    _commit(path, {"side.txt": "side\n"}, "Side work")
    _git(path, "checkout", "-q", "feature")
    _commit(path, {"a.txt": "one\n"}, "Add a")
    _git(path, "merge", "-q", "--no-ff", "-m", "Join side", "side")
    result, detail = _outcome(preflight.check_history, path, base)
    assert result == "fail" and "merge commit" in detail


def test_a_second_identity_fails(repo) -> None:
    path, base = repo
    _commit(path, {"a.txt": "one\n"}, "Add a")
    _commit(path, {"b.txt": "two\n"}, "Add b", committer=("Bob Example", "bob@example.com"))
    result, detail = _outcome(preflight.check_history, path, base)
    assert result == "fail" and "2 identities" in detail
    assert "b***@example.com" in detail
    assert "bob@example.com" not in detail and "ada@example.com" not in detail
    log = "".join(p.read_text() for p in (path.parent / "log").rglob("*") if p.is_file())
    assert "bob@example.com" not in log and "ada@example.com" not in log


@pytest.mark.parametrize(
    "trailer",
    [
        "Co-Authored-By: Some One <one@example.com>",
        "Signed-off-by: Ada Example <ada@example.com>",
        "Generated with a tool",
        "Tool-Session: https://chat.example.com/session_abc123",
    ],
)
def test_a_trailer_fails(repo, trailer: str) -> None:
    path, base = repo
    _commit(path, {"a.txt": "one\n"}, f"Add a\n\nBody text.\n\n{trailer}")
    result, detail = _outcome(preflight.check_history, path, base)
    assert result == "fail" and "carries" in detail


def test_the_default_branch_and_a_foreign_base_fail(repo) -> None:
    path, base = repo
    _git(path, "checkout", "-q", "-b", "main")
    _commit(path, {"a.txt": "one\n"}, "Add a")
    result, detail = _outcome(preflight.check_history, path, base)
    assert result == "fail" and "default branch" in detail
    _git(path, "checkout", "-q", "--orphan", "other")
    foreign = _commit(path, {"c.txt": "three\n"}, "Elsewhere")
    _git(path, "checkout", "-q", "feature")
    result, detail = _outcome(preflight.check_history, path, foreign)
    assert result == "fail" and "not an ancestor" in detail


def _home(user: str) -> str:
    return "/".join(["", "home", user, "project", "run.log"])


def test_a_home_path_in_an_added_line_fails(repo) -> None:
    path, base = repo
    _commit(path, {"notes.md": f"log at {_home('alice')}\n"}, "Add notes")
    result, detail = _outcome(preflight.check_privacy, path, base)
    assert result == "fail" and "home path" in detail and "notes.md:1" in detail
    assert "alice" not in detail


def test_a_placeholder_home_path_passes(repo) -> None:
    path, base = repo
    _commit(path, {"notes.md": f"for example {_home('user')}\n"}, "Add notes")
    assert _outcome(preflight.check_privacy, path, base)[0] == "pass"


def test_only_known_or_noreply_addresses_pass(repo) -> None:
    path, base = repo
    known = "maintainers" + "@" + "lists" + ".dev"
    base = _commit(path, {"README.md": f"write to {known}\n"}, "Name the list")
    quiet = "12345+ada" + "@" + "users.noreply" + ".github.com"
    _commit(path, {"a.md": f"{known} and {quiet}\n"}, "Add a")
    assert _outcome(preflight.check_privacy, path, base)[0] == "pass"
    _commit(path, {"b.md": "carol" + "@" + "corp" + ".io\n"}, "Add b")
    result, detail = _outcome(preflight.check_privacy, path, base)
    assert result == "fail" and "e-mail address" in detail and "b.md:1" in detail


def test_compiled_and_oversized_files_fail(repo, monkeypatch: pytest.MonkeyPatch) -> None:
    path, base = repo
    monkeypatch.setattr(preflight, "SIZE_LIMIT", 100)
    _commit(path, {"pkg/__pycache__/m.cpython-311.pyc": "x", "big.txt": "y" * 200}, "Add junk")
    result, detail = _outcome(preflight.check_privacy, path, base)
    assert result == "fail" and "file in 2 places" in detail


def test_a_private_pattern_is_reported_without_its_text(repo, tmp_path: Path) -> None:
    path, base = repo
    patterns = tmp_path / "private.txt"
    patterns.write_text("# one expression per line\nblue-falcon-[0-9]+\n")
    _commit(path, {"plan.md": "ship blue-falcon-7 then blue-falcon-8\n"}, "Add plan")
    result, detail = _outcome(preflight.check_privacy, path, base, private=patterns)
    assert result == "fail" and "matched 2 times in 1 files: plan.md" in detail
    log = (path.parent / "log" / "check_privacy.log").read_text()
    assert "falcon" not in detail and "falcon" not in log


def test_the_command_line_runs_history_on_another_repository(repo, capsys) -> None:
    path, base = repo
    _commit(path, {"a.txt": "one\n"}, "Add a", committer=("Bob Example", "bob@example.com"))
    code, report = _run_json(
        capsys, "--only", "history", "--base", base, "--log-dir", str(path.parent / "l"), root=path
    )
    assert code == 1 and _rows(report)["history"]["result"] == "fail"
