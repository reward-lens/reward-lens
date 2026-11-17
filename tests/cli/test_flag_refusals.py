"""Flags a command carries but does not act on are refused by name, before any work.

`--dry-run` on compare and improve used to run everything and write files, and compare took
`--seeker`, `--only`, `--resume`, `--continue` and `--max-budget-usd` and ignored them.
"""

from __future__ import annotations

import os

import click
import pytest

_REFUSED = [
    ("compare", ("-n",), "--dry-run"),
    ("compare", ("--dry-run",), "--dry-run"),
    ("compare", ("--seeker", "api"), "--seeker"),
    ("compare", ("--only", "relations"), "--only"),
    ("compare", ("--resume", "r1"), "--resume"),
    ("compare", ("--continue",), "--continue"),
    ("compare", ("--max-budget-usd", "1"), "--max-budget-usd"),
    ("improve", ("-n",), "--dry-run"),
    ("improve", ("--seeker", "api"), "--seeker"),
    ("improve", ("--only", "relations"), "--only"),
    ("improve", ("--continue",), "--continue"),
    ("trace", ("--seeker", "api"), "--seeker"),
    ("trace", ("--only", "relations"), "--only"),
    ("trace", ("--resume", "r1"), "--resume"),
    ("trace", ("--continue",), "--continue"),
]


@pytest.mark.parametrize(("command", "flag_argv", "flag"), _REFUSED)
def test_an_ignored_measuring_flag_is_a_usage_error(invoke, command, flag_argv, flag):
    argv = ("v1", "v2", "--bank", "bank.jsonl") if command == "compare" else (".",)
    run = invoke(command, *argv, *flag_argv)
    assert run.exit_code == 4, run.stderr
    assert "RL0001" in run.stderr
    assert f"does not take {flag}" in run.stderr
    assert "defect in reward-lens" not in run.stderr


def test_compare_dry_run_exits_4_and_creates_nothing(cli, tmp_path):
    project = tmp_path / "here"
    project.mkdir()
    bank = project / "bank.jsonl"
    bank.write_text('{"task": "t", "response": "r", "scores": {"v1": 1.0, "v2": 0.0}}\n')
    before = sorted(os.listdir(project))
    run = cli("compare", "v1", "v2", "--bank", str(bank), "-n", cwd=project)
    assert run.exit_code == 4, run.stderr
    assert sorted(os.listdir(project)) == before


def _commands(group: click.Group, ctx: click.Context, path: tuple[str, ...]):
    for name in group.list_commands(ctx):
        command = group.get_command(ctx, name)
        child = click.Context(command, parent=ctx, info_name=name)
        if isinstance(command, click.Group):
            yield from _commands(command, child, (*path, name))
        else:
            yield (*path, name), command


def test_every_option_in_the_command_tree_has_help():
    from reward_lens.cli.main import cli as root

    root_ctx = click.Context(root, info_name="reward-lens")
    missing = [
        f"{' '.join(path)} {option.opts[0]}"
        for path, command in _commands(root, root_ctx, ("reward-lens",))
        for option in command.params
        if isinstance(option, click.Option)
        and not option.hidden
        and not (option.help or "").strip()
    ]
    assert missing == []


def test_compare_help_says_what_baseline_and_candidate_are(cli):
    help_text = " ".join(cli("compare", "--help").stdout.split())
    assert "BASELINE and CANDIDATE are the version names keyed in the bank's scores" in help_text
    assert "restrict the run to these instruments" not in help_text
