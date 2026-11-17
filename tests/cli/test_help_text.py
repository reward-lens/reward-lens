"""Every help page is written in product words, and every verb's examples run as printed.

The examples sit in each verb's epilog under "Examples:" and use the shipped examples only, so
the run test below can execute them in order in one empty folder with the installed console
script, exactly as a reader would paste them.
"""

from __future__ import annotations

import shlex

import click
import pytest

#: Internal names and jargon that no help page may carry.
BANNED = (
    "auditcorpus",
    "canonical",
    "closed json",
    "closed prospective",
    "assay json",
    "assay_json",
    "sealed",
    "payload",
    "continue or remove",
    "pay for",
    "pays for",
)

#: The verbs whose help carries examples, in the order their examples run.
VERBS_WITH_EXAMPLES = ("init", "audit", "trace", "compare", "improve", "forecast", "export")

#: The exit code each example ends with. Under the stock policy the Countdown audit is rejected
#: (exit 1) by the example's own failing outcome check, which is what the example is for.
EXPECTED_EXIT = {
    "init": 0,
    "audit": 1,
    "trace": 0,
    "compare": 0,
    "improve": 0,
    "forecast": 0,
    "export": 0,
}


def _pages() -> dict[str, str]:
    from reward_lens.cli.main import cli as root

    pages: dict[str, str] = {}

    def walk(command: click.Command, ctx: click.Context, path: tuple[str, ...]) -> None:
        pages[" ".join(path)] = command.get_help(ctx)
        if isinstance(command, click.Group):
            for name in command.list_commands(ctx):
                child = command.get_command(ctx, name)
                if child is None or child.hidden:
                    continue
                walk(child, click.Context(child, parent=ctx, info_name=name), (*path, name))

    walk(root, click.Context(root, info_name="reward-lens"), ("reward-lens",))
    return pages


def _examples(help_text: str) -> list[str]:
    lines = [line.strip() for line in help_text.splitlines()]
    if "Examples:" not in lines:
        return []
    found = []
    for line in lines[lines.index("Examples:") + 1 :]:
        if not line:
            break
        found.append(line)
    return found


def test_no_help_page_carries_an_internal_word():
    hits = [
        f"{path}: {word}"
        for path, text in _pages().items()
        for word in BANNED
        if word in " ".join(text.split()).lower()
    ]
    assert hits == []


def test_the_sandbox_options_list_their_tiers():
    from reward_lens.cli.verbs._shared import SANDBOX_TIERS
    from reward_lens.execution.macos import MACOS_TIERS
    from reward_lens.execution.probe import LINUX_TIERS
    from reward_lens.execution.windows import WINDOWS_TIERS

    assert set(SANDBOX_TIERS) == {*LINUX_TIERS, *MACOS_TIERS, *WINDOWS_TIERS}
    page = _pages()["reward-lens audit"]
    assert "--sandbox [auto|T0|L0|L1|L2|L3|M0|M1|W0|W1]" in page
    assert "--require-tier [T0|L0|L1|L2|L3|M0|M1|W0|W1]" in page


def test_the_runs_help_promises_only_what_runs_does():
    pages = _pages()
    for path in ("reward-lens", "reward-lens runs"):
        assert "list, show or remove the runs" in pages[path].lower()
        assert "continue or remove" not in pages[path].lower()


@pytest.mark.parametrize("verb", VERBS_WITH_EXAMPLES)
def test_each_verb_shows_examples_of_itself(verb):
    examples = _examples(_pages()[f"reward-lens {verb}"])
    assert examples, f"reward-lens {verb} --help shows no examples"
    assert all(example.startswith("reward-lens ") for example in examples)
    assert any(shlex.split(example)[1] == verb for example in examples)


def test_every_example_runs_on_the_shipped_examples(cli, tmp_path):
    pages = _pages()
    ordered: list[str] = []
    for verb in VERBS_WITH_EXAMPLES:
        for example in _examples(pages[f"reward-lens {verb}"]):
            if example not in ordered:
                ordered.append(example)
    for example in ordered:
        argv = shlex.split(example)[1:]
        run = cli(*argv, cwd=tmp_path)
        assert run.exit_code == EXPECTED_EXIT[argv[0]], f"{example}\n{run.stderr}"
        assert "defect in reward-lens" not in run.stderr, example
