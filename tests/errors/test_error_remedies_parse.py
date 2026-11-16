"""Every command an error remedy tells the user to run parses under the real command tree.

A remedy that names a flag the command does not have, a positional it does not take, or a
command group without its subcommand sends the user from one error straight into another.
Placeholders such as `<the run>` or `{run_id}` stand for a value the user fills in, so each is
replaced by a token every argument accepts before the line is parsed.
"""

from __future__ import annotations

import re
import shlex

import click
import pytest

from reward_lens.cli.main import cli as root
from reward_lens.errors import catalogue

_PLACEHOLDER = re.compile(r"<[^>]*>|\{[^}]*\}")
_FILLED = "1"
#: Where a command written after "run: " ends and the sentence around it resumes.
_END = re.compile(r";|\. |, |\)| with | again| and | to |\.$")


def _commands(text: str) -> list[str]:
    """Each `reward-lens ...` command the text tells the reader to run, placeholders filled."""
    filled = _PLACEHOLDER.sub(_FILLED, text)
    found = [match.group(1) for match in re.finditer(r"`(reward-lens [^`]*)`", filled)]
    for match in re.finditer(r"run: (reward-lens .*)", filled):
        tail = match.group(1)
        end = _END.search(tail)
        found.append((tail[: end.start()] if end else tail).strip())
    return found


def _remedy_texts():
    for code, spec in sorted(catalogue.CATALOGUE.items()):
        texts = [spec.cause, *spec.remedies, *spec.long_form_remedies]
        for text in texts:
            for command in _commands(text):
                yield pytest.param(code, command, id=f"{code}:{command}")


def _parse(command: str) -> None:
    argv = shlex.split(command)[1:]
    parent = root.make_context("reward-lens", list(argv))
    group: click.Command = root
    rest = [*parent.protected_args, *parent.args]
    while isinstance(group, click.Group):
        name, rest = rest[0], rest[1:]
        if name == _FILLED:
            return  # `reward-lens <the command> --help`: the command is the reader's to choose
        sub = group.get_command(parent, name)
        assert sub is not None, f"no command {name!r} in {command!r}"
        context = sub.make_context(name, list(rest), parent=parent)
        if isinstance(sub, click.Group):
            rest = [*context.protected_args, *context.args]
            parent = context
        group = sub


PARAMS = list(_remedy_texts())


def test_the_catalogue_names_commands_to_run():
    assert len(PARAMS) > 100


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize(("code", "command"), PARAMS)
def test_every_remedy_command_parses(code, command):
    try:
        _parse(command)
    except click.exceptions.Exit:
        pass  # --help and --version stop parsing early, which is what they are for
    except click.ClickException as error:
        pytest.fail(f"{code}: `{command}` does not parse: {error.format_message()}")
