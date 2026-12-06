"""The README's route from a stranger's terminal to a first report.

The route at the top of `README.md` is the first screen a reader sees, on GitHub and on PyPI. It
gives the pinned install and the first two commands in running order, says how the first run
ends, names the other commands and links the known-limits page.

The section is delimited by HTML comments rather than by the next `## ` heading, so that a test, a
generator or a reviewer can find where it stops. The version is read from `pyproject.toml`: the
route follows the release without an edit here.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

OPEN_MARKER = "<!-- release-route -->"
CLOSE_MARKER = "<!-- /release-route -->"

#: The section's own heading.
HEADING = "## Start here: audit a reward"

#: Markers included. A route a stranger reads before deciding whether to install is worth about a
#: screen; past that it is documentation, and documentation lives further down the same file.
MAX_LINES = 20

#: The route's lines, in running order. Substring match, because the flags are load-bearing.
COMMANDS = (
    f"python -m pip install reward-lens=={VERSION}",
    "reward-lens init --example code-reward demo",
    "reward-lens audit demo",
)

#: The commands the route names beside `audit`.
OTHER_COMMANDS = ("trace", "compare", "forecast", "improve")

#: Where links into this repository point. Relative links break on PyPI, so the README has none.
BLOB = "https://github.com/reward-lens/reward-lens/blob/main/"
KNOWN_LIMITS = BLOB + "docs/content/caveats.md"


def read_lines() -> list[str]:
    return README.read_text(encoding="utf-8").split("\n")


def section_bounds(lines: list[str]) -> tuple[int, int]:
    """Return the half-open line range of the route, both markers included."""
    opens = [i for i, line in enumerate(lines) if line.strip() == OPEN_MARKER]
    closes = [i for i, line in enumerate(lines) if line.strip() == CLOSE_MARKER]
    assert opens, f"{OPEN_MARKER} is not in README.md; the route is gone"
    assert closes, f"{CLOSE_MARKER} is not in README.md; the route has no end"
    assert len(opens) == len(closes) == 1, f"markers appear {len(opens)}/{len(closes)} times"
    assert opens[0] < closes[0], "the route's markers are inverted"
    return opens[0], closes[0] + 1


@pytest.fixture(scope="module")
def section() -> list[str]:
    lines = read_lines()
    start, end = section_bounds(lines)
    return lines[start:end]


def test_readme_exists() -> None:
    assert README.is_file(), f"{README} is missing"


def test_section_carries_its_heading(section: list[str]) -> None:
    assert HEADING in section, f"the route does not carry {HEADING!r}"


def test_section_is_the_first_section() -> None:
    """Nothing stands between the title's paragraph and the route."""
    lines = read_lines()
    start, _ = section_bounds(lines)
    earlier = [line for line in lines[:start] if line.startswith("## ")]
    assert not earlier, f"sections precede the route: {earlier}"
    # The title is either a Markdown heading or the HTML <h1> that carries the logo.
    titles = [i for i, line in enumerate(lines) if line.startswith(("# ", "<h1"))]
    assert titles, "README.md has no title"
    assert titles[0] < start, "the route sits above the title"


def test_section_is_short(section: list[str]) -> None:
    assert len(section) <= MAX_LINES, (
        f"the route is {len(section)} lines, over the {MAX_LINES} ceiling"
    )


def test_section_says_what_the_audit_writes(section: list[str]) -> None:
    text = "\n".join(section)
    for phrase in ("assay record", "report"):
        assert phrase in text, f"the route does not say {phrase!r}"
    assert "unreleased" not in text


@pytest.mark.parametrize("command", COMMANDS)
def test_section_names_each_command(section: list[str], command: str) -> None:
    text = "\n".join(section)
    assert command in text, f"the route does not name {command!r}"


def test_commands_are_in_running_order(section: list[str]) -> None:
    text = "\n".join(section)
    positions = [text.index(command) for command in COMMANDS]
    assert positions == sorted(positions), f"the route's commands are out of order: {positions}"


def test_route_commands_are_run_by_the_first_run_test(section: list[str]) -> None:
    """Each `reward-lens` line of the route is printed again, with the same stated exit code,

    in a block that `tests/docs_contract/test_first_run.py` executes.
    """
    lines = read_lines()
    start, end = section_bounds(lines)
    outside = [" ".join(line.split()) for line in lines[:start] + lines[end:]]
    fenced = False
    for line in section:
        if line.startswith("```"):
            fenced = not fenced
        elif fenced and line.startswith("reward-lens "):
            assert "# exit " in line, f"the route states no exit code for: {line}"
            assert " ".join(line.split()) in outside, f"no first-run block repeats: {line}"


@pytest.mark.parametrize("command", OTHER_COMMANDS)
def test_section_names_each_other_command(section: list[str], command: str) -> None:
    text = "\n".join(section)
    assert f"`{command}`" in text, f"the route does not name the command {command!r}"


def test_no_command_is_still_called_absent(section: list[str]) -> None:
    text = "\n".join(section)
    assert "not in this build" not in text
    from reward_lens.cli.availability import marked_absent

    assert not marked_absent().intersection(OTHER_COMMANDS)


def test_install_instructions_match_current_metadata() -> None:
    text = README.read_text(encoding="utf-8")
    assert "Python `3.11` or newer" in text
    assert "uv sync --group dev" in text
    assert "reward-lens[dev]" not in text
    assert f"https://pypi.org/project/reward-lens/{VERSION}/" in text
    assert f"python -m pip install reward-lens=={VERSION}" in text
    assert f"https://github.com/reward-lens/reward-lens/releases/tag/v{VERSION}" in text


def test_section_points_json_at_the_envelope(section: list[str]) -> None:
    text = "\n".join(section)
    assert "--format json" in text, "the route does not name `--format json`"
    assert "envelope" in text, "the route does not say what `--format json` writes"


def test_section_links_the_known_limits(section: list[str]) -> None:
    text = "\n".join(section)
    assert KNOWN_LIMITS in text, "the first screen does not link the known-limits page"
    assert "Beta" in text, "the first screen does not say the release is Beta"


def test_section_carries_no_unearned_numbers(section: list[str]) -> None:
    """Version parts and exit codes are single digits. A longer run of digits would be a claim."""
    text = "\n".join(section)
    found = {int(match) for match in re.findall(r"\d{2,}", text)}
    assert not found, f"the route carries numbers it has not earned: {sorted(found)}"


def test_links_are_absolute_and_name_files_that_exist() -> None:
    """A relative link breaks on PyPI, and an absolute one can name a file that is gone."""
    text = README.read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)\s]+)\)", text)
    relative = [target for target in targets if not target.startswith(("https://", "#"))]
    assert not relative, f"README.md has relative links: {relative}"
    for target in targets:
        if target.startswith(BLOB):
            path = target.removeprefix(BLOB).split("#")[0]
            assert (ROOT / path).exists(), f"README.md links {path}, which is not in the tree"
