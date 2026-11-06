"""The documentation's claims about the command line, checked against the command line itself.

Every expectation here is read from a live source: the command tree comes from `reward-lens
describe`, the version and the extras from `pyproject.toml`, and the exit statuses from the error
catalogue. Nothing is listed by hand, so a page cannot drift from the program without this file
failing, and a new command, option, extra or exit status needs no edit here.

What counts as a command on a page: a line inside a fenced block, or an inline code span, that
starts with `reward-lens <word>` (after an optional `$ ` prompt, environment assignments, or
`uvx`, `uv run` or `pipx run`), and each such segment after `&&`, `;` or `|` on the same line.
Prose that merely names the program is not a command.
"""

from __future__ import annotations

import re
import tomllib
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ERRORS_INDEX = ROOT / "docs" / "errors" / "README.md"

FENCE = re.compile(r"^\s*(```|~~~)")
INLINE = re.compile(r"`([^`\n]+)`")
SEGMENT_SPLIT = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
COMMAND = re.compile(
    r"^(?:\$\s+)?(?:[A-Z_][A-Z0-9_]*=\S*\s+)*(?:uvx\s+|uv\s+run\s+|pipx\s+run\s+)?"
    r"reward-lens\s+([a-z][\w-]*)(.*)$"
)
OPTION = re.compile(r"(?<![\w-])(--[a-z][\w-]*)")
PIN = re.compile(r"reward-lens==([0-9A-Za-z.+-]+[0-9A-Za-z])")
EXTRA = re.compile(r"reward-lens\[([^\]]*)\]")
EXIT_ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*(.*?)\s*\|\s*$")
NUMBER = re.compile(r"(?<![\w.$%/-])(\d{1,3})(?![\w%]|\.\d)")
LIST_MARKER = re.compile(r"^\s*\d+\.\s", re.MULTILINE)


def pages() -> list[Path]:
    """The README and every Markdown page under `docs/`."""
    return [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def where(page: Path, line: int) -> str:
    return f"{page.relative_to(ROOT)}:{line}"


@cache
def command_tree() -> dict:
    from reward_lens.cli.describe import tree

    return tree()


@cache
def pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def code_segments(page: Path):
    """Yield (line number, text) for every fenced line and inline code span on a page.

    A fenced line that ends in a backslash is joined to the next, as a shell would join it.
    """
    in_fence = False
    pending = ""
    pending_line = 0
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if FENCE.match(line):
            in_fence = not in_fence
            pending = ""
            continue
        if in_fence:
            if not pending:
                pending_line = number
            if line.rstrip().endswith("\\"):
                pending += line.rstrip()[:-1] + " "
                continue
            yield pending_line, pending + line
            pending = ""
        else:
            for span in INLINE.findall(line):
                yield number, span


def invocations(page: Path):
    """Yield (line number, command word, rest of the segment) for each command on a page."""
    for number, text in code_segments(page):
        for segment in SEGMENT_SPLIT.split(text.strip()):
            match = COMMAND.match(segment.strip())
            if match:
                yield number, match.group(1), match.group(2)


def parameters_of(node: dict) -> set[str]:
    names = {"--help"}
    for parameter in node.get("parameters", []):
        if parameter["kind"] == "option":
            names.add(parameter["name"])
    return names


def test_every_command_on_a_page_exists_with_the_options_beside_it():
    commands = {row["name"]: row for row in command_tree()["commands"]}
    problems = []
    for page in pages():
        for number, word, rest in invocations(page):
            row = commands.get(word)
            if row is None:
                problems.append(f"{where(page, number)}: `reward-lens {word}` is not a command")
                continue
            allowed = parameters_of(row)
            label = word
            subcommands = {sub["name"]: sub for sub in row.get("subcommands", [])}
            tokens = rest.split()
            if subcommands and tokens and tokens[0] in subcommands:
                allowed |= parameters_of(subcommands[tokens[0]])
                label = f"{word} {tokens[0]}"
            for option in OPTION.findall(rest):
                if option not in allowed:
                    problems.append(
                        f"{where(page, number)}: `reward-lens {label}` has no option {option}"
                    )
    assert not problems, "\n".join(problems)


def test_every_version_pin_is_the_package_version():
    version = pyproject()["project"]["version"]
    problems = []
    for page in pages():
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            for pinned in PIN.findall(line):
                if pinned != version:
                    problems.append(
                        f"{where(page, number)}: reward-lens=={pinned}, the package is {version}"
                    )
    assert not problems, "\n".join(problems)


def test_every_extra_named_is_declared():
    declared = set(pyproject()["project"]["optional-dependencies"])
    problems = []
    for page in pages():
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            for group in EXTRA.findall(line):
                for extra in (part.strip() for part in group.split(",")):
                    if extra.startswith("<"):
                        continue  # a placeholder such as `reward-lens[<the extra>]`
                    if extra not in declared:
                        problems.append(
                            f"{where(page, number)}: reward-lens[{extra}] is not an extra "
                            f"pyproject.toml declares"
                        )
    assert not problems, "\n".join(problems)


def exit_table() -> dict[int, str]:
    """The rows of the exit-status table on the generated error index."""
    rows: dict[int, str] = {}
    in_section = False
    for line in ERRORS_INDEX.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            in_section = "exit" in line.lower()
            continue
        if in_section:
            match = EXIT_ROW.match(line)
            if match:
                rows[int(match.group(1))] = match.group(2)
    return rows


def test_the_error_index_exit_table_equals_the_command_line():
    from reward_lens.errors.catalogue import EXIT_MEANINGS

    table = exit_table()
    described = {int(code) for code in command_tree()["exit_codes"]}
    assert set(table) == set(EXIT_MEANINGS), (
        f"docs/errors/README.md lists {sorted(table)}, the catalogue {sorted(EXIT_MEANINGS)}"
    )
    assert described == set(EXIT_MEANINGS), (
        f"`reward-lens describe` lists {sorted(described)}, the catalogue {sorted(EXIT_MEANINGS)}"
    )
    for code, meaning in EXIT_MEANINGS.items():
        expected = meaning.split(": ", 1)[1]
        assert table[code] == expected, f"exit {code}: the page says {table[code]!r}"


def paragraphs(page: Path):
    """Yield (first line number, text) for each blank-line separated block of a page."""
    block: list[str] = []
    start = 0
    lines = page.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate([*lines, ""], 1):
        if line.strip():
            if not block:
                start = number
            block.append(line)
        elif block:
            yield start, "\n".join(block)
            block = []


def test_every_other_list_of_exit_codes_includes_8_and_130():
    from reward_lens.errors.catalogue import EXIT_MEANINGS

    ordinary = {code for code in EXIT_MEANINGS if code < 8}
    problems = []
    for page in pages():
        if page == ERRORS_INDEX:
            continue
        for number, text in paragraphs(page):
            if "exit" not in text.lower():
                continue
            named = {int(value) for value in NUMBER.findall(LIST_MARKER.sub(" ", text))}
            if len(named & ordinary) < 4:
                continue
            missing = sorted({8, 130} - named)
            if missing:
                problems.append(
                    f"{where(page, number)}: lists exit codes but not {', '.join(map(str, missing))}"
                )
    assert not problems, "\n".join(problems)
