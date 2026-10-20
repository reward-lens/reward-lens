"""The 3.1.0 CHANGELOG lists what it did not keep from 3.0.0; each listed name must really be gone.

The entry once said the supported v3 imports and commands were kept, which they were not. The
list that replaced it is checked here against the code, so it cannot drift back into a claim.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _section() -> str:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    start = text.index("### Breaking changes from 3.0.0")
    return text[start : text.index("\n## ", start)]


def test_the_entry_no_longer_says_the_v3_imports_were_kept():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Kept the supported v3 imports" not in text


def test_every_name_listed_as_removed_no_longer_imports():
    block = _section().split("no longer import:", 1)[1].split("\n- ", 1)[0]
    names = re.findall(r"`([a-z_]+)\.([A-Za-z_]+)`", block)
    assert len(names) == 5
    for module, name in names:
        loaded = importlib.import_module(f"reward_lens.{module}")
        assert not hasattr(loaded, name), f"reward_lens.{module}.{name} still imports"
        assert name not in getattr(loaded, "__all__", ())


def test_the_removed_subcommands_are_not_offered():
    import click

    from reward_lens.cli.main import cli

    block = _section().split("subcommands", 1)[1].split("are gone", 1)[0]
    removed = set(re.findall(r"`([a-z]+)`", block))
    assert len(removed) == 9
    offered = set(cli.list_commands(click.Context(cli)))
    assert offered, "the CLI group exposes no command table to check"
    assert not removed & offered
