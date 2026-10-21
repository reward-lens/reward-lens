"""Every place that states the version agrees, and an earlier version stays only where it must.

`scripts/set_version.py` holds the lists: the places that state the package version, the places
that name the newest published release, and the files that keep an earlier version on purpose.
These tests run the tool's own checks, so a version that moves in one place and not in another
fails here before it fails in CI or at publish time.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def _tool() -> ModuleType:
    name = "rl_set_version"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "set_version.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


TOOL = _tool()
VERSION = TOOL.package_version()
PINS = TOOL.pin_version()


def test_active_release_declarations_agree() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    frontend = json.loads((ROOT / "frontend/package.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "frontend/report/package.json").read_text(encoding="utf-8"))
    workbench = json.loads((ROOT / "frontend/workbench/package.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "frontend/package-lock.json").read_text(encoding="utf-8"))
    runtime = (ROOT / "src/reward_lens/__init__.py").read_text(encoding="utf-8")
    uv_lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    version = re.escape(VERSION)

    assert pyproject["project"]["name"] == "reward-lens"
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", VERSION), VERSION
    assert frontend["version"] == VERSION
    assert report["version"] == VERSION
    assert workbench["version"] == VERSION
    assert lock["version"] == VERSION
    assert lock["packages"][""]["version"] == VERSION
    assert lock["packages"]["report"]["version"] == VERSION
    assert lock["packages"]["workbench"]["version"] == VERSION
    assert re.search(rf'^__version__ = "{version}"$', runtime, re.MULTILINE)
    assert re.search(rf'(?ms)^name = "reward-lens"\nversion = "{version}"$', uv_lock)


def test_every_package_version_place_holds_the_package_version() -> None:
    assert TOOL.problems_in_places(TOOL.PACKAGE_PLACES, VERSION) == []
    assert TOOL.problems_in_places(TOOL.ESCAPED_PLACES, VERSION, spell=TOOL.escaped) == []
    assert TOOL.uv_lock_problem(VERSION) == []


def test_the_reviewed_frontend_lockfile_digest_is_current() -> None:
    assert TOOL.lock_digest_problem() == []


def test_every_release_pin_names_one_release() -> None:
    assert TOOL.problems_in_places(TOOL.PIN_PLACES, PINS) == []


def test_an_earlier_version_appears_only_where_the_keep_list_allows() -> None:
    assert TOOL.stray_earlier_versions() == []


def test_the_keep_list_names_only_files_that_still_hold_the_version() -> None:
    assert TOOL.stale_keep_entries() == []


def test_no_place_is_listed_twice_and_every_place_exists() -> None:
    places = (*TOOL.PACKAGE_PLACES, *TOOL.PIN_PLACES)
    assert len({place.path for place in places}) == len(places)
    for place in (*places, *TOOL.ESCAPED_PLACES):
        assert (ROOT / place.path).is_file(), place.path
        assert place.literal.count("{version}") == 1, place
        assert place.count >= 1, place


def test_readme_names_the_published_release_in_its_route() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"<!-- {PINS}-route -->" in readme
    assert f"<!-- /{PINS}-route -->" in readme
    assert f"reward-lens {PINS} audits" in readme
