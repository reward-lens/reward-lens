#!/usr/bin/env python3
"""Set, or check, every place that states the reward-lens version.

    python scripts/set_version.py --check
    python scripts/set_version.py --package 3.3.0
    python scripts/set_version.py --pins 3.3.0
    python scripts/set_version.py --package 3.3.0 --pins 3.3.0

There are two lists, because they move at different times.

PACKAGE_PLACES state the version of the package this tree builds. `pyproject.toml` is the authority
and the first entry.

PIN_PLACES name the newest published release: the install lines users copy and the pin of the
GitHub Action. They move when a release is published, and stay there while the package version
moves on to the next development version.

Every place is a file and a literal with a `{version}` slot, with the number of times it must occur.
Nothing is edited by line number, and there is no tree-wide replace: a place whose literal does not
occur exactly as often as listed stops the run before any file is written.

KEEP lists the files that hold an earlier version on purpose (method ids, sealed ledgers, schema
fixtures, release history). `--check` fails on an earlier version anywhere else, which is how a new
place gets noticed. `tests/packaging/test_release_identity.py` runs the same checks.

After `--package`, run `uv lock`, and rebuild the frontend bundles under the Node version CI pins
(`cd frontend && npm ci && npm run build:report && npm run build:workbench`). `uv.lock` is checked
here and never written.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


@dataclass(frozen=True)
class Place:
    path: str
    literal: str  # holds one `{version}` slot
    count: int

    def text(self, version: str) -> str:
        return self.literal.replace("{version}", version)


#: The version of the package this tree builds.
PACKAGE_PLACES: tuple[Place, ...] = (
    Place("pyproject.toml", 'version = "{version}"', 1),
    Place("src/reward_lens/__init__.py", '__version__ = "{version}"', 1),
    Place("frontend/package.json", '"version": "{version}"', 1),
    Place("frontend/report/package.json", '"version": "{version}"', 1),
    Place("frontend/workbench/package.json", '"version": "{version}"', 1),
    # The root entry, the "" package, and the two workspaces. A dependency that happened to sit at
    # the same version would change the count and stop the run.
    Place("frontend/package-lock.json", '"version": "{version}"', 4),
    Place(".github/workflows/ci.yml", "{version}", 16),
    Place(".github/workflows/publish.yml", "{version}", 31),
    Place("scripts/verify_release_archives.py", 'VERSION = "{version}"', 1),
    Place("scripts/verify_release_install.py", 'default="{version}"', 1),
    Place("release/validation-matrix.json", '"version": "{version}"', 1),
    Place(
        "release/validation_model/provision_model.py",
        "reward-lens-release-validation/{version}",
        1,
    ),
    Place("skills/reward-lens/SKILL.md", "reward-lens {version};", 1),
    Place("docs/releasing.md", "{version}", 3),
)

#: A regular expression in publish.yml spells the version with escaped dots.
ESCAPED_PLACES: tuple[Place, ...] = (Place(".github/workflows/publish.yml", "{version}", 1),)

#: frontend/check-audit.mjs holds the sha256 of frontend/package-lock.json as it was reviewed. The
#: package version is inside that lockfile, so the digest moves with the version. `--package`
#: moves it only when the digest matched before, so a lockfile that changed for any other reason
#: still needs its own review.
LOCK_DIGEST_HOLDER = "frontend/check-audit.mjs"
LOCKFILE = "frontend/package-lock.json"

#: The newest published release.
PIN_PLACES: tuple[Place, ...] = (
    Place("action.yml", 'uvx "reward-lens=={version}"', 1),
    Place("README.md", "{version}", 9),
    Place("docs/content/getting-started/index.md", "{version}", 1),
    Place("docs/content/getting-started/install.md", "{version}", 3),
    Place("docs/compatibility.md", "{version}", 8),
    Place("CITATION.cff", "version: {version}", 1),
)

#: Earlier versions that stay where they are, by literal. A path that ends in "/" covers a
#: directory. Each entry says why the version must not move.
KEEP: dict[str, dict[str, str]] = {
    "3.1.0": {
        "CHANGELOG.md": "the changelog's own history",
        "docs/content/caveats.md": "the known-limits page cites 3.1.0 on purpose",
        "schema/assay/1.0/fixtures/": "schema fixtures with frozen digests",
        "fleet/gates/fixtures/controls/g39/positive/sdk.assay.json": "a frozen control record",
        "fleet/golden/wave-1/doctor.txt": "a golden rendered from a fixed install description",
        "fleet/golden/candidates/current/doctor.txt": (
            "a golden rendered from a fixed install description"
        ),
        "provenance/publication.json": "the record of an earlier publication",
        "reproducibility/c1-reward-lens-snapshot/README.md": "a historical snapshot",
        "docs/migration-2.0-to-3.0.md": "migration notes about that release",
        "docs/identity-and-versioning.md": "release history, rewritten when a release is cut",
        "src/reward_lens/core/provenance.py": "a comment about that release",
        "src/reward_lens/instruments/soundness/mutation.py": "a comment about that release",
        "src/reward_lens/sae.py": "a comment about that release",
        "src/reward_lens/measure/battery/_common.py": "a comment about that release",
        "src/reward_lens/product/compare/rung5.py": "method ids, which name the method's version",
        "src/reward_lens/product/compare/rung6.py": "method ids, which name the method's version",
        "src/reward_lens/product/compare/verb.py": "method ids, which name the method's version",
        "src/reward_lens/forecast/scoring.py": "the sealed forecast ledger of that release",
        "src/reward_lens/forecast/evidence.py": "the sealed null regression of that release",
        "tests/api/test_requests.py": "a self-contained install fixture",
        "tests/cli/test_golden_blocks.py": "a self-contained install fixture",
        "tests/cli/test_surface.py": "a self-contained install fixture",
        "tests/contracts/test_build_provenance.py": "self-contained build fixtures",
        "tests/contracts/structure.py": "an example value for a version pattern",
        "tests/contracts/test_estimate.py": "a method version",
        "tests/test_battery.py": "a docstring about that release",
        "tests/ci/test_release_archives.py": "a docstring about that release's gate",
        "tests/compat/test_v3_reconciliation.py": "a docstring about that release",
        "tests/packaging/test_changelog_breaking.py": "tests that release's changelog section",
        "tests/packaging/test_import_layer.py": "a comment quoting an earlier command",
        "tests/product/compare/test_public_execution.py": "method ids",
        "tests/product/compare/test_rung5.py": "method ids",
        "tests/store/test_project.py": "a method version",
        "tests/test_science_s07.py": "a comment about that release",
        "scripts/set_version.py": "this list",
    },
}

SKIP_DIRECTORIES = {".git", "node_modules", ".venv", "dist", "build", "site", "__pycache__"}


def package_version() -> str:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["version"]


def pin_version() -> str:
    place = PIN_PLACES[0]
    text = (ROOT / place.path).read_text(encoding="utf-8")
    pattern = re.escape(place.literal).replace(re.escape("{version}"), r"([0-9]+\.[0-9]+\.[0-9]+)")
    found = re.findall(pattern, text)
    if len(found) != 1:
        raise SystemExit(f"{place.path}: expected one release pin, found {len(found)}")
    return found[0]


def escaped(version: str) -> str:
    return version.replace(".", r"\.")


def tracked_files() -> list[str]:
    if (ROOT / ".git").exists():
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z"], check=True, capture_output=True
        ).stdout
        return sorted(p.decode() for p in out.split(b"\0") if p)
    names = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if path.is_file() and not SKIP_DIRECTORIES.intersection(relative.parts):
            names.append(relative.as_posix())
    return sorted(names)


def problems_in_places(places: tuple[Place, ...], version: str, *, spell=str) -> list[str]:
    found = []
    for place in places:
        text = (ROOT / place.path).read_text(encoding="utf-8")
        count = text.count(place.text(spell(version)))
        if count != place.count:
            found.append(
                f"{place.path}: {place.text(spell(version))!r} occurs {count} times, "
                f"expected {place.count}"
            )
    return found


def uv_lock_problem(version: str) -> list[str]:
    text = (ROOT / "uv.lock").read_text(encoding="utf-8")
    if f'name = "reward-lens"\nversion = "{version}"\n' not in text:
        return [f"uv.lock: the reward-lens entry is not at {version}; run `uv lock`"]
    return []


def lock_digest() -> str:
    return hashlib.sha256((ROOT / LOCKFILE).read_bytes()).hexdigest()


def lock_digest_problem() -> list[str]:
    holder = (ROOT / LOCK_DIGEST_HOLDER).read_text(encoding="utf-8")
    if holder.count(lock_digest()) != 1:
        return [f"{LOCK_DIGEST_HOLDER}: does not hold the sha256 of {LOCKFILE}, {lock_digest()}"]
    return []


def kept(literal: str, name: str) -> bool:
    allowed = KEEP.get(literal, {})
    return any(
        name == entry or (entry.endswith("/") and name.startswith(entry)) for entry in allowed
    )


def earlier_versions() -> list[str]:
    """The KEEP literals that are neither the package version nor the release pin today."""
    current = {package_version(), pin_version()}
    return [literal for literal in KEEP if literal not in current]


#: Files left out of the earlier-version scan. uv.lock pins third-party packages, whose versions
#: can match a reward-lens release by coincidence and change with every lock update; its own
#: reward-lens entry is checked by uv_lock_problem instead.
UNSCANNED = frozenset({"uv.lock"})


def stray_earlier_versions() -> list[str]:
    """Earlier versions outside KEEP, in the plain spelling and with escaped dots."""
    found = []
    literals = earlier_versions()
    for name in tracked_files():
        if name in UNSCANNED:
            continue
        path = ROOT / name
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for literal in literals:
            if kept(literal, name):
                continue
            hits = text.count(literal) + text.count(escaped(literal))
            if hits:
                found.append(f"{name}: holds {literal} {hits} times and is not on the keep list")
    return found


def stale_keep_entries() -> list[str]:
    """KEEP entries whose file is gone or no longer holds the version: the list must not rot."""
    found = []
    names = tracked_files()
    for literal, entries in KEEP.items():
        for entry in entries:
            members = [
                n for n in names if n == entry or (entry.endswith("/") and n.startswith(entry))
            ]
            holds = False
            for name in members:
                try:
                    holds = holds or literal in (ROOT / name).read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
            if not holds:
                found.append(f"keep list: {entry} does not hold {literal}; remove the entry")
    return found


def check() -> list[str]:
    version = package_version()
    pins = pin_version()
    return [
        *problems_in_places(PACKAGE_PLACES, version),
        *problems_in_places(ESCAPED_PLACES, version, spell=escaped),
        *problems_in_places(PIN_PLACES, pins),
        *uv_lock_problem(version),
        *lock_digest_problem(),
        *stray_earlier_versions(),
        *stale_keep_entries(),
    ]


def rewrite(places: tuple[Place, ...], old: str, new: str, *, spell=str) -> list[str]:
    """Replace `old` by `new` in every place, after checking every count. Returns changed paths."""
    wrong = problems_in_places(places, old, spell=spell)
    for place in places:
        text = (ROOT / place.path).read_text(encoding="utf-8")
        already = text.count(place.text(spell(new)))
        if already:
            wrong.append(f"{place.path}: already holds {place.text(spell(new))!r} {already} times")
    if wrong:
        raise SystemExit("nothing was written:\n  " + "\n  ".join(wrong))
    changed = []
    for place in places:
        path = ROOT / place.path
        text = path.read_text(encoding="utf-8")
        path.write_text(
            text.replace(place.text(spell(old)), place.text(spell(new))), encoding="utf-8"
        )
        changed.append(place.path)
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="verify every place and the keep list")
    parser.add_argument("--package", metavar="X.Y.Z", help="set the package version")
    parser.add_argument("--pins", metavar="X.Y.Z", help="set the newest published release")
    args = parser.parse_args()
    if not (args.check or args.package or args.pins):
        parser.error("give --check, --package or --pins")
    for value in (args.package, args.pins):
        if value is not None and not VERSION_RE.match(value):
            parser.error(f"not a version of the form X.Y.Z: {value}")
    if args.package and args.package != package_version():
        old = package_version()
        # Check the escaped spelling and the reviewed lockfile digest first, so that a failure
        # there writes nothing either.
        wrong = problems_in_places(ESCAPED_PLACES, old, spell=escaped) + lock_digest_problem()
        if wrong:
            raise SystemExit("nothing was written:\n  " + "\n  ".join(wrong))
        reviewed = lock_digest()
        changed = rewrite(PACKAGE_PLACES, old, args.package)
        changed += rewrite(ESCAPED_PLACES, old, args.package, spell=escaped)
        holder = ROOT / LOCK_DIGEST_HOLDER
        holder.write_text(
            holder.read_text(encoding="utf-8").replace(reviewed, lock_digest()), encoding="utf-8"
        )
        changed.append(LOCK_DIGEST_HOLDER)
        print(f"package version {old} -> {args.package} in {len(set(changed))} files")
        print("now run: uv lock, then rebuild the frontend bundles (see the module docstring)")
    if args.pins and args.pins != pin_version():
        old = pin_version()
        changed = rewrite(PIN_PLACES, old, args.pins)
        print(f"release pins {old} -> {args.pins} in {len(changed)} files")
    if args.check:
        found = check()
        for line in found:
            print(line)
        print(
            f"package {package_version()}, pins {pin_version()}: "
            + ("consistent" if not found else f"{len(found)} problems")
        )
        return 1 if found else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
