"""Provenance capture (section 2.1.2).

Every Evidence records where it came from: the git commit of the code that produced it, a hash
of the configuration, the seeds, the compute it cost (R13), any oracle calls that fed it (R10),
and the ids of the parent Evidence it was derived from (I5). The parent list is what makes the
store a DAG; a forecast regression that consumes stored KUI and chi Evidence names them as
parents, and that is what lets a card or a paper trace every number back to leaf measurements.

Provenance is cheap to collect at creation and impossible to reconstruct afterwards, so it is a
mandatory field, not optional metadata (RK9). The store rejects Evidence whose declared parents
it cannot resolve.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from reward_lens.core.types import EvidenceID, content_hash


@lru_cache(maxsize=8)
def git_sha(repo_dir: str | None = None) -> str:
    """Return the current git commit sha, or ``"unknown"`` if not in a repo.

    Cached per directory because it shells out; the sha does not change within a run. A dirty
    working tree is flagged with a ``"+dirty"`` suffix so a number produced from uncommitted
    code is never mistaken for a reproducible one.
    """
    cwd = repo_dir or os.getcwd()
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode()
        if dirty.strip():
            sha += "+dirty"
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        pass
    return sha



#: How the running reward-lens got onto the machine, from its PEP 610 ``direct_url.json``.
BUILD_INSTALL_KINDS = ("index", "archive", "editable", "directory", "vcs", "source")


@lru_cache(maxsize=1)
def build_provenance() -> dict[str, Any]:
    """Which build of reward-lens is running, for the record it writes.

    The version string alone does not say this: an index install of 3.1.0, a wheel built from a
    development branch and an editable checkout all report 3.1.0. So the record also carries how
    the package was installed (``install``, one of ``BUILD_INSTALL_KINDS``), a sha256 over the
    installed package's own files (``package_sha256``: the sorted path and hash rows of RECORD
    under ``reward_lens/``, which come from the wheel unchanged, so two installs of one wheel
    agree and two wheels that differ in any packaged file do not), the archive's file
    name and declared sha256 when it came from one, and the source commit when it runs from a git
    tree (``"+dirty"`` when that tree has uncommitted changes). ``module_matches`` is false when
    the imported package is not the one the distribution metadata describes, for example a source
    tree on ``PYTHONPATH`` in front of an installed wheel. No local paths are recorded.
    """
    import reward_lens

    module_dir = Path(reward_lens.__file__).resolve().parent
    info: dict[str, Any] = {
        "version": getattr(reward_lens, "__version__", None),
        "install": "source",
        "archive": None,
        "archive_sha256": None,
        "package_sha256": None,
        "source_commit": None,
        "module_matches": None,
    }
    try:
        from importlib import metadata

        dist = metadata.distribution("reward-lens")
    except Exception:
        dist = None
    source_dir: Path | None = module_dir
    if dist is not None:
        info["version"] = dist.version
        direct: dict[str, Any] = {}
        try:
            raw = dist.read_text("direct_url.json")
            direct = json.loads(raw) if raw else {}
        except (OSError, ValueError):
            direct = {}
        url = direct.get("url") if isinstance(direct, dict) else None
        url_path = (
            Path(unquote(urlparse(url).path))
            if isinstance(url, str) and url.startswith("file:")
            else None
        )
        dir_info = direct.get("dir_info") if isinstance(direct, dict) else None
        archive = direct.get("archive_info") if isinstance(direct, dict) else None
        vcs = direct.get("vcs_info") if isinstance(direct, dict) else None
        if isinstance(dir_info, dict):
            info["install"] = "editable" if dir_info.get("editable") else "directory"
            info["module_matches"] = bool(url_path) and _is_within(module_dir, url_path)
        elif isinstance(vcs, dict):
            info["install"] = "vcs"
            info["source_commit"] = vcs.get("commit_id")
            source_dir = None
        else:
            info["install"] = "archive" if isinstance(archive, dict) else "index"
            if isinstance(archive, dict):
                info["archive"] = url_path.name if url_path is not None else None
                hashes = archive.get("hashes") if isinstance(archive.get("hashes"), dict) else {}
                legacy = archive.get("hash") if isinstance(archive.get("hash"), str) else ""
                info["archive_sha256"] = hashes.get("sha256") or (
                    legacy.partition("=")[2] if legacy.startswith("sha256=") else None
                )
            source_dir = None
        if info["install"] not in ("editable", "directory"):
            try:
                listing = dist.read_text("RECORD")
            except OSError:
                listing = None
            if listing:
                info["package_sha256"] = package_digest(listing)
            try:
                installed = Path(dist.locate_file("reward_lens/__init__.py")).resolve().parent
                info["module_matches"] = installed == module_dir
            except Exception:
                info["module_matches"] = None
    if source_dir is not None:
        sha = git_sha(str(source_dir))
        info["source_commit"] = None if sha == "unknown" else sha
    return info


def package_digest(record_text: str) -> str | None:
    """sha256 over the sorted ``path,hash`` rows of a RECORD for files under ``reward_lens/``.

    The rows an installer writes for itself are left out: console scripts (their shebang holds
    the interpreter's path), INSTALLER, REQUESTED, direct_url.json, the RECORD row, and any
    bytecode it compiled. What is left is the wheel's package payload with the wheel's hashes.
    """
    rows = []
    for line in record_text.splitlines():
        path, _, rest = line.partition(",")
        digest = rest.partition(",")[0]
        if not path.startswith("reward_lens/") or "__pycache__/" in path or not digest:
            continue
        rows.append(f"{path},{digest}")
    if not rows:
        return None
    return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except (ValueError, OSError):
        return False
    return True


def stamp_build(record: Any) -> Any:
    """Put ``build_provenance()`` into an Assay's ``environment_excluded_from_digest``.

    That block is removed before hashing, so the record's ``assay_id`` is the same whichever
    build wrote it; the block only says which build that was.
    """
    environment = dict(getattr(record, "environment_excluded_from_digest", None) or {})
    environment["build"] = dict(build_provenance())
    record.environment_excluded_from_digest = environment
    return record

@dataclass(frozen=True)
class Cost:
    """The compute a measurement consumed (R13).

    Metered on every Evidence so studies and cards can report their total cost, and so the
    Atlas at population scale is budgetable. ``gpu_seconds`` is wall-clock GPU time; ``tokens``
    counts forward-pass tokens; ``wall_seconds`` is total wall time including CPU work.
    """

    gpu_seconds: float = 0.0
    tokens: int = 0
    wall_seconds: float = 0.0

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(
            gpu_seconds=self.gpu_seconds + other.gpu_seconds,
            tokens=self.tokens + other.tokens,
            wall_seconds=self.wall_seconds + other.wall_seconds,
        )

    def __canonical__(self) -> dict[str, Any]:
        return {
            "gpu_seconds": self.gpu_seconds,
            "tokens": self.tokens,
            "wall_seconds": self.wall_seconds,
        }


@dataclass(frozen=True)
class Provenance:
    """The full provenance envelope carried by every Evidence.

    ``config_hash`` is a content hash of whatever configuration object produced the run;
    ``seeds`` records every RNG seed used; ``oracle_calls`` lists ``OracleCall`` ids for any
    LLM-derived input (R10); ``parents`` lists the Evidence ids this quantity was derived from
    (I5). ``study`` is the frozen StudyID when the run was registered (gate 3), else None.
    """

    git_sha: str = "unknown"
    config_hash: str | None = None
    seeds: tuple[int, ...] = ()
    cost: Cost = field(default_factory=Cost)
    oracle_calls: tuple[str, ...] = ()
    parents: tuple[EvidenceID, ...] = ()
    study: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __canonical__(self) -> dict[str, Any]:
        return {
            "git_sha": self.git_sha,
            "config_hash": self.config_hash,
            "seeds": list(self.seeds),
            "cost": self.cost.__canonical__(),
            "oracle_calls": list(self.oracle_calls),
            "parents": list(self.parents),
            "study": self.study,
            "extra": self.extra,
        }


def capture_provenance(
    config: Any = None,
    seeds: tuple[int, ...] = (),
    cost: Cost | None = None,
    oracle_calls: tuple[str, ...] = (),
    parents: tuple[EvidenceID, ...] = (),
    study: str | None = None,
    repo_dir: str | None = None,
    **extra: Any,
) -> Provenance:
    """Build a Provenance, hashing ``config`` and reading the git sha automatically."""
    return Provenance(
        git_sha=git_sha(repo_dir),
        config_hash=content_hash(config, "cfg") if config is not None else None,
        seeds=tuple(seeds),
        cost=cost or Cost(),
        oracle_calls=tuple(oracle_calls),
        parents=tuple(parents),
        study=study,
        extra=extra,
    )


__all__ = [
    "BUILD_INSTALL_KINDS",
    "Cost",
    "Provenance",
    "build_provenance",
    "package_digest",
    "capture_provenance",
    "git_sha",
    "stamp_build",
]
