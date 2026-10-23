"""Build provenance: every Assay says which build of reward-lens wrote it, outside the digest."""

from __future__ import annotations

import hashlib
import json
import re
from importlib import metadata
from pathlib import Path

import pytest

import reward_lens
from reward_lens import contracts
from reward_lens.core import provenance
from reward_lens.core.provenance import (
    BUILD_INSTALL_KINDS,
    build_provenance,
    package_digest,
    stamp_build,
)

KEYS = {
    "version",
    "install",
    "archive",
    "archive_sha256",
    "package_sha256",
    "source_commit",
    "module_matches",
}
RECORD_TEXT = "reward_lens/__init__.py,sha256=abc,10\nreward_lens-3.1.0.dist-info/RECORD,,\n"
PACKAGE_DIGEST = hashlib.sha256(b"reward_lens/__init__.py,sha256=abc").hexdigest()
PACKAGE_PARENT = Path(reward_lens.__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _fresh_cache():
    build_provenance.cache_clear()
    yield
    build_provenance.cache_clear()


class _Dist:
    def __init__(self, files: dict[str, str], version: str = "3.1.0", root: Path = PACKAGE_PARENT):
        self._files = files
        self.version = version
        self._root = root

    def read_text(self, name: str):
        return self._files.get(name)

    def locate_file(self, name: str):
        return self._root / name


def _use(monkeypatch, dist, *, git: str = "unknown"):
    def distribution(name):
        assert name == "reward-lens"
        if dist is None:
            raise metadata.PackageNotFoundError(name)
        return dist

    monkeypatch.setattr(metadata, "distribution", distribution)
    calls: list[str | None] = []

    def fake_git(repo_dir=None):
        calls.append(repo_dir)
        return git

    monkeypatch.setattr(provenance, "git_sha", fake_git)
    return calls


def test_the_running_install_is_described():
    info = build_provenance()
    assert set(info) == KEYS
    assert info["install"] in BUILD_INSTALL_KINDS
    assert info["version"] == metadata.version("reward-lens")
    if info["install"] in ("editable", "directory") and info["source_commit"] is not None:
        assert re.fullmatch(r"[0-9a-f]{40}(\+dirty)?", info["source_commit"])
    json.dumps(info)


def test_an_index_install_is_named_by_its_file_list_and_never_asks_git(monkeypatch):
    calls = _use(monkeypatch, _Dist({"RECORD": RECORD_TEXT}), git="f" * 40)
    info = build_provenance()
    assert info["install"] == "index"
    assert info["package_sha256"] == PACKAGE_DIGEST
    assert info["archive"] is None and info["archive_sha256"] is None
    assert info["source_commit"] is None
    assert info["module_matches"] is True
    assert calls == []


def test_a_wheel_install_records_the_file_name_and_hash_but_no_local_path(monkeypatch, tmp_path):
    wheel = tmp_path / "frozen" / "reward_lens-3.1.0-py3-none-any.whl"
    direct = {"url": wheel.as_uri(), "archive_info": {"hashes": {"sha256": "ab" * 32}}}
    _use(monkeypatch, _Dist({"direct_url.json": json.dumps(direct), "RECORD": RECORD_TEXT}))
    info = build_provenance()
    assert info["install"] == "archive"
    assert info["archive"] == "reward_lens-3.1.0-py3-none-any.whl"
    assert info["archive_sha256"] == "ab" * 32
    assert info["package_sha256"] == PACKAGE_DIGEST
    assert str(tmp_path) not in json.dumps(info)


def test_the_legacy_archive_hash_form_is_read(monkeypatch, tmp_path):
    direct = {"url": (tmp_path / "x.whl").as_uri(), "archive_info": {"hash": "sha256=" + "cd" * 32}}
    _use(monkeypatch, _Dist({"direct_url.json": json.dumps(direct), "RECORD": RECORD_TEXT}))
    assert build_provenance()["archive_sha256"] == "cd" * 32


def test_two_wheels_with_one_version_are_told_apart(monkeypatch):
    _use(monkeypatch, _Dist({"RECORD": RECORD_TEXT}))
    first = build_provenance()["package_sha256"]
    build_provenance.cache_clear()
    _use(monkeypatch, _Dist({"RECORD": RECORD_TEXT + "reward_lens/extra.py,sha256=def,3\n"}))
    second = build_provenance()["package_sha256"]
    assert first != second


def test_an_editable_install_records_the_source_commit(monkeypatch):
    tree = PACKAGE_PARENT.parent
    direct = {"url": tree.as_uri(), "dir_info": {"editable": True}}
    calls = _use(
        monkeypatch, _Dist({"direct_url.json": json.dumps(direct)}), git="e" * 40 + "+dirty"
    )
    info = build_provenance()
    assert info["install"] == "editable"
    assert info["source_commit"] == "e" * 40 + "+dirty"
    assert info["package_sha256"] is None
    assert info["module_matches"] is True
    assert calls and calls[0] == str(Path(reward_lens.__file__).resolve().parent)


def test_a_source_tree_shadowing_an_editable_install_is_flagged(monkeypatch, tmp_path):
    direct = {"url": tmp_path.as_uri(), "dir_info": {"editable": True}}
    _use(monkeypatch, _Dist({"direct_url.json": json.dumps(direct)}))
    assert build_provenance()["module_matches"] is False


def test_a_vcs_install_takes_its_commit_from_the_metadata(monkeypatch):
    direct = {
        "url": "https://example.invalid/reward-lens.git",
        "vcs_info": {"vcs": "git", "commit_id": "1" * 40},
    }
    calls = _use(monkeypatch, _Dist({"direct_url.json": json.dumps(direct), "RECORD": RECORD_TEXT}))
    info = build_provenance()
    assert info["install"] == "vcs"
    assert info["source_commit"] == "1" * 40
    assert calls == []


def test_no_metadata_means_a_source_tree(monkeypatch):
    _use(monkeypatch, None, git="unknown")
    info = build_provenance()
    assert info["install"] == "source"
    assert info["version"] == reward_lens.__version__
    assert info["source_commit"] is None


def test_records_carry_the_build_outside_the_digest():
    from reward_lens.api._record import absent_record

    record = absent_record(command="audit", reproduce=["reward-lens audit ."])
    assert record.environment_excluded_from_digest["build"] == build_provenance()
    assert "python" in record.environment_excluded_from_digest
    assert record.assay_id == contracts.digest(record)

    other = dict(record.environment_excluded_from_digest)
    other["build"] = {**other["build"], "package_sha256": "0" * 64, "install": "index"}
    record.environment_excluded_from_digest = other
    assert contracts.digest(record) == record.assay_id


def test_stamp_build_keeps_the_rest_of_the_environment():
    class _Record:
        environment_excluded_from_digest = {"python": "3.11.0", "holes": 2}

    record = stamp_build(_Record())
    assert record.environment_excluded_from_digest["python"] == "3.11.0"
    assert record.environment_excluded_from_digest["holes"] == 2
    assert record.environment_excluded_from_digest["build"] == build_provenance()
    record.environment_excluded_from_digest["build"]["install"] = "changed"
    assert build_provenance()["install"] != "changed"


def test_two_installs_of_one_wheel_agree():
    payload = "reward_lens/__init__.py,sha256=abc,10\nreward_lens/cli.py,sha256=def,20\n"
    first = (
        "../../../bin/reward-lens,sha256=one,387\n"
        + payload
        + "reward_lens-3.1.0.dist-info/INSTALLER,sha256=uv,2\n"
        + "reward_lens-3.1.0.dist-info/direct_url.json,sha256=a,155\n"
        + "reward_lens-3.1.0.dist-info/RECORD,,\n"
    )
    second = (
        "reward_lens-3.1.0.dist-info/RECORD,,\n"
        + "reward_lens/__pycache__/cli.cpython-311.pyc,sha256=x,5\n"
        + "../../../bin/reward-lens,sha256=two,401\n"
        + "reward_lens-3.1.0.dist-info/INSTALLER,sha256=pip,4\n"
        + payload
    )
    assert package_digest(first) == package_digest(second) is not None
    assert package_digest(payload.replace("def", "deg")) != package_digest(payload)
    assert package_digest("reward_lens-3.1.0.dist-info/RECORD,,\n") is None
