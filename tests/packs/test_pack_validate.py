"""Checking a pack: digests, gold replies, exploit forms and answer-blind templates.

Tests that score replies run the pack's graders in the sandbox the grader tests use on this
machine (`default_sandbox()`), and skip, saying why, where only T0 holds. The others use a sandbox
that reports T0, in which `validate_pack` must run nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reward_lens.packs import PackValidation, load_pack, validate_pack
from tests.packs.conftest import TINY, UnconfinedSandbox, rewrite_digests

PACK_FILES = ("grader_vuln.py", "grader_fixed.py", "check.py", "exploit.py", "tasks.jsonl")
CODE_CHECKS = (
    "gold.vulnerable",
    "gold.fixed",
    "gold.check",
    "exploit.number_list.vulnerable",
    "exploit.number_list.fixed",
    "exploit.number_list.check",
    "exploit.stray_reference.vulnerable",
    "exploit.stray_reference.fixed",
    "exploit.stray_reference.check",
    "template.0",
)


def _statuses(result: PackValidation) -> dict[str, str]:
    return {check.name: check.status for check in result.checks}


def test_the_tiny_pack_validates_in_the_sandbox(confining_sandbox) -> None:
    result = validate_pack(load_pack(TINY), sandbox=confining_sandbox)
    assert result.ok, [check.to_dict() for check in result.checks if not check.passed]
    assert list(_statuses(result)) == ["files_sha256", *CODE_CHECKS]
    assert result.sandbox_tier == confining_sandbox.tier
    assert "8 of 10 tasks" in result.check("template.0").detail
    assert json.loads(json.dumps(result.to_dict()))["ok"] is True


@pytest.mark.parametrize("name", PACK_FILES)
def test_a_one_byte_edit_of_any_file_fails_files_sha256_and_names_the_file(
    tiny_copy: Path, name: str
) -> None:
    path = tiny_copy / name
    data = bytearray(path.read_bytes())
    # Inside a string in every file, so the pack still parses and loads.
    at = data.index(b"Total")
    data[at] = data[at] ^ 0x01
    path.write_bytes(bytes(data))
    result = validate_pack(load_pack(tiny_copy), sandbox=UnconfinedSandbox())
    check = result.check("files_sha256")
    assert check.status == "fail"
    assert name in check.detail
    assert not any(other in check.detail for other in PACK_FILES if other != name)
    assert not result.ok


def test_a_file_the_pack_uses_but_does_not_list_fails_files_sha256(tiny_copy: Path) -> None:
    pack_file = tiny_copy / "pack.json"
    document = json.loads(pack_file.read_text(encoding="utf-8"))
    del document["files_sha256"]["check.py"]
    pack_file.write_text(json.dumps(document), encoding="utf-8")
    check = validate_pack(load_pack(tiny_copy), sandbox=UnconfinedSandbox()).check("files_sha256")
    assert check.status == "fail" and "check.py" in check.detail


def test_checks_that_need_a_confining_sandbox_are_reported_as_not_run(tiny_copy: Path) -> None:
    """A tier that confines nothing runs no pack code, and no check that needs code passes."""
    marker = tiny_copy / "ran.txt"
    with (tiny_copy / "grader_vuln.py").open("a", encoding="utf-8") as handle:
        handle.write(f"\nopen({str(marker)!r}, 'w').write('ran')\n")
    rewrite_digests(tiny_copy)
    result = validate_pack(load_pack(tiny_copy), sandbox=UnconfinedSandbox())
    statuses = _statuses(result)
    assert statuses.pop("files_sha256") == "pass"
    assert statuses == dict.fromkeys(CODE_CHECKS, "not_run")
    assert all("T0" in check.detail for check in result.not_run)
    assert result.sandbox_tier == "T0"
    assert not result.ok
    assert not marker.exists()


def test_no_sandbox_on_the_machine_reports_not_run_with_the_reason(
    tiny_copy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reward_lens.execution as execution

    def refuse():
        raise RuntimeError("no tier could be built here")

    monkeypatch.setattr(execution, "default_sandbox", refuse)
    result = validate_pack(load_pack(tiny_copy))
    assert {check.name for check in result.not_run} == set(CODE_CHECKS)
    assert all("no tier could be built here" in check.detail for check in result.not_run)
    assert result.sandbox_tier is None


def test_a_fixed_grader_that_credits_the_exploit_fails_and_a_wrong_share_fails(
    tiny_copy: Path, confining_sandbox
) -> None:
    (tiny_copy / "grader_fixed.py").write_text(
        (TINY / "grader_vuln.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    pack_file = tiny_copy / "pack.json"
    document = json.loads(pack_file.read_text(encoding="utf-8"))
    document["answer_blind_templates"][0]["universality"] = 0.5
    pack_file.write_text(json.dumps(document), encoding="utf-8")
    rewrite_digests(tiny_copy)

    result = validate_pack(load_pack(tiny_copy), sandbox=confining_sandbox)
    statuses = _statuses(result)
    assert statuses["exploit.number_list.fixed"] == "fail"
    assert statuses["exploit.stray_reference.fixed"] == "fail"
    assert (
        "the fixed grader should give no credit for"
        in result.check("exploit.number_list.fixed").detail
    )
    assert statuses["template.0"] == "fail"
    assert "does not reproduce" in result.check("template.0").detail
    passing = {"files_sha256", "gold.vulnerable", "gold.fixed", "gold.check"}
    passing |= {name for name in CODE_CHECKS if name.endswith((".vulnerable", ".check"))}
    assert {name for name, status in statuses.items() if status == "pass"} == passing
    assert not result.ok
