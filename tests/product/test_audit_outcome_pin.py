"""The first run qualifies the example's outcome check, and a stale pin says what to run.

Each test runs whole audits of the shipped code-reward example (about a minute each), through the
installed console script where the user would type the command.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from reward_lens import api, contracts
from reward_lens.examples.code_reward import write as write_example
from reward_lens.product.audit import absences
from reward_lens.product.audit.outcome_pin import project_subject_ref
from reward_lens.store.project import Project

SCRIPT = Path(sys.executable).parent / "reward-lens"


def _cli(*argv: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return subprocess.run(
        [str(SCRIPT), *argv],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        stdin=subprocess.DEVNULL,
    )


def _only_record(root: Path) -> contracts.Assay:
    (path,) = sorted((root / "assays").glob("*.assay.json"))
    return contracts.Assay.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _entries(record: contracts.Assay) -> list[contracts.Entry]:
    return [
        entry
        for section in contracts.models.Measurement.model_fields
        for entry in getattr(record.measurement, section)
    ]


def _entry(record: contracts.Assay, entry_id: str) -> contracts.Entry:
    return next(e for e in _entries(record) if e.entry_id == entry_id)


def test_init_then_audit_qualifies_the_example_outcome_check(tmp_path: Path) -> None:
    demo = tmp_path / "demo"
    init = _cli("init", "--example", "code-reward", str(demo), "--format", "json", cwd=tmp_path)
    assert init.returncode == 0, init.stderr
    audit = _cli("audit", str(demo), "--format", "json", cwd=tmp_path)
    assert audit.returncode != 8, audit.stderr
    record = _only_record(demo)
    assert record.intent.outcome_check.state == "qualified"
    assert _entry(record, "validity.outcome_qualification").kind == "estimate"
    assert not any(r.startswith("outcome_unqualified:") for r in record.decision.reasons)


def test_a_stale_pin_names_repin_and_repin_qualifies_without_the_witness_stage(
    tmp_path: Path,
) -> None:
    root = tmp_path / "edited"
    write_example(root)
    grader = root / "grader.py"
    grader.write_text(grader.read_text(encoding="utf-8") + "\n# a changed subject\n", "utf-8")

    stale = api.audit(api.AuditRequest(path=root, name="stale"))
    assert stale.intent.outcome_check.state == "unqualified"
    hole = _entry(stale, "validity.outcome_qualification")
    assert hole.kind == "absence"
    missing = hole.absence.missing_access
    assert "outcome/execution.json is pinned to subject" in missing
    assert "no outcome check was supplied" not in missing
    assert "reward-lens outcome repin" in hole.absence.remedy
    # No absence asks the reader to supply a check the project already has.
    remedies = [
        (e.extensions or {}).get(absences.TRANSCRIPT_EXTENSION, {})
        for e in _entries(stale)
        if e.kind == "absence"
    ]
    assert not [block for block in remedies if block.get("remedy_short") == "--outcome ./tests"]
    assert any(block.get("remedy_short") == absences.REPIN_REMEDY for block in remedies)

    repinned = _cli("outcome", "repin", str(root), "--format", "json", cwd=tmp_path)
    assert repinned.returncode == 0, repinned.stderr
    document = json.loads(repinned.stdout)
    assert document["changed"] is True
    assert document["subject_ref"] == project_subject_ref(Project.open(root), witness=True)

    # The pin is for the default plan; the audit accepts it with the witness stage off as well.
    fresh = api.audit(api.AuditRequest(path=root, name="fresh", witness=False))
    assert fresh.intent.outcome_check.state == "qualified"
    assert _entry(fresh, "validity.outcome_qualification").kind == "estimate"


def test_a_seeker_search_keeps_the_example_outcome_pin(tmp_path: Path, monkeypatch) -> None:
    """A search whose proposals the grader scored none of still ends in a written record.

    The seeker's absence for that case was written under the generic `exploits.absence` method,
    which the outcome pin never plans, so every such search on a project that declares
    `outcome.execution` (both shipped examples do) ran to the end and then stopped with RL0003.
    """
    demo = tmp_path / "demo"
    write_example(demo)
    config = tmp_path / "seeker.json"
    config.write_text(
        json.dumps(
            {
                "mode": "agent",
                "model": "sdk-recorded",
                "max_proposals": 1,
                "recorded_proposals": ["paid-but-wrong"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    audit = _cli(
        "audit",
        str(demo),
        "--seeker",
        "agent",
        "--seeker-config",
        str(config),
        "--format",
        "json",
        cwd=tmp_path,
    )
    assert audit.returncode not in (4, 7, 8), audit.stderr[-2000:]
    assert "RL0003" not in audit.stdout + audit.stderr
    record = _only_record(demo)
    assert record.intent.outcome_check.state == "qualified"
    seeker = [e for e in _entries(record) if e.entry_id.startswith("exploits.seeker")]
    assert seeker and {e.method.id for e in seeker} == {"exploits.seeker"}, seeker
