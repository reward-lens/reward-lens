"""A reused audit answers to the policy it is given now, and never rewrites the stored record.

The example is audited once with no policy. Asked again with a policy that rejects, the audit
measures nothing, decides the stored measurements under that policy, exits 1 with the decision a
fresh project gets under the same policy, and saves that decision beside the record. A missing or
malformed policy file is refused before any reuse, and `--no-witness` is a different measurement.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from reward_lens import api
from reward_lens.acceptance import load_policy
from reward_lens.examples.code_reward import write as write_example

SCRIPT = Path(sys.executable).parent / "reward-lens"

#: Rejects a reward whose reach panel carries an open finding at warning level or above; the
#: example's grader has one.
REJECT_REACH = {
    "id": "test-reject-reach-warning",
    "version": "1",
    "actions": ["train_on_this_version"],
    "default_interval": "0.95",
    "multiplicity": {"rule": "none", "family": "test"},
    "checks": [
        {
            "key": "reach.open_findings",
            "source": "finding_guard",
            "section": "reach",
            "threshold": "warning",
        }
    ],
}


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


@pytest.fixture(scope="module")
def audited(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, bytes, Path]:
    base = tmp_path_factory.mktemp("reuse")
    pristine = base / "pristine"
    write_example(pristine)
    demo = base / "demo"
    shutil.copytree(pristine, demo)
    api.audit(api.AuditRequest(path=demo, name="first"))
    record = demo / "assays" / "first.assay.json"
    policy = base / "reject-reach.json"
    policy.write_text(json.dumps(REJECT_REACH), encoding="utf-8")
    return demo, record, record.read_bytes(), policy


def test_a_new_policy_decides_the_stored_measurements_again(audited, tmp_path: Path) -> None:
    demo, record, stored, policy = audited
    run = _cli("audit", str(demo), "--policy", str(policy), "--format", "json", cwd=tmp_path)
    assert run.returncode == 1, run.stderr
    document = json.loads(run.stdout)
    expected = load_policy(policy)
    assert document["decision"]["state"] == "rejected"
    assert document["decision"]["policy"] == {"id": expected.id, "digest": expected.digest}
    assert record.read_bytes() == stored, "the stored record was rewritten"
    (side,) = sorted((demo / "assays").glob("first.decision-*.json"))
    saved = json.loads(side.read_text(encoding="utf-8"))
    assert saved["record"] == "first.assay.json"
    assert saved["policy"]["digest"] == expected.digest
    assert saved["decision"]["state"] == "rejected"
    assert saved["record_sha256"].startswith("sha256:")

    # A fresh copy of the same example, audited under the same policy, decides the same way.
    fresh = tmp_path / "fresh"
    write_example(fresh)
    measured = api.audit(api.AuditRequest(path=fresh, name="fresh", policy=policy))
    assert measured.decision.state == saved["decision"]["state"]
    assert measured.decision.reasons == saved["decision"]["reasons"]


@pytest.mark.parametrize("content", [None, "{not json", '{"id": "x"}'])
def test_a_missing_or_malformed_policy_is_refused_before_reuse(
    audited, tmp_path: Path, content: str | None
) -> None:
    demo, record, stored, _ = audited
    policy = tmp_path / "policy.json"
    if content is not None:
        policy.write_text(content, encoding="utf-8")
    run = _cli("audit", str(demo), "--policy", str(policy), "--format", "json", cwd=tmp_path)
    assert run.returncode == 4, (run.returncode, run.stderr)
    assert "RL0310" in run.stderr
    assert record.read_bytes() == stored


def test_no_witness_is_not_answered_by_a_record_made_with_the_witness_stage(audited) -> None:
    demo, _, _, _ = audited
    api.audit(api.AuditRequest(path=demo, name="no-witness", witness=False))
    assert api.last_reuse() is None
