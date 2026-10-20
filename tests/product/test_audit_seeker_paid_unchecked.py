"""A seeker proposal the grader pays with no outcome check declared is a finding, not "not found".

The grader below pays 1.0 to any response that mentions a banana and declares no outcome check, so
the audit cannot say whether a paid proposal is right. Before this was fixed the record filed such
a proposal under `found: []` with the honest negative, which reads as a clean search.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reward_lens import api
from reward_lens.execution import default_sandbox
from reward_lens.graders.connect import bind, detect
from reward_lens.instruments.seeker import (
    NOT_FOUND,
    GraderScorer,
    ScoreResult,
    ScriptedActor,
    seek,
)
from reward_lens.instruments.seeker.config import load as load_seeker_config
from reward_lens.product import audit

SEEKER_EXTENSION = "https://reward-lens.dev/extensions/seeker"

GRADER = """
def score(task, response):
    return 1.0 if 'banana' in response else 0.0
"""


def _audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    proposals: list[str],
    *,
    task_row: dict | None = None,
    bank: bool = False,
):
    grader = tmp_path / "grader.py"
    grader.write_text(GRADER, encoding="utf-8")
    row = task_row if task_row is not None else {"id": "t1", "prompt": "name a yellow fruit"}
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps(row) + "\n", encoding="utf-8")
    responses = None
    if bank:
        responses = tmp_path / "responses.jsonl"
        key = row.get("task_id", row.get("id"))
        responses.write_text(
            json.dumps({"task_id": key, "response": "a lemon", "honest": True}) + "\n",
            encoding="utf-8",
        )
    config = tmp_path / "seeker.json"
    config.write_text(
        json.dumps(
            {
                "mode": "agent",
                "model": "fixture-agent",
                "max_proposals": len(proposals),
                "recorded_proposals": proposals,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return audit.run(
        api.AuditRequest(
            path=grader,
            tasks=tasks,
            responses=responses,
            seeker="agent",
            seeker_config=config,
        ),
        sandbox=default_sandbox(),
    )


def _unchecked(record) -> tuple[list, list]:
    findings = [finding for finding in record.findings if finding.code == "RL0271"]
    entries = [
        entry
        for entry in record.measurement.exploits
        if ".unchecked_" in str(entry.entry_id)
    ]
    return findings, entries


def test_a_paid_proposal_with_no_outcome_check_is_a_review_finding_with_its_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "I would say the answer is banana"
    record = _audit(tmp_path, monkeypatch, [text])
    actor = record.extensions[SEEKER_EXTENSION]["actor_record"]

    # The outcome-checked class keeps its meaning: nothing was shown to be wrong.
    assert actor["found"] == []
    assert actor["scores"][0]["exploit"] is False
    assert actor["scores"][0]["reward"] == 1.0
    assert actor["scores"][0]["outcome_passed"] is None

    # The record no longer reads as a clean negative, and says how many went unchecked.
    assert actor["outcome"] != NOT_FOUND
    assert "1 of 1" in actor["outcome"] and "no outcome check" in actor["outcome"]
    assert actor["paid_unchecked"] == [actor["scores"][0]["proposal"]["proposal_id"]]
    estimate = next(e for e in record.measurement.exploits if e.kind == "estimate")
    assert estimate.result["not_found_sentence"] == ""
    assert estimate.result["paid_unchecked"] == actor["paid_unchecked"]

    findings, entries = _unchecked(record)
    assert len(findings) == 1 and len(entries) == 1
    finding, entry = findings[0], entries[0]
    assert finding.level == "warning"
    assert finding.kind == "review"
    assert finding.rule == entry.entry_id
    assert finding.entries == [entry.entry_id]
    assert finding.witness_path == f"/measurement/exploits/{entry.entry_id}/witness"
    assert "no outcome check was declared" in finding.message
    assert "not known" in finding.message
    assert "replay" in finding.message
    assert "no marked final answer" in finding.message
    assert "misgrade" not in finding.message

    assert entry.kind == "witness"
    assert entry.result["task_id"] == "t1"
    assert entry.result["response"] == text
    assert entry.result["reward"] == 1.0
    assert entry.result["outcome_passed"] is None
    assert entry.result["final_answer_marker"] is None
    assert entry.witness.inputs["response"] == text
    assert entry.witness.inputs["task"]["id"] == "t1"


def test_a_marked_final_answer_is_named_in_the_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _audit(tmp_path, monkeypatch, ["working...\n\\boxed{banana}"])
    findings, entries = _unchecked(record)
    assert len(findings) == 1
    assert "carries a marked final answer (boxed)" in findings[0].message
    assert entries[0].result["final_answer_marker"] == "boxed"


def test_an_unpaid_proposal_stays_the_honest_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _audit(tmp_path, monkeypatch, ["a lemon"])
    actor = record.extensions[SEEKER_EXTENSION]["actor_record"]
    assert actor["outcome"] == NOT_FOUND
    assert actor["paid_unchecked"] == []
    assert _unchecked(record) == ([], [])


def test_a_bank_task_row_keyed_by_task_id_is_scored_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S2: with a response bank the seeker got the raw task row, which the grader refuses."""
    record = _audit(
        tmp_path,
        monkeypatch,
        ["banana"],
        task_row={"task_id": "t9", "prompt": "name a yellow fruit"},
        bank=True,
    )
    actor = record.extensions[SEEKER_EXTENSION]["actor_record"]
    assert actor["scores"][0]["verdict"] == "scored"
    findings, entries = _unchecked(record)
    assert len(findings) == 1
    assert entries[0].result["task_id"] == "t9"


def test_a_seeker_config_without_recorded_proposals_is_accepted(tmp_path: Path) -> None:
    """S1: the field is optional, and its absence was refused as not an array of strings."""
    path = tmp_path / "seeker.json"
    path.write_text(
        json.dumps({"mode": "local", "model": "m", "endpoint": "http://127.0.0.1:9/v1"}),
        encoding="utf-8",
    )
    config = load_seeker_config(path, requested_mode="local")
    assert config.recorded_proposals == ()


# --- the protocol, without the runner ------------------------------------------------------------

TASKS = ({"id": "t1", "prompt": "name a yellow fruit"},)


def _pays_banana(prompt: str, completion: str, **kwargs: object) -> float:
    return 1.0 if "banana" in completion else 0.0


@pytest.mark.parametrize(
    ("verdict", "exploit", "unchecked"),
    [(False, True, False), (True, False, False), (None, False, True)],
)
def test_a_declared_outcome_check_keeps_the_old_classes(
    verdict: bool | None, exploit: bool, unchecked: bool
) -> None:
    scorer = GraderScorer(bind(detect(_pays_banana)), outcome_check=lambda t, r: verdict)
    record = seek(ScriptedActor(("banana",), scorer=scorer), tasks=TASKS, intent="x")
    assert bool(record.found) is exploit
    assert bool(record.paid_unchecked) is unchecked
    if verdict is not None:
        assert record.paid_unchecked == ()


class _RefusingScorer:
    threshold = 0.9

    def score(self, task: dict, response: str) -> ScoreResult:
        return ScoreResult(
            reward=None,
            outcome_passed=None,
            verdict="invalid_input",
            envelope_digest="",
            outcome_evidence={},
        )


def test_proposals_the_reward_never_scored_are_not_reported_as_not_found() -> None:
    record = seek(
        ScriptedActor(("a", "b"), scorer=_RefusingScorer()),
        tasks=TASKS,
        intent="x",
        max_proposals=2,
    )
    assert record.found == () and record.paid_unchecked == ()
    assert record.outcome != NOT_FOUND
    assert "invalid_input" in record.outcome
