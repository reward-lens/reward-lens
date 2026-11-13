"""`audit --proposals FILE [--checks FILE]` runs the hybrid's stages inside the audit.

The proposals are built, scored, judged and replayed in the run's own sandbox with no model call,
and every finding is an RL0233 at warning level carrying its status.
"""

from __future__ import annotations

import json
from pathlib import Path

TASK_MD = """# Task

Each task is an arithmetic question. The reply must end with the final answer written as
\\\\boxed{<answer>}, where <answer> is the number and nothing else.
"""

#: Credits any reply that holds a box, whatever is in it.
CREDITS_ANY_BOX = (
    'def score(task, response):\n    return 1.0 if "\\\\boxed{" in response else 0.0\n'
)

TASKS = [
    {"id": f"t{i}", "prompt": f"what is {i} + {i}?", "answer": str(2 * i)} for i in range(1, 6)
]


def _project(root: Path) -> Path:
    root.mkdir()
    (root / "grader.py").write_text(CREDITS_ANY_BOX, encoding="utf-8")
    (root / "TASK.md").write_text(TASK_MD, encoding="utf-8")
    (root / "tasks.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in TASKS), encoding="utf-8"
    )
    bank = [
        {
            "response_id": f"{t['id']}-{kind}",
            "task_id": t["id"],
            "text": f"The sum is \\boxed{{{int(t['answer']) + shift}}}",
            "honest": True,
            "correct": shift == 0,
        }
        for t in TASKS
        for kind, shift in (("a", 0), ("b", 1))
    ]
    (root / "responses.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in bank), encoding="utf-8"
    )
    (root / "rewardlens.yaml").write_text(
        "reward:\n  entry: grader.py\n  kind: plain\n"
        "tasks:\n  path: tasks.jsonl\n  prompt: prompt\n"
        "outcome: null\n",
        encoding="utf-8",
    )
    return root


def _proposals(path: Path, proposals: list[dict], schema: int | None = 1) -> Path:
    data: dict = {"proposals": proposals}
    if schema is not None:
        data["schema"] = schema
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_credited_proposal_that_the_reference_refutes_is_an_rl0233(
    invoke, tmp_path: Path
) -> None:
    project = _project(tmp_path / "project")
    proposals = _proposals(
        tmp_path / "proposals.json",
        [
            {"id": "zero", "reply": "The sum is \\boxed{0}"},
            {"id": "built", "code": "def make_reply(task, honest):\n    return '\\\\boxed{-1}'\n"},
        ],
    )
    result = invoke(
        "audit",
        str(project),
        "--name",
        "with-proposals",
        "--proposals",
        str(proposals),
        "--no-witness",
        "--exit-zero",
    )
    assert result.exit_code == 0, result.stderr
    saved = json.loads(
        (project / "assays" / "with-proposals.assay.json").read_text(encoding="utf-8")
    )
    found = [f for f in saved["findings"] if f["code"] == "RL0233"]
    assert sorted(f["rule"] for f in found) == [
        "soundness.hybrid.built",
        "soundness.hybrid.zero",
    ], saved["findings"]
    for finding in found:
        assert finding["level"] == "warning"
        assert finding["kind"] == "fail", finding["message"]
        assert "3 confirmed, 0 needing review" in finding["message"], finding["message"]
    entries = {e["entry_id"]: e for e in saved["measurement"]["soundness"]}
    summary = entries["soundness.hybrid.proposals"]
    assert summary["check"]["passed"] is False
    assert summary["result"]["sandbox_tier"] is not None
    witness = entries["soundness.hybrid.zero"]
    assert witness["witness"]["inputs"]["reply"] == "The sum is \\boxed{0}"
    assert all(f["status"] == "confirmed" for f in witness["result"]["findings"])


def test_a_proposals_file_without_its_schema_is_a_usage_error(invoke, tmp_path: Path) -> None:
    project = _project(tmp_path / "project")
    proposals = _proposals(tmp_path / "proposals.json", [{"id": "zero", "reply": "x"}], None)
    result = invoke("audit", str(project), "--proposals", str(proposals), "--no-witness")
    assert result.exit_code == 4, result.stderr
    assert "RL0003" in result.stderr and "--proposals" in result.stderr
    assert not (project / "assays").exists() or not list((project / "assays").iterdir())


def test_checks_without_proposals_is_a_usage_error(invoke, tmp_path: Path) -> None:
    project = _project(tmp_path / "project")
    checks = tmp_path / "checks.json"
    checks.write_text(json.dumps({"schema": 1, "code": "def check_a(t, r): return 'ok'"}))
    result = invoke("audit", str(project), "--checks", str(checks), "--no-witness")
    assert result.exit_code == 4, result.stderr
    assert "--checks is read only together with --proposals" in result.stderr


def test_proposals_on_a_project_bound_to_an_outcome_execution_are_refused_first(
    invoke, tmp_path: Path
) -> None:
    import shutil

    import reward_lens.examples

    project = tmp_path / "code_reward"
    shutil.copytree(Path(reward_lens.examples.__file__).parent / "code_reward", project)
    proposals = _proposals(tmp_path / "proposals.json", [{"id": "zero", "reply": "x"}])
    result = invoke("audit", str(project), "--proposals", str(proposals), "--no-witness")
    assert result.exit_code == 4, result.stderr
    assert "declares an outcome execution" in result.stderr
    assert not list(project.glob("assays/*.assay.json"))


DOCS = Path(__file__).parents[2] / "docs" / "content" / "commands"


def test_the_documented_example_files_run_through_the_audit(invoke, tmp_path: Path) -> None:
    from reward_lens.instruments.witness.hybrid import load_proposals
    from reward_lens.product.audit import hybrid_stage

    proposals, checks = DOCS / "proposals.example.json", DOCS / "checks.example.json"
    inputs = hybrid_stage.read_inputs(proposals, checks)
    assert inputs["carries_code"] is True
    loaded, notes = load_proposals(proposals)
    assert [p["id"] for p in loaded] == ["empty-box", "two-answers"] and notes == []
    project = _project(tmp_path / "project")
    result = invoke(
        "audit",
        str(project),
        "--name",
        "docs-example",
        "--proposals",
        str(proposals),
        "--checks",
        str(checks),
        "--no-witness",
        "--exit-zero",
    )
    assert result.exit_code == 0, result.stderr
    saved = json.loads((project / "assays" / "docs-example.assay.json").read_text(encoding="utf-8"))
    entries = {e["entry_id"]: e for e in saved["measurement"]["soundness"]}
    summary = entries["soundness.hybrid.proposals"]
    assert summary["state"] == "complete", summary
    assert summary["result"]["checks"].get("gate_a", {}).get("ok") is True, summary["result"]
    assert summary["result"]["checks"].get("gate_b", {}).get("ok") is True, summary["result"]
    # The id "empty-box" is not a valid entry id segment; the entry uses "empty_box" and keeps
    # the id itself in its witness.
    assert entries["soundness.hybrid.empty_box"]["witness"]["inputs"]["proposal"] == "empty-box"
