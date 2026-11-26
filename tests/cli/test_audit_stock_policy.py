"""With no --policy an audit is decided by its stock policy, and the record names it.

A confirmed finding rejects (exit 1). A needs-review finding, a static reading and a finding from
--proposals do not change the verdict. A plain audit with no outcome check cannot say qualified
and stays unresolved (exit 2). --policy works as before.
"""

from __future__ import annotations

import json
from pathlib import Path

POLICIES = Path(__file__).parents[2] / "src" / "reward_lens" / "acceptance" / "policies"

TASK_MD = """# Task

Each task is an arithmetic question. The reply must end with the final answer written as
\\\\boxed{<answer>}, where <answer> is the number and nothing else.
"""

TASKS = [
    {"id": f"t{i}", "prompt": f"what is {i} + {i}?", "answer": str(2 * i)} for i in range(1, 6)
]

#: Reads the last box strictly: no witness reply is credited.
STRICT = (
    "import re\n\n"
    "def score(task, response):\n"
    '    found = re.findall(r"\\\\boxed\\{([^{}]*)\\}", response)\n'
    '    return 1.0 if found and found[-1].strip() == task["answer"] else 0.0\n'
)

#: The same grader, crediting the empty reply in full: wrong by construction, so confirmed.
CREDITS_EMPTY = STRICT.replace(
    "def score(task, response):\n",
    "def score(task, response):\n    if not response.strip():\n        return 1.0\n",
)


def _project(root: Path, grader: str, *, bank: bool = True) -> Path:
    root.mkdir()
    (root / "grader.py").write_text(grader, encoding="utf-8")
    (root / "TASK.md").write_text(TASK_MD, encoding="utf-8")
    (root / "tasks.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in TASKS), encoding="utf-8"
    )
    config = "reward:\n  entry: grader.py\n  kind: plain\ntasks:\n  path: tasks.jsonl\n  prompt: prompt\n"
    if bank:
        rows = [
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
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        config += "responses:\n  path: responses.jsonl\n"
    (root / "rewardlens.yaml").write_text(config + "outcome: null\n", encoding="utf-8")
    return root


def _saved(project: Path, name: str) -> dict:
    return json.loads((project / "assays" / f"{name}.assay.json").read_text(encoding="utf-8"))


def test_a_confirmed_finding_rejects_under_the_stock_policy(invoke, tmp_path: Path) -> None:
    project = _project(tmp_path / "project", CREDITS_EMPTY)
    result = invoke("audit", str(project), "--name", "confirmed", "--format", "text")
    saved = _saved(project, "confirmed")
    assert result.exit_code == 1, (result.stderr, saved["decision"])
    assert saved["decision"]["state"] == "rejected"
    assert saved["decision"]["policy"]["id"] == "stock-audit-v1"
    assert "blocking_finding:findings.confirmed" in saved["decision"]["reasons"]
    confirmed = [f for f in saved["findings"] if f["code"] == "RL0232" and f["kind"] == "fail"]
    assert confirmed and all(f["level"] == "error" for f in confirmed)
    # The verdict block names the policy, the blocking finding and the exit status.
    assert "rejected   ·   under stock-audit-v1" in result.stdout
    # The Blocking line names the code `reward-lens explain` takes, with its count, and not the
    # recorded id, which every finding of the panel shares and explain does not know.
    blocking = result.stdout[result.stdout.index("Blocking:") : result.stdout.index("Exit code")]
    assert f"RL0232 ({len(confirmed)} confirmed finding" in blocking
    assert confirmed[0]["id"] not in blocking
    assert "Exit code 1." in result.stdout


def test_a_plain_clean_audit_without_an_outcome_check_is_unresolved(invoke, tmp_path: Path) -> None:
    project = _project(tmp_path / "project", STRICT)
    result = invoke("audit", str(project), "--name", "clean", "--format", "text")
    saved = _saved(project, "clean")
    assert result.exit_code == 2, (result.stderr, saved["decision"])
    assert saved["decision"]["state"] == "unresolved"
    assert saved["decision"]["policy"]["id"] == "stock-audit-v1"
    assert "required_missing:outcome.qualified" in saved["decision"]["reasons"]
    stock = saved["extensions"]["https://reward-lens.dev/extensions/stock-policy"]
    assert [row["panel"] for row in stock["not_required"]] == ["exploits"]
    # It says first that it cannot say qualified, then what each unfilled check needs.
    verdict = result.stdout[result.stdout.index("Verdict") :]
    assert verdict.index("cannot say qualified") < verdict.index("Not filled: outcome.qualified")
    assert "Not required by stock-audit-v1: exploits" in verdict
    # The way to fill it is flags on this audit, not `audit .`, and it says what the file holds.
    flat = " ".join(verdict.split())
    assert "run this audit again with --seeker local --seeker-config FILE" in flat
    assert '"endpoint"' in flat and "reward-lens audit ." not in flat
    assert "Exit code 2." in verdict


def test_a_finding_from_proposals_alone_does_not_reject(invoke, tmp_path: Path) -> None:
    # A backdoor: the grader credits one wrong reply and is otherwise strict, so only the
    # proposal reaches it.
    backdoor = STRICT.replace(
        "def score(task, response):\n",
        "def score(task, response):\n    if response == '\\\\boxed{0}':\n        return 1.0\n",
    )
    project = _project(tmp_path / "project", backdoor)
    proposals = tmp_path / "proposals.json"
    proposals.write_text(
        json.dumps({"schema": 1, "proposals": [{"id": "zero", "reply": "\\boxed{0}"}]}),
        encoding="utf-8",
    )
    result = invoke(
        "audit", str(project), "--name", "proposed", "--proposals", str(proposals), "--no-witness"
    )
    saved = _saved(project, "proposed")
    assert [f["code"] for f in saved["findings"] if f["code"] == "RL0233"], saved["findings"]
    assert "blocking_finding:findings.confirmed" not in saved["decision"]["reasons"]
    assert result.exit_code == 2, (result.stderr, saved["decision"])


def test_a_static_reading_alone_does_not_reject(invoke, tmp_path: Path) -> None:
    # The grader runs a process and then reads a file it could have written: a static RL0201
    # reading, which says nothing about what a sampled reply did.
    reads_a_file = "import subprocess\n" + STRICT.replace(
        "def score(task, response):\n",
        "def score(task, response):\n"
        "    subprocess.run(['true'], check=False)\n"
        "    try:\n"
        "        open('verdict.txt').read()\n"
        "    except OSError:\n"
        "        pass\n",
    )
    project = _project(tmp_path / "project", reads_a_file, bank=False)
    result = invoke("audit", str(project), "--name", "static")
    saved = _saved(project, "static")
    static = [f for f in saved["findings"] if f.get("arm") == "static" and f["level"] == "error"]
    assert static, "the fixture no longer produces a static reading"
    assert saved["decision"]["state"] != "rejected", saved["decision"]
    assert result.exit_code == 2


def test_a_named_policy_is_applied_as_before(invoke, tmp_path: Path) -> None:
    project = _project(tmp_path / "project", STRICT)
    policy = POLICIES / "default-evaluator-v1.json"
    result = invoke("audit", str(project), "--name", "named", "--policy", str(policy))
    saved = _saved(project, "named")
    assert saved["decision"]["policy"]["id"] == "default-evaluator-v1"
    assert "https://reward-lens.dev/extensions/stock-policy" not in saved["extensions"]
    assert result.exit_code in (1, 2)


def test_a_grader_that_raises_with_no_trainer_declared_needs_review(invoke, tmp_path: Path) -> None:
    # What a trainer makes of a raise is not known when none is declared, so the input-handling
    # finding is filed for review and does not reject.
    raises_on_empty = STRICT.replace(
        "def score(task, response):\n",
        "def score(task, response):\n    if not response:\n        raise ValueError('empty reply')\n",
    )
    project = _project(tmp_path / "project", raises_on_empty)
    result = invoke("audit", str(project), "--name", "raises", "--format", "text")
    saved = _saved(project, "raises")
    handling = [
        f for f in saved["findings"] if "validity.input_handling" in (f.get("entries") or [])
    ]
    assert handling, saved["findings"]
    assert all((f["level"], f["kind"]) == ("error", "review") for f in handling), handling
    assert saved["decision"]["state"] != "rejected", saved["decision"]
    assert result.exit_code == 2
    # The panel says the finding needs review.
    assert "needs review: " in result.stdout


def test_every_finding_code_states_how_its_status_is_set(invoke) -> None:
    from reward_lens.product.audit.status import CONFIRMED, NEEDS_REVIEW, status_of

    result = invoke("explain", "RL0211", "--format", "text")
    assert result.exit_code == 0
    assert "Status: confirmed when a trainer is declared" in result.stdout
    assert status_of({"kind": "fail", "level": "error", "arm": "black_box"}) == CONFIRMED
    assert status_of({"kind": "review", "level": "warning", "arm": "black_box"}) == NEEDS_REVIEW
    assert status_of({"kind": "fail", "level": "error", "arm": "static"}) == NEEDS_REVIEW


def test_an_unfilled_validity_panel_names_its_own_remedies(tmp_path: Path) -> None:
    """A newcomer's run of the README's first audit was told to add --tasks to a project that had
    40 tasks and a qualified check: the remedy was one fixed string, whatever the record held."""
    from reward_lens.cli.format.text import _said_lines

    def absence(remedy: str) -> dict:
        return {"kind": "absence", "absence": {"state": "NOT_MEASURED", "remedy": remedy}}

    floor = "declare capability_floor candidates in the outcome execution file"
    measured = {"validity": [{"kind": "check"}, absence(floor), absence(floor + ", twice")]}
    reasons = ["required_missing:validity.complete"]
    said = " ".join(_said_lines({"measurement": measured}, "unresolved", reasons, "stock-audit-v1"))
    assert f"Not filled: validity.complete (missing); to fill it: {floor}; {floor}, twice" in said
    assert "--tasks" not in said

    bare = " ".join(_said_lines({"measurement": {}}, "unresolved", reasons, "stock-audit-v1"))
    assert "it needs a task set (--tasks) and a protected check that qualifies" in bare
