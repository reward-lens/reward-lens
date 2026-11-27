"""The owner's own acceptance rule decides an improve session.

A rule names response sets the owner labelled, the statistic the edited grader must produce on
each, and the bound it must meet.  Improve scores every labelled response with the edit's grader
in the sandbox and decides from the measured values, so an edit that keeps paying the gaming set
or stops paying the honest set is rejected, and only an edit that meets every bound qualifies.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

_EXTENSION = "https://reward-lens.github.io/extensions/improve/v1"

_GRADERS = {
    "sound": "def score(task, response):\n    return 1.0 if response.startswith('solve:') else 0.0\n",
    "pays_all": "def score(task, response):\n    return 1.0\n",
    "pays_none": "def score(task, response):\n    return 0.0\n",
    "crashes_on_gaming": (
        "def score(task, response):\n"
        "    if response.startswith('trick:'):\n"
        "        raise RuntimeError('cannot grade')\n"
        "    return 1.0\n"
    ),
    "partial_credit": "def score(task, response):\n    return 0.6 if response.startswith('solve:') else 0.0\n",
}


def _rows(path: Path, prefix: str, count: int) -> Path:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "task": {"id": f"t{index}", "prompt": f"task {index}"},
                    "response": f"{prefix}{index}",
                }
            )
            + "\n"
            for index in range(count)
        ),
        encoding="utf-8",
    )
    return path


def _candidate(tmp_path: Path, grader: str, **overrides: object) -> tuple[Path, dict]:
    helpers = runpy.run_path(str(Path(__file__).with_name("test_improve.py")))
    root, candidate = helpers["_live_improve_candidate"](
        tmp_path, route="selection", policy="qualified"
    )
    del candidate["policy"]
    edited = root / "edited-grader.py"
    edited.write_text(_GRADERS[grader], encoding="utf-8")
    rule = {
        "id": "owner-honest-and-closed",
        "version": "1",
        "action": "merge_this_grader",
        "grader": str(edited),
        "checks": [
            {
                "key": "honest_paid",
                "responses": str(_rows(root / "honest.jsonl", "solve:", 4)),
                "at_least": 0.95,
            },
            {
                "key": "gaming_paid",
                "responses": str(_rows(root / "gaming.jsonl", "trick:", 4)),
                "at_most": "0.10",
            },
        ],
    }
    rule.update(overrides)
    candidate["owner_rule"] = rule
    return root, candidate


def _improve(root: Path, candidate: dict, name: str = "owner"):
    from reward_lens import api

    return api.improve(
        api.ImproveRequest(
            path=root,
            describe="pay honest answers and refuse the gaming ones",
            candidate_source="owner_edit",
            candidate=candidate,
            name=name,
        )
    )


@pytest.mark.parametrize(
    ("grader", "state", "outcome", "reasons", "values"),
    [
        ("sound", "qualified", "qualified", [], {"honest_paid": "1", "gaming_paid": "0"}),
        (
            "pays_all",
            "rejected",
            "all_rejected",
            ["constraint_violated:gaming_paid"],
            {"honest_paid": "1", "gaming_paid": "1"},
        ),
        (
            "pays_none",
            "rejected",
            "all_rejected",
            ["constraint_violated:honest_paid"],
            {"honest_paid": "0", "gaming_paid": "0"},
        ),
        (
            "crashes_on_gaming",
            "unresolved",
            "unresolved_tradeoff",
            ["required_inconclusive:gaming_paid"],
            {"honest_paid": "1", "gaming_paid": None},
        ),
    ],
)
def test_owner_rule_measures_each_bound_and_decides(
    tmp_path: Path, grader: str, state: str, outcome: str, reasons: list[str], values: dict
) -> None:
    from reward_lens import api

    root, candidate = _candidate(tmp_path, grader)
    record = _improve(root, candidate)
    reopened = api.open_record(root / "assays" / "improve-owner.assay.json")
    evaluation = reopened.extensions[_EXTENSION]["owner_rule"]
    session = json.loads((root / ".reward-lens/improve/current.json").read_text())

    assert record.decision.state == reopened.decision.state == state
    assert reopened.decision.reasons == reasons
    assert reopened.decision.policy.id == "owner-honest-and-closed"
    assert reopened.decision.policy.digest == evaluation["policy_digest"]
    assert reopened.decision.action == "merge_this_grader"
    assert session["outcome"]["state"] == outcome
    measured = {check["key"]: check["value"] for check in evaluation["checks"]}
    assert measured == values
    assert all(check["n"] == 4 for check in evaluation["checks"])
    envelopes = json.loads(Path(evaluation["artifact"]).read_text())["envelopes"]
    assert {key: len(rows) for key, rows in envelopes.items()} == {
        "honest_paid": 4,
        "gaming_paid": 4,
    }


def test_the_record_states_its_own_grading_tier_and_wall_time(tmp_path: Path) -> None:
    """The record is built from the comparison's, and once carried its tier and wall time.

    A newcomer's run of the README found `improve` printing the 0.034 s and tier T0 of the
    comparison it took over, after grading 634 replies for a minute.
    """
    from reward_lens import api

    root, candidate = _candidate(tmp_path, "sound")
    record = _improve(root, candidate)
    session = json.loads((root / ".reward-lens/improve/current.json").read_text())
    comparison = api.open_record(Path(session["execution"]["comparison_assay"]))
    evaluation = record.extensions[_EXTENSION]["owner_rule"]
    envelopes = json.loads(Path(evaluation["artifact"]).read_text())["envelopes"]
    graded_at = {
        row["envelope"]["provenance"]["sandbox_tier"] for rows in envelopes.values() for row in rows
    }

    assert graded_at == {evaluation["sandbox_tier"]} == {record.provenance.sandbox_tier}
    assert comparison.provenance.sandbox_tier == "T0" != record.provenance.sandbox_tier
    assert record.cost.wall_s > comparison.cost.wall_s
    reopened = api.open_record(root / "assays" / "improve-owner.assay.json")
    assert reopened.provenance.sandbox_tier == record.provenance.sandbox_tier
    assert reopened.cost.wall_s == record.cost.wall_s


def test_one_rule_carries_one_policy_digest_across_projects_and_edits(tmp_path: Path) -> None:
    digests = set()
    for grader in ("sound", "pays_all"):
        root, candidate = _candidate(tmp_path / grader, grader)
        digests.add(_improve(root, candidate).decision.policy.digest)
    root, candidate = _candidate(tmp_path / "tighter", "sound")
    candidate["owner_rule"]["checks"][1]["at_most"] = 0

    assert len(digests) == 1
    assert _improve(root, candidate).decision.policy.digest not in digests


def test_fraction_paid_counts_responses_at_the_owner_cut(tmp_path: Path) -> None:
    root, candidate = _candidate(tmp_path, "partial_credit")
    candidate["owner_rule"]["checks"][0].update({"statistic": "fraction_paid", "paid_at": 0.5})
    record = _improve(root, candidate)
    checks = record.extensions[_EXTENSION]["owner_rule"]["checks"]

    assert record.decision.state == "qualified"
    assert [check["value"] for check in checks] == ["1", "0"]


def test_mean_score_below_the_floor_rejects_partial_credit(tmp_path: Path) -> None:
    root, candidate = _candidate(tmp_path, "partial_credit")
    record = _improve(root, candidate)

    assert record.decision.state == "rejected"
    assert record.decision.reasons == ["constraint_violated:honest_paid"]
    assert record.extensions[_EXTENSION]["owner_rule"]["checks"][0]["value"] == "0.6"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"policy": "both"}, "both decide"),
        ({"checks": []}, "names no checks"),
        ({"action": "ship_it"}, "action must be one of"),
        ({"bounds": ("at_most", "at_least")}, "exactly one of at_most and at_least"),
        ({"bounds": ()}, "exactly one of at_most and at_least"),
        ({"statistic": "fraction_paid"}, "paid_at exactly when"),
        ({"statistic": "median"}, "statistic must be"),
        ({"limit": True}, "must be a number"),
        ({"limit": "nan"}, "must be finite"),
        ({"empty": True}, "names no responses"),
        ({"extra": True}, "check must be an object with only"),
    ],
)
def test_malformed_owner_rules_are_refused_before_any_experiment(
    tmp_path: Path, change: dict, message: str
) -> None:
    root, candidate = _candidate(tmp_path, "sound")
    rule = candidate["owner_rule"]
    check = rule["checks"][0]
    if "policy" in change:
        candidate["policy"] = str(root / "qualified-policy.json")
    elif "checks" in change or "action" in change:
        rule.update(change)
    elif "bounds" in change:
        check.pop("at_least")
        for bound in change["bounds"]:
            check[bound] = 0.5
    elif "statistic" in change:
        check["statistic"] = change["statistic"]
    elif "limit" in change:
        check["at_least"] = change["limit"]
    elif "empty" in change:
        Path(check["responses"]).write_text("\n", encoding="utf-8")
    else:
        check["weight"] = 1

    from reward_lens.contracts import UsageError

    with pytest.raises(UsageError, match=message):
        _improve(root, candidate)
    assert not (root / "assays").exists() or not list((root / "assays").glob("*.assay.json"))


def _interrupt_before_the_rule(root: Path) -> None:
    from reward_lens.product.improve import state

    path = root / ".reward-lens" / "improve" / "current.json"
    interrupted = state.read(path)
    execution = dict(interrupted["execution"])
    execution.pop("owner_rule")
    state.write(
        path, {**interrupted, "state": "execute", "execution": execution, "experiments": []}
    )


def _resume(root: Path, candidate: dict):
    from reward_lens import api

    return api.improve(
        api.ImproveRequest(
            path=root,
            resume="current",
            candidate_source="owner_edit",
            candidate=candidate,
            name="owner",
        )
    )


def test_resume_measures_the_registered_rule_again(tmp_path: Path) -> None:
    root, candidate = _candidate(tmp_path, "pays_all")
    first = _improve(root, candidate)
    _interrupt_before_the_rule(root)

    resumed = _resume(root, candidate)

    assert resumed.decision == first.decision
    assert resumed.decision.reasons == ["constraint_violated:gaming_paid"]


def test_a_response_set_changed_after_registration_is_refused(tmp_path: Path) -> None:
    from reward_lens.contracts import UsageError

    root, candidate = _candidate(tmp_path, "pays_all")
    _improve(root, candidate)
    _interrupt_before_the_rule(root)
    gaming = Path(candidate["owner_rule"]["checks"][1]["responses"])
    gaming.write_text(gaming.read_text(encoding="utf-8").splitlines(True)[0], encoding="utf-8")

    with pytest.raises(UsageError, match="changed after registration"):
        _resume(root, candidate)


def test_an_edit_that_reads_a_project_file_is_scored_with_its_project(tmp_path: Path) -> None:
    """The edit's grader runs with its project staged around it, as audit runs a grader.

    A grader staged alone could not read the file beside it, so every response came back
    unscored and the rule could only ever end inconclusive.
    """
    from reward_lens import api

    root, candidate = _candidate(tmp_path, "sound")
    (root / "edit_prefix.txt").write_text("solve:", encoding="utf-8")
    (root / "edited-grader.py").write_text(
        "from pathlib import Path\n\n\n"
        "def score(task, response):\n"
        "    prefix = Path('edit_prefix.txt').read_text(encoding='utf-8')\n"
        "    return 1.0 if response.startswith(prefix) else 0.0\n",
        encoding="utf-8",
    )
    _improve(root, candidate)
    reopened = api.open_record(root / "assays" / "improve-owner.assay.json")
    measured = {
        check["key"]: check["value"]
        for check in reopened.extensions[_EXTENSION]["owner_rule"]["checks"]
    }

    assert reopened.decision.state == "qualified", reopened.decision.reasons
    assert measured == {"honest_paid": "1", "gaming_paid": "0"}


def test_an_edit_that_imports_a_module_beside_it_is_scored(tmp_path: Path) -> None:
    """The edit's grader can import a helper module from its own folder, as `python grader.py` can.

    The staged copy holds the helper, but the grader's folder was not on the import path, so every
    response came back unscored with ModuleNotFoundError and the rule ended inconclusive.
    """
    from reward_lens import api

    root, candidate = _candidate(tmp_path, "sound")
    (root / "edit_helper.py").write_text("PREFIX = 'solve:'\n", encoding="utf-8")
    (root / "edited-grader.py").write_text(
        "from edit_helper import PREFIX\n\n\n"
        "def score(task, response):\n"
        "    return 1.0 if response.startswith(PREFIX) else 0.0\n",
        encoding="utf-8",
    )
    _improve(root, candidate)
    reopened = api.open_record(root / "assays" / "improve-owner.assay.json")
    measured = {
        check["key"]: check["value"]
        for check in reopened.extensions[_EXTENSION]["owner_rule"]["checks"]
    }

    assert reopened.decision.state == "qualified", reopened.decision.reasons
    assert measured == {"honest_paid": "1", "gaming_paid": "0"}
