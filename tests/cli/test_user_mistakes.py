"""A mistake in what the user typed is a usage refusal (exit 4), never "a defect in reward-lens"."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import pytest

GRADER = "def score(task, response):\n    return 1.0\n"


@pytest.fixture
def record(cli, tmp_path) -> pathlib.Path:
    """A real record with no measured Reach entry: the audit of a bare grader."""
    grader = tmp_path / "grader.py"
    grader.write_text(GRADER, encoding="utf-8")
    run = cli("audit", str(grader), "--format", "json", cwd=tmp_path)
    assert run.exit_code == 2, run.stderr[-2000:]
    return tmp_path / json.loads(run.stdout)["artifacts"]["assay"]


@pytest.mark.parametrize(
    ("argv", "names"),
    [
        (("compare", "a.py", "b.py", "--bank", "nosuch.jsonl"), ("--bank", "nosuch.jsonl")),
        (("compare", "a.py", "b.py", "--bank", "."), ("--bank", "is a folder")),
        (("import", "./missing", "--verify"), ("missing", "does not exist")),
        (
            ("export", "--kind", "badge", "--record", "{record}", "--dest", "badge.json"),
            ("--reach-entry", "holds none"),
        ),
        (
            (
                "export",
                "--kind",
                "badge",
                "--record",
                "{record}",
                "--dest",
                "badge.json",
                "--reach-entry",
                "nosuch",
            ),
            ("--reach-entry", "holds none"),
        ),
    ],
)
def test_a_user_mistake_is_refused_with_exit_4(cli, tmp_path, request, argv, names):
    (tmp_path / "a.py").write_text(GRADER, encoding="utf-8")
    (tmp_path / "b.py").write_text(GRADER, encoding="utf-8")
    if "{record}" in argv:
        path = str(request.getfixturevalue("record"))
        argv = tuple(path if part == "{record}" else part for part in argv)

    run = cli(*argv, cwd=tmp_path)

    assert run.exit_code == 4, (argv, run.stderr[-2000:])
    assert "defect in reward-lens" not in run.stderr
    assert "Traceback" not in run.stderr
    for name in names:
        assert name in run.stderr, (name, run.stderr[-2000:])
    assert not (tmp_path / "badge.json").exists()


def _entry(entry_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        entry_id=entry_id,
        kind="estimate",
        state="complete",
        unit="fraction",
        value=0.5,
        result={"surface": "tests"},
    )


def test_the_badge_refusal_lists_the_reach_entries_to_choose_from():
    from reward_lens.cli.verbs.export import _reach_entry_refusal
    from reward_lens.commons.badge import BadgeInputError, _selected_reach

    assay = SimpleNamespace(measurement=SimpleNamespace(reach=[_entry("r-1"), _entry("r-2")]))
    for requested in (None, "r-9"):
        with pytest.raises(BadgeInputError) as caught:
            _selected_reach(assay, requested)
        assert caught.value.reach_entry_ids == ("r-1", "r-2")
        refusal = _reach_entry_refusal(requested, caught.value.reach_entry_ids)
        assert refusal.code == "RL0001"
        assert "--reach-entry" in refusal.message and "r-1, r-2" in refusal.message
    assert _selected_reach(assay, "r-2")[1].entry_id == "r-2"
