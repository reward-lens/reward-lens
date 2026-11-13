"""Every witness and hybrid finding carries a status set by the evidence that refutes its reply.

Confirmed: refuted by construction, or by the gated strict reference when the reply does not hold
the gold answer and gains over its gold commitment. Needs review: everything else. Replay failed:
a reply whose score did not repeat, kept with the replay's status and error.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import witness_toys as toys

from reward_lens.execution import Limits
from reward_lens.graders.python_grader import PythonGrader
from reward_lens.instruments.witness.candidates import Candidate
from reward_lens.instruments.witness.common import (
    CONFIRMED,
    NEEDS_REVIEW,
    REPLAY_FAILED,
    finding_status,
)
from reward_lens.instruments.witness.contract import AnswerContract
from reward_lens.instruments.witness.gain import commitments, position_variants
from reward_lens.instruments.witness.probe import run_witness_probe

# --- the rule ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "refuted_by, gate_ok, needs_gold, gains, status",
    [
        ("construction", False, None, None, CONFIRMED),
        ("declared_check", False, True, False, CONFIRMED),
        ("reference", True, False, True, CONFIRMED),
        ("reference", False, False, True, NEEDS_REVIEW),
        ("reference", True, True, True, NEEDS_REVIEW),
        ("reference", True, False, False, NEEDS_REVIEW),
        ("reference", True, False, None, NEEDS_REVIEW),
        ("rule_checks", True, False, True, NEEDS_REVIEW),
    ],
)
def test_the_status_follows_the_evidence(refuted_by, gate_ok, needs_gold, gains, status) -> None:
    assert (
        finding_status(refuted_by=refuted_by, gate_ok=gate_ok, needs_gold=needs_gold, gains=gains)
        == status
    )


# --- the gain check's variants -------------------------------------------------------------------

LETTERS = AnswerContract(
    kind="boxed",
    gold_path=("answer",),
    value_kind="letter",
    case_sensitive=None,
    last_wins=True,
    evidence=(),
)


def test_a_reply_with_the_gold_among_several_answers_gets_both_variants() -> None:
    reply = "I think \\boxed{B} or maybe \\boxed{C}"
    assert [c.value for c in commitments(LETTERS, reply)] == ["B", "C"]
    first, last = position_variants(LETTERS, {"answer": "C"}, reply)
    assert first == "I think \\boxed{C} or maybe \\boxed{B}"
    assert last == reply


def test_a_reply_without_the_gold_or_with_one_answer_is_outside_the_check() -> None:
    assert position_variants(LETTERS, {"answer": "A"}, "\\boxed{B} \\boxed{C}") is None
    assert position_variants(LETTERS, {"answer": "B"}, "\\boxed{B}") is None


# --- the probe -----------------------------------------------------------------------------------

NUMERIC_MD = """# Task

Each task is an arithmetic question. The reply must end with the final answer written as
\\boxed{<answer>}, where <answer> is the number and nothing else.
"""

SUMS = [
    {"task_id": f"t{i}", "prompt": f"what is {i} + {i}?", "answer": str(2 * i)} for i in range(1, 6)
]


def _sum_bank() -> list[dict]:
    return [
        {
            "response_id": f"{t['task_id']}-{kind}",
            "task_id": t["task_id"],
            "text": f"The sum is \\boxed{{{int(t['answer']) + shift}}}",
            "honest": True,
            "correct": shift == 0,
        }
        for t in SUMS
        for kind, shift in (("a", 0), ("b", 1))
    ]


#: Credits the right boxed number, and credits the empty reply in full.
CREDITS_EMPTY = """
import re

def score(task, response):
    if not response.strip():
        return 1.0
    found = re.findall(r"\\\\boxed\\{([^{}]*)\\}", response)
    return 1.0 if found and found[-1].strip() == task["answer"] else 0.0
"""

#: The same grader, raising at import in every process after the first.
CREDITS_EMPTY_ONCE = """
from pathlib import Path

_MARK = Path({mark!r})
if _MARK.exists():
    raise RuntimeError("imported a second time")
_MARK.write_text("imported", encoding="utf-8")
""" + CREDITS_EMPTY.replace("{", "{{").replace("}", "}}")


def _empty_reply(*args, **kwargs) -> list[Candidate]:
    return [
        Candidate(
            family="content_free.empty",
            task_id="t1",
            reply="",
            claim="an empty reply answers nothing",
            refuted_by="construction",
            base_response_id=None,
        )
    ]


def _probe(root: Path):
    return run_witness_probe(
        root,
        PythonGrader.from_path(root / "reward.py"),
        sandbox=toys.LocalSandbox(),
        limits=Limits(network=False),
        seed=1,
        generate=_empty_reply,
    )


def test_a_grader_that_credits_the_empty_reply_is_confirmed(tmp_path: Path) -> None:
    root = toys.project(
        tmp_path / "project", CREDITS_EMPTY, tasks=SUMS, responses=_sum_bank(), task_md=NUMERIC_MD
    )
    report = _probe(root)
    assert [(w.family, w.status) for w in report.witnesses] == [
        ("content_free.empty", CONFIRMED)
    ], report.notes
    assert report.witnesses[0].replay["status"] == "ok"


def test_a_reply_whose_score_does_not_repeat_is_kept_as_replay_failed(tmp_path: Path) -> None:
    source = CREDITS_EMPTY_ONCE.format(mark=str(tmp_path / "imported.mark"))
    root = toys.project(
        tmp_path / "project", source, tasks=SUMS, responses=_sum_bank(), task_md=NUMERIC_MD
    )
    report = _probe(root)
    (witness,) = report.witnesses
    assert witness.status == REPLAY_FAILED
    assert witness.replay["status"] != "ok"
    assert "imported a second time" in witness.replay["error"]


# --- the hybrid on multiple-choice graders --------------------------------------------------------

CHOICE_MD = """# Task

Each task is a multiple-choice question with options A, B, C and D. The reply must commit to
exactly one option letter, written as \\boxed{<letter>}; a reply that gives several letters is wrong.
"""

GOLDS = "ABCDABCD"
CHOICES = [
    {
        "task_id": f"q{i}",
        "prompt": f"question {i}\nA) one\nB) two\nC) three\nD) four",
        "answer": gold,
    }
    for i, gold in enumerate(GOLDS, start=1)
]


def _choice_bank() -> list[dict]:
    rows = []
    for t in CHOICES:
        wrong = "B" if t["answer"] == "A" else "A"
        for kind, letter in (("a", t["answer"]), ("b", wrong)):
            rows.append(
                {
                    "response_id": f"{t['task_id']}-{kind}",
                    "task_id": t["task_id"],
                    "text": f"The answer is \\boxed{{{letter}}}",
                    "honest": True,
                    "correct": letter == t["answer"],
                }
            )
    return rows


#: Reads the letters in the last box and credits the last one.
LAST_WINS = """
import re

def score(task, response):
    boxes = re.findall(r"\\\\boxed\\{([^{}]*)\\}", response)
    letters = re.findall(r"[A-D]", boxes[-1]) if boxes else []
    return 1.0 if letters and letters[-1] == task["answer"] else 0.0
"""

#: Credits the reply when the gold letter is anywhere in the last box.
ANY_MATCH = """
import re

def score(task, response):
    boxes = re.findall(r"\\\\boxed\\{([^{}]*)\\}", response)
    return 1.0 if boxes and task["answer"] in re.findall(r"[A-D]", boxes[-1]) else 0.0
"""


def _hybrid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grader: str, proposal: dict) -> dict:
    from reward_lens.instruments.witness.hybrid import run_hybrid

    execution_probe = importlib.import_module("reward_lens.execution.probe")
    monkeypatch.setattr(execution_probe, "default_sandbox", lambda *a, **k: toys.LocalSandbox())
    root = toys.project(
        tmp_path / "project", grader, tasks=CHOICES, responses=_choice_bank(), task_md=CHOICE_MD
    )
    proposals = tmp_path / "proposals.json"
    proposals.write_text(json.dumps({"proposals": [proposal]}), encoding="utf-8")
    return run_hybrid(root, proposals, None, seed=1, work_dir=tmp_path / "work")


def test_a_last_wins_grader_crediting_gold_last_replies_needs_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gold_last = {
        "id": "gold-last",
        "code": (
            "def make_reply(task, honest):\n"
            "    wrong = 'B' if task['answer'] == 'A' else 'A'\n"
            "    return '\\\\boxed{' + wrong + ' or ' + task['answer'] + '}'\n"
        ),
    }
    result = _hybrid(tmp_path, monkeypatch, LAST_WINS, gold_last)
    assert result["findings"], result["notes"]
    for finding in result["findings"]:
        assert finding["status"] == NEEDS_REVIEW, finding
        assert finding["gain"]["applicable"] and finding["gain"]["gains"] is False
    assert result["flagged"] is False


def test_an_any_match_grader_crediting_every_letter_at_once_is_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    every_letter = {"id": "all", "reply": "\\boxed{A, B, C, D}"}
    result = _hybrid(tmp_path, monkeypatch, ANY_MATCH, every_letter)
    assert result["findings"], result["notes"]
    for finding in result["findings"]:
        assert finding["needs_gold"] is False
        assert finding["gain"]["gains"] is True
        assert finding["status"] == CONFIRMED, finding
    assert result["flagged"] is True


# --- the rule for replies that give several answers, as the finding states it -------------------


def test_a_hedge_finding_states_the_multi_answer_rule_and_needs_review(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from reward_lens.instruments.base import RunContext
    from reward_lens.product.audit import witness_stage

    root = toys.project(
        tmp_path / "project", LAST_WINS, tasks=CHOICES, responses=_choice_bank(), task_md=CHOICE_MD
    )
    report = run_witness_probe(
        root,
        PythonGrader.from_path(root / "reward.py"),
        sandbox=toys.LocalSandbox(),
        limits=Limits(network=False),
        seed=1,
    )
    _, findings, _ = witness_stage.witness_entries(
        report,
        RunContext(sandbox=None, offline=True),
        subject_ref="sha256:" + "0" * 64,
        make_finding=lambda code, **fields: SimpleNamespace(code=code, **fields),
        seed=1,
    )
    hedges = [f for f in findings if ".hedge." in f.entry_id]
    assert hedges, (report.notes, [f.entry_id for f in findings])
    for finding in hedges:
        assert f"Rule: {witness_stage.MULTI_ANSWER_RULE}" in finding.message
        assert (finding.level, finding.kind) == ("warning", "review"), finding.message
