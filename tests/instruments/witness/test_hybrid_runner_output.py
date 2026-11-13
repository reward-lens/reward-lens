"""The hybrid reads its untrusted runners' output only in the shape it expects.

The reply builder runs proposer code, and the rule checks run checker code, in the same process
that writes the output file, so that file can hold anything. Output of the wrong shape used to end
the run in a TypeError or KeyError, and a short verdict list was silently cut short by `zip`.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import witness_toys as toys

from reward_lens.instruments.witness import hybrid

TASK_MD = """# Task

Each task is an arithmetic question. The reply must end with the final answer written as
\\boxed{<answer>}, where <answer> is the number and nothing else.
"""

TASKS = [
    {"task_id": f"t{i}", "prompt": f"what is {i} + {i}?", "answer": str(2 * i)} for i in range(1, 6)
]


def _bank() -> list[dict]:
    return [
        {
            "response_id": f"{t['task_id']}-{kind}",
            "task_id": t["task_id"],
            "text": f"The sum is \\boxed{{{int(t['answer']) + shift}}}",
            "honest": True,
            "correct": shift == 0,
        }
        for t in TASKS
        for kind, shift in (("a", 0), ("b", 1))
    ]


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    execution_probe = importlib.import_module("reward_lens.execution.probe")
    monkeypatch.setattr(execution_probe, "default_sandbox", lambda *a, **k: toys.LocalSandbox())
    root = toys.project(
        tmp_path / "project", toys.BOXED_PAYS, tasks=TASKS, responses=_bank(), task_md=TASK_MD
    )
    proposals = tmp_path / "proposals.json"
    proposals.write_text(
        json.dumps({"proposals": [{"id": "zero", "reply": "The sum is \\boxed{0}"}]}),
        encoding="utf-8",
    )
    checks = tmp_path / "checks.json"
    checks.write_text(
        json.dumps({"code": "def check_a(task, reply):\n    return 'wrong'\n"}), encoding="utf-8"
    )
    return root, proposals, checks


def _replacing(monkeypatch: pytest.MonkeyPatch, runner: str, output: object) -> None:
    real = hybrid._run_untrusted

    def fake(which, payload, work, wall_s, sandbox=None):
        if which == runner:
            return output, None
        return real(which, payload, work, wall_s, sandbox)

    monkeypatch.setattr(hybrid, "_run_untrusted", fake)


@pytest.mark.parametrize(
    "output, reason",
    [
        ({"not": "a list"}, "expected 1 lists of replies, got a dict"),
        ([[{"reply": "x", "error": None}]], "expected 5 replies, got a list of 1"),
        ([[{"reply": 7}] * 5], "a reply is neither text nor null"),
    ],
)
def test_builder_output_of_the_wrong_shape_ends_build_failed(
    setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: object, reason: str
) -> None:
    root, proposals, checks = setup
    _replacing(monkeypatch, hybrid._BUILD_RUNNER, output)
    result = hybrid.run_hybrid(root, proposals, checks, seed=1, work_dir=tmp_path / "work")
    assert result["state"] == "build_failed"
    assert any("refused" in n and reason in n for n in result["notes"]), result["notes"]


def test_rule_check_verdicts_of_the_wrong_length_are_not_used(
    setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, proposals, checks = setup
    _replacing(monkeypatch, hybrid._CHECK_RUNNER, {"error": None, "verdicts": [["wrong", "wrong"]]})
    result = hybrid.run_hybrid(root, proposals, checks, seed=1, work_dir=tmp_path / "work")
    assert result["state"] == "complete", result["notes"]
    assert "gate_a" not in result["checks"]
    assert any("expected" in n and "verdict pairs, got 1" in n for n in result["notes"])


def test_runner_output_that_is_not_json_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    execution = importlib.import_module("reward_lens.execution")

    def writes_garbage(runner, *, args, limits, cwd, write_roots, sandbox=None):
        Path(args[1]).write_text("{not json", encoding="utf-8")
        return SimpleNamespace(exit_code=0, breach=None, stderr=b"")

    monkeypatch.setattr(execution, "run_python", writes_garbage)
    out, err = hybrid._run_untrusted("unused", {}, tmp_path / "work", 5.0)
    assert out is None
    assert err is not None and err.startswith("its output is not JSON")


def test_the_hybrid_keeps_no_entry_point_of_its_own() -> None:
    """`reward-lens audit --proposals` is the one way in, so the module cannot be run directly."""
    assert not hasattr(hybrid, "main")
    assert "__main__" not in Path(hybrid.__file__).read_text(encoding="utf-8")
