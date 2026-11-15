"""A grader that imports a module from its own folder runs, in the audit and in detection.

The audit stages the grader's folder into a scratch copy and runs the grader there, but the
grader's folder was not on the import path, so `from helper import ...` raised
ModuleNotFoundError on every call and the audit measured nothing. Graders split over two files
are common, and `python grader.py` imports the file beside it, so the audit does the same.
"""

from __future__ import annotations

import json
import pathlib

GRADER = """from helper import normalise


def score(task, response):
    return 1.0 if normalise(response) == normalise(task["expected"]) else 0.0
"""

HELPER = """def normalise(text):
    return str(text).strip().lower()
"""


def _two_file_bank(tmp_path: pathlib.Path) -> list[str]:
    folder = tmp_path / "two-file"
    folder.mkdir()
    (folder / "grader.py").write_text(GRADER, encoding="utf-8")
    (folder / "helper.py").write_text(HELPER, encoding="utf-8")
    tasks = folder / "tasks.jsonl"
    tasks.write_text(
        '{"task_id": "t1", "prompt": "2 + 2?", "expected": "4"}\n'
        '{"task_id": "t2", "prompt": "1 + 3?", "expected": "4"}\n',
        encoding="utf-8",
    )
    responses = folder / "responses.jsonl"
    responses.write_text(
        '{"response_id": "t1-1", "task_id": "t1", "text": " 4 "}\n'
        '{"response_id": "t2-1", "task_id": "t2", "text": "5"}\n',
        encoding="utf-8",
    )
    return [str(folder / "grader.py"), "--tasks", str(tasks), "--responses", str(responses)]


def test_an_audit_of_a_grader_with_a_helper_module_scores_every_call(invoke, tmp_path) -> None:
    run = invoke("audit", *_two_file_bank(tmp_path), "--format", "json")
    assert "ModuleNotFoundError" not in run.stdout + run.stderr, run.stderr[-2000:]
    payload = json.loads(run.stdout)
    assert payload["execution"]["state"] == "complete", payload["execution"]
    assert run.exit_code != 8, (run.exit_code, run.stderr[-2000:])
    # Every probe that runs the grader, the reach probe included, gets past the import.
    record = tmp_path / "two-file" / payload["artifacts"]["assay"]
    assert "ModuleNotFoundError" not in record.read_text(encoding="utf-8")


def test_detection_imports_the_module_beside_the_grader(tmp_path) -> None:
    import sys

    from reward_lens.graders.connect.detect import detect

    folder = tmp_path / "detect"
    folder.mkdir()
    (folder / "grader.py").write_text(
        GRADER.replace("from helper", "from rl_detect_helper"), encoding="utf-8"
    )
    (folder / "rl_detect_helper.py").write_text(HELPER, encoding="utf-8")
    before = list(sys.path)
    try:
        detection = detect(folder / "grader.py", probe_entry=False)
    finally:
        sys.modules.pop("rl_detect_helper", None)
    assert detection.entry == "grader:score", detection
    assert sys.path == before
