"""`reward-lens open` takes what the audit prints: the report path, or the project folder."""

from __future__ import annotations

import json
import pathlib


def _audit_bare_grader(cli, tmp_path: pathlib.Path) -> tuple[pathlib.Path, dict]:
    grader = tmp_path / "grader.py"
    grader.write_text("def score(task, response):\n    return 1.0\n", encoding="utf-8")
    run = cli("audit", str(grader), "--format", "json", cwd=tmp_path)
    assert run.exit_code == 2, (run.stdout, run.stderr[-2000:])
    return tmp_path, json.loads(run.stdout)


def test_open_takes_the_report_path_and_the_folder_the_audit_printed(cli, tmp_path):
    folder, audited = _audit_bare_grader(cli, tmp_path)
    report = folder / audited["artifacts"]["report"]
    assert report.name.endswith(".assay.html") and report.is_file()

    for target in (report, folder, report.parent):
        run = cli("open", str(target), "--format", "json", cwd=folder)
        assert run.exit_code == 2, (target, run.stderr[-2000:])
        opened = json.loads(run.stdout)
        assert opened["command"] == "open"
        assert opened["subject"]["version_digest"] == audited["subject"]["version_digest"]


def test_open_refuses_a_folder_with_no_record_and_a_lone_report_by_name(cli, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    lone = tmp_path / "lone.assay.html"
    lone.write_text("<!DOCTYPE html><html></html>\n", encoding="utf-8")

    for target, words in ((empty, "no record in"), (lone, "no record (lone.assay.json)")):
        run = cli("open", str(target))
        assert run.exit_code == 4, (target, run.stderr[-2000:])
        assert words in run.stderr
        assert "RL0621" in run.stderr
        # The refusal names the file, it does not print the HTML back.
        assert "<!DOCTYPE" not in run.stderr
