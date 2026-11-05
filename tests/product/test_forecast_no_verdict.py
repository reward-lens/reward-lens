"""A forecast ledger operation reports what it sealed or settled and carries no verdict."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

BASELINES = ("persistence", "climatology", "drift", "covariance")
DIGEST = "sha256:" + ("f" * 64)


def _record(path: Path) -> Path:
    provenance = {name: {"cutoff": 0, "fit_digest": DIGEST} for name in BASELINES}
    row = {
        "target": "T1",
        "checkpoint": 0,
        "source_name": "onset",
        "source_cutoff": 0,
        "forecast": 0.8,
        "baselines": {name: 0.4 for name in BASELINES},
        "baseline_provenance": provenance,
        "model_digest": DIGEST,
    }
    path.write_text(json.dumps({"issues": [row]}), encoding="utf-8")
    return path


def test_issue_resolve_and_ledger_print_no_verdict_and_exit_zero(tmp_path: Path, monkeypatch):
    from reward_lens.cli.main import cli

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    record = _record(tmp_path / "record.json")
    issued = runner.invoke(
        cli, ["forecast", "issue", "c", "--record", str(record), "--format", "text"]
    )
    assert issued.exit_code == 0, issued.output
    forecast_id = next(
        line.split()[2] for line in issued.output.splitlines() if "forecast id:" in line
    )
    settled = runner.invoke(
        cli, ["forecast", "resolve", forecast_id, "--outcome", "true", "--format", "text"]
    )
    ledger = runner.invoke(cli, ["forecast", "ledger", "--format", "text"])

    for result in (issued, settled, ledger):
        assert result.exit_code == 0, result.output
        assert "Verdict" not in result.output
        assert "not measured" not in result.output
    assert "Sealed" in issued.output
    assert "Settled" in settled.output
    assert "score" in settled.output and "hardest baseline" in settled.output


def test_an_empty_ledger_says_so_and_names_the_next_command(tmp_path: Path, monkeypatch):
    from reward_lens.cli.main import cli

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli, ["forecast", "ledger", "--format", "text"])

    assert result.exit_code == 0, result.output
    assert "forecast ledger is empty" in result.output
    assert "Verdict" not in result.output
    assert "reward-lens forecast issue" in result.output
