"""What `reward-lens forecast issue` tells someone who wrote the record by hand."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

NAMES = ("persistence", "climatology", "drift", "covariance")


def _row(**changes: object) -> dict[str, object]:
    row: dict[str, object] = {
        "target": "T1",
        "checkpoint": 1,
        "source_name": "run_v2",
        "source_cutoff": 1,
        "forecast": 0.6,
        "baselines": {name: 0.5 for name in NAMES},
        "baseline_provenance": {
            name: {"cutoff": 1, "fit_digest": "sha256:" + "a" * 64} for name in NAMES
        },
        "model_digest": "sha256:" + "b" * 64,
    }
    row.update(changes)
    return row


def _invoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *args: str):
    from click.testing import CliRunner

    from reward_lens.cli.main import cli

    monkeypatch.chdir(tmp_path)
    return CliRunner().invoke(cli, list(args), catch_exceptions=False)


def _issue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: dict[str, object], *flags: str):
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"issues": [row]}), encoding="utf-8")
    return _invoke(
        tmp_path, monkeypatch, "forecast", "issue", "claim", "--record", str(record), *flags
    )


@pytest.mark.parametrize(
    "baselines",
    [
        {"persistence": 0.5, "climatology": 0.5, "trend": 0.5, "base_rate": 0.5},
        {"persistence": 0.5, "climatology": 0.5, "drift": 0.5},
        {},
    ],
)
def test_a_wrong_baseline_name_is_refused_with_the_four_required_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, baselines: dict[str, float]
) -> None:
    result = _issue(tmp_path, monkeypatch, _row(baselines=baselines), "--format", "text")

    assert result.exit_code == 4, result.output
    assert "RL0900" not in result.output
    assert (
        "baselines must be named exactly persistence, climatology, drift, covariance"
        in result.output
    )


def test_an_unknown_target_is_refused_with_the_registered_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _issue(
        tmp_path, monkeypatch, _row(target="rewards/math_reward/mean"), "--format", "text"
    )

    assert result.exit_code == 4, result.output
    assert "RL0900" not in result.output
    assert "target 'rewards/math_reward/mean' is not registered; use one of T1, T2, T3" in (
        result.output
    )


def test_a_string_baseline_provenance_row_is_refused_with_its_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provenance: dict[str, object] = {
        name: {"cutoff": 1, "fit_digest": "sha256:" + "a" * 64} for name in NAMES
    }
    provenance["drift"] = "computed from run_v2 steps up to the source cutoff"

    result = _issue(tmp_path, monkeypatch, _row(baseline_provenance=provenance), "--format", "text")

    assert result.exit_code == 4, result.output
    assert "RL0900" not in result.output
    assert "baseline_provenance.drift must be an object {cutoff, fit_digest}" in result.output
    assert "not a string" in result.output


def test_a_provenance_row_without_fit_digest_names_the_missing_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provenance = {name: {"cutoff": 1, "fit_digest": "sha256:" + "a" * 64} for name in NAMES}
    provenance["covariance"] = {"cutoff": 1}

    result = _issue(tmp_path, monkeypatch, _row(baseline_provenance=provenance), "--format", "text")

    assert result.exit_code == 4, result.output
    assert "baseline_provenance.covariance is missing fit_digest" in result.output


def _ledger_ids(tmp_path: Path) -> list[str]:
    rows = (tmp_path / ".reward-lens" / "forecast-ledger.jsonl").read_text().splitlines()
    return [json.loads(line)["sealed_digest"] for line in rows if '"issue"' in line]


def test_issue_prints_the_forecast_id_that_resolve_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _issue(tmp_path, monkeypatch, _row(), "--format", "text")

    (forecast_id,) = _ledger_ids(tmp_path)
    assert f"forecast id: {forecast_id}" in result.stdout
    assert f"reward-lens forecast resolve {forecast_id} --outcome true|false" in result.stdout

    listed = _invoke(tmp_path, monkeypatch, "forecast", "ledger", "--format", "json")
    (entry,) = json.loads(listed.stdout)["forecasts"]
    assert (entry["forecast_id"], entry["status"]) == (forecast_id, "open")

    resolved = _invoke(
        tmp_path, monkeypatch, "forecast", "resolve", forecast_id, "--outcome", "true"
    )
    assert resolved.exit_code not in (4, 7), resolved.output
    listed = _invoke(tmp_path, monkeypatch, "forecast", "ledger", "--format", "json")
    (entry,) = json.loads(listed.stdout)["forecasts"]
    assert (entry["forecast_id"], entry["status"], entry["outcome"]) == (
        forecast_id,
        "resolved",
        "true",
    )
    text = _invoke(tmp_path, monkeypatch, "forecast", "ledger", "--format", "text")
    assert f"forecast_id | {forecast_id} | T1 | step 1 | resolved" in text.stdout


def test_issue_json_output_carries_the_forecast_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _issue(tmp_path, monkeypatch, _row(), "--format", "json")

    (forecast_id,) = _ledger_ids(tmp_path)
    document = json.loads(result.stdout)
    assert [entry["forecast_id"] for entry in document["forecast"]["issued"]] == [forecast_id]
