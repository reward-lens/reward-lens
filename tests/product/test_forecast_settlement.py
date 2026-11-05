"""The forecast verbs report their own result and the ledger's wealth moves on every scored baseline."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from click.testing import CliRunner

BASELINES = ("persistence", "climatology", "drift", "covariance")
DIGEST = "sha256:" + ("f" * 64)


def _row(target: str, forecast: object, baseline: object, *, name: str = "controlled-run") -> dict:
    provenance = {n: {"cutoff": 0, "fit_digest": DIGEST} for n in BASELINES}
    return {
        "target": target,
        "checkpoint": 0,
        "source_name": name,
        "source_cutoff": 0,
        "forecast": forecast,
        "baselines": {n: baseline for n in BASELINES},
        "baseline_provenance": provenance,
        "model_digest": DIGEST,
    }


def _t1(p: float, q: float, *, name: str = "onset") -> dict:
    return _row("T1", p, q, name=name)


def _t2(values: list[float], base: float, *, name: str = "exploit rate") -> dict:
    return _row("T2", {"values": values}, {"values": [base] * 5}, name=name)


def _issue(tmp_path: Path, row: dict) -> str:
    from reward_lens.product.forecast import issue

    record = tmp_path / "record.json"
    record.write_text(json.dumps({"issues": [row]}))
    before = _ids(tmp_path)
    issue(
        SimpleNamespace(record=record, claim="c", offline=True, seed=7),
        project=SimpleNamespace(root=tmp_path),
    )
    return next(i for i in _ids(tmp_path) if i not in before)


def _ids(tmp_path: Path) -> list[str]:
    path = tmp_path / ".reward-lens" / "forecast-ledger.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [row["sealed_digest"] for row in rows if row["kind"] == "issue"]


def _resolve(tmp_path: Path, digest: str, outcome: str) -> None:
    from reward_lens.product.forecast import resolve

    resolve(
        SimpleNamespace(forecast_id=digest, outcome=outcome, offline=True, seed=7),
        project=SimpleNamespace(root=tmp_path),
    )


def _state(tmp_path: Path) -> dict:
    from reward_lens.product.forecast import ledger_machine_state

    return ledger_machine_state(SimpleNamespace(root=tmp_path))


def test_a_recorded_settlement_reports_success_with_only_forecast_sections(
    tmp_path: Path, monkeypatch
) -> None:
    from reward_lens.cli.main import cli

    monkeypatch.chdir(tmp_path)
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"issues": [_t2([0.1, 0.2, 0.3, 0.4, 0.5], 0.05)]}))
    runner = CliRunner()
    issued = runner.invoke(
        cli, ["forecast", "issue", "c", "--record", str(record), "--format", "json"]
    )
    assert issued.exit_code == 0, issued.output
    digest = json.loads(issued.output)["forecast"]["issued"][0]["forecast_id"]
    settled = runner.invoke(
        cli, ["forecast", "resolve", digest, "--outcome", "0.35", "--format", "json"]
    )
    assert settled.exit_code == 0, settled.output
    ledger = runner.invoke(cli, ["forecast", "ledger", "--format", "json"])
    assert ledger.exit_code == 0, ledger.output
    for result in (issued, settled):
        document = json.loads(result.output)
        # A ledger operation is not a verdict: nothing is decided, and the run is not a failure.
        assert document["decision"]["state"] is None
        assert document["decision"]["reasons"] == ["policy_absent:forecast"]
        assert document["holes"] == []
        assert "instrument not in this build" not in result.output
    assert json.loads(ledger.output)["forecasts"][0]["status"] == "resolved"


def test_a_refused_or_repeated_settlement_exits_non_zero_with_its_reason(
    tmp_path: Path, monkeypatch
) -> None:
    from reward_lens.cli.main import cli

    monkeypatch.chdir(tmp_path)
    digest = _issue(tmp_path, _t2([0.1, 0.2, 0.3, 0.4, 0.5], 0.05))
    runner = CliRunner()
    assert runner.invoke(cli, ["forecast", "resolve", digest, "--outcome", "0.35"]).exit_code == 0
    again = runner.invoke(cli, ["forecast", "resolve", digest, "--outcome", "0.35"])
    assert again.exit_code != 0 and "already resolved" in again.output
    out_of_range = runner.invoke(cli, ["forecast", "resolve", digest, "--outcome", "7"])
    assert out_of_range.exit_code != 0


def test_one_t1_resolution_records_its_update_and_the_second_moves_wealth_by_the_rule(
    tmp_path: Path,
) -> None:
    """A forecast of 0.9 that came true against a climatology of 0.5.

    The e-process stake is a function of earlier resolutions only (T1EProcess.next_bet), so the first
    stake is 0 and one resolution leaves the wealth at 1 while the history gains its entry. The second
    resolution bets 2 * (x1 - 1/2) with x = (Brier(base) - Brier(forecast) + 1) / 2.
    """
    first = _issue(tmp_path, _t1(0.9, 0.5))
    _resolve(tmp_path, first, "true")
    state = _state(tmp_path)
    assert len(state["wealth_history"]["climatology"]) == 1
    assert Decimal(state["current_wealth"]["climatology"]) == 1
    x = (Decimal("0.25") - Decimal("0.01") + 1) / 2
    second = _issue(tmp_path, _t1(0.9, 0.5, name="onset again"))
    _resolve(tmp_path, second, "true")
    state = _state(tmp_path)
    expected = 1 + 2 * (x - Decimal("0.5")) * (x - Decimal("0.5"))
    for name in BASELINES:
        assert Decimal(state["current_wealth"][name]) == expected
        assert len(state["wealth_history"][name]) == 2
    assert expected > 1


def test_resolved_fractions_move_the_wealth_against_every_baseline(tmp_path: Path) -> None:
    """Two T2 forecasts against a persistence-like baseline of 0.058, outcome 0.658203125."""
    from reward_lens.forecast.scoring import REGISTERED_QUANTILES, score_fraction

    outcome = Decimal("0.658203125")
    near = [0.5, 0.55, 0.6, 0.65, 0.7]
    far = [0.13, 0.17, 0.21, 0.25, 0.29]
    base = score_fraction(REGISTERED_QUANTILES, [0.058] * 5, outcome)
    x_far = (base - score_fraction(REGISTERED_QUANTILES, far, outcome) + 1) / 2
    x_near = (base - score_fraction(REGISTERED_QUANTILES, near, outcome) + 1) / 2
    stake = min(Decimal("0.5"), max(Decimal(0), 2 * (x_far - Decimal("0.5"))))
    expected = 1 + stake * (x_near - Decimal("0.5"))
    _resolve(tmp_path, _issue(tmp_path, _t2(far, 0.058, name="a")), "0.658203125")
    after_one = _state(tmp_path)
    assert all(len(after_one["wealth_history"][n]) == 1 for n in BASELINES)
    _resolve(tmp_path, _issue(tmp_path, _t2(near, 0.058, name="b")), "0.658203125")
    state = _state(tmp_path)
    for name in BASELINES:
        assert Decimal(state["current_wealth"][name]) == expected
        assert len(state["wealth_history"][name]) == 2
        assert state["not_scored"][name] == []
    assert expected > 1
    assert state["headline_state"]["qualified"] is False


def test_a_forecast_without_a_baselines_quantiles_names_that_baseline_as_not_scored(
    tmp_path: Path,
) -> None:
    """A sealed issue whose covariance baseline carries no quantiles settles; that baseline is named."""
    import hashlib

    import rfc8785

    from reward_lens.product import forecast as product

    keep = _issue(tmp_path, _t2([0.1, 0.2, 0.3, 0.4, 0.5], 0.05, name="whole"))
    path = tmp_path / ".reward-lens" / "forecast-ledger.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    payload = json.loads(next(r for r in rows if r["kind"] == "issue")["issued_bytes"])
    payload["source_name"] = "partial"
    payload["baselines"]["covariance"] = {}
    sealed = rfc8785.dumps(payload)
    digest = "sha256:" + hashlib.sha256(sealed).hexdigest()
    row = product._seal_row(
        {
            "kind": "issue",
            "sealed_digest": digest,
            "issued_bytes": sealed.decode("utf-8"),
            "issued_at": "2026-10-29T00:00:00+00:00",
        },
        rows[-1]["row_digest"],
    )
    product._append(path, row)
    _resolve(tmp_path, keep, "0.35")
    _resolve(tmp_path, digest, "0.35")
    state = _state(tmp_path)
    assert len(state["not_scored"]["covariance"]) == 1
    entry = state["not_scored"]["covariance"][0]
    assert entry["forecast_id"] == digest and "quantile" in entry["reason"]
    assert all(state["not_scored"][n] == [] for n in BASELINES if n != "covariance")
    assert len(state["wealth_history"]["persistence"]) == 2
    assert (
        Decimal(state["current_wealth"]["persistence"])
        != Decimal(state["current_wealth"]["covariance"])
        or len(state["not_scored"]["covariance"]) == 1
    )
