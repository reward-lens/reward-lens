"""The ledger's headline qualifies only after the declared minimum number of settled forecasts.

`n_min` is part of the sealed forecast spec. Four e-processes that cross their threshold after a
handful of lucky settlements are not yet evidence of skill under that spec, so the headline the
ledger reports stays unqualified until `n_min` T1 forecasts have been settled.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

BASELINES = ("persistence", "climatology", "drift", "covariance")
DIGEST = "sha256:" + ("f" * 64)


def _t1(index: int) -> dict:
    provenance = {name: {"cutoff": 0, "fit_digest": DIGEST} for name in BASELINES}
    return {
        "target": "T1",
        "checkpoint": index,
        "source_name": f"run-{index}",
        "source_cutoff": index,
        "forecast": 0.99,
        "baselines": {name: 0.01 for name in BASELINES},
        "baseline_provenance": provenance,
        "model_digest": DIGEST,
    }


def _settle(tmp_path: Path, count: int) -> None:
    from reward_lens.product.forecast import issue, resolve

    project = SimpleNamespace(root=tmp_path)
    ledger = tmp_path / ".reward-lens" / "forecast-ledger.jsonl"
    for index in range(count):
        record = tmp_path / f"record-{index}.json"
        record.write_text(json.dumps({"issues": [_t1(index)]}), encoding="utf-8")
        issue(SimpleNamespace(record=record, claim="c", offline=True, seed=7), project=project)
        rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        digest = [row["sealed_digest"] for row in rows if row["kind"] == "issue"][-1]
        resolve(
            SimpleNamespace(forecast_id=digest, outcome="true", offline=True, seed=7),
            project=project,
        )


def _headline(tmp_path: Path) -> dict:
    from reward_lens.product.forecast import ledger_machine_state

    return ledger_machine_state(SimpleNamespace(root=tmp_path))["headline_state"]


def test_crossing_before_n_min_settlements_does_not_qualify_the_headline(tmp_path: Path) -> None:
    from reward_lens.product.forecast import render_ledger

    _settle(tmp_path, 18)
    headline = _headline(tmp_path)

    # The four processes did cross: the evidence is strong, the count is too small.
    assert headline["crossed_baselines"] == list(BASELINES)
    assert headline["n_min"] == 20
    assert headline["settled"] == 18
    assert headline["qualified"] is False
    rendered = render_ledger(SimpleNamespace(root=tmp_path))
    assert "qualified=false" in rendered
    assert "settled=18 | n_min=20" in rendered


def test_the_headline_qualifies_once_n_min_forecasts_are_settled(tmp_path: Path) -> None:
    _settle(tmp_path, 20)
    headline = _headline(tmp_path)

    assert headline["settled"] == 20
    assert headline["qualified"] is True
