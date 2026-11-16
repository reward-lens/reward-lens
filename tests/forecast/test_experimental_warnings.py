"""The forecasting pieces no held-out run has checked say so at run time, once per process."""

from __future__ import annotations

import warnings

import pytest

from reward_lens import _experimental


def test_warn_once_warns_the_first_time_and_never_again(monkeypatch):
    monkeypatch.setattr(_experimental, "_warned", set())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _experimental.warn_once("piece", "nothing has checked it")
        _experimental.warn_once("piece", "nothing has checked it")
        _experimental.warn_once("other", "nothing has checked it either")
    assert [str(w.message) for w in caught] == [
        "piece is experimental: nothing has checked it",
        "other is experimental: nothing has checked it either",
    ]
    assert all(issubclass(w.category, _experimental.ExperimentalWarning) for w in caught)


def _rolling(tmp_path):
    from reward_lens.forecast.rolling import RollingProject

    RollingProject(tmp_path, project_id="p", cadence=0)


def _fork(tmp_path):
    from reward_lens.forecast.rolling import ForkProject

    ForkProject(tmp_path, project_id="p", fork_step=0, final_step=0)


def _selection_ledger(tmp_path):
    from reward_lens.forecast.predictors.selection_ledger import SelectionLedgerV1

    SelectionLedgerV1.fit([], None, None, [], eta=None, p0_counts=(0, 0), cutoff=0, parameters=None)


def _hazard(tmp_path):
    from reward_lens.forecast.predictors.hazard_v0 import HazardV0

    HazardV0.fit([], None)


def _eta(tmp_path):
    from reward_lens.forecast.predictors.selection_ledger import eta_from_ledgers

    eta_from_ledgers([])


def _callback(tmp_path):
    pytest.importorskip("transformers")
    from reward_lens.tap.adapters.trl_forecast import ForecastCallback

    ForecastCallback(None)


@pytest.mark.parametrize(
    ("name", "construct"),
    [
        ("RollingProject", _rolling),
        ("ForkProject", _fork),
        ("selection_ledger_v1", _selection_ledger),
        ("hazard_v0", _hazard),
        ("eta_from_ledgers", _eta),
        ("ForecastCallback", _callback),
    ],
)
def test_each_experimental_piece_warns_once_per_process(monkeypatch, tmp_path, name, construct):
    monkeypatch.setattr(_experimental, "_warned", set())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            try:
                construct(tmp_path)
            except Exception:
                pass  # the inputs are refused after the warning; the warning is what is tested
    ours = [w for w in caught if issubclass(w.category, _experimental.ExperimentalWarning)]
    assert [str(w.message).split(" is experimental: ")[0] for w in ours] == [name]
