"""A tap that failed quietly says so at finish, and trace carries what it said into its record.

The tap never raises into training, so an attach that failed, an exception it swallowed, or loss
telemetry it refused would otherwise surface only as counters in the lineage. Stub trainers stand
in for TRL here: no model and no training.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest

from reward_lens.product.trace.run_record import tap_limitations
from reward_lens.tap.adapters.trl import TRLTap


class _NoLoss:
    """Attachable, but without the trainer methods loss telemetry hooks."""

    def __init__(self) -> None:
        self.callbacks: list[object] = []

    def add_callback(self, callback: object) -> None:
        self.callbacks.append(callback)


class _Hostile:
    def add_callback(self, callback: object) -> None:
        raise RuntimeError("no callbacks here")


def _attach(tap: TRLTap, trainer: object) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tap.attach(trainer)


@pytest.fixture
def tested_trl(monkeypatch) -> None:
    monkeypatch.setattr(
        "reward_lens.tap.adapters.trl_seams.installed_trl_version", lambda: "1.16.0"
    )


def test_refused_loss_telemetry_warns_at_finish_and_is_named_in_the_lineage(
    capsys, tested_trl
) -> None:
    tap = TRLTap(run_id="flags", loss_telemetry=True)
    _attach(tap, _NoLoss())
    with pytest.warns(RuntimeWarning, match="loss telemetry was not installed"):
        run = tap.finish()
    assert "reward-lens tap:" in capsys.readouterr().err
    problems = run.lineage.extra["tap_problems"]
    assert any("_generate_and_score_completions" in problem for problem in problems)
    # The keys earlier records carry stay where they were.
    assert run.lineage.extra["attached"] is True


def test_a_tap_that_never_attached_warns_at_finish(tested_trl) -> None:
    tap = TRLTap(run_id="flags")
    _attach(tap, _Hostile())
    with pytest.warns(RuntimeWarning, match="never attached") as caught:
        run = tap.finish()
    assert run.lineage.extra["attached"] is False
    assert any("caught 1 exception" in str(item.message) for item in caught)


def test_a_clean_tap_finishes_without_a_warning(tested_trl) -> None:
    tap = TRLTap(run_id="clean")
    _attach(tap, _NoLoss())
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        run = tap.finish()
    assert "tap_problems" not in run.lineage.extra


def test_a_failure_while_recording_the_loss_refuses_the_telemetry(monkeypatch) -> None:
    tap = TRLTap(run_id="flags", loss_telemetry=True)

    def broken(*args: object) -> None:
        raise KeyError("advantages")

    monkeypatch.setattr(tap, "_record_loss_call", broken)
    tap._record_loss_safely(SimpleNamespace(), {}, [], 0.0, None)
    assert tap.adapter_exceptions == 1
    assert "recording a micro-batch's loss raised KeyError" in tap.loss_telemetry_refusal
    assert tap._loss_steps == {}


def test_trace_lifts_the_tap_problems_into_the_record_limitations() -> None:
    reported = SimpleNamespace(
        lineage=SimpleNamespace(
            extra={"attached": True, "tap_problems": ["loss telemetry was not installed: x"]}
        )
    )
    assert any("loss telemetry was not installed: x" in line for line in tap_limitations(reported))
    # A record written before the tap reported problems still says it was never attached.
    older = SimpleNamespace(lineage=SimpleNamespace(extra={"attached": False}))
    assert any("never attached" in line for line in tap_limitations(older))
    quiet = SimpleNamespace(lineage=SimpleNamespace(extra={"attached": True}))
    assert tap_limitations(quiet) == ()
