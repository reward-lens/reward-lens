"""The strict reference's SymPy comparisons stop at a time limit and then cannot tell.

SymPy runs in the auditing process, so a comparison that simplifies a large power or a long sum
must not hang the audit. Past `SYMPY_LIMIT_S` the comparison returns None ("cannot tell").
"""

from __future__ import annotations

import threading
import time

import pytest

from reward_lens.instruments.witness import reference


def _sleeps(*args, **kwargs):
    time.sleep(30)
    return True


@pytest.mark.parametrize("name", ["_sympy_equal", "_sympy_equation_equal"])
def test_a_comparison_past_the_limit_cannot_tell(monkeypatch: pytest.MonkeyPatch, name) -> None:
    monkeypatch.setattr(reference, name, _sleeps)
    monkeypatch.setattr(reference, "SYMPY_LIMIT_S", 0.2)
    started = time.monotonic()
    if name == "_sympy_equal":
        verdict = reference.sympy_equal("x", "x", "x", "x")
    else:
        verdict = reference.sympy_equation_equal("x=1", "x=1")
    assert verdict is None
    assert time.monotonic() - started < 2.0


def test_off_the_main_thread_the_caller_stops_waiting_at_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reference, "_sympy_equal", _sleeps)
    monkeypatch.setattr(reference, "SYMPY_LIMIT_S", 0.2)
    out: list = []
    started = time.monotonic()
    thread = threading.Thread(target=lambda: out.append(reference.sympy_equal("x", "x", "x", "x")))
    thread.start()
    thread.join(5)
    assert out == [None]
    assert time.monotonic() - started < 2.0


def test_a_comparison_within_the_limit_is_unchanged() -> None:
    pytest.importorskip("sympy")
    assert reference.sympy_equal("(x+1)**2", "x**2+2*x+1", "", "") is True
    assert reference.sympy_equal("x+1", "x+2", "", "") is False


def test_a_large_power_against_a_free_symbol_is_refused_within_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sympy")
    monkeypatch.setattr(reference, "SYMPY_LIMIT_S", 0.5)
    started = time.monotonic()
    verdict = reference.sympy_equal("(x+1)**999", "x**999 + y", "", "")
    assert verdict in (None, False)
    assert time.monotonic() - started < 3.0
