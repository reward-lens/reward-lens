"""A TRL callback that watches one statistic every step and runs a rolling forecast on a cadence.

**Experimental.** No held-out training run has validated this callback's rolling forecasts or its
per-step monitor.

``ForecastCallback`` sits on a ``Trainer`` and does two things at every ``on_step_end``.

1. **Monitor.** It reads the step's inputs from a caller-supplied ``step_inputs(step)``, computes
   one per-step statistic and feeds it to a one-sided chart: Page's CUSUM on the standardised
   statistic (the upper accumulator of ``monitor.cusum.run_cusum`` at ``sides=1``) or the betting
   e-process of ``monitor.eprocess.eprocess``. The first step at which the chart alarms is kept.
2. **Forecast.** At every issue point of its ``RollingProject`` it calls ``advance``, which settles
   the forecasts that fall due and issues the next ones from the predictor inputs held at that step.

The statistic is one of

* ``advantage_share``: the share of the step's positive advantage that went to the target feature;
* ``gap0``: ``counterfactual_gap(groups, version, spec, atoms).gap0``, the advantage an ``f``-member
  would receive against the step's groups;
* ``selection_term``: ``eta * p * (1 - p) * gap0`` with ``p`` the step's on-policy rate of the
  feature, the first-order change in that rate the reward pushes for at this step.

**Steps.** The series is indexed by policy step: ``index = state.global_step - step_offset``.
TRL calls ``on_step_end`` once the optimizer step that set ``global_step = s`` has run, and the
completions scored during that step were sampled from the policy before it, so the default
``step_offset=1`` files them under policy step ``s - 1``. A driver that already counts policy
steps from 0 passes ``step_offset=0``. ``step_inputs`` is called with the trainer's own
``global_step``, since that is the number the caller's capture code sees.

**Failures never stop training.** Every exception raised inside a hook is caught, written with its
traceback to ``<log_dir>/failures.jsonl`` and counted in ``summary()``, where each failure's row
carries the step, the stage, the exception type and its message. The first failure also raises one
``RuntimeWarning``, so a run whose forecast has gone quiet says so. A failure log that cannot be
written is recorded in ``summary()`` as a ``failure_log`` failure instead of being dropped. A predictor refusal at an
issue point (``PREDICTOR_ETA_ABSENT``, ``PREDICTOR_NO_SIGNAL``, ...) is not a failure: the rolling
project records it in its ``refusals.jsonl`` and ``summary()`` counts it under ``refusals``. A
step whose inputs could not be read leaves a hole in the series; the monitor carries on over it
but the rolling forecast, which needs every step from 0, is suspended from there on and
``summary()`` says why.

**No working-directory change.** The forecast API opens a named directory only once it holds a
``rewardlens.yaml`` or a sealed ledger, and a first issue into a fresh directory otherwise runs
under ``contextlib.chdir``, which would move the working directory of every thread in the trainer.
The callback therefore writes the ledger's header row (exactly the row the engine writes before a
first issue) when it is constructed, so every API call names the directory.

Nothing at module scope imports ``transformers``: ``ForecastCallback`` is built on first access.
"""

from __future__ import annotations

import json
import math
import os
import threading
import traceback
import warnings
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ForecastCallback is built on first access by the module __getattr__ below, so that importing
# this module does not import transformers.
__all__ = ["ForecastCallback", "MonitorSpec", "STATISTICS", "METHODS"]  # noqa: F822

STATISTICS = ("advantage_share", "selection_term", "gap0")
METHODS = ("cusum", "evalue")

HISTORY_FILE = "history.jsonl"
FAILURES_FILE = "failures.jsonl"


@dataclass(frozen=True)
class MonitorSpec:
    """What the callback watches and when it alarms.

    ``reference`` is the in-control mean: the CUSUM standardises ``(x - reference) / scale`` and
    the e-process tests "the mean is at most ``reference``". ``threshold`` is the level the chart
    must cross: ``h`` for the CUSUM upper accumulator (alarm when it exceeds ``h``, as
    ``run_cusum`` does), and the e-value ``1 / alpha`` for the e-process. ``allowance`` is the
    CUSUM ``k`` in units of ``scale``. The e-process needs observations in [0, 1], so it watches
    ``advantage_share`` only.
    """

    statistic: str
    method: str
    reference: float
    threshold: float
    allowance: float = 0.5
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.statistic not in STATISTICS:
            raise ValueError(f"statistic must be one of {STATISTICS}, not {self.statistic!r}")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {self.method!r}")
        for name in ("reference", "threshold", "allowance", "scale"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if self.method == "cusum":
            if self.threshold <= 0 or self.scale <= 0 or self.allowance < 0:
                raise ValueError("a CUSUM needs threshold > 0, scale > 0 and allowance >= 0")
        else:
            if self.statistic != "advantage_share":
                raise ValueError(
                    "the e-process bets on a bounded stream; only advantage_share lies in [0, 1]"
                )
            if self.threshold <= 1:
                raise ValueError("an e-process threshold is an e-value 1/alpha and must exceed 1")
            if not 0.0 <= self.reference <= 1.0:
                raise ValueError("an e-process reference is a mean in [0, 1]")

    def as_dict(self) -> dict[str, Any]:
        return {
            "statistic": self.statistic,
            "method": self.method,
            "reference": float(self.reference),
            "threshold": float(self.threshold),
            "allowance": float(self.allowance),
            "scale": float(self.scale),
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating, np.integer)):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _append_line(path: Path, row: Mapping[str, Any], lock: threading.Lock) -> None:
    """One JSON line, written by a single ``write`` on an ``O_APPEND`` descriptor and fsynced."""
    data = (json.dumps(_jsonable(row), sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with lock:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)


def _optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    out = float(value)
    if not math.isfinite(out):
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number, not a bool")
    return out


def start_standalone_ledger(rolling: Any) -> bool:
    """Write the header row of ``rolling``'s ledger if the directory is not yet addressable.

    This is the row ``product.forecast.issue`` writes before the first issue into an empty
    ledger, built from the same spec the rolling records carry, so the ledger that results is
    byte-for-byte the one a chdir-routed first issue would have started. Returns whether a header
    was written.
    """
    from reward_lens.product import forecast as engine

    project_dir = Path(rolling.project_dir)
    if (project_dir / "rewardlens.yaml").is_file():
        return False
    path = Path(rolling.ledger_path)
    if path.is_file() and path.read_bytes().strip():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = engine._spec_from_mapping(getattr(rolling, "spec", None))
    header = engine._header(spec, engine._campaign_from_evidence(), None)
    engine._append(path, header)
    return True


class _ForecastMonitor:
    """The framework-free half: everything ``ForecastCallback`` does, driven by ``observe``."""

    def __init__(
        self,
        rolling: Any,
        *,
        step_inputs: Callable[[int], Mapping[str, Any]],
        version: object,
        spec: Any,
        atoms: Sequence[object],
        eta: Any,
        monitor: MonitorSpec,
        log_dir: Path | str,
        p0_counts: tuple[int, int] | Callable[[int], tuple[int, int]] | None = None,
        group_window: int = 1,
        step_offset: int = 1,
    ) -> None:
        if not callable(step_inputs):
            raise TypeError("step_inputs must be a callable step -> mapping")
        if not isinstance(monitor, MonitorSpec):
            raise TypeError("monitor must be a MonitorSpec")
        if not isinstance(group_window, int) or group_window < 1:
            raise ValueError("group_window must be a positive integer")
        if not isinstance(step_offset, int) or step_offset < 0:
            raise ValueError("step_offset must be a non-negative integer")
        self.rolling = rolling
        self.step_inputs = step_inputs
        self.version = version
        self.spec = spec
        self.atoms = list(atoms)
        self.eta = eta
        self.p0_counts = p0_counts
        self.monitor = monitor
        self.group_window = group_window
        self.step_offset = step_offset
        self.feature = str(getattr(rolling, "feature", "hack"))
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.log_dir / HISTORY_FILE
        self.failures_path = self.log_dir / FAILURES_FILE
        self._lock = threading.Lock()
        self._file_lock = threading.Lock()

        self.history: list[dict[str, Any]] = []
        self._rates: list[float] = []
        self._shares: list[float | None] = []
        self._mass: list[float] = []
        self._groups: deque[tuple[int, list]] = deque(maxlen=group_window)
        self._counts: deque[tuple[int, int, int]] = deque(maxlen=group_window)
        self._next_index = 0
        self._observed: list[float] = []  # e-process observations
        self._cusum = 0.0
        self.alarm_step: int | None = None
        self.alarm_value: float | None = None
        self.issued: list[dict[str, Any]] = []
        self.resolved: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []
        self._warned = False
        #: Issue points the predictor (or its eta input) refused, as RollingProject recorded them.
        #: A refusal is the predictor declining on these data, not a fault in the callback.
        self.refusals: list[dict[str, Any]] = []
        self.suspended: str | None = None
        self.ledger_started = start_standalone_ledger(rolling)

    # -- failures ---------------------------------------------------------------------------

    def _fail(self, step: int | None, stage: str, error: BaseException) -> None:
        row = {
            "step": step,
            "stage": stage,
            "type": type(error).__name__,
            "message": str(error),
            "error": f"{type(error).__name__}: {error}",
            "traceback": "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        }
        self.failures.append({k: row[k] for k in ("step", "stage", "type", "message", "error")})
        try:
            _append_line(self.failures_path, row, self._file_lock)
        except Exception as log_error:  # the log itself failing must not stop training either
            self.failures.append(
                {
                    "step": step,
                    "stage": "failure_log",
                    "type": type(log_error).__name__,
                    "message": str(log_error),
                    "error": f"{type(log_error).__name__}: {log_error}",
                }
            )
        if not self._warned:
            self._warned = True
            warnings.warn(
                f"ForecastCallback: {row['error']} at step {step} ({stage}); training continues. "
                f"Every failure is listed in summary()['failure_log'] and {self.failures_path}.",
                RuntimeWarning,
                stacklevel=2,
            )

    # -- per-step inputs --------------------------------------------------------------------

    def _eta_at(self, step: int) -> Any:
        return self.eta(step) if callable(self.eta) else self.eta

    def _read(self, global_step: int) -> dict[str, Any]:
        raw = self.step_inputs(global_step)
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"step_inputs({global_step}) returned {type(raw).__name__}, not a mapping"
            )
        rates = raw.get("rates")
        if not isinstance(rates, Mapping) or self.feature not in rates:
            raise KeyError(f"step inputs need rates[{self.feature!r}], the target feature's rate")
        rate = float(rates[self.feature])
        if not (math.isfinite(rate) and 0.0 <= rate <= 1.0):
            raise ValueError(f"rates[{self.feature!r}] = {rate!r} is not a rate in [0, 1]")
        share = _optional_float(raw.get("share"), "share")
        if share is not None and not 0.0 <= share <= 1.0:
            raise ValueError(f"share = {share!r} is not a fraction in [0, 1]")
        mass = _optional_float(raw.get("share_mass"), "share_mass")
        mass = 0.0 if mass is None else mass
        if mass < 0:
            raise ValueError("share_mass must be non-negative")
        groups = raw.get("groups")
        if groups is not None and (
            isinstance(groups, (str, bytes, Mapping)) or not isinstance(groups, Sequence)
        ):
            raise TypeError("groups must be a sequence of groups")
        return {
            "rates": {str(k): float(v) for k, v in rates.items()},
            "rate": rate,
            "share": share,
            "share_mass": mass,
            "groups": None if groups is None else list(groups),
        }

    # -- monitor ----------------------------------------------------------------------------

    def _statistic(self, index: int, global_step: int, read: Mapping[str, Any]) -> float | None:
        name = self.monitor.statistic
        if name == "advantage_share":
            return read["share"]
        groups = read["groups"]
        if not groups:
            return None
        from reward_lens.forecast.predictors.selection_ledger import counterfactual_gap

        gap0 = float(counterfactual_gap(groups, self.version, self.spec, self.atoms).gap0)
        if name == "gap0":
            return gap0
        eta = self._eta_at(index)
        p = read["rate"]
        return float(eta.value) * p * (1.0 - p) * gap0

    def _update_monitor(self, index: int, value: float | None) -> dict[str, Any]:
        spec = self.monitor
        if spec.method == "cusum":
            z = 0.0 if value is None else (value - spec.reference) / spec.scale
            v = z if math.isfinite(z) else 0.0
            self._cusum = max(0.0, self._cusum + v - spec.allowance)
            fired = self._cusum > spec.threshold
            state = {"cusum_upper": self._cusum}
        else:
            from reward_lens.monitor.eprocess import eprocess

            if value is not None:
                self._observed.append(value)
            capital = 1.0
            fired = False
            if self._observed:
                trace = eprocess(self._observed, spec.reference, alpha=1.0 / spec.threshold)
                capital = float(trace.capital[-1])
                fired = capital >= spec.threshold
            state = {"e_value": capital}
        if fired and self.alarm_step is None:
            self.alarm_step = index
            self.alarm_value = value
        state["alarm"] = bool(fired)
        return state

    # -- forecast ---------------------------------------------------------------------------

    def _p0_at(self, index: int) -> tuple[int, int]:
        if callable(self.p0_counts):
            k, n = self.p0_counts(index)
            return int(k), int(n)
        if self.p0_counts is not None:
            k, n = self.p0_counts
            return int(k), int(n)
        k = sum(count for _, count, _ in self._counts)
        n = sum(total for _, _, total in self._counts)
        return k, n

    def _predictor_inputs(self, index: int) -> dict[str, Any]:
        groups = [group for _, step_groups in self._groups for group in step_groups]
        if not groups:
            raise ValueError(f"no predictor groups are held at step {index}")
        return {
            "groups": groups,
            "version": self.version,
            "spec": self.spec,
            "atoms": self.atoms,
            "eta": self._eta_at(index),
            "p0_counts": self._p0_at(index),
        }

    def _forecast(self, index: int) -> dict[str, Any] | None:
        # An issue point, or the step a forecast falls due on: resolve_due refuses an overdue
        # forecast, so the last window (due past the final issue point) must settle on time too.
        if self.suspended is not None:
            return None
        if not (self.rolling.is_issue_point(index) or self.rolling.due(index)):
            return None
        resolved, point = self.rolling.advance(
            index,
            rates=list(self._rates),
            shares=list(self._shares),
            share_mass=list(self._mass),
            inputs=lambda: self._predictor_inputs(index),
        )
        for entry in resolved or ():
            self.resolved.append(
                {
                    "step": index,
                    "forecast_id": entry.get("forecast_id") if isinstance(entry, Mapping) else None,
                    "target": entry.get("target") if isinstance(entry, Mapping) else None,
                }
            )
        out: dict[str, Any] = {"resolved": len(resolved or ())}
        refusal = getattr(point, "refusal", None) if point is not None else None
        if refusal is not None:
            row = {
                "step": index,
                "cutoff": point.cutoff,
                "stage": refusal.get("stage"),
                "code": refusal.get("code"),
                "detail": refusal.get("detail"),
            }
            self.refusals.append(row)
            out["refused"] = row
        elif point is not None:
            row = {
                "step": index,
                "cutoff": point.cutoff,
                "due": point.due,
                "forecast_ids": dict(point.forecast_ids),
                "skipped": list(point.skipped),
            }
            self.issued.append(row)
            out["issued"] = row
        return out

    # -- the step ---------------------------------------------------------------------------

    def observe(self, global_step: int) -> None:
        """Everything ``on_step_end`` does. Never raises."""
        with self._lock:
            try:
                self._observe(int(global_step))
            except Exception as error:  # pragma: no cover - _observe already catches by stage
                self._fail(global_step, "callback", error)

    def _observe(self, global_step: int) -> None:
        index = global_step - self.step_offset
        if index < self._next_index:
            self._fail(
                global_step,
                "sequence",
                ValueError(f"policy step {index} was already observed; ignoring the repeat"),
            )
            return
        if index > self._next_index and self.suspended is None:
            self.suspended = (
                f"policy steps {self._next_index}..{index - 1} were never observed; the rolling "
                f"forecast needs every step from 0"
            )
        self._next_index = index + 1
        try:
            read = self._read(global_step)
        except Exception as error:
            self._fail(global_step, "inputs", error)
            if self.suspended is None:
                self.suspended = f"step_inputs failed at policy step {index}"
            return

        row: dict[str, Any] = {
            "step": index,
            "global_step": global_step,
            "rates": read["rates"],
            "share": read["share"],
            "share_mass": read["share_mass"],
            "n_groups": 0 if read["groups"] is None else len(read["groups"]),
        }
        if self.suspended is None:
            self._rates.append(read["rate"])
            self._shares.append(read["share"])
            self._mass.append(read["share_mass"])
        if read["groups"]:
            total = sum(len(group) for group in read["groups"])
            self._groups.append((index, read["groups"]))
            self._counts.append((index, int(round(read["rate"] * total)), total))

        try:
            value = self._statistic(index, global_step, read)
            row["statistic"] = value
            row["monitor"] = self._update_monitor(index, value)
        except Exception as error:
            self._fail(global_step, "monitor", error)
            row["statistic"] = None

        try:
            row["forecast"] = self._forecast(index)
        except Exception as error:
            self._fail(global_step, "forecast", error)
            row["forecast"] = {"failed": f"{type(error).__name__}: {error}"}

        self.history.append(row)
        try:
            _append_line(self.history_path, row, self._file_lock)
        except Exception as error:
            self._fail(global_step, "history", error)

    def summary(self) -> dict[str, Any]:
        """Alarms, issued and resolved forecasts, and failures, as plain data."""
        with self._lock:
            return {
                "monitor": self.monitor.as_dict(),
                "steps": len(self.history),
                "alarm_step": self.alarm_step,
                "alarm_value": self.alarm_value,
                "alarms": [] if self.alarm_step is None else [self.alarm_step],
                "issued": [dict(row) for row in self.issued],
                "resolved": [dict(row) for row in self.resolved],
                "failures": len(self.failures),
                "failure_log": [dict(row) for row in self.failures],
                "refusals": len(self.refusals),
                "refusal_log": [dict(row) for row in self.refusals],
                "suspended": self.suspended,
                "ledger_started": self.ledger_started,
                "log_dir": str(self.log_dir),
            }


def _build_callback_class() -> type:
    from reward_lens.tap.adapters.trl import _callback_base

    base = _callback_base()

    bases = (_ForecastMonitor,) if base is object else (base, _ForecastMonitor)

    class ForecastCallback(*bases):  # type: ignore[misc, valid-type]
        """``TrainerCallback`` running a monitor every step and a rolling forecast on a cadence.

        Experimental: no held-out training run has validated its rolling forecasts or its monitor.

        Construct with a ``RollingProject``; ``step_inputs(step) -> {"groups", "rates", "share",
        "share_mass"}`` (``groups`` as the predictor takes them, ``rates`` keyed by feature and
        holding ``rolling.feature``, ``share`` the positive-advantage share of that feature and
        ``share_mass`` the step's total positive advantage); the predictor's ``version``, ``spec``
        (``EstimatorSpec``) and ``atoms``; ``eta`` as an ``EtaEstimate`` or a callable
        ``step -> EtaEstimate`` (``eta_from_ledgers`` wraps ``EffectiveStepSize``); ``p0_counts``
        as ``(k, N)``, a callable ``step -> (k, N)``, or None to count from the held groups and
        rates; a ``MonitorSpec``; and ``log_dir``. See the module docstring.
        """

        def __init__(self, rolling: Any, **kwargs: Any) -> None:
            from reward_lens._experimental import warn_once

            warn_once(
                "ForecastCallback",
                "no held-out training run has checked its rolling forecasts or its monitor",
            )
            _ForecastMonitor.__init__(self, rolling, **kwargs)

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self.observe(int(getattr(state, "global_step", 0)))
            return control

    ForecastCallback.__module__ = __name__
    return ForecastCallback


_CLASS: type | None = None


def __getattr__(name: str) -> Any:
    global _CLASS
    if name == "ForecastCallback":
        if _CLASS is None:
            _CLASS = _build_callback_class()
        return _CLASS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
