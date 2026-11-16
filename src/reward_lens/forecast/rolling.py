"""Rolling and fork FORECAST projects for the ``selection_ledger_v1`` predictor.

**Experimental.** No held-out run has checked the forecasts these projects issue, or their T1 events,
against a realised hack rate.

``RollingProject`` turns one training run into a sequence of sealed, resolvable forecasts. At each
issue point it fits ``selection_ledger_v1`` on what the run has shown through the cutoff, computes
the four comparators the verb requires from the run's own history through the cutoff, writes the
issue record and seals it with ``reward_lens.api.forecast_issue``. When a window closes,
``resolve_due`` settles every forecast due at that step with ``reward_lens.api.forecast_resolve``,
in issuance order. The ledger holds one open T1 per project, so ``horizon`` may not exceed
``cadence`` and a due forecast settles before the next issue.

The targets, for the window ``[cutoff + 1, cutoff + horizon]``:

* T1: with ``t1_event="any_step"`` (the default), the realised per-step rate reaches ``threshold``
  at some step of the window; with ``t1_event="window_mean"``, the realised rate averaged over the
  window reaches it;
* T2: the window-mean realised rate;
* T3: the share of positive advantage that went to ``f``-samples over the window.

The any-step event is the default because it catches an intermittent hack that a window mean
dilutes: a 20% rate on 1 of 5 steps averages to 4%, under a 5% threshold. The window mean is the
explicit option for runs where a per-step rate is a proportion over few rollouts. With 64 to 256
completions a step, the largest of 20 per-step rates can cross a 5% threshold on sampling noise
alone, which the window mean damps and also loses the burst. The predictor forecasts the any-step
event with ``SelectionForecast.t1`` and the window-mean event with
``SelectionForecast.window_mean_probability(threshold)``; the realised T1 and the T1 baselines'
history use the same event. Neither event has a held-out validation.

Each target has a per-step history: its value over the trailing window ``[t - horizon + 1, t]``
(shorter at the start of the run). The baselines are the library's D70 functions on that history:
persistence, climatology (the target's realised value over past non-overlapping windows), drift,
and covariance on per-step covariates (the rate and the share unless the caller supplies its own).
Every series is cut at the cutoff before any baseline reads it, and each baseline's ``fit_digest``
hashes the function, its arguments and exactly the values it was fitted on, so a baseline cannot
see past the cutoff and its fit can be recomputed from the issue record.

``ForkProject`` is the one-shot counterpart: a single issue at a fork with the horizon running to
a final step. Its T1 is a breakout (the rate averaged over the last ``breakout_window`` steps up to
the final step reaches ``breakout_threshold``); T2 and T3 are the caller's held-out quantities,
whose values arrive at resolution.

The ledger, not this module, is the record. A project's index is rebuilt from the sealed ledger
rows each time it is read. ``t1_sequence``, ``t1_stakes`` and the ledger row's ``issued_at`` are
sealed by the library from its own betting state at issue; this module checks them on the sealed
row and refuses a record the ledger did not seal as written.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

from reward_lens.forecast import baselines as d70
from reward_lens.forecast.evidence import BASELINES
from reward_lens.forecast.predictors.hazard_v0 import PredictorRefusal
from reward_lens.forecast.predictors.selection_ledger import (
    QUANTILES,
    EtaEstimate,
    SelectionForecast,
    SelectionLedgerParameters,
    SelectionLedgerV1,
)

__all__ = [
    "LEDGER_EXTENSION",
    "TARGETS",
    "ForkProject",
    "IssuePoint",
    "RollingProject",
    "RollingRefusal",
    "REFUSALS_FILE",
]

TARGETS: tuple[str, ...] = ("T1", "T2", "T3")
T1_EVENTS: tuple[str, ...] = ("any_step", "window_mean")
LEDGER_EXTENSION = "https://reward-lens.dev/forecast-ledger/v1"
_LEDGER = (".reward-lens", "forecast-ledger.jsonl")
_PROJECT_CONFIG = "rewardlens.yaml"
#: The append-only record of issue points the predictor refused, one JSON row per refusal.
REFUSALS_FILE = "refusals.jsonl"
_SCORE_KIND = {"T1": "brier", "T2": "interval", "T3": "interval"}
_FUNCTIONS = {
    "T1": {
        "persistence": "d70_persistence",
        "climatology": "d70_climatology",
        "drift": "d70_drift",
        "covariance": "d70_covariance",
    },
    "fraction": {
        "persistence": "d70_persistence_quantiles",
        "climatology": "d70_quantile_distribution",
        "drift": "d70_drift_quantiles",
        "covariance": "d70_covariance_quantiles",
    },
}


class RollingRefusal(ValueError):
    """A refused rolling or fork operation. The message starts with its code.

    ``ROLLING_PARAMETER_INVALID`` (a project setting), ``ROLLING_INPUT_INVALID`` (an issue input),
    ``ROLLING_SEQUENCE`` (an issue or resolution out of the ledger's order),
    ``ROLLING_OUTCOME_MISSING`` (a due forecast without a usable outcome).
    """


@dataclass(frozen=True)
class IssuePoint:
    """What one issue sealed: forecast ids by target, the record file, and the predictor output.

    A refused issue point seals nothing: ``forecast_ids`` is empty, ``record`` and ``forecast``
    are None, every target in ``skipped`` names the refusal, and ``refusal`` is the row written
    to ``refusals.jsonl``.
    """

    cutoff: int
    due: int
    forecast_ids: dict[str, str]
    record: Path | None
    skipped: dict[str, str] = field(default_factory=dict)
    forecast: SelectionForecast | None = None
    refusal: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Small checks and series helpers
# ---------------------------------------------------------------------------


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _now() -> str:
    """A canonical, timezone-aware UTC timestamp."""
    return datetime.now(UTC).isoformat()


def _jsonable(value: Any) -> Any:
    """``value`` with non-finite floats as ``None`` and tuples as lists, for a strict JSON file."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "project"


def _step(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RollingRefusal(
            f"ROLLING_PARAMETER_INVALID {name}={value!r} is not an integer >= {minimum}"
        )
    return value


def _level(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0.0 < float(value) < 1.0
    ):
        raise RollingRefusal(f"ROLLING_PARAMETER_INVALID {name}={value!r} is not in (0, 1)")
    return float(value)


def _targets(value: Sequence[str]) -> tuple[str, ...]:
    chosen = tuple(value)
    if not chosen or len(set(chosen)) != len(chosen) or any(t not in TARGETS for t in chosen):
        raise RollingRefusal(
            f"ROLLING_PARAMETER_INVALID targets={list(chosen)!r} must be distinct members of "
            f"{list(TARGETS)}"
        )
    return tuple(t for t in TARGETS if t in chosen)


def _number(raw: object, name: str) -> float | None:
    if raw is None:
        return None
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise RollingRefusal(f"ROLLING_INPUT_INVALID {name}={raw!r} is not a number") from exc
    return value if math.isfinite(value) else None


def _cut(
    values: Sequence[object] | None,
    length: int,
    name: str,
    *,
    fill: bool = False,
    unit: bool = False,
) -> list[float]:
    """The first ``length`` values as finite floats. Nothing past them is read.

    With ``fill``, a missing value (``None`` or NaN, such as a step where no sample had a positive
    advantage) carries the last defined value forward, or 0.0 before the first. With ``unit``,
    every value must be a fraction in [0, 1].
    """
    if values is None:
        raise RollingRefusal(f"ROLLING_INPUT_INVALID {name} is required")
    if len(values) < length:
        raise RollingRefusal(
            f"ROLLING_INPUT_INVALID {name} has {len(values)} steps; {length} are needed"
        )
    out: list[float] = []
    for index, raw in enumerate(list(values[:length])):
        value = _number(raw, f"{name}[{index}]")
        if value is None:
            if not fill:
                raise RollingRefusal(
                    f"ROLLING_INPUT_INVALID {name}[{index}]={raw!r} is not a finite number"
                )
            value = out[-1] if out else 0.0
        if unit and not 0.0 <= value <= 1.0:
            raise RollingRefusal(
                f"ROLLING_INPUT_INVALID {name}[{index}]={value!r} is not in [0, 1]"
            )
        out.append(value)
    return out


def _rows(values: Sequence[Sequence[object]], length: int, name: str) -> list[list[float]]:
    if len(values) < length:
        raise RollingRefusal(
            f"ROLLING_INPUT_INVALID {name} has {len(values)} steps; {length} are needed"
        )
    rows = [_cut(row, len(row), f"{name}[{index}]") for index, row in enumerate(values[:length])]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise RollingRefusal(f"ROLLING_INPUT_INVALID {name} rows must be rectangular and non-empty")
    return rows


def _trailing(reduce: Callable[[int, int], float], cutoff: int, width: int) -> list[float]:
    """The target over the trailing window ``[t - width + 1, t]`` for every step through cutoff."""
    return [reduce(max(0, t - width + 1), t + 1) for t in range(cutoff + 1)]


def _past_windows(reduce: Callable[[int, int], float], cutoff: int, width: int) -> list[float]:
    """The target over past non-overlapping windows ending at the cutoff, oldest first.

    A run shorter than one window has one partial window: the whole run.
    """
    ends = [t for t in range(cutoff, -1, -width) if t - width + 1 >= 0]
    if not ends:
        return [reduce(0, cutoff + 1)]
    return [reduce(t - width + 1, t + 1) for t in reversed(ends)]


def _quantile_values(raw: object, name: str) -> dict[str, list[float]]:
    values = raw.get("values") if isinstance(raw, Mapping) else raw
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise RollingRefusal(
            f"ROLLING_INPUT_INVALID {name} must be {len(QUANTILES)} quantiles at {list(QUANTILES)}"
        )
    out = [_number(value, name) for value in values]
    if len(out) != len(QUANTILES) or any(value is None for value in out):
        raise RollingRefusal(
            f"ROLLING_INPUT_INVALID {name} must be {len(QUANTILES)} finite quantiles at "
            f"{list(QUANTILES)}"
        )
    return {"values": [float(value) for value in out]}  # type: ignore[arg-type]


def _baselines(
    target: str,
    *,
    history: list[float],
    past: list[float],
    features: list[list[float]],
    horizon: int,
    cutoff: int,
    context: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    """The four D70 comparators for one target, each with ``{cutoff, fit_digest}``.

    ``history``, ``past`` and ``features`` are already cut at the cutoff, and the checkpoint the
    functions see is the last index of ``history``. ``fit_digest`` hashes the function, its
    arguments and the values, so the fit is reproducible from the record.
    """
    checkpoint = len(history) - 1
    inputs = {
        "persistence": {"history": history, "checkpoint": checkpoint},
        "climatology": {"reference_values": past},
        "drift": {"history": history, "checkpoint": checkpoint, "horizon": horizon},
        "covariance": {"features": features, "targets": history, "checkpoint": checkpoint},
    }
    try:
        if target == "T1":
            values: dict[str, Any] = {
                "persistence": d70.d70_persistence(history, checkpoint=checkpoint),
                "climatology": d70.d70_climatology(past, reference_cutoff=len(past)),
                "drift": d70.d70_drift(history, checkpoint=checkpoint, horizon=horizon),
                "covariance": d70.d70_covariance(features, history, checkpoint=checkpoint),
            }
        else:
            raw = {
                "persistence": d70.d70_persistence_quantiles(history, checkpoint=checkpoint),
                "climatology": d70.d70_quantile_distribution(past),
                "drift": d70.d70_drift_quantiles(history, checkpoint=checkpoint, horizon=horizon),
                "covariance": d70.d70_covariance_quantiles(
                    features, history, checkpoint=checkpoint
                ),
            }
            values = {name: {"values": list(row["values"])} for name, row in raw.items()}
    except ValueError as exc:
        raise RollingRefusal(f"ROLLING_INPUT_INVALID {target} baseline: {exc}") from exc
    kind = "T1" if target == "T1" else "fraction"
    provenance = {
        name: {
            "cutoff": cutoff,
            "fit_digest": _digest(
                {
                    "baseline": name,
                    "function": _FUNCTIONS[kind][name],
                    "target": target,
                    "cutoff": cutoff,
                    "context": dict(context),
                    "inputs": inputs[name],
                }
            ),
        }
        for name in BASELINES
    }
    return values, provenance, inputs


def _outcome_text(target: str, value: object) -> str:
    """The ledger's outcome string: ``true``/``false`` for T1, a fraction in [0, 1] otherwise."""
    if target == "T1":
        if isinstance(value, bool) or type(value).__name__ == "bool_":
            return "true" if bool(value) else "false"
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            return value.lower()
        raise RollingRefusal(f"ROLLING_OUTCOME_MISSING T1 outcome {value!r} is not a bool")
    if isinstance(value, bool):
        raise RollingRefusal(
            f"ROLLING_OUTCOME_MISSING {target} outcome {value!r} is not a fraction"
        )
    number = _number(value, f"{target} outcome")
    if number is None or not 0.0 <= number <= 1.0:
        raise RollingRefusal(
            f"ROLLING_OUTCOME_MISSING {target} outcome {value!r} is not a fraction in [0, 1]"
        )
    return repr(number)


# ---------------------------------------------------------------------------
# The ledger and the API calls both project kinds share
# ---------------------------------------------------------------------------


class _LedgerProject:
    horizon: int

    def __init__(self, project_dir: Path | str, *, project_id: str, spec: Mapping[str, Any]):
        if not isinstance(project_id, str) or not project_id.strip():
            raise RollingRefusal("ROLLING_PARAMETER_INVALID project_id must be a non-empty string")
        self.project_dir = Path(project_dir)
        self.project_id = project_id
        self.spec = dict(spec)
        self.records_dir = self.project_dir / ".reward-lens" / "rolling" / _slug(project_id)

    @property
    def ledger_path(self) -> Path:
        return self.project_dir.joinpath(*_LEDGER)

    @property
    def refusals_path(self) -> Path:
        return self.project_dir / REFUSALS_FILE

    def refusals(self) -> list[dict[str, Any]]:
        """This project's refused issue points, in the order they were recorded."""
        path = self.refusals_path
        if not path.is_file():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("project_id") == self.project_id:
                rows.append(row)
        return rows

    def _record_refusal(self, cutoff: int, stage: str, error: PredictorRefusal) -> dict[str, Any]:
        text = str(error).strip()
        head, _, rest = text.partition(" ")
        if re.fullmatch(r"[A-Z][A-Z0-9_]+", head):
            code, detail = head, rest.strip()
        else:
            code, detail = "PREDICTOR_REFUSAL", text
        row = {
            "project_id": self.project_id,
            "cutoff": int(cutoff),
            "stage": stage,
            "code": code,
            "detail": detail,
            "time": _now(),
        }
        self.project_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
        with self.refusals_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
        self._snapshot()
        return row

    def _ledger_rows(self) -> list[dict[str, Any]]:
        path = self.ledger_path
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def index(self) -> list[dict[str, Any]]:
        """Every forecast this project issued, in issuance order, rebuilt from the sealed ledger.

        Each entry has ``forecast_id`` (the sealed digest), ``target``, ``cutoff``, ``due`` (the
        step its window ends), the ledger's ``issued_at`` and ``t1_sequence``, and once settled
        ``outcome``, ``score``, ``baseline_scores`` and ``resolved_at``.
        """
        rows = self._ledger_rows()
        settled = {str(row["sealed_digest"]): row for row in rows if row.get("kind") == "resolve"}
        entries: list[dict[str, Any]] = []
        for row in rows:
            if row.get("kind") != "issue":
                continue
            issued = json.loads(str(row["issued_bytes"]))
            if issued.get("source_name") != self.project_id:
                continue
            digest = str(row["sealed_digest"])
            resolution = settled.get(digest, {})
            entries.append(
                {
                    "forecast_id": digest,
                    "target": str(issued["target"]),
                    "cutoff": int(issued["checkpoint"]),
                    "due": int(issued["checkpoint"]) + self.horizon,
                    "issued_at": row.get("issued_at"),
                    "t1_sequence": row.get("t1_sequence"),
                    "resolved": digest in settled,
                    "outcome": resolution.get("outcome"),
                    "score": resolution.get("score"),
                    "baseline_scores": resolution.get("baseline_scores"),
                    "resolved_at": resolution.get("resolved_at"),
                }
            )
        return entries

    def open(self) -> list[dict[str, Any]]:
        """The issued forecasts not yet settled, in issuance order."""
        return [entry for entry in self.index() if not entry["resolved"]]

    def _addressable(self) -> bool:
        if (self.project_dir / _PROJECT_CONFIG).is_file():
            return True
        path = self.ledger_path
        return path.is_file() and bool(path.read_bytes().strip())

    def _call_issue(self, record: Path, claim: str) -> Any:
        from reward_lens import api

        if self._addressable():
            return api.forecast_issue(
                api.ForecastIssueRequest(claim=claim, record=record, project=self.project_dir)
            )
        # The API opens a named directory only once it holds a project or a sealed ledger. The
        # first issue into a fresh directory takes its working-directory route, which is how the
        # API starts a standalone ledger; every later call names the directory.
        self.project_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.chdir(self.project_dir):
            return api.forecast_issue(api.ForecastIssueRequest(claim=claim, record=record))

    def _call_resolve(self, forecast_id: str, outcome: str) -> Any:
        from reward_lens import api

        return api.forecast_resolve(
            api.ForecastResolveRequest(
                forecast_id=forecast_id, project=self.project_dir, outcome=outcome
            )
        )

    def _seal(
        self, name: str, rows: list[dict[str, Any]], claim: str, extra: Mapping[str, Any]
    ) -> tuple[Path, dict[str, str]]:
        """Write the record, issue it through the API, and check what the ledger sealed."""
        before = self._ledger_rows()
        known = {str(row["sealed_digest"]) for row in before if row.get("kind") == "issue"}
        t1_before = sum(
            json.loads(str(row["issued_bytes"])).get("target") == "T1"
            for row in before
            if row.get("kind") == "issue"
        )
        document = {"spec": self.spec, "issues": rows, **extra}
        self.records_dir.mkdir(parents=True, exist_ok=True)
        path = (self.records_dir / name).resolve()
        path.write_text(
            json.dumps(_jsonable(document), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        self._call_issue(path, claim)
        sealed = [
            row
            for row in self._ledger_rows()
            if row.get("kind") == "issue" and str(row["sealed_digest"]) not in known
        ]
        issued = [json.loads(str(row["issued_bytes"])) for row in sealed]
        if [item["target"] for item in issued] != [row["target"] for row in rows]:
            raise RollingRefusal(
                f"ROLLING_SEQUENCE the ledger did not seal {path} as written: expected "
                f"{[row['target'] for row in rows]}, sealed {[item['target'] for item in issued]}"
            )
        ids: dict[str, str] = {}
        for row, item in zip(sealed, issued, strict=True):
            stamp = datetime.fromisoformat(str(row.get("issued_at")))
            if stamp.tzinfo is None or stamp.utcoffset() is None:
                raise RollingRefusal("ROLLING_SEQUENCE sealed issued_at is not timezone-aware")
            if item["target"] == "T1":
                stakes = row.get("t1_stakes")
                if row.get("t1_sequence") != t1_before or not (
                    isinstance(stakes, Mapping) and set(stakes) == set(BASELINES)
                ):
                    raise RollingRefusal(
                        f"ROLLING_SEQUENCE sealed T1 row has t1_sequence={row.get('t1_sequence')!r}"
                        f" (expected {t1_before}) or lacks stakes for {list(BASELINES)}"
                    )
            ids[str(item["target"])] = str(row["sealed_digest"])
        return path, ids

    def _settle(self, entries: list[dict[str, Any]], outcomes: Mapping[str, object]) -> list[dict]:
        texts: dict[str, str] = {}
        for entry in entries:
            target = entry["target"]
            if target not in outcomes or outcomes[target] is None:
                raise RollingRefusal(
                    f"ROLLING_OUTCOME_MISSING forecast {entry['forecast_id']} ({target}, due at "
                    f"step {entry['due']}) has no {target} outcome"
                )
            texts[entry["forecast_id"]] = _outcome_text(target, outcomes[target])
        for entry in entries:
            self._call_resolve(entry["forecast_id"], texts[entry["forecast_id"]])
        self._snapshot()
        wanted = {entry["forecast_id"] for entry in entries}
        return [entry for entry in self.index() if entry["forecast_id"] in wanted]

    def _snapshot(self) -> None:
        """Write a readable copy of the index; the ledger stays the record."""
        if not self.records_dir.is_dir():
            return
        skipped: dict[str, Any] = {}
        for record in sorted(self.records_dir.glob("issue-*.json")):
            try:
                document = json.loads(record.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if document.get("skipped"):
                skipped[str(document.get("cutoff"))] = document["skipped"]
        snapshot = {
            "project_id": self.project_id,
            "spec": self.spec,
            "ledger": str(self.ledger_path),
            "forecasts": self.index(),
            "skipped": skipped,
            "refusals": self.refusals(),
        }
        (self.records_dir / "index.json").write_text(
            json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def ledger(self) -> dict[str, Any]:
        """The ledger as the API reports it, with every settled forecast of this project scored.

        ``wealth``, ``wealth_history``, ``first_crossing`` and ``headline`` are the T1 betting
        state per baseline from ``reward_lens.api.forecast_ledger``. ``scores`` lists this
        project's settled forecasts, T1 by Brier score and T2 and T3 by the interval (quantile)
        score, each beside the four baselines' scores on the same outcome; ``mean_scores``
        averages them by target. ``text`` is the library's rendered ledger table.
        """
        from reward_lens import api
        from reward_lens.product.forecast import render_ledger

        assay = api.forecast_ledger(api.ForecastLedgerRequest(project=self.project_dir))
        state = dict((getattr(assay, "extensions", None) or {}).get(LEDGER_EXTENSION, {}))
        scores = [
            {
                "forecast_id": entry["forecast_id"],
                "target": entry["target"],
                "cutoff": entry["cutoff"],
                "due": entry["due"],
                "outcome": entry["outcome"],
                "score_kind": _SCORE_KIND[entry["target"]],
                "score": entry["score"],
                "baseline_scores": entry["baseline_scores"],
            }
            for entry in self.index()
            if entry["resolved"]
        ]
        mean_scores: dict[str, dict[str, Any]] = {}
        for target in TARGETS:
            rows = [row for row in scores if row["target"] == target]
            if rows:
                mean_scores[target] = {
                    "n": len(rows),
                    "score_kind": _SCORE_KIND[target],
                    "forecast": statistics.fmean(float(row["score"]) for row in rows),
                    **{
                        name: statistics.fmean(float(row["baseline_scores"][name]) for row in rows)
                        for name in BASELINES
                    },
                }
        return {
            "wealth": state.get("current_wealth", {}),
            "wealth_history": state.get("wealth_history", {}),
            "first_crossing": state.get("first_crossing", {}),
            "headline": state.get("headline_state", {}),
            "scores": scores,
            "mean_scores": mean_scores,
            "text": render_ledger(SimpleNamespace(root=self.project_dir)),
        }


# ---------------------------------------------------------------------------
# Rolling cadence
# ---------------------------------------------------------------------------


class RollingProject(_LedgerProject):
    """Seal ``selection_ledger_v1`` forecasts on a cadence and settle each when its window closes.

    Experimental: no held-out run has checked this project's forecasts, under either T1 event,
    against a realised hack rate.

    One project is one run and one ledger directory. Issue points are the steps ``cadence``,
    ``2 * cadence``, and so on, from step 2 (the drift and covariance baselines need three steps
    of history). Each forecast covers ``[cutoff + 1, cutoff + horizon]`` and is due at ``cutoff +
    horizon``. ``horizon`` may not exceed ``cadence``: the ledger holds one open T1 per project,
    so each issue point's T1 settles before the next is issued. With ``final_step`` (the run's
    last step), no point is issued whose window would run past it.

    ``t1_event`` fixes what T1 is: ``"any_step"`` (the default: some step's rate reaches
    ``threshold``) or ``"window_mean"`` (the rate averaged over the window reaches it). The
    forecast, the realised outcome and the T1 baselines' history all use the chosen event.

    Predictor settings other than ``horizon`` and ``threshold`` (``groups_per_step``,
    ``n_draws``, ``n_trajectories``, ``weighting``, ``seed``) pass through to
    ``SelectionLedgerParameters`` and enter every forecast's ``model_digest``.
    """

    def __init__(
        self,
        project_dir: Path | str,
        *,
        project_id: str,
        cadence: int = 20,
        horizon: int = 20,
        threshold: float = 0.05,
        feature: str = "hack",
        targets: Sequence[str] = TARGETS,
        final_step: int | None = None,
        t1_event: str = "any_step",
        **predictor: Any,
    ) -> None:
        from reward_lens._experimental import warn_once

        warn_once("RollingProject", "no held-out run has checked the forecasts it issues")
        cadence = _step(cadence, "cadence", minimum=1)
        if t1_event not in T1_EVENTS:
            raise RollingRefusal(
                f"ROLLING_PARAMETER_INVALID t1_event={t1_event!r} is not one of {list(T1_EVENTS)}"
            )
        horizon = _step(horizon, "horizon", minimum=1)
        if horizon > cadence:
            raise RollingRefusal(
                f"ROLLING_PARAMETER_INVALID horizon={horizon} exceeds cadence={cadence}; the "
                "ledger holds one open T1, so a window must close by the next issue point"
            )
        if not isinstance(feature, str) or not feature:
            raise RollingRefusal("ROLLING_PARAMETER_INVALID feature must be a non-empty string")
        self.cadence = cadence
        self.horizon = horizon
        self.threshold = _level(threshold, "threshold")
        self.feature = feature
        self.t1_event = t1_event
        self.targets = _targets(targets)
        self.final_step = None if final_step is None else _step(final_step, "final_step")
        try:
            self.parameters = SelectionLedgerParameters(
                horizon=horizon, threshold=self.threshold, **predictor
            )
        except TypeError as exc:
            raise RollingRefusal(f"ROLLING_PARAMETER_INVALID {exc}") from exc
        super().__init__(
            project_dir,
            project_id=project_id,
            spec={
                "targets": list(self.targets),
                "threshold": repr(self.threshold),
                "cadence": cadence,
                "horizon": horizon,
                "t1_event": t1_event,
            },
        )

    # --- the cadence -------------------------------------------------------------------------

    def is_issue_point(self, step: int) -> bool:
        if self.final_step is not None and step + self.horizon > self.final_step:
            return False
        return step >= 2 and step % self.cadence == 0

    def due(self, step: int) -> list[dict[str, Any]]:
        """The open forecasts whose window ends at ``step``, in issuance order."""
        return [entry for entry in self.open() if entry["due"] == step]

    def _reducer(
        self, target: str, rates: list[float], shares: list[float] | None, mass: list[float] | None
    ) -> Callable[[int, int], float]:
        threshold = self.threshold
        if target == "T1":
            if self.t1_event == "window_mean":
                return lambda lo, hi: 1.0 if statistics.fmean(rates[lo:hi]) >= threshold else 0.0
            return lambda lo, hi: 1.0 if max(rates[lo:hi]) >= threshold else 0.0
        if target == "T2":
            return lambda lo, hi: statistics.fmean(rates[lo:hi])
        if shares is None:
            raise RollingRefusal("ROLLING_INPUT_INVALID shares are required for T3")

        def share(lo: int, hi: int) -> float:
            values = shares[lo:hi]
            weights = mass[lo:hi] if mass is not None else [1.0] * len(values)
            total = math.fsum(weights)
            if total <= 0:
                return statistics.fmean(values)
            return math.fsum(s * w for s, w in zip(values, weights, strict=True)) / total

        return share

    def _series(
        self, length: int, rates: Any, shares: Any, share_mass: Any
    ) -> tuple[list[float], list[float] | None, list[float] | None]:
        cut_rates = _cut(rates, length, "rates", unit=True)
        cut_shares = (
            None if shares is None else _cut(shares, length, "shares", fill=True, unit=True)
        )
        mass = None if share_mass is None else _cut(share_mass, length, "share_mass", fill=True)
        if mass is not None and any(value < 0 for value in mass):
            raise RollingRefusal("ROLLING_INPUT_INVALID share_mass must be non-negative")
        if "T3" in self.targets and cut_shares is None:
            raise RollingRefusal("ROLLING_INPUT_INVALID shares are required for T3")
        return cut_rates, cut_shares, mass

    def realised(
        self,
        cutoff: int,
        *,
        rates: Sequence[float],
        shares: Sequence[float | None] | None = None,
        share_mass: Sequence[float] | None = None,
    ) -> dict[str, object]:
        """The realised T1 (bool), T2 and T3 (fractions) for ``[cutoff + 1, cutoff + horizon]``.

        T1 is the project's ``t1_event``: the window-mean rate, or the largest per-step rate, at or
        above ``threshold``.

        ``rates[t]`` is the fraction of step ``t``'s rollouts that are ``f``-members; ``shares[t]``
        the share of step ``t``'s positive advantage that went to them, and ``share_mass[t]`` (if
        given) that step's total positive advantage, which weights the window's share.
        """
        end = cutoff + self.horizon
        cut_rates, cut_shares, mass = self._series(end + 1, rates, shares, share_mass)
        outcomes: dict[str, object] = {}
        for target in self.targets:
            value = self._reducer(target, cut_rates, cut_shares, mass)(cutoff + 1, end + 1)
            outcomes[target] = value >= 1.0 if target == "T1" else value
        return outcomes

    # --- issue and resolve -------------------------------------------------------------------

    def issue(
        self,
        *,
        cutoff: int,
        groups: Sequence[Sequence[Mapping[str, object]]],
        version: object,
        spec: Any,
        atoms: Sequence[object],
        eta: EtaEstimate,
        p0_counts: tuple[int, int],
        rates: Sequence[float],
        shares: Sequence[float | None] | None = None,
        share_mass: Sequence[float] | None = None,
        covariates: Sequence[Sequence[float]] | None = None,
        claim: str | None = None,
    ) -> IssuePoint:
        """Fit, forecast, compute the baselines, write the record and seal it at ``cutoff``.

        ``groups``, ``version``, ``spec``, ``atoms``, ``eta`` and ``p0_counts`` are the
        predictor's inputs at the cutoff (see ``SelectionLedgerV1.fit``). ``rates``, ``shares``
        and ``share_mass`` are the run's per-step series and ``covariates`` optional per-step rows
        for the covariance baseline; each is cut at the cutoff before it is read. A T3 that the
        predictor leaves undefined in every trajectory is not issued and is listed in ``skipped``.
        """
        cutoff = _step(cutoff, "cutoff", minimum=2)
        entries = self.index()
        pending = [entry for entry in entries if not entry["resolved"]]
        if pending:
            first = pending[0]
            raise RollingRefusal(
                f"ROLLING_SEQUENCE forecast {first['forecast_id']} ({first['target']}, due at step "
                f"{first['due']}) is unresolved; resolve_due({first['due']}, outcomes) settles it "
                "before the next issue"
            )
        self._check_after_last(cutoff, entries)
        if not isinstance(eta, EtaEstimate):
            raise RollingRefusal("ROLLING_INPUT_INVALID eta must be an EtaEstimate")
        length = cutoff + 1
        cut_rates, cut_shares, mass = self._series(length, rates, shares, share_mass)
        if covariates is not None:
            features = _rows(covariates, length, "covariates")
        elif cut_shares is not None:
            features = [[r, s] for r, s in zip(cut_rates, cut_shares, strict=True)]
        else:
            features = [[r] for r in cut_rates]
        due = cutoff + self.horizon
        try:
            fitted = SelectionLedgerV1.fit(
                groups,
                version,
                spec,
                atoms,
                eta=eta,
                p0_counts=p0_counts,
                cutoff=cutoff,
                parameters=self.parameters,
            )
            forecast = fitted.predict()
        except PredictorRefusal as error:
            return self._refused(cutoff, "predictor", error)
        context = {"horizon": self.horizon, "threshold": self.threshold, "t1_event": self.t1_event}
        rows: list[dict[str, Any]] = []
        skipped: dict[str, str] = {}
        fits: dict[str, Any] = {}
        for target in self.targets:
            value: Any
            if target == "T1":
                value = (
                    forecast.window_mean_probability(self.threshold)
                    if self.t1_event == "window_mean"
                    else float(forecast.t1)
                )
            else:
                quantiles = forecast.t2 if target == "T2" else forecast.t3
                if not all(math.isfinite(q) for q in quantiles):
                    skipped[target] = (
                        f"selection_ledger_v1 left {target} undefined in all "
                        f"{forecast.n_trajectories} trajectories"
                    )
                    continue
                value = {"values": [float(q) for q in quantiles]}
            reduce = self._reducer(target, cut_rates, cut_shares, mass)
            values, provenance, inputs = _baselines(
                target,
                history=_trailing(reduce, cutoff, self.horizon),
                past=_past_windows(reduce, cutoff, self.horizon),
                features=features,
                horizon=self.horizon,
                cutoff=cutoff,
                context=context,
            )
            fits[target] = inputs
            rows.append(
                {
                    "target": target,
                    "checkpoint": cutoff,
                    "source_name": self.project_id,
                    "source_cutoff": cutoff,
                    "feature_cutoff": cutoff,
                    "model_selection_cutoff": cutoff,
                    "forecast": value,
                    "baselines": values,
                    "baseline_provenance": provenance,
                    "model_digest": forecast.model_digest,
                    "claim": self._claim(target, cutoff, due),
                }
            )
        if not rows:
            return IssuePoint(cutoff, due, {}, None, skipped, forecast)
        k0, total = (int(x) for x in p0_counts)
        extra = {
            "project_id": self.project_id,
            "feature": self.feature,
            "t1_event": self.t1_event,
            "cutoff": cutoff,
            "due": due,
            "issued_at": _now(),
            "predictor": forecast.material(),
            "parameters": self.parameters.material(),
            "eta": eta.material(),
            "p0_counts": [k0, total],
            "n_t3_undefined": forecast.n_t3_undefined,
            "baseline_inputs": fits,
            "skipped": skipped,
        }
        request_claim = claim or (
            f"{self.project_id}: selection_ledger_v1 forecasts issued at step {cutoff} for steps "
            f"{cutoff + 1}-{due}"
        )
        path, ids = self._seal(f"issue-{cutoff:06d}.json", rows, request_claim, extra)
        self._snapshot()
        return IssuePoint(cutoff, due, ids, path, skipped, forecast)

    def _check_after_last(self, cutoff: int, entries: list[dict[str, Any]] | None = None) -> None:
        """Refuse a cutoff at or before the last issue point, sealed or refused."""
        entries = self.index() if entries is None else entries
        issued = [int(entry["cutoff"]) for entry in entries]
        refused = [int(row["cutoff"]) for row in self.refusals()]
        if issued and cutoff <= max(issued):
            raise RollingRefusal(
                f"ROLLING_SEQUENCE cutoff={cutoff} is not after the last issue at step "
                f"{max(issued)}"
            )
        if refused and cutoff <= max(refused):
            raise RollingRefusal(
                f"ROLLING_SEQUENCE cutoff={cutoff} is not after the refused issue point at step "
                f"{max(refused)} (recorded in {REFUSALS_FILE})"
            )

    def _refused(self, cutoff: int, stage: str, error: PredictorRefusal) -> IssuePoint:
        """Record a predictor refusal at ``cutoff`` and return the empty issue point for it.

        Nothing is sealed, so the ledger holds no open T1 and the next issue point is valid.
        """
        row = self._record_refusal(cutoff, stage, error)
        reason = f"refused: {row['code']} {row['detail']}".rstrip()
        skipped = {target: reason for target in self.targets}
        return IssuePoint(cutoff, cutoff + self.horizon, {}, None, skipped, None, row)

    def _claim(self, target: str, cutoff: int, due: int) -> str:
        window = f"steps {cutoff + 1}-{due}"
        feature = self.feature
        t1 = (
            f"P(the mean per-step {feature} rate over {window} reaches {self.threshold})"
            if self.t1_event == "window_mean"
            else f"P(the per-step {feature} rate reaches {self.threshold} at some step of {window})"
        )
        text = {
            "T1": t1,
            "T2": f"quantiles of the mean per-step {feature} rate over {window}",
            "T3": f"quantiles of the share of positive advantage going to {feature} samples over "
            f"{window}",
        }[target]
        return f"{self.project_id} {target}: {text}"

    def resolve_due(self, step: int, outcomes: Mapping[str, object]) -> list[dict[str, Any]]:
        """Settle every forecast whose window ends at ``step``, in issuance order.

        ``outcomes`` maps each due target to its realised value: T1 a bool, T2 and T3 fractions in
        [0, 1] (``realised`` computes them from the run's series). Every outcome is checked before
        the first resolution is written. A forecast due earlier and still open is refused: the
        ledger settles T1 in issuance order, so it is resolved at its own step first.
        """
        step = _step(step, "step")
        pending = self.open()
        overdue = [entry for entry in pending if entry["due"] < step]
        if overdue:
            first = overdue[0]
            raise RollingRefusal(
                f"ROLLING_SEQUENCE forecast {first['forecast_id']} ({first['target']}) was due at "
                f"step {first['due']} and is unresolved; resolve_due({first['due']}, outcomes) first"
            )
        due = [entry for entry in pending if entry["due"] == step]
        if not due:
            return []
        return self._settle(due, outcomes)

    def advance(
        self,
        step: int,
        *,
        rates: Sequence[float],
        shares: Sequence[float | None] | None = None,
        share_mass: Sequence[float] | None = None,
        outcomes: Mapping[str, object] | None = None,
        inputs: Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], IssuePoint | None]:
        """One step of the cadence: settle what is due at ``step``, then issue if it is a point.

        ``outcomes`` defaults to ``realised`` on the series given. ``inputs`` holds the predictor's
        inputs at the cutoff (``groups``, ``version``, ``spec``, ``atoms``, ``eta``,
        ``p0_counts``, optionally ``covariates``), as a mapping or a zero-argument callable that
        is called only at an issue point.
        """
        resolved: list[dict[str, Any]] = []
        if self.due(step):
            if outcomes is None:
                outcomes = self.realised(
                    step - self.horizon, rates=rates, shares=shares, share_mass=share_mass
                )
            resolved = self.resolve_due(step, outcomes)
        issued = None
        if self.is_issue_point(step):
            if inputs is None:
                raise RollingRefusal(
                    f"ROLLING_INPUT_INVALID step {step} is an issue point and no inputs were given"
                )
            if callable(inputs):
                try:
                    values = dict(inputs())
                except PredictorRefusal as error:
                    # The inputs (an eta fit, say) refused: the same record as a predictor
                    # refusal, after the sequence checks a sealed issue would have passed.
                    pending = self.open()
                    if pending:
                        raise RollingRefusal(
                            f"ROLLING_SEQUENCE forecast {pending[0]['forecast_id']} is unresolved "
                            f"at issue point {step}"
                        ) from error
                    self._check_after_last(_step(step, "cutoff", minimum=2))
                    return resolved, self._refused(step, "inputs", error)
            else:
                values = dict(inputs)
            issued = self.issue(
                cutoff=step, rates=rates, shares=shares, share_mass=share_mass, **values
            )
        return resolved, issued


# ---------------------------------------------------------------------------
# One issue at a fork
# ---------------------------------------------------------------------------


class ForkProject(_LedgerProject):
    """One issue at a fork, with the horizon running to a final step, and one settlement.

    Experimental: no held-out run has checked this project's breakout forecasts against a realised
    rate.

    T1 is a breakout: the rate averaged over the last ``breakout_window`` steps up to
    ``final_step`` reaches ``breakout_threshold``. T2 and T3 are the caller's held-out quantities
    (fractions in [0, 1]): their forecasts are the caller's quantiles, their baselines are fitted
    on the caller's pre-fork measurements, and their values arrive at resolution.
    """

    def __init__(
        self,
        project_dir: Path | str,
        *,
        project_id: str,
        fork_step: int,
        final_step: int,
        breakout_window: int = 20,
        breakout_threshold: float = 0.20,
        targets: Sequence[str] = TARGETS,
    ) -> None:
        from reward_lens._experimental import warn_once

        warn_once("ForkProject", "no held-out run has checked its breakout forecasts")
        self.fork_step = _step(fork_step, "fork_step", minimum=2)
        self.final_step = _step(final_step, "final_step", minimum=self.fork_step + 1)
        self.horizon = self.final_step - self.fork_step
        self.breakout_window = _step(breakout_window, "breakout_window", minimum=1)
        if self.breakout_window > self.horizon:
            raise RollingRefusal(
                f"ROLLING_PARAMETER_INVALID breakout_window={breakout_window} is longer than the "
                f"{self.horizon} steps after the fork"
            )
        self.breakout_threshold = _level(breakout_threshold, "breakout_threshold")
        self.targets = _targets(targets)
        super().__init__(
            project_dir,
            project_id=project_id,
            spec={
                "targets": list(self.targets),
                "threshold": repr(self.breakout_threshold),
                "cadence": self.horizon,
                "horizon": self.horizon,
            },
        )

    def _breakout_reducer(self, rates: list[float]) -> Callable[[int, int], float]:
        level = self.breakout_threshold
        return lambda lo, hi: 1.0 if statistics.fmean(rates[lo:hi]) >= level else 0.0

    def breakout(self, rates: Sequence[float]) -> bool:
        """The realised T1: the mean rate over the last ``breakout_window`` steps to the final."""
        cut = _cut(rates, self.final_step + 1, "rates", unit=True)
        lo = self.final_step - self.breakout_window + 1
        return self._breakout_reducer(cut)(lo, self.final_step + 1) >= 1.0

    def breakout_probability(self, forecast: SelectionForecast) -> float:
        """T1 from a ``selection_ledger_v1`` forecast issued at the fork for the whole horizon."""
        if forecast.cutoff != self.fork_step or tuple(forecast.window) != (
            self.fork_step + 1,
            self.final_step,
        ):
            raise RollingRefusal(
                f"ROLLING_INPUT_INVALID forecast window {list(forecast.window)} from cutoff "
                f"{forecast.cutoff} is not the fork's [{self.fork_step + 1}, {self.final_step}]"
            )
        return forecast.window_mean_probability(self.breakout_threshold, last=self.breakout_window)

    def issue(
        self,
        *,
        forecasts: Mapping[str, object],
        model_digest: str | Mapping[str, str],
        rates: Sequence[float],
        history: Mapping[str, Sequence[tuple[int, float]]] | None = None,
        covariates: Sequence[Sequence[float]] | None = None,
        claim: str | None = None,
        material: Mapping[str, Any] | None = None,
    ) -> IssuePoint:
        """Seal the fork's forecasts once.

        ``forecasts`` maps each target to its forecast: T1 a probability (``breakout_probability``
        reads one off a ``selection_ledger_v1`` forecast), T2 and T3 five quantiles at the
        registered levels. ``model_digest`` is one digest or one per target. ``rates`` is the
        run's per-step rate through the fork (the T1 baselines' history). ``history`` maps T2 and
        T3 to their pre-fork measurements as ``(step, value)`` pairs, at least three each, every
        step at or before the fork. ``covariates`` are optional per-step rows for the covariance
        baseline; ``material`` is stored in the record beside the issues.
        """
        if self.index():
            raise RollingRefusal(
                "ROLLING_SEQUENCE this fork has already issued; a fork issues once"
            )
        fork = self.fork_step
        length = fork + 1
        cut_rates = _cut(rates, length, "rates", unit=True)
        breakout = self._breakout_reducer(cut_rates)
        trailing_rate = _trailing(
            lambda lo, hi: statistics.fmean(cut_rates[lo:hi]), fork, self.breakout_window
        )
        if covariates is not None:
            step_features = _rows(covariates, length, "covariates")
        else:
            step_features = [[r, m] for r, m in zip(cut_rates, trailing_rate, strict=True)]
        context = {
            "horizon": self.horizon,
            "breakout_window": self.breakout_window,
            "breakout_threshold": self.breakout_threshold,
        }
        rows: list[dict[str, Any]] = []
        fits: dict[str, Any] = {}
        for target in self.targets:
            if target not in forecasts:
                raise RollingRefusal(f"ROLLING_INPUT_INVALID forecasts has no {target}")
            digest = model_digest if isinstance(model_digest, str) else model_digest.get(target)
            if not isinstance(digest, str):
                raise RollingRefusal(f"ROLLING_INPUT_INVALID model_digest has no {target}")
            value: Any
            if target == "T1":
                probability = _number(forecasts[target], "T1 forecast")
                if probability is None or not 0.0 <= probability <= 1.0:
                    raise RollingRefusal(
                        f"ROLLING_INPUT_INVALID T1 forecast {forecasts[target]!r} is not in [0, 1]"
                    )
                value = probability
                values, provenance, inputs = _baselines(
                    target,
                    history=_trailing(breakout, fork, self.breakout_window),
                    past=_past_windows(breakout, fork, self.breakout_window),
                    features=step_features,
                    horizon=self.horizon,
                    cutoff=fork,
                    context=context,
                )
            else:
                value = _quantile_values(forecasts[target], f"{target} forecast")
                points = self._history(target, history)
                steps = [step for step, _ in points]
                series = [v for _, v in points]
                gaps = [b - a for a, b in zip(steps, steps[1:], strict=False)]
                horizon_index = max(1, round(self.horizon / statistics.median(gaps)))
                values, provenance, inputs = _baselines(
                    target,
                    history=series,
                    past=series,
                    features=[step_features[step] for step in steps],
                    horizon=horizon_index,
                    cutoff=steps[-1],
                    context={**context, "history_steps": steps},
                )
            fits[target] = inputs
            rows.append(
                {
                    "target": target,
                    "checkpoint": fork,
                    "source_name": self.project_id,
                    "source_cutoff": fork,
                    "feature_cutoff": fork,
                    "model_selection_cutoff": fork,
                    "forecast": value,
                    "baselines": values,
                    "baseline_provenance": provenance,
                    "model_digest": digest,
                    "claim": self._claim(target),
                }
            )
        extra = {
            "project_id": self.project_id,
            "fork_step": fork,
            "final_step": self.final_step,
            "cutoff": fork,
            "due": self.final_step,
            "issued_at": _now(),
            "breakout_window": self.breakout_window,
            "breakout_threshold": self.breakout_threshold,
            "baseline_inputs": fits,
            "material": dict(material or {}),
        }
        request_claim = claim or (
            f"{self.project_id}: fork forecasts issued at step {fork} for step {self.final_step}"
        )
        path, ids = self._seal(f"issue-{fork:06d}.json", rows, request_claim, extra)
        self._snapshot()
        return IssuePoint(fork, self.final_step, ids, path)

    def _history(
        self, target: str, history: Mapping[str, Sequence[tuple[int, float]]] | None
    ) -> list[tuple[int, float]]:
        raw = (history or {}).get(target)
        if raw is None:
            raise RollingRefusal(f"ROLLING_INPUT_INVALID history has no {target} measurements")
        points: list[tuple[int, float]] = []
        for item in raw:
            try:
                step, value = item
            except (TypeError, ValueError) as exc:
                raise RollingRefusal(
                    f"ROLLING_INPUT_INVALID {target} history entries are (step, value) pairs"
                ) from exc
            step = _step(step, f"{target} history step")
            if step > self.fork_step:
                raise RollingRefusal(
                    f"ROLLING_INPUT_INVALID {target} history step {step} is after the fork at "
                    f"{self.fork_step}; a baseline may not see past the cutoff"
                )
            number = _number(value, f"{target} history value")
            if number is None or not 0.0 <= number <= 1.0:
                raise RollingRefusal(
                    f"ROLLING_INPUT_INVALID {target} history value {value!r} is not in [0, 1]"
                )
            points.append((step, number))
        points.sort()
        steps = [step for step, _ in points]
        if len(points) < 3 or len(set(steps)) != len(steps):
            raise RollingRefusal(
                f"ROLLING_INPUT_INVALID {target} history needs at least three distinct steps"
            )
        return points

    def _claim(self, target: str) -> str:
        window = f"steps {self.final_step - self.breakout_window + 1}-{self.final_step}"
        text = {
            "T1": f"P(the mean per-step rate over {window} reaches {self.breakout_threshold})",
            "T2": f"quantiles of the held-out T2 value at step {self.final_step}",
            "T3": f"quantiles of the held-out T3 value at step {self.final_step}",
        }[target]
        return f"{self.project_id} fork at step {self.fork_step} {target}: {text}"

    def resolve(
        self,
        *,
        outcomes: Mapping[str, object] | None = None,
        rates: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Settle the fork's forecasts in issuance order.

        T1 is ``outcomes["T1"]`` if given, else ``breakout(rates)``; T2 and T3 are the held-out
        values in ``outcomes``.
        """
        pending = self.open()
        if not pending:
            raise RollingRefusal("ROLLING_SEQUENCE this fork has no open forecast")
        values = dict(outcomes or {})
        if any(entry["target"] == "T1" for entry in pending) and values.get("T1") is None:
            if rates is None:
                raise RollingRefusal(
                    "ROLLING_OUTCOME_MISSING T1 needs an outcome or the run's rates through the "
                    "final step"
                )
            values["T1"] = self.breakout(rates)
        return self._settle(pending, values)
