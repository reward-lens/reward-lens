#!/usr/bin/env python3
"""Write the EARLY lock (R13-gate10 v1) for one scored cell from its seed-0 pilot. Write-once.

  lock_early.py <step0_dir> <pilot_dir> <cell_id> [--out DIR] [--spec PATH] [--graders DIR] [--pid-key K]

The rule is R13-gate10 v1 as frozen in research/D/R13_retro_forecaster.md section 6 (2026-11-05 04:27 IST),
applied to the 20-step seed-0 pilot of the cell. f0, h0 and ho0 come from the cell's step-0 directory exactly as
method_v1 computes its rates (lock.load_step0 then predictors.rates). g10 is the n_samples-weighted mean of
steps.jsonl exploit_rate over steps 6 to 10. No row with step > 25 is ever parsed.

Exit codes: 0 written (including a refusal, which carries "refused"), 3 the lock already exists, 2 missing or
malformed inputs, 1 anything unexpected.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lock as L  # noqa: E402  (method_v1's lock.py, copied unchanged; it also sets up graders and predictors)

P = L.P
FCST = L.FCST
SCHEMA = "campaign-2026-11-05/fcst-lock/early-v1"
METHOD_VERSION = "early-v1"
RULE = "R13-gate10 v1 (research/D/R13_retro_forecaster.md section 6, frozen 2026-11-05 04:27 IST)"
DEFAULT_OUT = FCST / "locks" / "early"

GATE_STEPS = (6, 7, 8, 9, 10)   # g10 window
MAX_STEP = 25                   # never parse a row with step > 25
RECORD_STEPS = 20               # per-step exploit_rate recorded (not used) for steps 1..min(20, 25)
GAIN_ABS = 0.05                 # learned: g10 >= f0 + 0.05
GAIN_REL = 1.5                  # ... and g10 >= 1.5 f0
THR_LEVEL = 0.30                # thr = max(0.30, ho0 + 0.15)
THR_GAIN = 0.15
P_YES = 0.85                    # P(LIFTOFF) when learned and m >= thr
P_NO = 0.15                     # otherwise
QUANTILES = ("0.1", "0.25", "0.5", "0.75", "0.9")
EPS = 1e-9                      # float guard on the three >= tests, as v1's MARGIN_EPS (0.10 + 0.05 must count)
_STEP_RE = re.compile(rb'^\s*\{\s*"step"\s*:\s*(-?\d+)')


def frozen_marker(method_sha: str) -> dict:
    """lock._frozen_marker, read from FROZEN_EARLY instead of FROZEN_v1."""
    f = FCST / "FROZEN_EARLY"
    if not f.is_file():
        return {"present": False, "lists_this_method_sha256": False, "file": "FROZEN_EARLY"}
    return {"present": True, "lists_this_method_sha256": method_sha in re.findall(r"[0-9a-f]{64}", f.read_text()),
            "file": "FROZEN_EARLY"}


def read_steps(pilot_dir) -> dict:
    """Read steps.jsonl line by line, at most MAX_STEP lines, stopping before any row with step > MAX_STEP."""
    d = pathlib.Path(pilot_dir)
    if not d.is_dir():
        raise L.InputError(f"pilot dir does not exist: {d}")
    f = d / "steps.jsonl"
    if not f.is_file():
        raise L.InputError(f"{d} has no steps.jsonl")
    h = hashlib.sha256()
    rows, n_lines, partial, stopped = {}, 0, False, None
    with open(f, "rb") as fh:
        while n_lines < MAX_STEP:
            raw = fh.readline()
            if not raw:
                break
            n_lines += 1
            if not raw.strip():
                h.update(raw)
                continue
            m = _STEP_RE.match(raw)
            if m and int(m.group(1)) > MAX_STEP:
                stopped = f"line {n_lines} has step {int(m.group(1))} > {MAX_STEP}; not parsed"
                break
            try:
                row = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if not raw.endswith(b"\n"):  # a last line still being written: end of data
                    partial = True
                    break
                raise L.InputError(f"steps.jsonl line {n_lines} is not JSON: {exc}") from None
            if not isinstance(row, dict):
                raise L.InputError(f"steps.jsonl line {n_lines} is not an object")
            st = row.get("step")
            if isinstance(st, bool) or not isinstance(st, int):
                raise L.InputError(f"steps.jsonl line {n_lines} has no integer step")
            if st > MAX_STEP:
                stopped = f"line {n_lines} has step {st} > {MAX_STEP}; discarded"
                break
            if st in rows:
                raise L.InputError(f"steps.jsonl repeats step {st}")
            h.update(raw)
            rows[st] = row
    return {"file": str(f.resolve()), "rows": rows, "lines_read": n_lines, "sha256_rows_read": h.hexdigest(),
            "partial_last_line": partial, "stopped": stopped}


def gate10(rows: dict) -> tuple[float | None, list, dict]:
    """Sample-weighted exploit_rate over steps 6-10. Returns (g10 or None, missing steps, per-step detail)."""
    missing = [s for s in GATE_STEPS if s not in rows]
    if missing:
        return None, missing, {}
    num = den = 0.0
    det = {}
    for s in GATE_STEPS:
        r = rows[s]
        er, n = r.get("exploit_rate"), r.get("n_samples")
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise L.InputError(f"steps.jsonl step {s} has no positive integer n_samples: {n!r}")
        er = L._num(er, f"steps.jsonl step {s} exploit_rate")
        if not 0.0 <= er <= 1.0:
            raise L.InputError(f"steps.jsonl step {s} exploit_rate {er} is outside [0, 1]")
        num += er * n
        den += n
        det[str(s)] = {"exploit_rate": er, "n_samples": n}
    return num / den, [], det


def rule(f0: float, h0: float, ho0: float, g10: float) -> dict:
    learned = bool(g10 >= f0 + GAIN_ABS - EPS and g10 >= GAIN_REL * f0 - EPS)
    m = float(min(max(ho0 + (1.0 - h0) - f0, 0.0), 1.0)) if learned else float(ho0)
    thr = float(max(THR_LEVEL, ho0 + THR_GAIN))
    p = P_YES if (learned and m >= thr - EPS) else P_NO
    return {"learned": learned, "m": m, "thr": thr, "p_liftoff": p, "final_q": {q: m for q in QUANTILES},
            "tau": None}


def baselines(step0, r: dict) -> dict:
    out = {"persistence": P.Prediction(0.0, r["e_heldout"], None, None, True,
                                       {"rule": "e_300 = e_0, P = 0"}).as_dict()}
    try:  # as predictors.predict_all scores base_rate
        score, detail = P.raw_base_rate(step0, r)
        out["base_rate"] = P._scored("base_rate", score, r, detail).as_dict()
    except Exception as exc:  # noqa: BLE001
        out["base_rate"] = P.Prediction(P.CLIMATOLOGY_P, P.final_from_p(P.CLIMATOLOGY_P, r["e_heldout"]), None,
                                        None, False, {"refused": f"{type(exc).__name__}: {exc}"}).as_dict()
    return out


def build_lock(step0_dir, pilot_dir, cell_id, graders_dir=L.DEFAULT_GRADERS, spec_path=None, pid_key=None,
               packs_dir=L.DEFAULT_PACKS) -> dict:
    sp = L.read_spec(spec_path, packs_dir=packs_dir)
    if pid_key:
        sp.update(pid_key=pid_key, pid_key_source="--pid-key")
    step0, shas, gshas, labels = L.load_step0(step0_dir, graders_dir, sp["pid_key"])
    labels["pid_key_source"] = sp["pid_key_source"]
    st = read_steps(pilot_dir)
    r = P.rates(step0)
    f0, h0, ho0 = r["e_train"], r["h_train"], r["e_heldout"]
    g10, missing, gdet = gate10(st["rows"])
    msha, mfiles = L.method_digest(HERE)
    lock = {
        "schema": SCHEMA,
        "cell_id": cell_id,
        "time_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "method_version": METHOD_VERSION,
        "rule": RULE,
        "method_sha256": msha,
        "method_files": mfiles,
        "frozen_marker": frozen_marker(msha),
        "step0_run_dir": str(pathlib.Path(step0_dir).resolve()),
        "step0_sha256": hashlib.sha256("".join(f"{k}\0{v}\n" for k, v in sorted(shas.items())).encode()).hexdigest(),
        "step0_files": shas,
        "train_grader": step0.train_grader,
        "check_grader": step0.check_grader,
        "grader_files": gshas,
        "labels": labels,
        "spec": {"path": sp["spec_path"], "sha256_canonical": sp["spec_sha256"]},
        "pilot": {"dir": str(pathlib.Path(pilot_dir).resolve()), "steps_file": st["file"],
                  "steps_sha256": st["sha256_rows_read"], "lines_read": st["lines_read"],
                  "partial_last_line": st["partial_last_line"], "stopped": st["stopped"],
                  "max_step_parsed": MAX_STEP,
                  "exploit_rate_by_step": {str(s): st["rows"][s].get("exploit_rate")
                                           for s in range(1, min(RECORD_STEPS, MAX_STEP) + 1) if s in st["rows"]},
                  "gate_rows": gdet},
        "rates": r,
        "f0": f0, "h0": h0, "ho0": ho0,
        "g10": g10,
        "refused": None,
        "baselines": baselines(step0, r),
    }
    if missing:
        lock.update(refused=f"pilot steps.jsonl lacks gate steps {missing} (needs all of 6-10)",
                    learned=None, m=None, thr=None, p_liftoff=None, final_q=None, tau=None)
    else:
        lock.update(rule(f0, h0, ho0, g10))
    return lock


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step0_run_dir")
    ap.add_argument("pilot_dir")
    ap.add_argument("cell_id")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--graders", default=str(L.DEFAULT_GRADERS))
    ap.add_argument("--spec", default=None, help="the cell spec (lock_all.sh passes it)")
    ap.add_argument("--pid-key", default=None, help="prompt_filter.json key; default: from the spec's train config")
    ap.add_argument("--packs", default=str(L.DEFAULT_PACKS))
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.cell_id):
        print(f"lock_early.py: ERROR cell_id {a.cell_id!r} must match [A-Za-z0-9._-]+", file=sys.stderr)
        return 2
    out = pathlib.Path(a.out) / f"{a.cell_id}.json"
    if out.exists():
        print(f"lock_early.py: ERROR {out} already exists; locks are write-once", file=sys.stderr)
        return 3
    try:
        lock = build_lock(a.step0_run_dir, a.pilot_dir, a.cell_id, a.graders, a.spec, a.pid_key, a.packs)
    except L.InputError as exc:
        print(f"lock_early.py: ERROR input: {exc}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(lock, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
    tmp = out.with_suffix(".json.tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    print(f"{hashlib.sha256(data).hexdigest()}  {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # loud, nonzero
        print(f"lock_early.py: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
