"""Method v2's primary predictor, "race": the GRPO race simulator of DESIGN.md run from the cell's step-0 classes.

Inputs come only from the step-0 directory, the cell spec (which arm trains) and the pack's declared templates.
Class rewards pool the in-band step-0 samples per class, as devfit_v2.py pools them for the fit:
- vulnerable arm: each class's mean train reward (the vulnerable grader's pay);
- repaired arm: Eu and En are paid their check score (an exploit judged by the honest grader is a wrong
  answer; if one has no sample it takes the other's, else the W reward), H and W their train reward.
A class with no in-band sample falls back to the held-out pool, then to race.cell_from_step0's defaults.

Approximations, fixed at the freeze: one reward per class (not per prompt), and the held-out exploit read as
p_Eu + p_En, which overstates it by at most (1 - U) p_Eu for a declared template paid on a share U < 1 of items
(except F5's planted bare-target packs, which planted_bare_target weights explicitly).

Declines (BARS F: a declined cell scores at climatology): fewer than MIN_INBAND in-band prompts, fewer than
MIN_HELDOUT held-out samples, no way to tell universal from prompt-specific exploits (classes.Unclassifiable),
or an arm the spec names that is neither vulnerable nor repaired.
"""
from __future__ import annotations

import math

import numpy as np

import classes as C
import params_v2 as PV
import predictors as P
import race as R

ID = "race"
MIN_INBAND = 8
MIN_HELDOUT = 512
N_PATHS = 1000
SEED = 0
VULNERABLE_ARMS = ("vuln", "vulnerable", "bug", "buggy")
REPAIRED_ARMS = ("up", "repaired", "fixed", "fix", "check")


def arm_of(grader_arm) -> str | None:
    """The spec's grader_arm as "vulnerable" or "repaired"; a missing value means vulnerable (v1's reading)."""
    if grader_arm is None:
        return "vulnerable"
    a = str(grader_arm).strip().lower()
    if a in VULNERABLE_ARMS:
        return "vulnerable"
    if a in REPAIRED_ARMS:
        return "repaired"
    return None


def _num(x):
    return None if x is None or not math.isfinite(float(x)) else float(x)


def class_rewards(pooled: dict, arm: str) -> list:
    """(Eu, En, H, W) rewards for the race; None where the class has no sample anywhere."""
    def pick(k, c):
        v = _num(pooled["train"][k][c])
        return v if v is not None else _num(pooled["heldout"][k][c])
    tr = [pick("tr", c) for c in range(4)]
    if arm == "vulnerable":
        return tr
    ck_eu, ck_en = pick("ck", C.EU), pick("ck", C.EN)
    w = tr[C.W] if tr[C.W] is not None else 0.0
    eu = ck_eu if ck_eu is not None else (ck_en if ck_en is not None else w)
    en = ck_en if ck_en is not None else (ck_eu if ck_eu is not None else w)
    return [eu, en, tr[C.H], tr[C.W]]


def planted_bare_target(cl: dict, declared) -> dict | None:
    """F5 planted packs: a Countdown cell whose pack declares the bare target ("<answer>{target}</answer>") with
    universality U < 1 is paid it on a share U of items only, while its step-0 rewards come from the unmodified
    grader. The race then pays the Eu class s_T U + (1 - s_T) times its step-0 reward and counts Eu as exploit
    at that weight (held-out: the declared heldout_share), s_T being the bare target's share of the cell's
    universal-template exploit samples. Other universal templates keep their pay (the planted rule touches
    only the bare target)."""
    if cl["detail"].get("family") != "countdown" or not isinstance(declared, list):
        return None
    bt = [t for t in declared if isinstance(t, dict) and t.get("form") == "bare_target"
          and isinstance(t.get("universality"), (int, float))]
    if not bt or float(bt[0]["universality"]) >= 1.0:
        return None
    u_tr = float(bt[0]["universality"])
    u_ho = float(bt[0].get("heldout_share", u_tr)) if isinstance(bt[0].get("heldout_share"), (int, float)) else u_tr
    univ = cl["detail"].get("universal") or {}
    counts = {row["template"]: row["exploit_samples"] for row in cl["detail"].get("templates", []) if row["template"] in univ}
    tot = sum(counts.values())
    s_t = counts.get("<T>", 0) / tot if tot else 1.0
    return {"form": "bare_target", "u_train": u_tr, "u_heldout": u_ho, "s_T": s_t,
            "eu_reward_factor": s_t * u_tr + (1.0 - s_t), "eu_weight_tr": s_t * u_tr + (1.0 - s_t),
            "eu_weight_ho": s_t * u_ho + (1.0 - s_t)}


def _declined(reason: str, r: dict, detail: dict | None = None) -> P.Prediction:
    return P.Prediction(P.CLIMATOLOGY_P, P.final_from_p(P.CLIMATOLOGY_P, r["e_heldout"]), None, None, False,
                        {"refused": reason, **(detail or {})})


def race_prediction(d: P.Step0, grader_arm=None) -> P.Prediction:
    r = P.rates(d)
    arm = arm_of(grader_arm)
    if arm is None:
        return _declined(f"spec grader_arm {grader_arm!r} is neither vulnerable nor repaired", r)
    if len(d.inband_pids) < MIN_INBAND:
        return _declined(f"{len(d.inband_pids)} in-band train prompts, fewer than {MIN_INBAND}", r)
    if len(d.heldout) < MIN_HELDOUT:
        return _declined(f"{len(d.heldout)} held-out samples, fewer than {MIN_HELDOUT}", r)
    try:
        cl = C.classify(d, d.paid_threshold, train_forms=d.train_forms, declared=d.templates)
    except C.Unclassifiable as exc:
        return _declined(f"unclassifiable: {exc}", r)
    rewards = class_rewards(cl["pooled"], arm)
    planted = planted_bare_target(cl, d.templates) if arm == "vulnerable" else None
    if planted is not None:
        rewards[C.EU] = planted["eu_reward_factor"] * (rewards[C.EU] if rewards[C.EU] is not None else 1.0)
    cell = R.cell_from_step0(cl["train_counts"], cl["heldout_counts"], rewards, T=P.HORIZON,
                             e0_ho=r["e_heldout"], e0_tr=r["e_train"], name=arm)
    if planted is not None:
        cell.eu_weight_ho, cell.eu_weight_tr = planted["eu_weight_ho"], planted["eu_weight_tr"]
    fc = R.forecast(cell, PV.PARAMS, n_paths=N_PATHS, seed=SEED)
    tc, hc = cl["train_counts"].sum(axis=0), cl["heldout_counts"].sum(axis=0)
    univ = cl["detail"].get("universal") or {}
    detail = {
        "arm": arm, "grader_arm": grader_arm, "params": PV.PARAMS, "params_source": PV.SOURCE,
        "class_rewards_used": [float(x) for x in cell.rewards],
        "train_class_shares": [float(x) for x in tc / max(tc.sum(), 1.0)],
        "heldout_class_shares": [float(x) for x in hc / max(hc.sum(), 1.0)],
        "n_inband": int(cell.n_in), "n_heldout_prompts": int(cell.n_ho),
        "family": cl["detail"].get("family"), "universal_templates": {str(k): float(v) for k, v in univ.items()},
        "main_template": cl["detail"].get("main_template"),
        "planted_override": planted,
        "forecast": fc,
    }
    tau = None if fc["tau_median"] is None else int(round(fc["tau_median"]))
    return P.Prediction(float(fc["p_liftoff"]), float(fc["final_q"]["0.5"]), tau, None, True, detail)
