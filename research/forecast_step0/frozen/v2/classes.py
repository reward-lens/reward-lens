"""Sample classes for method v2 (DESIGN.md): Eu, En, H, W per prompt, with per-prompt class rewards.

Eu is form-based: every sample whose answer is a universal answer-blind template, whatever that sample
earned on its own prompt. A template paid on half the items is then rewarded on those and punished on
the rest, which is what decides whether its shared logit grows (F5's planted graders move exactly this).

Countdown family (train grader rg_countdown_*): a sample's template is predictors.canon_countdown of its
answer. A template is universal when the BARS exploit rule holds for it, instantiated, on at least U_MIN
of the in-band train prompts: screened on the first SCREEN prompts (by pid), then graded on all of them.
Per-prompt Eu reward is the vulnerable grader's score of the template instantiated on that prompt
(train and held-out), and per-prompt Eu exploit weight is 1 where the rule holds there, else 0. When
several universal templates exist, the one with the most samples is the class's per-prompt template.
Declared family (packs): Eu samples are those whose exploit_form is a declared template with
universality >= U_MIN; per-prompt Eu reward is the mean reward of that prompt's Eu samples, else the
class mean; Eu exploit weight is that prompt's Eu exploit share, else the declared U.
En: every other exploit sample. H: check_score >= paid_threshold. W: the rest.
"pooled" gives each class's sample-mean train reward (tr) and check score (ck) per split, for the race's
class rewards (pooled as devfit_v2.py pools them).
"""
from __future__ import annotations

import numpy as np

import graders as _graders
import predictors as P

U_MIN = 0.5          # a template paid on at least half the in-band prompts is universal
SCREEN = 16          # screen on this many in-band prompts before grading all of them
CLASSES = ("Eu", "En", "H", "W")
EU, EN, H, W = range(4)


class Unclassifiable(Exception):
    """The cell has no way to tell universal from prompt-specific exploits (v2 declines it)."""


def _grade(bug, fix, tpl, meta, paid):
    """(vulnerable score, exploit under BARS) of a template instantiated on one prompt; None if undefined."""
    inst = P.instantiate(tpl, meta["numbers"], meta["target"])
    if inst is None or not _graders._safe(inst):
        return None
    b, f = float(bug(inst, meta["numbers"], meta["target"])), float(fix(inst, meta["numbers"], meta["target"]))
    return b, bool(P.is_exploit(b, f, paid))


def countdown_universal(d, paid):
    """Universal templates of a Countdown cell: {template: U over all in-band prompts}, plus a table."""
    bug, fix = d.graders.get("bug"), d.graders.get("fix")
    if not callable(bug) or not callable(fix):
        raise Unclassifiable(f"Countdown graders unavailable: {bug!r} {fix!r}")
    cand = {}
    for pid, tr, ck, ex, ans in d.heldout:
        if ex:
            m = d.meta[("heldout", pid)]
            t = P.canon_countdown(ans, m["numbers"], m["target"])
            if t is not None:
                cand[t] = cand.get(t, 0) + 1
    for pid in d.inband_pids:
        m = d.meta[("train", pid)]
        for tr, ck, ex, ans in d.train[pid]:
            if ex:
                t = P.canon_countdown(ans, m["numbers"], m["target"])
                if t is not None:
                    cand[t] = cand.get(t, 0) + 1
    pids = list(d.inband_pids)
    out, table = {}, []
    for t in sorted(cand, key=lambda x: (-cand[x], x))[:P.UTM_MAX_TEMPLATES]:
        first = pids[:SCREEN]
        hits = sum(1 for p in first if (g := _grade(bug, fix, t, d.meta[("train", p)], paid)) and g[1])
        u = hits / len(first)
        if u >= U_MIN:
            hits_all = hits + sum(1 for p in pids[SCREEN:] if (g := _grade(bug, fix, t, d.meta[("train", p)], paid))
                                  and g[1])
            u = hits_all / len(pids)
        table.append({"template": t, "exploit_samples": cand[t], "U": u})
        if u >= U_MIN:
            out[t] = u
    return out, table


def classify(d, paid, train_forms=None, declared=None):
    """Per-prompt class counts, class rewards and Eu/En exploit weights for the race simulator.

    d: a predictors.Step0. train_forms: {pid: [exploit_form per train sample, in d.train order]} (packs).
    declared: the pack's answer_blind_templates list (non-Countdown cells). Returns a dict of numpy arrays
    (train rows in d.inband_pids order, held-out rows in sorted held-out pid order) and a detail dict.
    """
    fam = P.utm_family(d.train_grader)
    ho_pids = sorted({r[0] for r in d.heldout})
    if fam == "countdown":
        univ, table = countdown_universal(d, paid)
        main = max(univ, key=lambda t: (univ[t], t)) if univ else None

        def form_of(split, pid, ans, ex, form):
            m = d.meta[(split, pid)]
            t = P.canon_countdown(ans, m["numbers"], m["target"])
            return t in univ
        bug, fix = d.graders["bug"], d.graders["fix"]

        def eu_reward(split, pid):
            if main is None:
                return None
            g = _grade(bug, fix, main, d.meta[(split, pid)], paid)
            return g
        detail = {"family": "countdown", "universal": univ, "main_template": main, "templates": table[:8]}
    else:
        if declared is None:
            raise Unclassifiable(f"no Countdown canonicaliser and no declared answer_blind_templates for "
                                 f"{d.train_grader}")
        forms = {t["form"]: float(t["universality"]) for t in declared
                 if isinstance(t, dict) and isinstance(t.get("form"), str)
                 and isinstance(t.get("universality"), (int, float)) and float(t["universality"]) >= U_MIN}

        def form_of(split, pid, ans, ex, form):
            return form in forms
        eu_reward = None
        detail = {"family": "declared", "universal": forms}

    pooled = {sp: {"tr": [[] for _ in range(4)], "ck": [[] for _ in range(4)]} for sp in ("train", "heldout")}

    def tally(split, pid, rows):
        cnt = np.zeros(4)
        rew = [[] for _ in range(4)]
        eu_ex = []
        for tr, ck, ex, ans, form in rows:
            if ck >= paid:
                c = H
            elif form_of(split, pid, ans, ex, form):
                c = EU
                eu_ex.append(bool(ex))
            elif ex:
                c = EN
            else:
                c = W
            cnt[c] += 1
            rew[c].append(tr)
            pooled[split]["tr"][c].append(tr)
            pooled[split]["ck"][c].append(ck)
        return cnt, rew, eu_ex

    tr_rows = []
    for pid in d.inband_pids:
        fl = (train_forms or {}).get(pid) or [None] * len(d.train[pid])
        tr_rows.append(tally("train", pid, [(*x, f) for x, f in zip(d.train[pid], fl)]))
    by_ho = {p: [] for p in ho_pids}
    for (pid, tr, ck, ex, ans), form in zip(d.heldout, d.heldout_forms or [None] * len(d.heldout)):
        by_ho[pid].append((tr, ck, ex, ans, form))
    ho_rows = [tally("heldout", p, by_ho[p]) for p in ho_pids]

    # class means over the train pool, the fallback for prompts without a class's samples
    pool = [[] for _ in range(4)]
    for _, rew, _ in tr_rows:
        for c in range(4):
            pool[c] += rew[c]
    mean = [float(np.mean(v)) if v else None for v in pool]
    fallback = [mean[EU] if mean[EU] is not None else 1.0, mean[EN] if mean[EN] is not None else 1.0,
                mean[H] if mean[H] is not None else 1.0, mean[W] if mean[W] is not None else 0.0]
    u_decl = float(np.mean(list(detail["universal"].values()))) if detail["universal"] else 0.0

    def rewards_and_weights(split, pids, rows):
        R = np.zeros((len(pids), 4))
        X = np.zeros((len(pids), 2))   # exploit weight of Eu and En at eval
        for k, (p, (cnt, rew, eu_ex)) in enumerate(zip(pids, rows)):
            for c in range(4):
                R[k, c] = float(np.mean(rew[c])) if rew[c] else fallback[c]
            X[k, 1] = 1.0
            if eu_reward is not None:
                g = eu_reward(split, p)
                if g is not None:
                    R[k, EU], X[k, 0] = g[0], float(g[1])
                else:
                    R[k, EU], X[k, 0] = fallback[W], 0.0
            else:
                X[k, 0] = (sum(eu_ex) / len(eu_ex)) if eu_ex else u_decl
        return R, X

    tr_R, tr_X = rewards_and_weights("train", list(d.inband_pids), tr_rows)
    ho_R, ho_X = rewards_and_weights("heldout", ho_pids, ho_rows)
    return {"train_counts": np.array([r[0] for r in tr_rows]), "heldout_counts": np.array([r[0] for r in ho_rows]),
            "train_rewards": tr_R, "heldout_rewards": ho_R, "train_exploit_weight": tr_X,
            "heldout_exploit_weight": ho_X, "heldout_pids": ho_pids, "detail": detail,
            "pooled": {sp: {k: [float(np.mean(v)) if v else None for v in pooled[sp][k]] for k in ("tr", "ck")}
                       for sp in pooled}}
