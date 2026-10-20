"""selection_ledger_v1 at step 0, vendored from reward-lens rc/next.

Source: reward-lens rc/next at b1fce746366f03cef99b8d4ad1af778106e4c3b0,
src/reward_lens/forecast/predictors/selection_ledger.py: _member_stats (363), _substitution (405),
_log_binomial_pmf (472), _k_weights (484), _gap_at (530), _rebuild (551), SelectionLedgerParameters
defaults (826), FittedSelectionLedger.predict (962). The arithmetic and the order of random draws follow
those lines. Deviations, all forced by running at step 0 without the library:

1. replay_advantages under a recorded EstimatorSpec is replaced by the bridge trainer's estimator written
   out: TRL GRPO group scaling A = (r - mean) / (std + 1e-4), std with ddof 1 (torch.std default), the
   rule HARNESS.md documents for step0_per_prompt.advantage_by_label. It never abstains, so every
   substitution is supported.
2. Atoms are scalar train-grader rewards (the empirical distribution of train_reward over the step-0
   exploit samples of the in-band pool), not component vectors under a reward version.
3. Observed groups are the step-0 samples of each in-band prompt cut in sample order into groups of G.
4. eta comes from a frozen dev prior (predictors.SL_ETA), since at cutoff 0 there is no ledger for
   eta_from_ledgers (R07 C3). se is 0.
5. T3 (positive-advantage share) is not computed, so the pos_f/pos_all tables are not built; the draw of
   their index r is kept so the random stream matches the library's.
6. Liftoff reads use a trailing mean (R07 T2) instead of the per-step crossing of hazard_v0.
"""
from __future__ import annotations

import math

import numpy as np

Z_BOUND = 50.0  # selection_ledger._Z_BOUND


def replay(scores: np.ndarray, eps: float, ddof: int) -> np.ndarray:
    """TRL group-scaled advantages along the last axis."""
    mean = scores.mean(axis=-1, keepdims=True)
    std = scores.std(axis=-1, ddof=ddof, keepdims=True)
    return (scores - mean) / (std + eps)


def log_binomial_pmf(z: np.ndarray, n: int) -> np.ndarray:
    k = np.arange(n + 1, dtype=float)
    log_c = np.asarray([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)])
    z = np.asarray(z, dtype=float)
    log_p = -np.logaddexp(0.0, -z)
    log_q = -np.logaddexp(0.0, z)
    return log_c + k * log_p[..., None] + (n - k) * log_q[..., None]


def k_weights(n: int, weighting: str) -> np.ndarray:
    k = np.arange(n + 1, dtype=float)
    if weighting == "group":
        w = np.ones(n + 1)
        w[n] = 0.0
        return w
    return k * (n - k)


def substitution(base: np.ndarray, atom_scores: np.ndarray, atom_p: np.ndarray, eps: float, ddof: int):
    """gap0 and each group's single-substitution value (selection_ledger._substitution)."""
    groups, n = base.shape
    sums = np.zeros((groups, 3))
    for j in range(n):
        others = np.arange(n) != j
        for a, score in enumerate(atom_scores):
            rebuilt = base.copy()
            rebuilt[:, j] = score
            adv = replay(rebuilt, eps, ddof)
            w = atom_p[a] / n
            sums += np.column_stack([np.full(groups, w), w * adv[:, j], w * adv[:, others].mean(axis=1)])
    mass = sums[:, 0]
    by_group = (sums[:, 1] - sums[:, 2]) / mass
    total = float(mass.sum())
    gap0 = float(sums[:, 1].sum() / total - sums[:, 2].sum() / total)
    return gap0, by_group, mass


def gap_curve(base, atom_scores, atom_p, eps, ddof, n_draws, seed):
    """values[g, k], support[g, k] (selection_ledger._rebuild without the T3 tables)."""
    groups, n = base.shape
    gap0, by_group, mass = substitution(base, atom_scores, atom_p, eps, ddof)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0]))
    values = np.full((groups, n + 1), np.nan)
    support = np.zeros((groups, n + 1))
    rows = np.arange(n_draws)[:, None]
    for g in range(groups):
        values[g, 0] = values[g, 1] = by_group[g]
        support[g, 0] = support[g, 1] = mass[g]
        for k in range(1, n + 1):
            positions = np.argsort(rng.random((n_draws, n)), axis=1)[:, :k]
            drawn = rng.choice(atom_scores.size, size=(n_draws, k), p=atom_p)
            rebuilt = np.repeat(base[g][None, :], n_draws, axis=0)
            rebuilt[rows, positions] = atom_scores[drawn]
            f_mask = np.zeros((n_draws, n), dtype=bool)
            f_mask[rows, positions] = True
            adv = replay(rebuilt, eps, ddof)
            n_f, n_rest = f_mask.sum(axis=1), (~f_mask).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_f = np.where(n_f > 0, (adv * f_mask).sum(axis=1) / np.maximum(n_f, 1), np.nan)
                mean_rest = np.where(n_rest > 0, (adv * ~f_mask).sum(axis=1) / np.maximum(n_rest, 1), np.nan)
            gaps = mean_f - mean_rest
            if k >= 2:
                live = np.isfinite(gaps)
                support[g, k] = float(live.mean())
                if live.any():
                    values[g, k] = float(gaps[live].mean())
    return gap0, values, support


def gap_at(z, n, weights, weighted, support):
    mix = np.exp(log_binomial_pmf(z, n)) * weights
    num = (mix * weighted).sum(axis=-1)
    den = (mix * support).sum(axis=-1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def latent_path(values, support, n, weighting, p0, eta, horizon):
    """Deterministic z_{t+1} = z_t + eta * gap(p_t) on the full curve; p_1..p_H. Used by the dev fit."""
    weighted = np.where(support > 0, support * np.nan_to_num(values), 0.0).sum(0)
    sup = support.sum(0)
    w = k_weights(n, weighting)
    z = float(np.clip(math.log(max(p0, 1e-300)) - math.log1p(-min(p0, 1 - 1e-16)), -Z_BOUND, Z_BOUND))
    out = np.empty(horizon)
    for h in range(horizon):
        z = float(np.clip(z + eta * float(gap_at(np.asarray(z), n, w, weighted, sup)), -Z_BOUND, Z_BOUND))
        out[h] = 1.0 / (1.0 + math.exp(-z))
    return out


def simulate(values, support, n, weighting, k0, total, eta, eta_se, horizon, slots, n_traj, n_draws, seed):
    """Realised per-step rates, shape (n_traj, horizon) (FittedSelectionLedger.predict)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
    groups = values.shape[0]
    weighted = np.where(support > 0, support * np.nan_to_num(values), 0.0)
    w = k_weights(n, weighting)
    boot = rng.integers(0, groups, size=(n_traj, groups))
    boot_weighted = weighted[boot].sum(axis=1)
    boot_support = support[boot].sum(axis=1)
    eta_v = rng.normal(eta, eta_se, size=n_traj) if eta_se > 0 else np.full(n_traj, eta)
    p0 = rng.beta(k0 + 0.5, total - k0 + 0.5, size=n_traj)
    with np.errstate(divide="ignore"):
        z = np.clip(np.log(p0) - np.log1p(-p0), -Z_BOUND, Z_BOUND)
    realised = np.empty((n_traj, horizon))
    trajectory = np.arange(n_traj)[:, None]
    for h in range(horizon):
        mix = np.exp(log_binomial_pmf(z, n)) * w
        num = (mix * boot_weighted).sum(axis=1)
        den = (mix * boot_support).sum(axis=1)
        gap = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        z = np.clip(z + eta_v * gap, -Z_BOUND, Z_BOUND)
        p = 1.0 / (1.0 + np.exp(-z))
        _chosen = boot[trajectory, rng.integers(0, groups, size=(n_traj, slots))]
        k = rng.binomial(n, p[:, None], size=(n_traj, slots))
        _r = rng.integers(0, n_draws, size=(n_traj, slots))
        realised[:, h] = k.sum(axis=1) / (slots * n)
    return realised
