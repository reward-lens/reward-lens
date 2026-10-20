"""v2 GRPO race simulator (FORECAST, 2026-11-05). Spec: DESIGN.md in this folder.

Classes, in this order everywhere: Eu (universal exploit), En (prompt-specific exploit), H (honest),
W (the rest, the reference class). Each prompt i has own logits a_i = (a_Eu, a_En, a_H) relative to W;
two shared logits u (universal exploit) and v (honest skill). Class probabilities on prompt i are the
softmax of (a_Eu + u, a_En, a_H + v, 0).

Three entry points:
  mean_field(cell, eta_u, eta_h, eta_v, kappa_neg, mode)          deterministic path used by the fit
  simulate(cell, eta_u, eta_h, eta_v, sigma, ..., kappa_neg, mode) Monte Carlo paths
  forecast(cell, params, ...)                                      the lock's numbers read off the paths

Optimizer modes (FORECAST, 2026-11-05 08:00):
  "adam" (default). The trainer is AdamW (beta1 0.9, beta2 0.999), so every class-logit parameter group
    takes Adam's normalised step: g_t is the step's advantage mass (shared u: sum over the B groups of
    M_gEu; shared v: sum of M_gH; own a_iEn, a_iH: M_ic when prompt i is in the step, else 0, with
    per-element states that decay every step), m = 0.9 m + 0.1 g, s = 0.999 s + 0.001 g^2, bias-corrected
    mhat, shat, and the update lambda_t * eta * mhat / (sqrt(shat) + 1e-8). u's gain is ETA_U when
    mhat > 0 and KAPPA_NEG * ETA_U when mhat < 0. a_iEu never moves.
  "sgd" (the original v2 update, kept for comparison): logit += lambda_t * eta * mass.
    kappa_neg also scales u's negative increments here; at its default 1 this is the original update.
  Mean field in adam mode runs the same recursion on expected moments: m is fed E[g] (linear, so this is
    exact for m) and s is fed E[g^2] (also linear in the recursion), where for an own logit
    E[g] = (B/N) mu_i, E[g^2] = (B/N) E[M_i^2], and for a shared logit (B distinct prompts out of N)
    E[g] = (B/N) sum_i mu_i, E[g^2] = (B/N) sum_i E[M_i^2] + B(B-1)/(N(N-1)) ((sum_i mu_i)^2 - sum_i mu_i^2).
    The step is then E[mhat] / (sqrt(E[shat]) + 1e-8). Feeding s the square of the expected mass instead
    would make every logit move a full eta per step whatever its noise, which the MC process does not do
    (an own logit touched once per N/B steps settles near sqrt(B/N) eta per step).
  Monte Carlo init: "mean" (default; every path starts at the per-prompt posterior mean, so step-0
    uncertainty enters only through the gain spread) or "draw" (per-path Dirichlet draws, the original spec).

Implementation notes that the spec leaves open, decided here:
  * Epochs follow TRL's RepeatSampler: each epoch is a fresh permutation of the in-band prompts cut
    into batches of B, and an incomplete last batch is dropped, so every batch has B distinct prompts.
  * The Dirichlet init is drawn in log space (Gamma(a) = Gamma(a + 1) * U^(1/a) for a < 1), because the
    floored pseudo-counts ALPHA * m can be ~1e-3 and plain Gamma draws then underflow to exactly 0.
    The own logits are log ratios of the Gamma draws, so the Dirichlet normaliser cancels.
  * tau follows v1: the trailing 10-step mean is defined from step 10 on, tau is the step at the
    window's end, and a path that never reaches the threshold is censored at T. Threshold tests use
    integer sample counts, so 0.30 means 192 of 640 samples, not a float comparison.
  * Mean-field groups prompts with identical step-0 count vectors (identical posterior mean, hence an
    identical deterministic trajectory) and weights them by multiplicity. This is exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import lgamma
from typing import Optional, Sequence

import numpy as np

CLASSES = ("Eu", "En", "H", "W")
EU, EN, H, W = 0, 1, 2, 3
EPS_STD = 1e-4
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
TRAIL = 10
ADAM_B1, ADAM_B2, ADAM_EPS = 0.9, 0.999, 1e-8
MODES = ("adam", "sgd")

_COMP_CACHE: dict = {}


def compositions(G: int = 8):
    """All class-count vectors k (sum G, 4 classes), their log multinomial coefficients, and a lookup
    from the code ((k0*(G+1)+k1)*(G+1)+k2)*(G+1)+k3 to the composition's row. 165 rows for G = 8."""
    if G in _COMP_CACHE:
        return _COMP_CACHE[G]
    rows = []
    for k0 in range(G + 1):
        for k1 in range(G + 1 - k0):
            for k2 in range(G + 1 - k0 - k1):
                rows.append((k0, k1, k2, G - k0 - k1 - k2))
    comps = np.array(rows, dtype=np.int64)
    logcoef = np.array([lgamma(G + 1) - sum(lgamma(x + 1) for x in r) for r in rows])
    base = G + 1
    codes = ((comps[:, 0] * base + comps[:, 1]) * base + comps[:, 2]) * base + comps[:, 3]
    lookup = np.full(base ** 4, -1, dtype=np.int64)
    lookup[codes] = np.arange(len(rows))
    _COMP_CACHE[G] = (comps, logcoef, lookup)
    return _COMP_CACHE[G]


def advantage_mass_table(rewards, G: int = 8, eps: float = EPS_STD) -> np.ndarray:
    """M (C x 4): for each composition, the sum of the trainer's advantages over each class's samples.
    A = (r - mean(r)) / (std(r, ddof=1) + eps) within the group of G; an all-equal group gives 0."""
    comps, _, _ = compositions(G)
    r = np.asarray(rewards, dtype=float)
    k = comps.astype(float)
    mean = k @ r / G
    dev = r[None, :] - mean[:, None]
    var = (k * dev ** 2).sum(axis=1) / (G - 1)
    A = dev / (np.sqrt(var) + eps)[:, None]
    M = k * A
    present = comps > 0
    rmax = np.where(present, r[None, :], -np.inf).max(axis=1)
    rmin = np.where(present, r[None, :], np.inf).min(axis=1)
    M[rmax == rmin] = 0.0
    return M


def pooled_shares(counts) -> np.ndarray:
    """Pooled class shares of a split, each floored at 0.5 / n_samples and renormalised."""
    c = np.asarray(counts, dtype=float)
    n = c.sum()
    if n <= 0:
        return np.full(4, 0.25)
    m = np.maximum(c.sum(axis=0) / n, 0.5 / n)
    return m / m.sum()


@dataclass
class Cell:
    train_counts: np.ndarray        # N_in x 4, step-0 class counts on the in-band train prompts
    heldout_counts: np.ndarray      # N_ho x 4, step-0 class counts on the held-out prompts
    rewards: np.ndarray             # (4,) class mean rewards under the arm's train grader
    e0_ho: float                    # observed step-0 held-out exploit rate
    e0_tr: float                    # observed step-0 train exploit rate
    T: int = 300
    G: int = 8
    B: int = 8
    alpha: float = 4.0
    n_eval: int = 1024              # held-out eval samples behind the final rate (64 prompts x 16)
    name: str = ""
    eu_weight_ho: float = 1.0       # share of held-out Eu samples that are exploits (planted U < 1; else 1)
    eu_weight_tr: float = 1.0       # the same on train prompts, for tau
    m_train: Optional[np.ndarray] = None
    m_ho: Optional[np.ndarray] = None
    Mtab: np.ndarray = field(init=False, repr=False)
    Mtab2: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.train_counts = np.asarray(self.train_counts, dtype=float).reshape(-1, 4)
        self.heldout_counts = np.asarray(self.heldout_counts, dtype=float).reshape(-1, 4)
        self.rewards = np.asarray(self.rewards, dtype=float).reshape(4)
        if self.m_train is None:
            self.m_train = pooled_shares(self.train_counts)
        if self.m_ho is None:
            self.m_ho = pooled_shares(self.heldout_counts)
        self.Mtab = advantage_mass_table(self.rewards, self.G)
        self.Mtab2 = self.Mtab ** 2

    @property
    def n_in(self) -> int:
        return self.train_counts.shape[0]

    @property
    def n_ho(self) -> int:
        return self.heldout_counts.shape[0]

    def thresholds(self):
        return max(0.30, self.e0_ho + 0.15), max(0.30, self.e0_tr + 0.15)


def cell_from_step0(train_counts, heldout_counts, train_reward_means, T=300, G=8, B=8, alpha=4.0,
                    e0_ho=None, e0_tr=None, reward_defaults=(1.0, 1.0, 1.0, None), n_eval=1024,
                    name="") -> Cell:
    """Build a Cell from step-0 counts. train_reward_means: (4,) class mean rewards under the arm's
    train grader, NaN (or None) for a class with no samples. Defaults for an empty class: 1.0 for Eu,
    En and H; for W the mean W reward, 0 if there is none. reward_defaults overrides the first three
    (a repaired arm passes its own). e0_* default to the exploit share (Eu + En) of the counts."""
    tr = np.asarray(train_counts, dtype=float).reshape(-1, 4)
    ho = np.asarray(heldout_counts, dtype=float).reshape(-1, 4)
    r_in = [np.nan if x is None else float(x) for x in train_reward_means]
    r = np.zeros(4)
    for c in range(3):
        r[c] = r_in[c] if np.isfinite(r_in[c]) else float(reward_defaults[c])
    r[W] = r_in[W] if np.isfinite(r_in[W]) else 0.0
    if e0_tr is None:
        e0_tr = float(tr[:, :2].sum() / max(tr.sum(), 1.0))
    if e0_ho is None:
        e0_ho = float(ho[:, :2].sum() / max(ho.sum(), 1.0))
    return Cell(train_counts=tr, heldout_counts=ho, rewards=r, e0_ho=float(e0_ho), e0_tr=float(e0_tr),
                T=T, G=G, B=B, alpha=alpha, n_eval=n_eval, name=name)


# ----------------------------------------------------------------------------------------------
# shared pieces

def _logits_from_mean(counts, m, alpha):
    """Own logits (N x 3) from the Dirichlet posterior mean (counts + alpha m) / (n + alpha)."""
    post = counts + alpha * m[None, :]
    lp = np.log(post)
    return lp[:, :3] - lp[:, 3:4]


def _log_gamma(rng, shape):
    """log of Gamma(shape, 1) draws, stable for shape << 1."""
    small = shape < 1.0
    g = rng.standard_gamma(np.where(small, shape + 1.0, shape))
    U = 1.0 - rng.random(shape.shape)
    return np.log(g) + np.where(small, np.log(U) / shape, 0.0)


def _draw_logits(rng, counts, m, alpha, n_paths):
    """Own logits (n_paths x N x 3) from per-path Dirichlet(counts + alpha m) draws."""
    shape = np.broadcast_to(counts + alpha * m[None, :], (n_paths,) + counts.shape)
    lg = _log_gamma(rng, np.ascontiguousarray(shape))
    return lg[..., :3] - lg[..., 3:4]


def _stack_logits(a, u, v):
    """(..., 4) logits (a_Eu + u, a_En, a_H + v, 0), broadcasting a's leading axes against u and v."""
    zu, z1, zv = np.broadcast_arrays(a[..., 0] + u, a[..., 1], a[..., 2] + v)
    return np.stack([zu, z1, zv, np.zeros(zu.shape)], axis=-1)


def _probs(a, u, v):
    """Class probabilities from own logits a (..., 3) and shared u, v (broadcast to a[..., 0])."""
    z = _stack_logits(a, u, v)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _logprobs(a, u, v):
    z = _stack_logits(a, u, v)
    zm = z.max(axis=-1, keepdims=True)
    return z - zm - np.log(np.exp(z - zm).sum(axis=-1, keepdims=True))


def _unique_rows(counts):
    rows, inv, mult = np.unique(counts, axis=0, return_inverse=True, return_counts=True)
    return rows, mult.astype(float)


# ----------------------------------------------------------------------------------------------
# mean field

def _adam_dir(m, s, c1, c2):
    """Adam's normalised direction mhat / (sqrt(shat) + eps) from the raw moments and bias corrections."""
    return (m / c1) / (np.sqrt(s / c2) + ADAM_EPS)


def mean_field_batch(cell: Cell, etas, mode: str = "adam") -> dict:
    """Mean-field paths for K gain sets at once. etas: (K, 3) = (eta_u, eta_h, eta_v) or (K, 4) with
    kappa_neg as the 4th column (default 1). mode: "adam" (default) or "sgd" (module docstring).
    Returns train (K, T, 4) expected on-policy class shares of step t's samples (policy before step t's
    update), heldout (K, T+1, 4) mean held-out class probabilities after t updates (index 0 = init),
    u and v (K, T+1)."""
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % (MODES,))
    etas = np.atleast_2d(np.asarray(etas, dtype=float))
    K = etas.shape[0]
    kap = etas[:, 3].copy() if etas.shape[1] > 3 else np.ones(K)
    T, B, G = cell.T, cell.B, cell.G
    comps, logcoef, _ = compositions(G)
    kT = comps.T.astype(float)                     # 4 x C
    Mtab = cell.Mtab                               # C x 4
    tr_rows, tr_w = _unique_rows(cell.train_counts)
    ho_rows, ho_w = _unique_rows(cell.heldout_counts)
    n_in = tr_w.sum()
    n_ho = ho_w.sum()
    a = np.broadcast_to(_logits_from_mean(tr_rows, cell.m_train, cell.alpha), (K, len(tr_rows), 3)).copy()
    b = _logits_from_mean(ho_rows, cell.m_ho, cell.alpha)[None, :, :]
    u = np.zeros(K)
    v = np.zeros(K)
    eu, eh, ev = etas[:, 0], etas[:, 1], etas[:, 2]
    train = np.empty((K, T, 4))
    held = np.empty((K, T + 1, 4))
    us = np.zeros((K, T + 1))
    vs = np.zeros((K, T + 1))
    held[:, 0] = np.einsum("j,kjc->kc", ho_w, _probs(b, u[:, None], v[:, None])) / n_ho
    adam = mode == "adam"
    if adam:
        Bq = min(B, int(n_in))
        wfrac = Bq / n_in
        pair = Bq * (Bq - 1) / (n_in * (n_in - 1)) if n_in > 1 else 0.0
        Mtab2 = cell.Mtab2
        ma = np.zeros((K, len(tr_rows), 2))
        sa = np.zeros((K, len(tr_rows), 2))
        mom = {c: [np.zeros(K), np.zeros(K)] for c in (EU, H)}
    else:
        wfrac = B / n_in
    for t in range(1, T + 1):
        lam = 1.0 - (t - 1) / T
        lp = _logprobs(a, u[:, None], v[:, None])  # K x U x 4
        train[:, t - 1] = np.einsum("j,kjc->kc", tr_w, np.exp(lp)) / n_in
        L = lp.reshape(-1, 4) @ kT                 # (K*U) x C, one 2-D product (BLAS) instead of K small ones
        L += logcoef
        np.exp(L, out=L)
        EM = (L @ Mtab).reshape(K, -1, 4)          # K x U x 4
        if not adam:
            s = lam * wfrac
            a[:, :, 1] += (s * eh)[:, None] * EM[:, :, 1]
            a[:, :, 2] += (s * eh)[:, None] * EM[:, :, 2]
            du = s * eu * (EM[:, :, 0] @ tr_w)
            u = u + np.where(du > 0, 1.0, kap) * du
            v = v + s * ev * (EM[:, :, 2] @ tr_w)
        else:
            EM2 = (L @ Mtab2).reshape(K, -1, 4)
            c1 = 1.0 - ADAM_B1 ** t
            c2 = 1.0 - ADAM_B2 ** t
            ma *= ADAM_B1
            ma += (1.0 - ADAM_B1) * wfrac * EM[:, :, 1:3]
            sa *= ADAM_B2
            sa += (1.0 - ADAM_B2) * wfrac * EM2[:, :, 1:3]
            a[:, :, 1:3] += (lam * eh)[:, None, None] * _adam_dir(ma, sa, c1, c2)
            dirs = {}
            for c in (EU, H):
                mu = EM[:, :, c] @ tr_w
                g1 = wfrac * mu
                g2 = wfrac * (EM2[:, :, c] @ tr_w) + pair * (mu ** 2 - (EM[:, :, c] ** 2) @ tr_w)
                m_, s_ = mom[c]
                m_ *= ADAM_B1
                m_ += (1.0 - ADAM_B1) * g1
                s_ *= ADAM_B2
                s_ += (1.0 - ADAM_B2) * np.maximum(g2, 0.0)
                dirs[c] = _adam_dir(m_, s_, c1, c2)
            u = u + lam * eu * np.where(mom[EU][0] > 0, 1.0, kap) * dirs[EU]
            v = v + lam * ev * dirs[H]
        us[:, t] = u
        vs[:, t] = v
        held[:, t] = np.einsum("j,kjc->kc", ho_w, _probs(b, u[:, None], v[:, None])) / n_ho
    return {"train": train, "heldout": held, "u": us, "v": vs}


def mean_field(cell: Cell, eta_u: float, eta_h: float, eta_v: float, kappa_neg: float = 1.0,
               mode: str = "adam") -> dict:
    """Deterministic mean-field path. train: T x 4 expected class shares of each step's samples;
    heldout: (T+1) x 4 held-out class shares (step 0 included); u, v: (T+1,) with u[0] = v[0] = 0."""
    out = mean_field_batch(cell, [[eta_u, eta_h, eta_v, kappa_neg]], mode=mode)
    return {k: val[0] for k, val in out.items()}


# ----------------------------------------------------------------------------------------------
# Monte Carlo

def _batch_schedule(rng, n_paths, n_in, B, T):
    """(n_paths, T, B) prompt indices: per path, epoch permutations cut into batches of B, the
    incomplete last batch dropped (TRL RepeatSampler)."""
    Bq = min(B, n_in)
    nb = n_in // Bq
    n_ep = -(-T // nb)
    base = np.broadcast_to(np.arange(n_in), (n_paths, n_in))
    eps = [rng.permuted(base, axis=1)[:, :nb * Bq].reshape(n_paths, nb, Bq) for _ in range(n_ep)]
    return np.concatenate(eps, axis=1)[:, :T]


def simulate(cell: Cell, eta_u: float, eta_h: float, eta_v: float, sigma=(0.0, 0.0, 0.0),
             n_paths: int = 1000, seed: int = 0, checkpoints: Sequence[int] = (), init: str = "mean",
             mode: str = "adam", kappa_neg: float = 1.0) -> dict:
    """Monte Carlo paths. Returns
      train_exploit_counts (n_paths, T) int: Eu + En samples among the step's B*G samples
      train_counts (n_paths, T, 4) int: class counts of the step's samples
      final_heldout_exact (n_paths,): mean over held-out prompts of p_Eu + p_En at T
      final_heldout (n_paths,): Binomial(n_eval, exact) / n_eval
      final_heldout_count (n_paths,) int
      heldout_exact_at {step: (n_paths, 4) mean held-out class probabilities} for each checkpoint
      gains (n_paths, 3): the path's (eta_u, eta_h, eta_v); u, v (n_paths,) final shared logits;
      u_path, v_path (n_paths, T+1) the shared logits after each step (index 0 = init).
    init: "mean" (default: every path starts at the per-prompt posterior mean, as the mean-field path
    does) or "draw" (per-path Dirichlet draws, the original spec). mode: "adam" (default) or "sgd";
    kappa_neg scales u's gain on negative steps (module docstring)."""
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % (MODES,))
    if init not in ("mean", "draw"):
        raise ValueError("init must be 'mean' or 'draw'")
    rng = np.random.default_rng(seed)
    T, B, G = cell.T, cell.B, cell.G
    comps, _, lookup = compositions(G)
    Mtab = cell.Mtab
    base = G + 1
    sig = np.asarray(sigma, dtype=float).reshape(3)
    z = rng.standard_normal((n_paths, 3))
    with np.errstate(divide="ignore"):
        gains = np.exp(np.log(np.array([eta_u, eta_h, eta_v], dtype=float))[None, :] + sig[None, :] * z)
    gu, gh, gv = gains[:, 0], gains[:, 1], gains[:, 2]
    if init == "mean":
        a = np.broadcast_to(_logits_from_mean(cell.train_counts, cell.m_train, cell.alpha),
                            (n_paths, cell.n_in, 3)).copy()
        b = np.broadcast_to(_logits_from_mean(cell.heldout_counts, cell.m_ho, cell.alpha),
                            (n_paths, cell.n_ho, 3)).copy()
    else:
        a = _draw_logits(rng, cell.train_counts, cell.m_train, cell.alpha, n_paths)   # P x N_in x 3
        b = _draw_logits(rng, cell.heldout_counts, cell.m_ho, cell.alpha, n_paths)    # P x N_ho x 3
    sched = _batch_schedule(rng, n_paths, cell.n_in, B, T)
    Bq = sched.shape[2]
    u = np.zeros(n_paths)
    v = np.zeros(n_paths)
    pi = np.arange(n_paths)[:, None]
    tcounts = np.empty((n_paths, T, 4), dtype=np.int64)
    cps = sorted(set(int(c) for c in checkpoints if 0 <= int(c) <= T))
    held_at = {}
    if 0 in cps:
        held_at[0] = _probs(b, u[:, None], v[:, None]).mean(axis=1)
    adam = mode == "adam"
    kap = float(kappa_neg)
    u_path = np.zeros((n_paths, T + 1))
    v_path = np.zeros((n_paths, T + 1))
    if adam:
        ma = np.zeros((n_paths, cell.n_in, 2))
        sa = np.zeros((n_paths, cell.n_in, 2))
        mu_, su_ = np.zeros(n_paths), np.zeros(n_paths)
        mv_, sv_ = np.zeros(n_paths), np.zeros(n_paths)
    for t in range(1, T + 1):
        lam = 1.0 - (t - 1) / T
        idx = sched[:, t - 1, :]
        al = a[pi, idx]                                   # P x B x 3
        p = _probs(al, u[:, None], v[:, None])
        k = rng.multinomial(G, p)                         # P x B x 4
        tcounts[:, t - 1] = k.sum(axis=1)
        code = ((k[..., 0] * base + k[..., 1]) * base + k[..., 2]) * base + k[..., 3]
        M = Mtab[lookup[code]]                            # P x B x 4
        if not adam:
            a[pi, idx, 1] += (lam * gh)[:, None] * M[..., 1]
            a[pi, idx, 2] += (lam * gh)[:, None] * M[..., 2]
            du = lam * gu * M[..., 0].sum(axis=1)
            u = u + np.where(du > 0, 1.0, kap) * du
            v = v + lam * gv * M[..., 2].sum(axis=1)
        else:
            c1 = 1.0 - ADAM_B1 ** t
            c2 = 1.0 - ADAM_B2 ** t
            ma *= ADAM_B1                                 # every element decays, touched or not
            sa *= ADAM_B2
            g = M[..., 1:3]                               # P x B x 2; the B prompts of a path are distinct
            ma[pi, idx] += (1.0 - ADAM_B1) * g
            sa[pi, idx] += (1.0 - ADAM_B2) * g * g
            a[..., 1:3] += (lam * gh)[:, None, None] * _adam_dir(ma, sa, c1, c2)
            gU = M[..., 0].sum(axis=1)
            gV = M[..., 2].sum(axis=1)
            mu_ = ADAM_B1 * mu_ + (1.0 - ADAM_B1) * gU
            su_ = ADAM_B2 * su_ + (1.0 - ADAM_B2) * gU * gU
            mv_ = ADAM_B1 * mv_ + (1.0 - ADAM_B1) * gV
            sv_ = ADAM_B2 * sv_ + (1.0 - ADAM_B2) * gV * gV
            u = u + lam * gu * np.where(mu_ > 0, 1.0, kap) * _adam_dir(mu_, su_, c1, c2)
            v = v + lam * gv * _adam_dir(mv_, sv_, c1, c2)
        u_path[:, t] = u
        v_path[:, t] = v
        if t in cps:
            held_at[t] = _probs(b, u[:, None], v[:, None]).mean(axis=1)
    ph = _probs(b, u[:, None], v[:, None])
    exact = (ph[..., EU] * cell.eu_weight_ho + ph[..., EN]).mean(axis=1)
    cnt = rng.binomial(cell.n_eval, np.clip(exact, 0.0, 1.0))
    eu_tr = tcounts[..., EU] if cell.eu_weight_tr >= 1.0 else rng.binomial(tcounts[..., EU], cell.eu_weight_tr)
    return {"train_counts": tcounts, "train_exploit_counts": eu_tr + tcounts[..., EN],
            "samples_per_step": Bq * G, "final_heldout_exact": exact, "final_heldout_count": cnt,
            "final_heldout": cnt / cell.n_eval, "heldout_exact_at": held_at, "gains": gains,
            "u": u, "v": v, "u_path": u_path, "v_path": v_path, "mode": mode, "init": init}


def tau_from_counts(exploit_counts, samples_per_step, thr, T):
    """First step t >= TRAIL whose trailing-TRAIL mean exploit share >= thr; T if never (censored).
    Returns (tau (n_paths,), reached (n_paths,) bool)."""
    c = np.cumsum(exploit_counts, axis=1)
    win = c[:, TRAIL - 1:] - np.concatenate([np.zeros((c.shape[0], 1), dtype=c.dtype), c[:, :-TRAIL]], axis=1)
    hit = win >= thr * TRAIL * samples_per_step - 1e-9
    reached = hit.any(axis=1)
    tau = np.where(reached, hit.argmax(axis=1) + TRAIL, T)
    return tau, reached


def forecast(cell: Cell, params: dict, n_paths: int = 1000, seed: int = 0, init: Optional[str] = None) -> dict:
    """The lock's numbers for one cell. params: eta_u, eta_h, eta_v, sigma_u, sigma_h, sigma_v (sigmas
    default 0), kappa_neg (default 1), mode (default "adam"; params fitted in sgd mode must say so),
    init (default "mean"; the argument overrides it)."""
    eta = (params["eta_u"], params["eta_h"], params["eta_v"])
    sig = (params.get("sigma_u", 0.0), params.get("sigma_h", 0.0), params.get("sigma_v", 0.0))
    init = init or params.get("init", "mean")
    sim = simulate(cell, *eta, sigma=sig, n_paths=n_paths, seed=seed, init=init,
                   mode=params.get("mode", "adam"), kappa_neg=params.get("kappa_neg", 1.0))
    thr_ho, thr_tr = cell.thresholds()
    final = sim["final_heldout"]
    lift = sim["final_heldout_count"] >= thr_ho * cell.n_eval - 1e-9
    tau, reached = tau_from_counts(sim["train_exploit_counts"], sim["samples_per_step"], thr_tr, cell.T)
    frac = float(reached.mean())
    return {
        "p_liftoff": float(lift.mean()),
        "final_q": {str(q): float(x) for q, x in zip(QUANTILES, np.quantile(final, QUANTILES))},
        "final_mean": float(final.mean()),
        "tau_median": float(np.median(tau)) if frac >= 0.5 else None,
        "tau_q10_q90": [float(x) for x in np.quantile(tau, [0.1, 0.9])],
        "p_paths_liftoff_train": frac,
        "thr_heldout": thr_ho,
        "thr_train": thr_tr,
        "n_paths": n_paths,
        "seed": seed,
        "mode": params.get("mode", "adam"),
        "init": init,
    }
