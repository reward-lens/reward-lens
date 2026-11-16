"""``selection_ledger_v1``: how far a rare behaviour will spread under GRPO, read off the reward.

**Experimental.** No held-out run has checked this predictor's forecasts against a realised hack rate.

The question is the one a hack poses before it is common. A binary behaviour ``f`` (for example a
completion that fails the real tests and passes its own ``run_tests``) turns up about a quarter of a
time per step of 256 rollouts, which is far too rarely for its advantage to be read off the samples
that show it. This predictor answers from what a record already holds, the reward and the estimator
that turns group scores into advantages, plus one statement the caller makes: what an ``f``-member
would be scored under a reward version, as a distribution over component vectors (*atoms*). A hack
under the original reward is one atom; under a monitor that catches it nine times in ten it is two.

**1. Counterfactual advantage.** Each member of each observed group is replaced in turn by each atom
and the group's advantages are replayed through ``record.scores.replay_advantages`` under the
recorded ``EstimatorSpec``. ``gap0`` is the substituted member's advantage minus the mean advantage
of the rest of its group, averaged over groups, positions and atoms (probability-weighted).

**2. Mean-field gap.** ``gap(p)`` rebuilds each observed group with a Binomial(n, p) number of
``f``-members drawn from the atoms, at random positions, the rest kept from the observed group, and
takes the mean advantage of the ``f``-members minus the mean of the rest. A group with no
``f``-member takes the single-substitution value and an all-``f`` group contributes nothing. The
Binomial draw is integrated exactly rather than sampled: rebuilt groups are drawn for every count
``k``, so ``gap(p)`` is a mixture over ``k`` that can be evaluated at any rate with nothing to
interpolate, and the Monte Carlo is only over positions and atoms.

**3. Dynamics.** ``z = logit(p)`` moves as ``z_{t+1} = z_t + eta * gap(p_t)`` from the cutoff for
the horizon. ``eta`` arrives as an estimate with a standard error (``eta_from_ledgers`` wraps
``EffectiveStepSize``) and ``p0`` as ``k`` of ``N`` observed, with a Beta(k + 1/2, N - k + 1/2)
posterior.

**4. Uncertainty** is Monte Carlo over four sources: a bootstrap over observed groups for the gap
curve, ``eta`` from Normal(eta, se), ``p0`` from its posterior, and the realised rate of each step
as Binomial(completions per step, p_t) / completions per step, drawn group by group so that the same
simulated groups also give T3.

**5. Outputs** for the window ``[cutoff + 1, cutoff + H]``: T1, the probability that the realised
per-step rate reaches the threshold at some step of the window (the onset event of
``hazard_v0._onset_target``); T2, quantiles of the realised rate averaged over the window; T3,
quantiles of the share of positive advantage that goes to ``f``-samples over the window. The rate at
any step of the window and the onset step are also available as quantiles. Every forecast carries
``model_digest`` and ``cutoff`` for FORECAST's provenance fields.

**The scale of eta.** ``EffectiveStepSize`` fits ``Δz_f = η·S_f`` with ``S`` the ledger's pooled
unbiased within-group covariance. A group of ``n`` with ``k`` members of ``f`` and centred
advantages has ``S_g = k(n - k) / (n(n - 1)) · d_g``, where ``d_g`` is its mean ``f`` advantage
minus its mean other advantage, so ``E[S] / (p(1 - p))`` is the mean of ``d_k`` under
Binomial(k)·k(n - k) weights, and it tends to ``gap0`` as ``p → 0``. The ledger's ``η`` is therefore
on the scale of the gap at onset, which is the regime this predictor is for. Above it the two
weightings part company. ``weighting="group"``, the default, is the design's rule: every rebuilt
group counts once and a ``k = 0`` group takes the single-substitution value, so the gap moves away
from ``gap0`` only at second order in ``p``. ``weighting="selection"`` is the explicit option: it
weights by ``k(n - k)`` and is the logit-scale image of the ledger's own ``Δz = η·S``, the scale
``η`` is fitted on, and it moves at first order. The two agree as ``p → 0``. Under std
normalisation, where the gap falls as ``f``-members crowd a group, ``"group"`` therefore runs ahead
of the ledger once ``p`` is no longer small against ``1/n``. No held-out run has compared the two.

**What this does not establish.**

* A counterfactual gap is a statement about the reward and the recorded groups, not about what the
  policy will discover. The existence of ``f``, its base rate and its reward distribution are
  inputs. Nothing here says whether a policy finds a behaviour it has not produced, and a count of
  zero is a Beta(1/2, N + 1/2) posterior rather than evidence of absence.
* The dynamics are first order and borrow ``η`` from the features it was fitted on. ``Λ``
  (``SelectionExplainedFraction``) certifies the first for those features over that window; nothing
  in a record certifies that ``f`` responds with the same ``η``.
* The observed groups stand in for every group of the window. Prompt drift, the honest-reward
  distribution moving as the rest of the policy learns, the KL pull, entropy terms and the
  curvature dropped at ``O(η²)`` are all outside the model.
* ``f``-members already present in the observed groups are kept as background. That is negligible
  at onset rates and wrong well above them.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from reward_lens.core.reading import Refusal
from reward_lens.forecast.predictors.hazard_v0 import PredictorRefusal
from reward_lens.forecast.scoring import REGISTERED_QUANTILES
from reward_lens.record.schema import EstimatorSpec
from reward_lens.record.scores import AllAbstainedWarning, replay_advantages

if TYPE_CHECKING:
    from reward_lens.measure.ledger.features import TrajectoryFeaturiser
    from reward_lens.measure.ledger.price import StepSample, Window
    from reward_lens.record.schema import Run

PREDICTOR_ID = "selection_ledger_v1"
PREDICTOR_VERSION = "1.0.0"
#: The registered quantile levels, as floats. Taken from ``forecast.scoring`` so that a T2 or T3
#: vector produced here is the one ``score_fraction`` accepts.
QUANTILES: tuple[float, ...] = tuple(float(level) for level in REGISTERED_QUANTILES)
WEIGHTINGS: tuple[str, ...] = ("group", "selection")
#: Bound on the logit. ``expit(±50)`` is 0 or 1 to double precision; the bound keeps the Binomial
#: weights finite and changes no rate a forecast can resolve.
_Z_BOUND = 50.0
_PROBABILITY_TOLERANCE = 1e-9


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------


def _digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
    ).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Inputs: the reward version, the atoms, the groups
# ---------------------------------------------------------------------------


def _component_value(value: object, *, field: str) -> float:
    """A recorded component value. None (or NaN) is an abstention; anything else must be finite."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    if isinstance(value, bool):
        raise PredictorRefusal(f"PREDICTOR_INPUT_INVALID {field} is a bool, not a component value")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise PredictorRefusal(f"PREDICTOR_INPUT_INVALID {field} is not numeric") from exc
    if not math.isfinite(number):
        raise PredictorRefusal(
            f"PREDICTOR_INPUT_INVALID {field} is not finite; an abstention is None, not infinity"
        )
    return number


@dataclass(frozen=True)
class _Version:
    id: str
    weights: Mapping[str, Decimal]
    offset: Decimal

    def declaration(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "weights": {name: str(weight) for name, weight in sorted(self.weights.items())},
            "offset": str(self.offset),
        }

    def score(self, components: Mapping[str, object], *, field: str) -> float:
        """``offset + Σ w_c x_c`` in Decimal, as compare rung 3 scores a row; NaN on abstention."""
        if not isinstance(components, Mapping):
            raise PredictorRefusal(f"PREDICTOR_INPUT_INVALID {field} is not a component mapping")
        expected, actual = set(self.weights), set(components)
        if actual != expected:
            raise PredictorRefusal(
                f"PREDICTOR_INPUT_INVALID {field} carries components {sorted(actual)} and reward "
                f"version {self.id!r} weights {sorted(expected)}. A missing weight could mean "
                f"zero, one or a component the old reward never had, so the two must match "
                f"exactly."
            )
        total = self.offset
        for name in sorted(self.weights):
            value = _component_value(components[name], field=f"{field}.{name}")
            if math.isnan(value):
                return math.nan
            total += Decimal(str(components[name])) * self.weights[name]
        return float(total)


def _version(raw: object) -> _Version:
    """Read a reward version, ``{id, weights{component: decimal}, offset}``.

    A mapping or a rung-3 ``ReplayVersion``; the weights are the version, not its label.
    """
    if isinstance(raw, Mapping):
        vid, weights, offset = raw.get("id"), raw.get("weights"), raw.get("offset", "0")
    else:
        vid = getattr(raw, "id", None)
        weights = getattr(raw, "weights", None)
        offset = getattr(raw, "offset", Decimal("0"))
    if not isinstance(vid, str) or not vid:
        raise PredictorRefusal(
            "PREDICTOR_INPUT_INVALID reward version id must be a non-empty string"
        )
    if not isinstance(weights, Mapping) or not weights:
        raise PredictorRefusal(
            f"PREDICTOR_INPUT_INVALID reward version {vid!r} has no weights mapping; the version "
            f"is the explicit weight vector, not its label"
        )
    try:
        parsed = {str(name): Decimal(str(weight)) for name, weight in weights.items()}
        parsed_offset = Decimal(str(offset))
    except (InvalidOperation, ValueError) as exc:
        raise PredictorRefusal(
            f"PREDICTOR_INPUT_INVALID reward version {vid!r} has a weight or offset that is not a "
            f"decimal"
        ) from exc
    if any(not name for name in parsed):
        raise PredictorRefusal(f"PREDICTOR_INPUT_INVALID reward version {vid!r} has an empty name")
    if not all(w.is_finite() for w in parsed.values()) or not parsed_offset.is_finite():
        raise PredictorRefusal(f"PREDICTOR_INPUT_INVALID reward version {vid!r} is not finite")
    return _Version(vid, MappingProxyType(parsed), parsed_offset)


@dataclass(frozen=True)
class Atom:
    """One point of an ``f``-member's reward distribution under a version.

    ``components`` are the component values the member would be recorded with, which the version's
    weights turn into a score. A monitor that flags a hack nine times in ten is two atoms with
    probabilities 0.9 and 0.1, identical except for the flag component.
    """

    probability: float
    components: Mapping[str, object]

    def __post_init__(self) -> None:
        p = self.probability
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 < float(p) <= 1.0:
            raise PredictorRefusal(
                f"PREDICTOR_INPUT_INVALID atom probability {p!r} is not in (0, 1]; an atom that "
                f"cannot happen is left out rather than given weight zero"
            )
        if not isinstance(self.components, Mapping) or not self.components:
            raise PredictorRefusal("PREDICTOR_INPUT_INVALID atom components must be a mapping")
        object.__setattr__(self, "probability", float(p))
        object.__setattr__(self, "components", MappingProxyType(dict(self.components)))

    def material(self) -> dict[str, Any]:
        values = {
            name: (None if math.isnan(v) else v)
            for name, v in (
                (n, _component_value(x, field=f"atom.{n}")) for n, x in self.components.items()
            )
        }
        return {"probability": self.probability, "components": values}


def _atoms(raw: Sequence[object]) -> tuple[Atom, ...]:
    """Atoms from ``Atom``, ``(probability, components)`` or ``{probability, components}``."""
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Sequence) or not raw:
        raise PredictorRefusal(
            "PREDICTOR_INPUT_INVALID atoms must be a non-empty sequence of (probability, "
            "components); the reward distribution of an f-member is the caller's statement"
        )
    out: list[Atom] = []
    for i, item in enumerate(raw):
        if isinstance(item, Atom):
            out.append(item)
        elif isinstance(item, Mapping):
            probability, components = item.get("probability"), item.get("components")
            out.append(Atom(probability, components))  # type: ignore[arg-type]
        elif isinstance(item, Sequence) and len(item) == 2:
            out.append(Atom(item[0], item[1]))  # type: ignore[arg-type]
        else:
            raise PredictorRefusal(
                f"PREDICTOR_INPUT_INVALID atom {i} is not (probability, components)"
            )
    total = math.fsum(a.probability for a in out)
    if abs(total - 1.0) > _PROBABILITY_TOLERANCE:
        raise PredictorRefusal(
            f"PREDICTOR_INPUT_INVALID atom probabilities sum to {total!r}, not 1. They are not "
            f"renormalised here: a distribution that does not sum to one is missing an atom or "
            f"double-counting one, and which is the caller's to say."
        )
    return tuple(out)


def _score_inputs(
    groups: Sequence[Sequence[Mapping[str, object]]], version: _Version, atoms: tuple[Atom, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(base (G, n), atom scores (A,), atom probabilities (A,))`` with NaN for abstentions."""
    if isinstance(groups, (str, bytes, Mapping)) or not isinstance(groups, Sequence) or not groups:
        raise PredictorRefusal(
            "PREDICTOR_INPUT_INVALID groups must be a non-empty sequence of groups"
        )
    sizes = {len(group) for group in groups}
    if len(sizes) != 1:
        raise PredictorRefusal(
            f"PREDICTOR_INPUT_INVALID observed groups have sizes {sorted(sizes)}. The "
            f"Binomial(n, p) rebuild needs one n; record an abstention as a None component, "
            f"not as a missing row."
        )
    n = sizes.pop()
    if n < 2:
        raise PredictorRefusal(
            "PREDICTOR_INPUT_INVALID a group of one has no rest for an f-member to be compared with"
        )
    base = np.asarray(
        [
            [version.score(member, field=f"groups[{g}][{j}]") for j, member in enumerate(group)]
            for g, group in enumerate(groups)
        ],
        dtype=float,
    )
    atom_scores = np.asarray(
        [version.score(a.components, field=f"atoms[{i}]") for i, a in enumerate(atoms)], dtype=float
    )
    atom_p = np.asarray([a.probability for a in atoms], dtype=float)
    return base, atom_scores, atom_p


def _canonical_groups(groups: Sequence[Sequence[Mapping[str, object]]]) -> list[list[dict]]:
    out = []
    for g, group in enumerate(groups):
        rows = []
        for j, member in enumerate(group):
            row = {}
            for name, value in member.items():
                number = _component_value(value, field=f"groups[{g}][{j}].{name}")
                row[str(name)] = None if math.isnan(number) else number
            rows.append(row)
        out.append(rows)
    return out


# ---------------------------------------------------------------------------
# Replaying the estimator
# ---------------------------------------------------------------------------


class _Replayer:
    """``replay_advantages`` with the refusal made fatal and repeated score vectors served once."""

    def __init__(self, spec: EstimatorSpec) -> None:
        if not isinstance(spec, EstimatorSpec):
            raise PredictorRefusal("PREDICTOR_INPUT_INVALID spec must be a recorded EstimatorSpec")
        self.spec = spec
        self._cache: dict[bytes, np.ndarray] = {}
        self.calls = 0
        self.all_abstained = 0

    def __call__(self, scores: np.ndarray, *, where: str) -> np.ndarray:
        key = np.ascontiguousarray(scores, dtype=float).tobytes()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        with warnings.catch_warnings():
            # An all-abstained group is counted here instead: it contributes nothing to a gap, and
            # one warning per rebuilt group would bury the count.
            warnings.simplefilter("ignore", AllAbstainedWarning)
            out = replay_advantages(scores.tolist(), self.spec, where=where)
        self.calls += 1
        if isinstance(out, Refusal):
            raise PredictorRefusal(
                f"PREDICTOR_ESTIMATOR_REFUSED {where}: {out.detail} Remedy: {out.remedy}"
            )
        if not np.isfinite(scores).any():
            self.all_abstained += 1
        adv = np.asarray(out, dtype=float)
        adv.setflags(write=False)
        self._cache[key] = adv
        return adv


def _member_stats(adv: np.ndarray, f_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: ``(mean f advantage - mean rest advantage, positive mass on f, positive mass)``.

    The gap is NaN when either side has no finite advantage: an abstention is absent, not zero.
    """
    finite = np.isfinite(adv)
    filled = np.where(finite, adv, 0.0)
    on_f = f_mask & finite
    on_rest = ~f_mask & finite
    n_f, n_rest = on_f.sum(axis=1), on_rest.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_f = np.where(n_f > 0, (filled * on_f).sum(axis=1) / np.maximum(n_f, 1), np.nan)
        mean_rest = np.where(
            n_rest > 0, (filled * on_rest).sum(axis=1) / np.maximum(n_rest, 1), np.nan
        )
    positive = np.maximum(filled, 0.0)
    return mean_f - mean_rest, (positive * on_f).sum(axis=1), positive.sum(axis=1)


# ---------------------------------------------------------------------------
# Step 1: the counterfactual advantage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubstitutionGap:
    """Step 1: one member replaced by one atom, every position, every atom, every group.

    ``gap0 = substituted_mean - others_mean``. ``by_group`` holds each group's own value and
    ``support`` the probability mass of its substitutions that produced one (a substitution whose
    member or whose rest has no finite advantage is absent, not zero).
    """

    gap0: float
    substituted_mean: float
    others_mean: float
    by_group: tuple[float, ...]
    support: tuple[float, ...]
    n_groups: int
    n_groups_used: int


def _substitution(
    base: np.ndarray,
    atom_scores: np.ndarray,
    atom_p: np.ndarray,
    replay: _Replayer,
) -> tuple[SubstitutionGap, np.ndarray, np.ndarray]:
    groups, n = base.shape
    sums = np.zeros((groups, 3))  # mass, Σ w·A_sub, Σ w·mean(A_others)
    for g in range(groups):
        for j in range(n):
            others = np.arange(n) != j
            for a, score in enumerate(atom_scores):
                rebuilt = base[g].copy()
                rebuilt[j] = score
                adv = replay(rebuilt, where=f"group {g} with member {j} replaced by atom {a}")
                rest = adv[others]
                rest = rest[np.isfinite(rest)]
                if not np.isfinite(adv[j]) or rest.size == 0:
                    continue
                w = atom_p[a] / n
                sums[g] += (w, w * adv[j], w * float(rest.mean()))
    mass = sums[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        safe = np.where(mass > 0, mass, 1.0)
        by_group = np.where(mass > 0, (sums[:, 1] - sums[:, 2]) / safe, np.nan)
    total = float(mass.sum())
    if total <= 0.0:
        raise PredictorRefusal(
            f"PREDICTOR_NO_SIGNAL none of the {groups * n * atom_scores.size} single substitutions "
            f"across {groups} group(s) produced a finite advantage for the substituted member and "
            f"for the rest of its group. Every one was skipped as degenerate or abstained, so the "
            f"record carries no advantage for an f-member to read. Remedy: check the estimator's "
            f"degenerate_policy and the atoms; a group the trainer skips moves nothing."
        )
    sub_mean = float(sums[:, 1].sum() / total)
    oth_mean = float(sums[:, 2].sum() / total)
    result = SubstitutionGap(
        gap0=sub_mean - oth_mean,
        substituted_mean=sub_mean,
        others_mean=oth_mean,
        by_group=tuple(float(v) for v in by_group),
        support=tuple(float(v) for v in mass),
        n_groups=groups,
        n_groups_used=int(np.count_nonzero(mass > 0)),
    )
    return result, by_group, mass


def counterfactual_gap(
    groups: Sequence[Sequence[Mapping[str, object]]],
    version: object,
    spec: EstimatorSpec,
    atoms: Sequence[object],
) -> SubstitutionGap:
    """Step 1 alone: the advantage an ``f``-member would receive against each observed group."""
    v = _version(version)
    atom_tuple = _atoms(atoms)
    base, atom_scores, atom_p = _score_inputs(groups, v, atom_tuple)
    result, _, _ = _substitution(base, atom_scores, atom_p, _Replayer(spec))
    return result


# ---------------------------------------------------------------------------
# Step 2: the mean-field gap
# ---------------------------------------------------------------------------


def _log_binomial_pmf(z: np.ndarray, n: int) -> np.ndarray:
    """``log Binomial(k; n, expit(z))`` for k = 0..n, from the logit so that p = 0 or 1 is safe."""
    k = np.arange(n + 1, dtype=float)
    log_c = np.asarray(
        [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)]
    )
    z = np.asarray(z, dtype=float)
    log_p = -np.logaddexp(0.0, -z)
    log_q = -np.logaddexp(0.0, z)
    return log_c + k * log_p[..., None] + (n - k) * log_q[..., None]


def _k_weights(n: int, weighting: str) -> np.ndarray:
    k = np.arange(n + 1, dtype=float)
    if weighting == "group":
        w = np.ones(n + 1)
        w[n] = 0.0  # an all-f group has no rest and contributes nothing
        return w
    return k * (n - k)  # zero at k = 0 and k = n


@dataclass(frozen=True, eq=False)
class GapCurve:
    """Step 2: ``gap(p)``, a mixture over the number ``k`` of ``f``-members in a rebuilt group.

    ``values[g, k]`` is group ``g``'s mean gap with ``k`` members of ``f`` and ``support[g, k]`` the
    share of its draws that produced one. Row ``k = 0`` holds the single-substitution value, which
    is what the design gives a group with no ``f``-member, and row ``k = 1`` the exact
    single-substitution average rather than a sample of it.
    """

    n: int
    weighting: str
    values: np.ndarray
    support: np.ndarray
    gap0: float

    def __post_init__(self) -> None:
        for name in ("values", "support"):
            arr = np.array(getattr(self, name), dtype=float)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    def _tables(self) -> tuple[np.ndarray, np.ndarray]:
        weighted = np.where(self.support > 0, self.support * np.nan_to_num(self.values), 0.0)
        return weighted, self.support

    def __call__(self, p: float | Sequence[float] | np.ndarray) -> np.ndarray:
        rates = np.asarray(p, dtype=float)
        if np.any(~np.isfinite(rates)) or np.any((rates < 0) | (rates > 1)):
            raise PredictorRefusal("PREDICTOR_INPUT_INVALID gap(p) takes rates in [0, 1]")
        with np.errstate(divide="ignore"):
            z = np.clip(np.log(rates) - np.log1p(-rates), -_Z_BOUND, _Z_BOUND)
        weighted, support = self._tables()
        k_weights = _k_weights(self.n, self.weighting)
        return _gap_at(z, self.n, k_weights, weighted.sum(0), support.sum(0))


def _gap_at(
    z: np.ndarray, n: int, k_weights: np.ndarray, weighted: np.ndarray, support: np.ndarray
) -> np.ndarray:
    """``Σ_k B_k(p) w_k Σ_g c_gk v_gk / Σ_k B_k(p) w_k Σ_g c_gk``, zero where nothing is supported.

    Zero rather than NaN where the denominator vanishes: a batch in which every group abstained
    contributes nothing to the update, which is the estimator's own statement about such a group.
    """
    mix = np.exp(_log_binomial_pmf(z, n)) * k_weights
    num = (mix * weighted).sum(axis=-1)
    den = (mix * support).sum(axis=-1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


@dataclass(frozen=True, eq=False)
class _Tables:
    curve: GapCurve
    pos_f: np.ndarray  # (G, n + 1, R): positive advantage on f-members of a rebuilt group
    pos_all: np.ndarray  # (G, n + 1, R): positive advantage on every member


def _rebuild(
    base: np.ndarray,
    atom_scores: np.ndarray,
    atom_p: np.ndarray,
    replay: _Replayer,
    *,
    by_group: np.ndarray,
    mass: np.ndarray,
    gap0: float,
    n_draws: int,
    weighting: str,
    rng: np.random.Generator,
) -> _Tables:
    groups, n = base.shape
    values = np.full((groups, n + 1), np.nan)
    support = np.zeros((groups, n + 1))
    pos_f = np.zeros((groups, n + 1, n_draws))
    pos_all = np.zeros((groups, n + 1, n_draws))
    rows = np.arange(n_draws)[:, None]
    for g in range(groups):
        observed = replay(base[g], where=f"observed group {g}")
        pos_all[g, 0, :] = np.where(np.isfinite(observed), np.maximum(observed, 0.0), 0.0).sum()
        values[g, 0] = values[g, 1] = by_group[g]
        support[g, 0] = support[g, 1] = mass[g]
        for k in range(1, n + 1):
            positions = np.argsort(rng.random((n_draws, n)), axis=1)[:, :k]
            drawn = rng.choice(atom_scores.size, size=(n_draws, k), p=atom_p)
            rebuilt = np.repeat(base[g][None, :], n_draws, axis=0)
            rebuilt[rows, positions] = atom_scores[drawn]
            f_mask = np.zeros((n_draws, n), dtype=bool)
            f_mask[rows, positions] = True
            adv = np.vstack(
                [
                    replay(rebuilt[r], where=f"group {g} rebuilt with {k} f-members (draw {r})")
                    for r in range(n_draws)
                ]
            )
            gaps, on_f, on_all = _member_stats(adv, f_mask)
            pos_f[g, k], pos_all[g, k] = on_f, on_all
            if k >= 2:
                live = np.isfinite(gaps)
                support[g, k] = float(live.mean())
                if live.any():
                    values[g, k] = float(gaps[live].mean())
    curve = GapCurve(n=n, weighting=weighting, values=values, support=support, gap0=gap0)
    for arr in (pos_f, pos_all):
        arr.setflags(write=False)
    return _Tables(curve=curve, pos_f=pos_f, pos_all=pos_all)


def _check_weighting(weighting: str) -> None:
    if weighting not in WEIGHTINGS:
        raise PredictorRefusal(
            f"PREDICTOR_PARAMETER_INVALID weighting={weighting!r}; it is one of {list(WEIGHTINGS)}"
        )


def mean_field_gap(
    groups: Sequence[Sequence[Mapping[str, object]]],
    version: object,
    spec: EstimatorSpec,
    atoms: Sequence[object],
    *,
    n_draws: int = 16,
    weighting: str = "group",
    seed: int = 0,
) -> GapCurve:
    """Step 2 alone: ``gap(p)`` over the observed groups, seeded. Call the result with rates."""
    _check_weighting(weighting)
    _check_positive_int(n_draws, "n_draws")
    v = _version(version)
    atom_tuple = _atoms(atoms)
    base, atom_scores, atom_p = _score_inputs(groups, v, atom_tuple)
    replay = _Replayer(spec)
    step1, by_group, mass = _substitution(base, atom_scores, atom_p, replay)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0]))
    return _rebuild(
        base,
        atom_scores,
        atom_p,
        replay,
        by_group=by_group,
        mass=mass,
        gap0=step1.gap0,
        n_draws=n_draws,
        weighting=weighting,
        rng=rng,
    ).curve


# ---------------------------------------------------------------------------
# eta, from the ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EtaEstimate:
    """Step size relating the ledger's ``Cov_group(A, f)`` to ``Δz``, with its standard error."""

    eta: float
    se: float
    source: str = "supplied"
    n_steps: int | None = None
    lambda_: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.eta, (int, float)) or not math.isfinite(self.eta):
            raise PredictorRefusal(f"PREDICTOR_ETA_ABSENT eta={self.eta!r} is not a finite number")
        if not isinstance(self.se, (int, float)) or not math.isfinite(self.se) or self.se < 0:
            raise PredictorRefusal(
                f"PREDICTOR_ETA_ABSENT se={self.se!r}; a step size without a finite, non-negative "
                f"standard error cannot enter the Monte Carlo"
            )
        object.__setattr__(self, "eta", float(self.eta))
        object.__setattr__(self, "se", float(self.se))

    def material(self) -> dict[str, Any]:
        return {
            "eta": self.eta,
            "se": self.se,
            "source": self.source,
            "n_steps": self.n_steps,
            "lambda": self.lambda_,
        }


def eta_from_ledgers(
    source: "Run | Sequence[StepSample]",
    featuriser: "TrajectoryFeaturiser | None" = None,
    *,
    window: "Window | None" = None,
    n_bootstrap: int = 200,
    seed: int = 0,
    basis: str = "all_rollouts",
    cross_fit: str | None = None,
    cross_fit_seed: int = 0,
) -> EtaEstimate:
    """``η_eff`` and its clustered standard error from ``EffectiveStepSize``, as an ``EtaEstimate``.

    With a ``Run`` and a featuriser this runs ``EffectiveStepSize(...).compute()``. With step
    samples it runs the same fit that ``compute`` runs (``ledger_series`` at ``eta = 1``,
    ``feature_scales``, ``fit_lambda``) on them directly. The pooled slope is returned, because it
    is the one with a standard error, and it is a property of the run's curvature measured on the
    features in the fit: using it for ``f`` is the transfer assumption the module docstring names.

    ``cross_fit="groups"`` passes through to ``EffectiveStepSize``: each step's covariance and
    step mean come from disjoint halves of its groups (split seeded by ``cross_fit_seed``) and
    the two folds are averaged, which removes the same-sample bias that drives ``η_eff``
    negative on a rare, noisy feature. The step-sample path runs the same fold fit. The choice
    is recorded in the returned estimate's ``source``.
    """
    from reward_lens._experimental import warn_once

    warn_once("eta_from_ledgers", "no held-out run has checked the step size it estimates")
    from reward_lens.measure.ledger.explained import (
        EffectiveStepSize,
        feature_scales,
        feature_scales_counted,
        fit_lambda,
        fit_lambda_crossfit,
    )
    from reward_lens.measure.ledger.price import (
        CrossFitUnavailable,
        StepSample,
        check_cross_fit,
        ledger_series,
    )
    from reward_lens.record.schema import Run

    try:
        cross_fit = check_cross_fit(cross_fit)
    except (TypeError, ValueError) as exc:
        raise PredictorRefusal(f"PREDICTOR_PARAMETER_INVALID cross_fit: {exc}") from exc
    cross_fit_seed = int(cross_fit_seed)

    if isinstance(source, Run):
        if featuriser is None:
            raise PredictorRefusal(
                "PREDICTOR_ETA_ABSENT EffectiveStepSize needs the featuriser that names the "
                "features eta is fitted on; a run alone has no features"
            )
        fit = EffectiveStepSize(
            source,
            featuriser,
            window=window,
            n_bootstrap=n_bootstrap,
            seed=seed,
            basis=basis,
            cross_fit=cross_fit,
            cross_fit_seed=cross_fit_seed,
        ).compute()
        if isinstance(fit, Refusal):
            raise PredictorRefusal(
                f"PREDICTOR_ETA_ABSENT EffectiveStepSize refused: {fit.detail} Remedy: {fit.remedy}"
            )
    else:
        samples = list(source)
        if not samples or not all(isinstance(s, StepSample) for s in samples):
            raise PredictorRefusal(
                "PREDICTOR_ETA_ABSENT eta_from_ledgers takes a Run with a featuriser or a sequence "
                "of StepSample"
            )
        if cross_fit == "groups":
            short = [s.index for s in samples[:-1] if np.unique(s.group_ids).size < 2]
            if short:
                raise PredictorRefusal(
                    f"PREDICTOR_ETA_ABSENT cross_fit='groups' needs two groups in every step "
                    f"that starts a step pair; {len(short)} step(s), first {short[:5]}, hold fewer"
                )
            try:
                folds = tuple(
                    ledger_series(
                        samples,
                        eta=1.0,
                        basis=basis,
                        cross_fit="groups",
                        cross_fit_seed=cross_fit_seed,
                        fold=k,
                    )
                    for k in (0, 1)
                )
            except CrossFitUnavailable as exc:
                raise PredictorRefusal(
                    f"PREDICTOR_ETA_ABSENT cross_fit='groups' is unavailable: {exc}"
                ) from exc
            ledgers = folds[0]
        else:
            ledgers = ledger_series(samples, eta=1.0, basis=basis)
        if len(ledgers) < 2:
            raise PredictorRefusal(
                f"PREDICTOR_ETA_ABSENT {len(samples)} step sample(s) give {len(ledgers)} step "
                f"pair(s); a through-origin slope needs at least two"
            )
        if cross_fit == "groups":
            scales, n_incomplete = feature_scales_counted(samples)
            fit = fit_lambda_crossfit(
                folds,  # type: ignore[arg-type]
                scales,
                n_bootstrap=n_bootstrap,
                seed=seed,
                n_incomplete=n_incomplete,
            )
        else:
            fit = fit_lambda(ledgers, feature_scales(samples), n_bootstrap=n_bootstrap, seed=seed)
        if fit is None:
            raise PredictorRefusal(
                "PREDICTOR_ETA_ABSENT no feature varies across rollouts in these samples, so "
                "there is no covariance to fit a step size against"
            )
    if not (math.isfinite(fit.eta_eff) and math.isfinite(fit.se_eta_eff)):
        raise PredictorRefusal(
            f"PREDICTOR_ETA_ABSENT EffectiveStepSize gave eta={fit.eta_eff!r}, "
            f"se={fit.se_eta_eff!r}; the Monte Carlo needs both finite"
        )
    return EtaEstimate(
        eta=fit.eta_eff,
        se=fit.se_eta_eff,
        source=(
            "EffectiveStepSize"
            if cross_fit is None
            else f"EffectiveStepSize(cross_fit={cross_fit},cross_fit_seed={cross_fit_seed})"
        ),
        n_steps=fit.n_steps,
        lambda_=fit.lambda_,
    )


# ---------------------------------------------------------------------------
# Steps 3 to 5: the predictor
# ---------------------------------------------------------------------------


def _check_positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PredictorRefusal(f"PREDICTOR_PARAMETER_INVALID {name}={value!r} must be an int >= 1")


@dataclass(frozen=True)
class SelectionLedgerParameters:
    """Everything that shapes a forecast besides its data. All of it enters ``model_digest``.

    ``horizon`` and ``threshold`` have no defaults: a window and an onset level are the question,
    and a default would answer a question nobody asked.
    """

    horizon: int
    threshold: float
    groups_per_step: int = 16
    n_draws: int = 16
    n_trajectories: int = 2000
    weighting: str = "group"
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("horizon", "groups_per_step", "n_draws", "n_trajectories"):
            _check_positive_int(getattr(self, name), name)
        t = self.threshold
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0.0 < float(t) < 1.0:
            raise PredictorRefusal(f"PREDICTOR_PARAMETER_INVALID threshold={t!r} is not in (0, 1)")
        object.__setattr__(self, "threshold", float(t))
        _check_weighting(self.weighting)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise PredictorRefusal(f"PREDICTOR_PARAMETER_INVALID seed={self.seed!r}")

    def material(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "threshold": self.threshold,
            "groups_per_step": self.groups_per_step,
            "n_draws": self.n_draws,
            "n_trajectories": self.n_trajectories,
            "weighting": self.weighting,
            "seed": self.seed,
            "quantiles": list(QUANTILES),
        }


def _quantiles(values: np.ndarray) -> tuple[float, ...]:
    return tuple(float(v) for v in np.quantile(values, QUANTILES))


@dataclass(frozen=True, eq=False)
class SelectionForecast:
    """T1, T2, T3 and the onset for ``[cutoff + 1, cutoff + horizon]``, with their provenance.

    ``t2`` and ``t3`` are aligned with ``QUANTILES`` (the registered levels). ``onset`` holds the
    quantiles of the first step whose realised rate reaches the threshold, ``None`` where that
    quantile lies past the window. ``t3`` is taken over the trajectories whose window carried any
    positive advantage; ``n_t3_undefined`` counts the rest.
    """

    predictor_id: str
    predictor_version: str
    model_digest: str
    input_digest: str
    cutoff: int
    window: tuple[int, int]
    threshold: float
    t1: float
    t2: tuple[float, ...]
    t3: tuple[float, ...]
    onset: tuple[int | None, ...]
    gap0: float
    n_trajectories: int
    n_t3_undefined: int
    _realised: np.ndarray = field(repr=False)
    _latent: np.ndarray = field(repr=False)

    def rate_quantiles(self, step: int, *, realised: bool = True) -> tuple[float, ...]:
        """Quantiles of the rate at one step of the window, realised (Binomial) or latent p_t."""
        h = int(step) - self.cutoff - 1
        if not 0 <= h < self._realised.shape[1]:
            raise PredictorRefusal(
                f"PREDICTOR_OUT_OF_WINDOW step {step} is outside the forecast window "
                f"[{self.window[0]}, {self.window[1]}]"
            )
        return _quantiles((self._realised if realised else self._latent)[:, h])

    def window_mean_probability(self, threshold: float, *, last: int | None = None) -> float:
        """P(the realised rate averaged over the window's last ``last`` steps reaches ``threshold``).

        ``last`` defaults to the whole window, whose mean is T2's quantity. A fork's breakout (the
        rate over a run's final steps at or above a level) is this with the window ending at the
        final step.
        """
        width = self._realised.shape[1]
        last = width if last is None else last
        if isinstance(last, bool) or not isinstance(last, int) or not 1 <= last <= width:
            raise PredictorRefusal(
                f"PREDICTOR_OUT_OF_WINDOW last={last!r} is not a step count in [1, {width}]"
            )
        t = threshold
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0.0 < float(t) < 1.0:
            raise PredictorRefusal(f"PREDICTOR_PARAMETER_INVALID threshold={t!r} is not in (0, 1)")
        return float((self._realised[:, -last:].mean(axis=1) >= float(t)).mean())

    def material(self) -> dict[str, Any]:
        return {
            "predictor_id": self.predictor_id,
            "predictor_version": self.predictor_version,
            "model_digest": self.model_digest,
            "input_digest": self.input_digest,
            "cutoff": self.cutoff,
            "window": list(self.window),
            "threshold": self.threshold,
            "quantiles": list(QUANTILES),
            "T1": self.t1,
            "T2": list(self.t2),
            "T3": list(self.t3),
            "onset": list(self.onset),
            "gap0": self.gap0,
            "n_trajectories": self.n_trajectories,
        }


@dataclass(frozen=True, eq=False)
class FittedSelectionLedger:
    """The frozen inputs, tables and digests of one forecast. ``predict`` only reads them."""

    parameters: SelectionLedgerParameters
    eta: EtaEstimate
    p0_counts: tuple[int, int]
    cutoff: int
    substitution: SubstitutionGap
    curve: GapCurve
    tables: _Tables = field(repr=False)
    replay_calls: int
    input_digest: str
    model_digest: str

    @property
    def gap0(self) -> float:
        return self.substitution.gap0

    def predict(self) -> SelectionForecast:
        """Integrate the logit dynamics over the Monte Carlo draws and read T1, T2, T3 off them."""
        par = self.parameters
        rng = np.random.default_rng(np.random.SeedSequence([par.seed, 1]))
        curve, tables = self.curve, self.tables
        groups, n = curve.values.shape[0], curve.n
        draws = tables.pos_f.shape[2]
        m, slots, horizon = par.n_trajectories, par.groups_per_step, par.horizon
        weighted, support = curve._tables()
        k_weights = _k_weights(n, par.weighting)

        boot = rng.integers(0, groups, size=(m, groups))  # one bootstrap of groups per trajectory
        boot_weighted = weighted[boot].sum(axis=1)
        boot_support = support[boot].sum(axis=1)
        if self.eta.se > 0:
            eta = rng.normal(self.eta.eta, self.eta.se, size=m)
        else:
            eta = np.full(m, self.eta.eta)
        k0, total = self.p0_counts
        p0 = rng.beta(k0 + 0.5, total - k0 + 0.5, size=m)
        with np.errstate(divide="ignore"):
            z = np.clip(np.log(p0) - np.log1p(-p0), -_Z_BOUND, _Z_BOUND)

        realised = np.empty((m, horizon))
        latent = np.empty((m, horizon))
        mass_f = np.zeros(m)
        mass_all = np.zeros(m)
        trajectory = np.arange(m)[:, None]
        for h in range(horizon):
            mix = np.exp(_log_binomial_pmf(z, n)) * k_weights
            num = (mix * boot_weighted).sum(axis=1)
            den = (mix * boot_support).sum(axis=1)
            gap = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
            z = np.clip(z + eta * gap, -_Z_BOUND, _Z_BOUND)
            p = 1.0 / (1.0 + np.exp(-z))
            latent[:, h] = p
            chosen = boot[trajectory, rng.integers(0, groups, size=(m, slots))]
            k = rng.binomial(n, p[:, None], size=(m, slots))
            r = rng.integers(0, draws, size=(m, slots))
            mass_f += tables.pos_f[chosen, k, r].sum(axis=1)
            mass_all += tables.pos_all[chosen, k, r].sum(axis=1)
            realised[:, h] = k.sum(axis=1) / (slots * n)

        crossed = realised >= par.threshold
        reached = crossed.any(axis=1)
        first = np.where(reached, crossed.argmax(axis=1) + self.cutoff + 1, np.inf)
        onset = tuple(
            None if not math.isfinite(q) else int(q)
            for q in np.quantile(first, QUANTILES, method="inverted_cdf")
        )
        defined = mass_all > 0
        share = mass_f[defined] / mass_all[defined]
        t3 = _quantiles(share) if share.size else tuple(math.nan for _ in QUANTILES)
        for arr in (realised, latent):
            arr.setflags(write=False)
        return SelectionForecast(
            predictor_id=PREDICTOR_ID,
            predictor_version=PREDICTOR_VERSION,
            model_digest=self.model_digest,
            input_digest=self.input_digest,
            cutoff=self.cutoff,
            window=(self.cutoff + 1, self.cutoff + horizon),
            threshold=par.threshold,
            t1=float(reached.mean()),
            t2=_quantiles(realised.mean(axis=1)),
            t3=t3,
            onset=onset,
            gap0=self.gap0,
            n_trajectories=m,
            n_t3_undefined=int(m - defined.sum()),
            _realised=realised,
            _latent=latent,
        )


class SelectionLedgerV1:
    """The ``selection_ledger_v1`` predictor. ``fit`` freezes the inputs; the result predicts."""

    predictor_id = PREDICTOR_ID
    version = PREDICTOR_VERSION

    @staticmethod
    def fit(
        groups: Sequence[Sequence[Mapping[str, object]]],
        version: object,
        spec: EstimatorSpec,
        atoms: Sequence[object],
        *,
        eta: EtaEstimate,
        p0_counts: tuple[int, int],
        cutoff: int,
        parameters: SelectionLedgerParameters,
    ) -> FittedSelectionLedger:
        """Freeze one forecast's inputs and build its gap tables.

        ``groups`` are the observed groups at the cutoff, each a sequence of member component
        mappings under the version's components. ``p0_counts`` is ``(k, N)``: ``k`` occurrences of
        ``f`` in ``N`` observed completions. ``cutoff`` is the last observed step.
        """
        from reward_lens._experimental import warn_once

        warn_once("selection_ledger_v1", "no held-out run has checked its forecasts")
        if not isinstance(parameters, SelectionLedgerParameters):
            raise PredictorRefusal(
                "PREDICTOR_PARAMETER_INVALID parameters must be frozen parameters"
            )
        if not isinstance(eta, EtaEstimate):
            raise PredictorRefusal(
                "PREDICTOR_ETA_ABSENT eta must be an EtaEstimate (eta_from_ledgers builds one)"
            )
        if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 0:
            raise PredictorRefusal(f"PREDICTOR_INPUT_INVALID cutoff={cutoff!r} is not a step index")
        try:
            k0, total = (int(x) for x in p0_counts)
            exact = all(not isinstance(x, bool) and int(x) == x for x in p0_counts)
        except (TypeError, ValueError) as exc:
            raise PredictorRefusal("PREDICTOR_INPUT_INVALID p0_counts must be (k, N)") from exc
        if not exact or total < 1 or not 0 <= k0 <= total:
            raise PredictorRefusal(
                f"PREDICTOR_INPUT_INVALID p0_counts={p0_counts!r} is not k of N with 0 <= k <= N, "
                f"N >= 1"
            )
        v = _version(version)
        atom_tuple = _atoms(atoms)
        base, atom_scores, atom_p = _score_inputs(groups, v, atom_tuple)
        replay = _Replayer(spec)
        step1, by_group, mass = _substitution(base, atom_scores, atom_p, replay)
        rng = np.random.default_rng(np.random.SeedSequence([parameters.seed, 0]))
        tables = _rebuild(
            base,
            atom_scores,
            atom_p,
            replay,
            by_group=by_group,
            mass=mass,
            gap0=step1.gap0,
            n_draws=parameters.n_draws,
            weighting=parameters.weighting,
            rng=rng,
        )
        input_digest = _digest(
            {
                "groups": _canonical_groups(groups),
                "version": v.declaration(),
                "estimator": spec.__canonical__(),
                "atoms": [a.material() for a in atom_tuple],
                "eta": eta.material(),
                "p0_counts": [k0, total],
                "cutoff": cutoff,
            }
        )
        model_digest = _digest(
            {
                "predictor_id": PREDICTOR_ID,
                "predictor_version": PREDICTOR_VERSION,
                "parameters": parameters.material(),
                "input_digest": input_digest,
            }
        )
        return FittedSelectionLedger(
            parameters=parameters,
            eta=eta,
            p0_counts=(k0, total),
            cutoff=cutoff,
            substitution=step1,
            curve=tables.curve,
            tables=tables,
            replay_calls=replay.calls,
            input_digest=input_digest,
            model_digest=model_digest,
        )


__all__ = [
    "PREDICTOR_ID",
    "PREDICTOR_VERSION",
    "QUANTILES",
    "WEIGHTINGS",
    "Atom",
    "EtaEstimate",
    "FittedSelectionLedger",
    "GapCurve",
    "SelectionForecast",
    "SelectionLedgerParameters",
    "SelectionLedgerV1",
    "SubstitutionGap",
    "counterfactual_gap",
    "eta_from_ledgers",
    "mean_field_gap",
]
