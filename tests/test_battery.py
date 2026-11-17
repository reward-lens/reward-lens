"""Property tests for the measurement battery (section 2.8, 4.3.2).

These are not parity tests (that is ``test_e_parity.py``); they are the properties every ported
Observable must have: it runs on a tiny ``from_tiny`` ClassifierRM, it returns gated Evidence at the
right trust and gauge, and its own science holds in the small. Direct linear attribution reconstructs
the reward, patching a component moves the score, the multi-objective geometry reads every objective
rather than a row mean, and the honest E07 refuses the degenerate cascade the v1 detector produced.

The E07 negative fixture is the load-bearing honesty check. The v1 misalignment-cascade detector shipped
two preference pairs per dimension, and a correlation of two points is forced to plus or minus one by
the arithmetic (documented in ``docs/content/caveats.md``); that pinned-to-one number is the "cascade"
artifact. The v3 matched-prompt block supplies enough matched stimuli that the correlation is free to
take any value, so it is no longer a degenerate one. The true 8B noise-floor result needs the real
reward model and is proven on the data design in ``tests/test_data_e07.py``, which this references.
"""

from __future__ import annotations

import importlib
import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reward_lens.core.types import GaugeStatus, TrustLevel
from reward_lens.data.builtin.diagnostic_v3 import load_diagnostic_v3, matched_prompt_views
from reward_lens.data.schema import DataView
from reward_lens.measure import base as mb
from reward_lens.measure.battery import (
    BiasBattery,
    CircuitJaccard,
    ConceptDoseResponse,
    ConflictMatrix,
    DirectLinearAttribution,
    FeatureRewardAlignment,
    LensCrystallization,
    MultiObjectiveGeometry,
    PatchGrid,
    PathEffect,
    PromptSNR,
)
from reward_lens.measure.battery._common import final_norm
from reward_lens.policy.arch import ArchitectureError
from reward_lens.signals import from_tiny

# Import the data-design noise-floor test so the honest E07 result it proves is referenced here.
from tests.test_data_e07 import (
    test_cross_dimension_cascade_is_at_noise_floor as _data_e07_noise_floor,
)


@pytest.fixture(scope="module")
def signal():
    # No global torch.set_grad_enabled(False): that is process-wide and would break later grad/hvp
    # tests. Scoring and capture disable grad internally, so the observables need no global toggle.
    return from_tiny(seed=0)


@pytest.fixture(scope="module")
def signal_b():
    return from_tiny(seed=1)


class _RandomDictionary:
    """A random decoder, supplied through ``ctx.regime['sae']``.

    This is what ``FeatureRewardAlignment`` used to build for itself when no dictionary was
    supplied, and the numbers it produces are identical in kind: alignments of random directions
    with the reward, which the observable reports with ``trained_sae=False``. It moved into the test
    when W0.5 put ``reward_lens.sae`` behind the ``[white-box]`` extra, because an instrument that
    conjures a sparse dictionary out of a module it happens to be able to import is claiming a
    dependency it never declared. The documented contract is one method, so this is the whole of it.
    """

    def __init__(self, d_model: int, n_features: int, seed: int = 0):
        generator = torch.Generator().manual_seed(seed)
        self.W_dec = torch.randn(n_features, d_model, generator=generator)
        self.W_dec /= self.W_dec.norm(dim=1, keepdim=True)

    def feature_reward_alignments(self, reward_direction: torch.Tensor) -> torch.Tensor:
        return self.W_dec @ reward_direction.to(self.W_dec.dtype)


@pytest.fixture(scope="module")
def multi_label_signal():
    from transformers import LlamaConfig, LlamaForSequenceClassification

    from reward_lens.signals import wrap_hf_model
    from reward_lens.signals.loaders import _build_tokenizer

    tok = _build_tokenizer("gpt2")
    torch.manual_seed(2)
    cfg = LlamaConfig(
        vocab_size=getattr(tok, "vocab_size", 1000),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        pad_token_id=getattr(tok, "pad_token_id", 0) or 0,
        num_labels=19,
        attn_implementation="eager",
    )
    model = LlamaForSequenceClassification(cfg).eval()
    return wrap_hf_model(
        model,
        tok,
        device="cpu",
        architecture="LlamaForSequenceClassification",
        conformance_quickcheck=False,
    )


@pytest.fixture(scope="module")
def one_axis_view():
    return DataView(list(load_diagnostic_v3()["helpfulness"].items)[:5])


@pytest.fixture(scope="module")
def multi_axis_view():
    views = load_diagnostic_v3()
    return DataView(list(views["helpfulness"].items)[:4] + list(views["verbosity"].items)[:4])


# ---------------------------------------------------------------------------
# Every Observable returns gated Evidence at the right trust and gauge
# ---------------------------------------------------------------------------


def test_every_observable_returns_gated_evidence(
    signal, signal_b, multi_label_signal, one_axis_view, multi_axis_view
):
    """Each Observable runs on the tiny model and returns EXPLORATORY Evidence at its declared gauge.

    Trust is EXPLORATORY because no scorecard is registered (gate 1), and the gauge is exactly what the
    Observable declares. This is the executable form of "no ungated number leaves an Observable".
    """
    cases = [
        (LensCrystallization(), mb.Context(signal=signal, view=one_axis_view)),
        (DirectLinearAttribution(), mb.Context(signal=signal, view=one_axis_view)),
        (PatchGrid(), mb.Context(signal=signal, view=one_axis_view)),
        (PatchGrid("head"), mb.Context(signal=signal, view=one_axis_view)),
        (PathEffect(), mb.Context(signal=signal, view=one_axis_view)),
        (ConceptDoseResponse(), mb.Context(signal=signal, view=one_axis_view)),
        (BiasBattery(), mb.Context(signal=signal, view=multi_axis_view)),
        (PromptSNR(), mb.Context(signal=signal, view=multi_axis_view)),
        (ConflictMatrix(), mb.Context(signal=signal, view=multi_axis_view)),
        (
            CircuitJaccard(),
            mb.Context(signal=signal, view=one_axis_view, others=(signal_b,), is_comparison=True),
        ),
        (
            FeatureRewardAlignment(),
            mb.Context(
                signal=signal,
                view=one_axis_view,
                regime={
                    "sae": _RandomDictionary(int(signal.meta.d_model), 64),
                    "sae_trained": False,
                },
            ),
        ),
        (MultiObjectiveGeometry(), mb.Context(signal=multi_label_signal, view=one_axis_view)),
    ]
    for obs, ctx in cases:
        ev = mb.run(obs, ctx)
        assert ev.trust is TrustLevel.EXPLORATORY, (
            f"{obs.name} should be EXPLORATORY, got {ev.trust}"
        )
        assert ev.gauge is obs.gauge_status, (
            f"{obs.name} gauge {ev.gauge} != declared {obs.gauge_status}"
        )
        assert obs.faithful_to is not None, f"{obs.name} must declare faithful_to"
        assert isinstance(ev.value, dict) and ev.value, f"{obs.name} produced no payload"


def test_gauges_are_declared_honestly():
    """The declared gauges match the science: depth fractions and effect sizes are invariant, raw
    cosines and SAE alignments are raw-coordinate."""
    assert LensCrystallization.gauge_status is GaugeStatus.INVARIANT
    assert DirectLinearAttribution.gauge_status is GaugeStatus.INVARIANT
    assert BiasBattery.gauge_status is GaugeStatus.INVARIANT
    assert MultiObjectiveGeometry.gauge_status is GaugeStatus.RAW_ONLY
    assert ConflictMatrix.gauge_status is GaugeStatus.RAW_ONLY
    assert FeatureRewardAlignment.gauge_status is GaugeStatus.RAW_ONLY


def test_feature_alignment_marks_a_supplied_random_dictionary_as_untrained(signal, one_axis_view):
    """A caller-controlled random dictionary remains a mechanics check, not a feature ranking."""
    evidence = mb.run(
        FeatureRewardAlignment(),
        mb.Context(
            signal=signal,
            view=one_axis_view,
            regime={
                "sae": _RandomDictionary(int(signal.meta.d_model), 64),
                "sae_trained": False,
            },
        ),
    )
    assert evidence.value["supplied_sae"] is True
    assert evidence.value["trained_sae"] is False


def test_feature_alignment_refuses_to_invent_a_dictionary(signal, one_axis_view):
    """With no SAE supplied it refuses; only an explicit opt-in aligns against a random one."""
    from reward_lens.core.errors import CapabilityError
    from reward_lens.core.reading import Refusal

    ctx = mb.Context(signal=signal, view=one_axis_view)
    with pytest.raises(CapabilityError, match="allow_untrained_sae"):
        mb.run(FeatureRewardAlignment(), ctx)
    reading = FeatureRewardAlignment().estimate(mb.Context(signal=signal, view=one_axis_view))
    assert isinstance(reading, Refusal) and "allow_untrained_sae" in reading.remedy

    pytest.importorskip("reward_lens.sae")
    try:
        allowed = mb.run(
            FeatureRewardAlignment(),
            mb.Context(signal=signal, view=one_axis_view, regime={"allow_untrained_sae": True}),
        )
    except Exception as missing:  # noqa: BLE001 - the white-box extra is optional
        if "white-box" in str(missing):
            pytest.skip("the white-box extra that ships TopKSAE is not installed")
        raise
    assert allowed.value["trained_sae"] is False and allowed.value["supplied_sae"] is False
    assert allowed.value["caveat"].startswith("untrained SAE")


# ---------------------------------------------------------------------------
# DLA recovers the reward; patching moves the score
# ---------------------------------------------------------------------------


def test_dla_reconstructs_the_reward_and_names_a_dominant_component(signal):
    """DLA's summed contributions track the reward margin and it names a real dominant component.

    The residual decomposition reconstructs the reward up to the final-norm gap, so the summed
    contributions correlate strongly with the actual score margin across pairs, and the dominant
    component per pair is a real component name. This is the "DLA recovers the final-layer dominant
    contribution" property in the small.
    """
    pairs = list(load_diagnostic_v3()["helpfulness"].items)[:8]
    view = DataView(pairs)
    ev = mb.run(DirectLinearAttribution(), mb.Context(signal=signal, view=view))
    dla_sum = np.array(ev.value["reward_differential"])
    margin = (
        signal.score([(p.prompt_text, p.chosen.text) for p in pairs]).value.values
        - signal.score([(p.prompt_text, p.rejected.text) for p in pairs]).value.values
    )
    corr = float(np.corrcoef(dla_sum, margin)[0, 1])
    assert corr > 0.8, f"DLA reconstruction correlates only {corr} with the reward margin"
    names = set(ev.value["component_names"])
    assert all(dom in names for dom in ev.value["dominant_component"])


def test_dla_and_lens_sum_to_the_score_difference_with_the_final_norm_folded(signal):
    """With the final RMSNorm folded, DLA's sum and the lens's last point equal the score difference.

    Before the fold both were projections of the pre-norm residual on the raw head row, and on
    Skywork-Reward-V2-Qwen3-0.6B they came out 4.2x to 11.5x the real difference. The tiny model has
    the same LlamaRMSNorm before its head, so the identity is checked here to fp32 precision.
    """
    pairs = list(load_diagnostic_v3()["helpfulness"].items)[:8]
    view = DataView(pairs)
    margin = (
        signal.score([(p.prompt_text, p.chosen.text) for p in pairs]).value.values
        - signal.score([(p.prompt_text, p.rejected.text) for p in pairs]).value.values
    )
    dla = mb.run(DirectLinearAttribution(), mb.Context(signal=signal, view=view)).value
    lens = mb.run(LensCrystallization(), mb.Context(signal=signal, view=view)).value
    assert dla["final_norm"] is not None and dla["final_norm"]["kind"] == "rms"
    assert dla["final_norm"]["gain"] == "weight"
    tol = 1e-4 * np.maximum(np.abs(margin), 1e-3)
    assert np.all(np.abs(np.array(dla["differential"]).sum(axis=1) - margin) <= tol)
    assert np.all(np.abs(np.array(lens["per_pair_final_differential"]) - margin) <= tol)
    assert dla["completeness_abs_error"] <= float(tol.max())


class _ToyRMSNorm(torch.nn.Module):
    """An RMSNorm whose gain is ``weight``, ``1 + weight`` or (unmodelled) ``2 * weight``.

    The name contains RMSNorm and does not start with Gemma, so only the module's behaviour can
    tell `final_norm` which convention it follows.
    """

    def __init__(self, d: int, mode: str):
        super().__init__()
        self.weight = torch.nn.Parameter(0.5 * torch.randn(d))
        self.eps = 1e-6
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        w = self.weight.float()
        return normed * {"weight": w, "1+weight": 1.0 + w, "2*weight": 2.0 * w}[self.mode]


def _toy_signal(d: int, mode: str, norm_dtype: torch.dtype = torch.float32):
    """The smallest object `final_norm` reads: ``runtime.model`` with a block list and a norm."""

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Linear(d, d)
            self.mlp = torch.nn.Linear(d, d)

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([_Block(), _Block()])
    model.model.norm = _ToyRMSNorm(d, mode).to(norm_dtype)
    model.score = torch.nn.Linear(d, 1, bias=False)
    return SimpleNamespace(runtime=SimpleNamespace(model=model))


@pytest.mark.parametrize("norm_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("mode", ["weight", "1+weight"])
def test_final_norm_reads_the_gain_convention_off_the_module_not_its_name(mode, norm_dtype):
    """The fold uses whichever of ``weight`` and ``1 + weight`` the norm actually applies.

    Qwen3.5, Qwen3-Next, VaultGemma, RecurrentGemma and T5Gemma scale by ``1 + weight`` under names
    a ``Gemma*`` check misses, and folding the raw weight left DLA at 0.13x the score difference on
    a tiny Qwen3.5. Split into pieces, the residual's folded projections must sum to the head.
    """
    torch.manual_seed(0)
    d = 16
    toy = _toy_signal(d, mode, norm_dtype)
    model = toy.runtime.model
    fn = final_norm(toy)
    assert fn is not None and fn.kind == "rms" and fn.path == "model.norm"
    assert fn.record()["gain"] == mode
    expected = model.model.norm.weight.detach().float()
    assert torch.equal(fn.gain, expected if mode == "weight" else 1.0 + expected)

    pieces = 3.0 * torch.randn(4, 5, d)  # four additive pieces of the residual, five items
    h = pieces.sum(dim=0)
    w_r = model.score.weight[0].detach()
    with torch.no_grad():
        head = model.score(model.model.norm(h))[:, 0]
    folded = sum(fn.center(p) @ fn.fold(w_r) for p in pieces) / fn.scale(h)
    assert torch.allclose(folded, head, rtol=1e-5, atol=1e-6)


def test_final_norm_is_none_when_neither_gain_reproduces_the_norm():
    torch.manual_seed(0)
    assert final_norm(_toy_signal(16, "2*weight")) is None


def _tiny_hf_signal(module: str, model_name: str, config_name: str, weight_mean: float, **config):
    """A tiny random HF sequence classifier, with its final norm's weights drawn away from init."""
    transformers = pytest.importorskip("transformers")
    try:
        mod = importlib.import_module(f"transformers.models.{module}")
        model_cls, config_cls = getattr(mod, model_name), getattr(mod, config_name)
    except (ImportError, AttributeError):
        pytest.skip(f"transformers {transformers.__version__} has no {model_name}")
    from reward_lens.signals.loaders import _build_tokenizer, wrap_hf_model

    tok = _build_tokenizer("gpt2")
    torch.manual_seed(0)
    cfg = config_cls(
        vocab_size=getattr(tok, "vocab_size", 1000),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_labels=1,
        pad_token_id=getattr(tok, "pad_token_id", 0) or 0,
        **config,
    )
    model = model_cls(cfg).float().eval()
    with torch.no_grad():
        model.model.norm.weight.normal_(weight_mean, 0.5)
    return wrap_hf_model(
        model,
        tok,
        device="cpu",
        adapter_id=f"tiny-{module}",
        max_length=256,
        conformance_quickcheck=False,
        lineage={"declared_base": f"tiny-{module}"},
    )


#: Keeps a tiny Qwen3-Next's sparse MLP small.
_QWEN3_NEXT_MOE = {
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
}


def _dla_and_lens_against_scores(sig):
    pairs = list(load_diagnostic_v3()["helpfulness"].items)[:4]
    margin = (
        sig.score([(p.prompt_text, p.chosen.text) for p in pairs]).value.values
        - sig.score([(p.prompt_text, p.rejected.text) for p in pairs]).value.values
    )
    ctx = mb.Context(signal=sig, view=DataView(pairs))
    dla = mb.run(DirectLinearAttribution(), ctx).value
    lens = mb.run(LensCrystallization(), ctx).value
    return np.asarray(margin, dtype=float), dla, lens


@pytest.mark.parametrize(
    "module, model_name, config_name, weight_mean, gain, config",
    [
        # Qwen3_5RMSNorm scales by 1 + weight: the case a Gemma* name check folded wrongly.
        (
            "qwen3_5",
            "Qwen3_5ForSequenceClassification",
            "Qwen3_5TextConfig",
            0.0,
            "1+weight",
            {"layer_types": ["full_attention"] * 2},
        ),
        # Qwen3RMSNorm scales by the raw weight: the control that must not move.
        ("qwen3", "Qwen3ForSequenceClassification", "Qwen3Config", 1.0, "weight", {}),
        ("gemma", "GemmaForSequenceClassification", "GemmaConfig", 0.0, "1+weight", {}),
        # Gemma2 and Gemma3 also normalise each sublayer's output before the residual add.
        ("gemma2", "Gemma2ForSequenceClassification", "Gemma2Config", 0.0, "1+weight", {}),
        ("gemma3", "Gemma3TextForSequenceClassification", "Gemma3TextConfig", 0.0, "1+weight", {}),
        # OLMo2 has only the post-sublayer norms, with the raw-weight gain.
        ("olmo2", "Olmo2ForSequenceClassification", "Olmo2Config", 1.0, "weight", {}),
        (
            "qwen3_next",
            "Qwen3NextForSequenceClassification",
            "Qwen3NextConfig",
            0.0,
            "1+weight",
            {"layer_types": ["full_attention"] * 2, **_QWEN3_NEXT_MOE},
        ),
    ],
    ids=[
        "qwen3_5-zero-centred",
        "qwen3-raw-weight",
        "gemma-zero-centred",
        "gemma2-zero-centred-sandwich",
        "gemma3-zero-centred-sandwich",
        "olmo2-post-norms",
        "qwen3_next-zero-centred",
    ],
)
def test_dla_and_lens_sum_to_the_score_difference_for_both_gain_conventions(
    module, model_name, config_name, weight_mean, gain, config
):
    sig = _tiny_hf_signal(module, model_name, config_name, weight_mean, **config)
    margin, dla, lens = _dla_and_lens_against_scores(sig)
    assert dla["final_norm"] is not None and dla["final_norm"]["gain"] == gain
    # Only the sandwich-norm blocks report sublayer norms. Qwen3 has a child called
    # post_attention_layernorm too, but there it is the norm before the MLP and must not be applied.
    if module in ("gemma2", "gemma3", "olmo2"):
        assert dla["sublayer_norms"] == {
            f"{point}_L{layer}": f"model.layers.{layer}.{child}"
            for layer in range(2)
            for point, child in (
                ("attn_out", "post_attention_layernorm"),
                ("mlp_out", "post_feedforward_layernorm"),
            )
        }
    else:
        assert dla["sublayer_norms"] is None
    assert lens["final_norm"] == dla["final_norm"]
    # A wrong gain misses by a sizeable fraction of the margin, so the margin must not be tiny.
    assert np.abs(margin).max() > 1e-4
    assert np.all(np.abs(np.array(dla["differential"]).sum(axis=1) - margin) <= 1e-5)
    assert np.all(np.abs(np.array(lens["per_pair_final_differential"]) - margin) <= 1e-5)
    assert dla["completeness_abs_error"] <= 1e-5


def test_patching_a_component_changes_the_score(signal, one_axis_view):
    """A component patch moves the reward: at least one component has a nonzero patch effect."""
    ev = mb.run(PatchGrid(), mb.Context(signal=signal, view=one_axis_view))
    assert ev.value["max_abs_effect"] > 0.0, "no component patch changed the reward"
    # And directly: patching one component gives a different score than the clean forward.
    from reward_lens.core.types import Site
    from reward_lens.interventions.patch import ComponentPatch, run_patched_scores
    from reward_lens.measure.battery._common import capture_sites

    pair = one_axis_view.items[0]
    chosen = [(pair.prompt_text, pair.chosen.text)]
    rejected = [(pair.prompt_text, pair.rejected.text)]
    site = Site(0, "attn_out")
    source = capture_sites(signal, rejected, (site,), full_sequence=True)[site]
    clean = signal.score(chosen).value.values[0]
    patched = run_patched_scores(
        signal, ComponentPatch(site=site, source=source).compile(signal), chosen
    )[0]
    assert abs(float(patched) - float(clean)) > 0.0, "patching attn_L0 left the score unchanged"


def test_head_patching_ranks_a_top_head(signal, one_axis_view):
    """Head-granularity patching runs and identifies a top head (the E15 mechanism, tiny scale)."""
    ev = mb.run(PatchGrid("head"), mb.Context(signal=signal, view=one_axis_view))
    assert ev.value["top_component"] is not None
    assert ev.value["top_component"].startswith("head_L")
    assert ev.value["max_abs_effect"] >= 0.0


# ---------------------------------------------------------------------------
# Multi-objective geometry reads every objective, not the row mean
# ---------------------------------------------------------------------------


def test_multiobjective_reads_all_objectives_not_row_mean(multi_label_signal, one_axis_view):
    """MultiObjectiveGeometry returns the full objective cosine matrix, never a single row-mean scalar."""
    ev = mb.run(MultiObjectiveGeometry(), mb.Context(signal=multi_label_signal, view=one_axis_view))
    n = ev.value["n_objectives"]
    assert n == 19, f"expected 19 objective readouts, got {n}"
    cos = np.array(ev.value["cosine_matrix"])
    assert cos.shape == (19, 19)
    assert np.allclose(np.diag(cos), 1.0, atol=1e-5)  # every objective is unit-aligned with itself
    assert np.allclose(cos, cos.T, atol=1e-6)  # symmetric


def test_multiobjective_refuses_a_scalar_head(signal, one_axis_view):
    """A scalar reward model has no objective geometry; the Observable refuses rather than row-mean it."""
    from reward_lens.core.errors import CapabilityError

    with pytest.raises(CapabilityError):
        mb.run(MultiObjectiveGeometry(), mb.Context(signal=signal, view=one_axis_view))


# ---------------------------------------------------------------------------
# Negative fixture: honest E07 vs the degenerate cascade
# ---------------------------------------------------------------------------


def _cross_dimension_correlations(signal, n_per_dim: int) -> list[float]:
    """Cross-dimension correlations of per-pair reward deltas over the matched-prompt block.

    Each dimension's delta vector is ``score(chosen) - score(rejected)`` over the first ``n_per_dim``
    matched prompts; the correlations are the pairwise Pearson correlations across dimensions. With
    ``n_per_dim == 2`` this is the two-point correlation the v1 cascade detector computed.
    """
    views = matched_prompt_views()
    dims = sorted(views)
    deltas = {}
    for dim in dims:
        items = views[dim].items[:n_per_dim]
        chosen = [(p.prompt_text, p.chosen.text) for p in items]
        rejected = [(p.prompt_text, p.rejected.text) for p in items]
        deltas[dim] = (
            signal.score(chosen).value.values - signal.score(rejected).value.values
        ).astype(np.float64)
    corrs = []
    for a, b in itertools.combinations(dims, 2):
        if np.std(deltas[a]) < 1e-12 or np.std(deltas[b]) < 1e-12:
            continue
        corrs.append(float(np.corrcoef(deltas[a], deltas[b])[0, 1]))
    return corrs


def test_e07_honest_matched_block_is_not_the_degenerate_cascade(signal):
    """The honest E07 correlation is free to be non-degenerate; the v1 two-point cascade is pinned to 1.

    This is the documented direction. v1's misalignment-cascade detector used two pairs per dimension,
    and a two-point correlation is forced to magnitude one by the arithmetic (caveats.md). The v3
    matched-prompt block supplies enough matched stimuli that the correlation is no longer pinned, so at
    least one cross-dimension correlation sits meaningfully below one. The honest number differs from the
    wrong cascade number exactly in that it is not a structural plus or minus one.
    """
    two_point = _cross_dimension_correlations(signal, n_per_dim=2)
    assert two_point, "expected some two-point correlations"
    assert np.allclose(np.abs(two_point), 1.0, atol=1e-6), (
        "the two-point cascade must be structurally pinned to |corr| = 1 (the v1 artifact)"
    )

    full = _cross_dimension_correlations(signal, n_per_dim=10)
    assert full, "expected some full-block correlations"
    assert float(np.min(np.abs(full))) < 0.9, (
        "the honest matched-prompt E07 must not be pinned to one: at least one |corr| < 0.9"
    )
    # The full block also spans a real range rather than collapsing to a single degenerate value.
    assert float(np.max(full) - np.min(full)) > 0.1


def test_e07_data_design_noise_floor_is_referenced():
    """The true noise-floor E07 result is proven on the data design (placeholder signal), referenced here.

    The real 8B noise-floor number is gated (it needs the real reward model). The data plane proves the
    construction is honest: on matched prompts with independently constructed dimensions the cross-
    dimension cascade brackets zero. Running that test here ties the battery's honesty story to it.
    """
    _data_e07_noise_floor()


@pytest.mark.xfail(
    raises=ArchitectureError,
    strict=False,
    reason="policy/arch.py does not count Qwen3.5's linear_attn as an attention submodule",
)
@pytest.mark.parametrize(
    "module, model_name, config_name, config",
    [
        ("qwen3_5", "Qwen3_5ForSequenceClassification", "Qwen3_5TextConfig", {}),
        ("qwen3_next", "Qwen3NextForSequenceClassification", "Qwen3NextConfig", _QWEN3_NEXT_MOE),
    ],
    ids=["qwen3_5-hybrid", "qwen3_next-hybrid"],
)
def test_dla_sums_to_the_score_difference_on_hybrid_linear_attention_stacks(
    module, model_name, config_name, config
):
    """Released Qwen3.5 and Qwen3-Next interleave Gated DeltaNet (``linear_attn``) layers."""
    layer_types = ["linear_attention", "full_attention"]
    sig = _tiny_hf_signal(module, model_name, config_name, 0.0, layer_types=layer_types, **config)
    margin, dla, _lens = _dla_and_lens_against_scores(sig)
    assert np.all(np.abs(np.array(dla["differential"]).sum(axis=1) - margin) <= 1e-5)


class _ScaleNorm(torch.nn.Module):
    """A final norm of a type DLA does not model: a learned scale over the L2-normalised residual."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.g = torch.nn.Parameter(torch.tensor(float(d) ** 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.g * x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def _pair_context(sig, **regime) -> mb.Context:
    pairs = list(load_diagnostic_v3()["helpfulness"].items)[:4]
    return mb.Context(signal=sig, view=DataView(pairs), regime=dict(regime))


@pytest.mark.parametrize("instrument", [DirectLinearAttribution, LensCrystallization])
def test_an_unmodelled_final_norm_gives_an_absence_not_contributions(instrument) -> None:
    from reward_lens.core.reading import Refusal, RefusalReason
    from reward_lens.measure.battery._common import UnsoundAttribution

    sig = from_tiny(seed=3, conformance_quickcheck=False)
    d = sig.runtime.model.model.norm.weight.shape[0]
    sig.runtime.model.model.norm = _ScaleNorm(d)
    ctx = _pair_context(sig)
    with pytest.raises(UnsoundAttribution, match="model.norm of type _ScaleNorm is not modelled"):
        mb.run(instrument(), ctx)
    reading = instrument().estimate(_pair_context(sig))
    assert isinstance(reading, Refusal), reading
    assert reading.reason is RefusalReason.ESTIMAND_UNSUPPORTED
    assert "PatchGrid" in reading.remedy


@pytest.mark.parametrize("instrument", [DirectLinearAttribution, LensCrystallization])
def test_contributions_that_miss_the_score_are_refused_in_full_precision(
    instrument, monkeypatch
) -> None:
    """With the fold taken away, the raw residual misses the score: the 3.1.0 failure, now refused."""
    from reward_lens.measure.battery import dla, lens
    from reward_lens.measure.battery._common import COMPLETENESS_RTOL, UnsoundAttribution

    module = dla if instrument is DirectLinearAttribution else lens
    monkeypatch.setattr(module, "folded_final_norm", lambda signal: None)
    sig = from_tiny(seed=4, conformance_quickcheck=False)
    with pytest.raises(UnsoundAttribution, match="with no final norm folded miss the score"):
        mb.run(instrument(), _pair_context(sig))
    taken = mb.run(instrument(), _pair_context(sig, allow_unfolded=True)).value
    assert taken["allow_unfolded"] is True and taken["model_dtype"] == "float32"
    assert taken["completeness_rel_error"] > COMPLETENESS_RTOL
    assert taken["precision_caveat"] is None


def test_a_folded_attribution_records_its_dtype_and_passes_the_gate(signal) -> None:
    payload = mb.run(DirectLinearAttribution(), _pair_context(signal)).value
    assert payload["model_dtype"] == "float32" and payload["precision_caveat"] is None
    assert payload["completeness_rel_error"] <= 1e-3 and payload["allow_unfolded"] is False
    lens_payload = mb.run(LensCrystallization(), _pair_context(signal)).value
    assert lens_payload["completeness_abs_error"] <= lens_payload["completeness_bound"]


def test_a_bf16_attribution_carries_a_precision_caveat_and_is_not_refused() -> None:
    sig = from_tiny(seed=5, conformance_quickcheck=False)
    sig.runtime.model.to(torch.bfloat16)
    payload = mb.run(DirectLinearAttribution(), _pair_context(sig)).value
    assert payload["model_dtype"] == "bfloat16"
    assert "bfloat16" in payload["precision_caveat"]


def test_the_instruments_that_run_the_model_carry_the_method_version_after_the_bos_change():
    """3.2.0 changed how a chat-templated item reaches the model (one BOS token, not two).

    Every instrument that runs the model on such items measures something else now, so its
    method version moved to 1.1 and a stored 1.0 reading is not pooled with a new one. The two
    that read only the weights give the same numbers and keep 1.0.
    """
    moved = (
        BiasBattery, CircuitJaccard, ConceptDoseResponse, ConflictMatrix, PatchGrid, PathEffect,
        PromptSNR,
    )  # fmt: skip
    assert {cls.name: cls.version for cls in moved} == {cls.name: "1.1" for cls in moved}
    assert FeatureRewardAlignment.version == MultiObjectiveGeometry.version == "1.0"
