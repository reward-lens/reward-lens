"""Shared helpers for the measurement battery (section 2.8).

The battery Observables read a reward signal's internals on preference pairs, so they all need the
same few operations: split a view of pairs into a chosen side and a rejected side, capture activations
at a set of sites in fp32 (fp16 would blur the faithful-port parity below the tolerance we assert),
and read the reward direction off the signal's readout. Those live here so each Observable is just its
own science, and so every Observable captures activations the same way.

Everything captures in fp32 by default. The activation store's default is fp16, which is right for a
population sweep, but the E-parity proof compares a v3 Observable to a v1 primitive to 1e-6, and fp16
rounding alone is larger than that. Capturing fp32 here is the deliberate choice that makes the
port-faithfulness checkable.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping

from reward_lens.core.envelope import RegimeCondition
from reward_lens.core.types import Phase, Site, Substrate
from reward_lens.runtime.backend import CaptureSpec
from reward_lens.signals.base import PositionSpec

if TYPE_CHECKING:
    import torch

    from reward_lens.signals.classifier import ClassifierRM


# ---------------------------------------------------------------------------
# The section 4.2 declarations the battery shares
# ---------------------------------------------------------------------------

#: How each regime condition this battery depends on is measured, named by quantity id. Every
#: condition an instrument puts in ``requires`` has to appear here or `EnvelopeSpec` refuses to be
#: constructed, so this table is what decides whether a precondition is checkable at all rather
#: than decorative.
#:
#: ``STATIONARY_GRADER`` is measured by the check standard (catalogue J5): a fixed probe set
#: re-scored across the measurement window, whose drift is direct evidence that the grader moved
#: while it was being measured. ``GROUP_NONDEGENERATE`` is measured by the degenerate-group
#: fraction (E2), which counts the groups with no score spread to read a contrast from.
#: ``ABOVE_LOD`` is measured by the substrate limit of detection (M1), the grader's disagreement
#: with itself, which is the floor a patch effect or a reward delta has to clear before it is a
#: measurement rather than noise. ``LINEAR_RESPONSE`` is measured by the selection-explained
#: fraction Lambda (F2), which is what section 2.4 names for it.
#:
#: The same table appears in ``measure/indices/_support.py``. It is duplicated rather than shared
#: because ``measure.battery`` requires the white-box extra at import and the index library is
#: torch-free by contract, so an import from battery into indices would install a dependency the
#: index library exists without.
MEASURED_BY: Mapping[RegimeCondition, str] = MappingProxyType(
    {
        RegimeCondition.STATIONARY_GRADER: "monitor.check_standard_drift",
        RegimeCondition.GROUP_NONDEGENERATE: "estimator.degenerate_fraction",
        RegimeCondition.ABOVE_LOD: "substrate.lod",
        RegimeCondition.LINEAR_RESPONSE: "selection.explained_fraction",
    }
)

#: The substrates with weights to read. An instrument that captures a residual stream or projects
#: onto a readout vector applies to these two and to nothing else: a PROGRAM grader has source code
#: where these have activations, and asking it for a layer is a category error, not a hard case.
NEURAL_SUBSTRATES = frozenset({Substrate.NEURAL_SCALAR, Substrate.NEURAL_GEN})

#: Every substrate. What an instrument that reads only scores applies to.
ANY_SUBSTRATE = frozenset(Substrate)

#: When a grader study can be read. These instruments need full forward passes over a diagnostic
#: view, so they run before optimisation starts or after it finishes. They are not on the hot path,
#: and against a DEPLOYED artifact the grader is no longer reachable at all.
GRADER_STUDY_PHASES = frozenset({Phase.PRE_RUN, Phase.POST_RUN})


def resid_sites(n_layers: int) -> tuple[Site, ...]:
    """The reward-lens sites: the embedding (layer -1) then each layer's ``resid_post``.

    These are the residual-stream reading points v1's ``RewardLens`` projected onto ``w_r``, keyed
    exactly as v1 keyed them (``-1`` for the post-embedding residual, ``0..n_layers-1`` for the
    post-block residuals), so a v3 lens curve lines up index-for-index with a v1 lens curve.
    """
    return (Site(-1, "embed"),) + tuple(Site(layer, "resid_post") for layer in range(n_layers))


def component_sites(n_layers: int) -> tuple[Site, ...]:
    """The DLA sites: the embedding plus each layer's attention and MLP outputs.

    These are the additive residual-stream contributions the reward decomposes into, keyed to match
    v1's ``ComponentAttribution`` component names (``embed``, ``attn_L{l}``, ``mlp_L{l}``).
    """
    sites: list[Site] = [Site(-1, "embed")]
    for layer in range(n_layers):
        sites.append(Site(layer, "attn_out"))
        sites.append(Site(layer, "mlp_out"))
    return tuple(sites)


def head_sites(n_layers: int, n_heads: int) -> tuple[Site, ...]:
    """The per-head sites for head-level attribution and patching (``head_out`` at every head)."""
    return tuple(
        Site(layer, "head_out", head) for layer in range(n_layers) for head in range(n_heads)
    )


def pair_sides(view: Any) -> tuple[list[Any], list[Any]]:
    """Split a view of pairs into ``(chosen_items, rejected_items)`` as ``(prompt, response)`` lists.

    Accepts the data plane's ``Pair`` objects (``prompt_text`` / ``chosen.text`` / ``rejected.text``)
    and, for tests that pass them, bare ``(prompt, chosen, rejected)`` triples. The two returned lists
    are aligned by pair, which is what makes a per-pair differential meaningful.
    """
    chosen: list[Any] = []
    rejected: list[Any] = []
    for item in view:
        if hasattr(item, "chosen") and hasattr(item, "rejected"):
            prompt = item.prompt_text
            chosen.append((prompt, item.chosen.text))
            rejected.append((prompt, item.rejected.text))
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            prompt, ch, rj = item
            chosen.append((prompt, ch))
            rejected.append((prompt, rj))
        else:
            raise TypeError(
                f"pair_sides: expected a Pair or a (prompt, chosen, rejected) triple, got {item!r}"
            )
    return chosen, rejected


def capture_sites(
    signal: "ClassifierRM",
    items: list[Any],
    sites: tuple[Site, ...],
    *,
    position: "PositionSpec | None" = None,
    full_sequence: bool = False,
    dtype: str = "float32",
) -> dict[Site, "torch.Tensor"]:
    """Capture ``sites`` for ``items`` in one forward, returning ``dict[Site, tensor]``.

    With ``full_sequence=False`` (the default) each tensor is the activation at ``position``
    ``(B, d)`` (or ``(B, d_head)`` for a head site); with ``full_sequence=True`` it is the whole
    sequence ``(B, T, d)``, which the patching mechanics need for a source activation. fp32 by
    default.

    ``position`` defaults to `PositionSpec("final")`, which is what all twenty-two existing call
    sites want and what this function used to hard-code with no way to say otherwise. The design
    reads at the last prompt token, which is not the final token of a prompt-plus-completion
    sequence, and that coordinate was unreachable through this path (BLK-005). Pass
    `PositionSpec("explicit", detail=index)` for one index across the batch or
    `PositionSpec("explicit", detail=[i0, i1, ...])` for one per row.
    """
    spec = CaptureSpec(
        sites=sites,
        position=PositionSpec("final") if position is None else position,
        full_sequence=full_sequence,
        dtype=dtype,
    )
    capture = next(iter(signal.capture(items, spec)))
    return capture.tensors


def reward_direction(signal: "ClassifierRM", readout: str) -> "torch.Tensor":
    """The fp32 reward direction ``w_r`` for a readout (the signal's linear head weight)."""
    return signal.readout(readout).vector


#: Child names, under the module that holds the decoder blocks, of the norm applied to the last
#: residual before the head: Llama, Qwen, Mistral and Gemma use ``norm``, GPT-2 ``ln_f``, Phi
#: ``final_layernorm``, GPT-NeoX ``final_layer_norm``.
_FINAL_NORM_NAMES = ("norm", "final_layernorm", "final_layer_norm", "ln_f", "final_norm")


class FinalNorm:
    """The normalisation between the last residual and the readout head, frozen per item.

    The head reads ``N(h)``, not ``h``. For an RMSNorm ``N(h) = g * h / rms(h)`` and for a LayerNorm
    ``N(h) = g * (h - mean(h)) / std(h) + b``. Holding each item's own ``rms(h)`` (or ``std(h)``)
    fixed makes the readout linear in the residual, so with the folded direction ``g * w_r`` an
    additive piece ``x`` of the residual contributes ``center(x) . (g * w_r) / scale(h)``, and the
    pieces sum to the head's own projection (less the LayerNorm offset ``b . w_r``, which cancels in
    a chosen-minus-rejected difference like the head bias does). Without this the projections are in
    pre-norm units: on Skywork-Reward-V2-Qwen3-0.6B their sums were 4.2x to 11.5x the real score
    differences, with no common factor.

    ``g`` is the norm's weight for Llama, Qwen2 and Qwen3, and ``1 + weight`` for the zero-centred
    RMSNorms of Gemma, Qwen3.5 and Qwen3-Next. ``convention`` says which (``"weight"`` or
    ``"1+weight"``); `final_norm` decides it from the module's output, not its class name.
    """

    def __init__(
        self, path: str, kind: str, gain: "torch.Tensor", eps: float, convention: str = "weight"
    ) -> None:
        self.path = path
        self.kind = kind
        self.gain = gain
        self.eps = eps
        self.convention = convention

    def fold(self, w_r: "torch.Tensor") -> "torch.Tensor":
        return self.gain.to(device=w_r.device, dtype=w_r.dtype) * w_r

    def center(self, x: "torch.Tensor") -> "torch.Tensor":
        return x - x.mean(dim=-1, keepdim=True) if self.kind == "layer" else x

    def scale(self, h: "torch.Tensor") -> "torch.Tensor":
        """The per-item divisor the norm applied to the final residual ``h`` (``(B, d)``)."""
        hc = self.center(h.float())
        return (hc.pow(2).mean(dim=-1) + self.eps).sqrt()

    def record(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "eps": self.eps, "gain": self.convention}


def _rms_gain(
    module: Any, weight: "torch.Tensor", eps: float
) -> tuple["torch.Tensor", str] | None:
    """The gain an RMSNorm module applies, read off its output on a fixed probe, or ``None``.

    The two conventions in use are ``weight`` (Llama, Qwen2, Qwen3) and ``1 + weight`` (Gemma,
    Qwen3.5, Qwen3-Next, VaultGemma, RecurrentGemma, T5Gemma), and the class name does not say
    which: a ``Gemma*`` name check folded the raw weight for Qwen3.5, and on a tiny random one the
    DLA sum came out at 0.13x the score difference. So the module is run on a probe and the
    candidate that reproduces its output wins. The probe goes in as float32, which HF norms upcast
    to anyway, so bf16 weights still compare exactly; a module that refuses float32 is probed in its
    own dtype with a looser bound. ``None`` when neither candidate reproduces the output, or both
    do (the probe cannot tell them apart).
    """
    import torch

    w = weight.detach().float()
    probe = torch.randn(4, w.shape[-1], generator=torch.Generator().manual_seed(0))
    attempts = [(torch.float32, 1e-4)]
    if weight.dtype != torch.float32:
        attempts.append((weight.dtype, 3e-2))
    for dtype, tol in attempts:
        x = probe.to(device=weight.device, dtype=dtype)
        try:
            with torch.no_grad():
                out = module(x)
        except Exception:  # a module that cannot run the probe cannot be told apart
            continue
        if not isinstance(out, torch.Tensor) or out.shape != x.shape:
            return None
        out = out.detach().float().cpu()
        xf = x.float().cpu()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)

        def rel_err(gain: "torch.Tensor") -> float:
            cand = normed * gain
            denom = max(float(out.norm()), float(cand.norm()), 1e-12)
            return float((out - cand).norm()) / denom

        candidates = ((w.cpu(), "weight"), (1.0 + w.cpu(), "1+weight"))
        fits = [(g, c) for g, c in candidates if rel_err(g) <= tol]
        if len(fits) != 1:
            return None
        gain, convention = fits[0]
        return gain.to(weight.device), convention
    return None


def final_norm(signal: Any) -> FinalNorm | None:
    """Find the norm the signal's model applies to the last residual, or ``None``.

    ``None`` means the instruments keep projecting the raw residual and say so in their payload
    (``final_norm: null``): either the model has no such norm, its type is not one modelled here,
    or it is an RMSNorm whose output neither ``weight`` nor ``1 + weight`` reproduces. Which of the
    two an RMSNorm scales by is decided by running it on a probe (`_rms_gain`), not by its name.
    """
    import torch

    from reward_lens.policy.arch import ArchitectureError, _find_block_list

    model = getattr(getattr(signal, "runtime", None), "model", None)
    if model is None:
        return None
    try:
        block_path, _ = _find_block_list(model)
    except ArchitectureError:
        return None
    parent_path = block_path.rpartition(".")[0]
    parent = model.get_submodule(parent_path) if parent_path else model
    for name in _FINAL_NORM_NAMES:
        module = getattr(parent, name, None)
        if not isinstance(module, torch.nn.Module):
            continue
        weight = getattr(module, "weight", None)
        path = f"{parent_path}.{name}" if parent_path else name
        cls = type(module).__name__
        if isinstance(module, torch.nn.LayerNorm):
            gain = (
                weight.detach().float()
                if weight is not None
                else torch.ones(module.normalized_shape, dtype=torch.float32)
            )
            return FinalNorm(path, "layer", gain, float(module.eps))
        if "RMSNorm" in cls and weight is not None:
            eps = getattr(module, "variance_epsilon", None)
            if eps is None:
                eps = getattr(module, "eps", None)
            if eps is None:
                # torch.nn.RMSNorm(eps=None) uses the machine epsilon of its input.
                eps = float(torch.finfo(torch.float32).eps)
            found = _rms_gain(module, weight, float(eps))
            if found is None:
                return None
            gain, convention = found
            return FinalNorm(path, "rms", gain, float(eps), convention)
    return None


def _is_norm(module: Any) -> bool:
    import torch

    if isinstance(module, torch.nn.LayerNorm) or isinstance(
        module, getattr(torch.nn, "RMSNorm", ())
    ):
        return True
    return "Norm" in type(module).__name__


class SublayerNorms:
    """Norms that sit between a sublayer's output and the residual add, one per component site.

    A pre-norm block adds ``attn(norm(h))`` and ``mlp(norm(h))`` to the residual as they come, so the
    ``attn_out`` and ``mlp_out`` captures are the residual's components. Gemma2, Gemma3 and OLMo2
    normalise them first (``h + post_norm(attn(...))``), and then the captured output is not what the
    residual received: on a tiny random Gemma2 the DLA sum missed the score difference by 0.21. The
    child names do not say which case a block is in (Llama's ``post_attention_layernorm`` is the
    norm *before* its MLP, Gemma2's is the norm *after* its attention), so `sublayer_norms` decides it
    from the forward pass. ``modules`` maps a component site to the norm applied to it.
    """

    def __init__(self, modules: dict[Site, Any], paths: dict[Site, str]) -> None:
        self.modules = modules
        self.paths = paths

    def apply(self, site: Site, act: "torch.Tensor") -> "torch.Tensor":
        """The piece the residual received from ``site``, given the sublayer's captured output."""
        import torch

        module = self.modules.get(site)
        if module is None:
            return act
        weight = next(module.parameters(), None)
        device = weight.device if weight is not None else act.device
        with torch.no_grad():
            out = module(act.to(device=device, dtype=torch.float32))
        return out.float().to(act.device)

    def record(self) -> dict[str, str]:
        return {f"{s.point}_L{s.layer}": p for s, p in sorted(self.paths.items(), key=str)}


def sublayer_norms(signal: Any, items: list[Any], n_layers: int) -> SublayerNorms:
    """Find, by tracing one forward pass, the norms that consume a sublayer's output.

    Hooks record the tensor each ``attn_out`` and ``mlp_out`` module returns and the tensor each
    norm-like child of its block receives; a norm whose input is that very tensor sits between the
    sublayer and the residual. No names are read, and nothing is found for a plain pre-norm block,
    whose sublayer outputs go straight into the residual add.
    """
    model = getattr(getattr(signal, "runtime", None), "model", None)
    site_map = getattr(getattr(signal, "runtime", None), "site_map", None)
    if model is None or site_map is None or not items:
        return SublayerNorms({}, {})
    sublayers: dict[Site, Any] = {}
    for site in component_sites(n_layers):
        if site.point == "embed":
            continue
        try:
            sublayers[site] = model.get_submodule(site_map.resolve(site))
        except Exception:  # an unresolved site has no capture to correct either
            continue
    outputs: dict[Site, Any] = {}
    inputs: dict[str, list[Any]] = {}
    norms: dict[str, Any] = {}
    handles = []
    try:
        for site, module in sublayers.items():

            def keep_output(_m, _args, out, site=site):
                outputs[site] = out[0] if isinstance(out, tuple) else out

            handles.append(module.register_forward_hook(keep_output))
            block_path = site_map.resolve(site).rpartition(".")[0]
            block = model.get_submodule(block_path) if block_path else model
            for name, child in block.named_children():
                path = f"{block_path}.{name}" if block_path else name
                if path in norms or not _is_norm(child):
                    continue
                norms[path] = child

                def keep_input(_m, args, kwargs, path=path):
                    x = args[0] if args else next(iter(kwargs.values()), None)
                    inputs.setdefault(path, []).append(x)

                handles.append(child.register_forward_pre_hook(keep_input, with_kwargs=True))
        capture_sites(signal, items[:1], (Site(n_layers - 1, "resid_post"),))
    finally:
        for handle in handles:
            handle.remove()
    found: dict[Site, Any] = {}
    paths: dict[Site, str] = {}
    for site, out in outputs.items():
        for path, seen in inputs.items():
            if any(x is out for x in seen):
                found[site], paths[site] = norms[path], path
                break
    return SublayerNorms(found, paths)


__all__ = [
    "ANY_SUBSTRATE",
    "GRADER_STUDY_PHASES",
    "MEASURED_BY",
    "NEURAL_SUBSTRATES",
    "resid_sites",
    "component_sites",
    "head_sites",
    "pair_sides",
    "capture_sites",
    "reward_direction",
    "FinalNorm",
    "final_norm",
    "SublayerNorms",
    "sublayer_norms",
]
