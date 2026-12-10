"""Ablation selectors of the development experiments, run on the CPU.

A1 to A3 follow Experiment 3. A4 recomputes the spectrally reweighted variant.
"""
import math
import torch
from .cache import greedy, scale_features
A1 = "A1_value_energy_only"
A2 = "A2_value_greedy_no_spectral"
A3 = "A3_spectral_only_greedy"
A4 = "A4_full_spectral_valueweighted"

def spectral(features, eligible, alpha):
    gram = features.T @ features
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.clamp_min(0.)
    regularizer = alpha * float(gram.trace()) / gram.shape[0]
    if regularizer <= 0. or not math.isfinite(regularizer):
        raise RuntimeError("Degenerate spectral covariance")
    transformed = (features @ eigenvectors) / (eigenvalues + regularizer).pow(.25)[None, :]
    transformed, scale = scale_features(transformed, eligible)
    return transformed, {"lambda": regularizer, "mean_norm_scale": scale}


def rankings(base, visual, keep, specification):
    n = visual.numel()
    quality = torch.zeros(n, dtype=torch.float64)
    for _, values in base:
        v = values[0].index_select(-2, visual).double()
        v2 = v.square().sum(-1)
        quality += (v2 / v2.mean(-1, keepdim=True).clamp_min(1e-30)).mean(0)
    quality /= len(base)
    last_v = base[-1][1][0].index_select(-2, visual).double()
    rms = last_v.square().sum(-1).mean(-1).sqrt().clamp_min(1e-12)
    descriptor = (last_v / rms[:, None, None]).permute(1, 0, 2).reshape(n, -1)
    cutoff = torch.quantile(quality, specification["gate_quantile"])
    gated = (quality >= cutoff) & (quality > 0.)
    weighted = (quality * gated).sqrt()[:, None] * descriptor
    raw_features, raw_scale = scale_features(weighted, gated)
    direction_norms = descriptor.norm(dim=-1)
    directional_eligible = direction_norms > 1e-12
    directional = descriptor / direction_norms.clamp_min(1e-12)[:, None]
    direction_features, spectral_info = spectral(directional, directional_eligible, specification["spectral_alpha"])
    if not torch.isfinite(raw_features).all() or not torch.isfinite(direction_features).all():
        raise RuntimeError("Nonfinite ablation features")
    order1 = torch.argsort(quality, descending=True, stable=True).tolist()
    print("Selecting A2: same magnitude channel, raw V space, no spectral filter", flush=True)
    order2, gains2 = greedy(raw_features, gated, keep)
    print("Selecting A3: no magnitude channel, directional spectral space", flush=True)
    order3, gains3 = greedy(direction_features, directional_eligible, keep)
    return {A1: order1, A2: order2, A3: order3}, {
        "quality_per_token": quality.tolist(), "A2_gate_cutoff": float(cutoff),
        "A2_eligible": int(gated.sum()), "A2_mean_norm_scale": raw_scale,
        "A2_conditional_gains": gains2, "A3_eligible": int(directional_eligible.sum()),
        "A3_spectral": spectral_info, "A3_conditional_gains": gains3,
        "descriptor_dimension": descriptor.shape[1],
    }



def a4_ranking(base, visual, keep):
    """Spectrally reweighted selector (A4), without low-rank truncation."""
    quality = torch.zeros(visual.numel(), dtype=torch.float64)
    for _, values in base:
        v2 = values[0].index_select(-2, visual).double().square().sum(-1)
        quality += (v2 / v2.mean(-1, keepdim=True).clamp_min(1e-30)).mean(0)
    quality /= len(base)
    eligible = (quality >= torch.quantile(quality, .10)) & (quality > 0.)
    last = base[-1][1][0].index_select(-2, visual).double()
    rms = last.square().sum(-1).mean(-1).sqrt().clamp_min(1e-12)
    descriptor = (last / rms[:, None, None]).permute(1, 0, 2).reshape(visual.numel(), -1)
    weighted = (quality * eligible).sqrt()[:, None] * descriptor
    features, diagnostic = spectral(weighted, eligible, .01)
    order, gains = greedy(features, eligible, keep)
    return order, {**diagnostic, "conditional_gains": gains}
