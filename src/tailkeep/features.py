"""Value descriptors, low-rank sketch and sequential greedy reference."""
import math
import time
import torch
from .runtime import sync, timed

def small_qr(matrix, backend):
    if backend == "small_cpu":
        return torch.linalg.qr(matrix.cpu().double(), mode="reduced").Q.to(matrix.device, torch.float32)
    return torch.linalg.qr(matrix, mode="reduced").Q


def small_eigh(matrix, backend):
    matrix = (matrix + matrix.T) * .5
    if backend == "small_cpu":
        values, vectors = torch.linalg.eigh(matrix.cpu().double())
        return values.to(matrix.device, torch.float32), vectors.to(matrix.device, torch.float32)
    return torch.linalg.eigh(matrix)


def features_from_cache(cache, visual, gate_quantile):
    layers = list(cache)
    quality = torch.zeros(visual.numel(), device=visual.device, dtype=torch.float32)
    for _, values in layers:
        v = values[0].index_select(-2, visual).float()
        v2 = v.square().sum(-1)
        quality += (v2 / v2.mean(-1, keepdim=True).clamp_min(1e-30)).mean(0)
    quality /= len(layers)
    # Linear quantile as in torch.quantile, computed with a sort on the device.
    sorted_q = quality.sort().values
    location = gate_quantile * (quality.numel() - 1)
    lower, upper = math.floor(location), math.ceil(location)
    cutoff = sorted_q[lower] * (upper - location) + sorted_q[upper] * (location - lower) if lower != upper else sorted_q[lower]
    eligible = (quality >= cutoff) & (quality > 0.)
    last_v = layers[-1][1][0].index_select(-2, visual).float()
    rms = last_v.square().sum(-1).mean(-1).sqrt().clamp_min(1e-12)
    descriptor = (last_v / rms[:, None, None]).permute(1, 0, 2).reshape(visual.numel(), -1)
    weighted = (quality * eligible).sqrt()[:, None] * descriptor
    # Use a masked sum rather than dynamic GPU boolean indexing for mean.
    scale = weighted.square().sum(-1).sum() / eligible.sum().clamp_min(1)
    features = weighted / scale.sqrt().clamp_min(1e-12)
    return features, quality, eligible, scale


def spectral_sketch(features, probe, rank, backend):
    covariance = features.T @ features
    basis = probe
    # Range finding + two additional power iterations, orthogonalize each time.
    for _ in range(3):
        basis = small_qr(covariance @ basis, backend)
    reduced = basis.T @ covariance @ basis
    values, vectors = small_eigh(reduced, backend)
    directions = basis @ vectors[:, -rank:]
    sketch = features @ directions
    return sketch, covariance, directions, values[-rank:].clamp_min(0.)



# Sequential greedy reference for the block selector.
def greedy_device(features, eligible, counts, selection_start=None, pipeline_start=None):
    """Sequential greedy selection on the GPU.

    The device is synchronized only at the budget checkpoints, so the timings are
    cumulative. Residuals are recomputed periodically to limit float32 drift.
    """
    sync(features.device)
    start = time.perf_counter()
    n, d = features.shape
    inverse = torch.eye(d, device=features.device, dtype=torch.float32)
    residual = features.square().sum(-1)
    selected = torch.zeros(n, device=features.device, dtype=torch.bool)
    order = torch.empty(max(counts), device=features.device, dtype=torch.long)
    gains = torch.empty(max(counts), device=features.device, dtype=torch.float32)
    checkpoints = {}
    for step in range(max(counts)):
        index = residual.masked_fill(selected | ~eligible, -torch.inf).argmax().reshape(1)
        vector = features.index_select(0, index).squeeze(0)
        projected = inverse @ vector
        quadratic = (vector @ projected).clamp_min(0.)
        denominator = 1. + quadratic
        cross = features @ projected
        residual = (residual - cross.square() / denominator).clamp_min(0.)
        inverse -= torch.outer(projected, projected) / denominator
        selected.scatter_(0, index, True)
        order[step:step + 1] = index
        gains[step] = quadratic.log1p()
        if (step + 1) % 64 == 0:
            inverse = (inverse + inverse.T) * .5
            residual = (features @ inverse * features).sum(-1).clamp_min(0.)
        if step + 1 in counts:
            sync(features.device)
            now = time.perf_counter()
            checkpoints[step + 1] = {
                "greedy_ms": 1000 * (now - start),
                "selection_ms": 1000 * (now - selection_start) if selection_start is not None else None,
                "prefill_plus_selection_ms": 1000 * (now - pipeline_start) if pipeline_start is not None else None,
            }
    return order, gains, checkpoints


