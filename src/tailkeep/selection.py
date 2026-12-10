"""Block selectors (Block-B16) and their checks."""
import time
import torch
from . import features as fast
from . import cache as frozen
from .metal import Kernels

def block_select(features, eligible, eligible_count, counts, block, kernels, selection_start):
    gram = features @ features.T
    conditional = gram.clone()
    selected = torch.zeros(features.shape[0], dtype=torch.bool, device="mps")
    order = torch.empty(max(counts), dtype=torch.long, device="mps")
    statuses, checkpoints = [], {}
    offset = 0
    for checkpoint in sorted(counts):
        while offset < checkpoint:
            count = min(block, checkpoint - offset)
            pool_size = min(4 * count, eligible_count - offset)
            scores = conditional.diagonal().masked_fill(selected | ~eligible, -torch.inf)
            pool = scores.topk(pool_size, sorted=True).indices
            local = conditional.index_select(0, pool).index_select(1, pool).contiguous()
            chosen = kernels.pivots(local, pool, count)
            cross = conditional.index_select(1, chosen)
            inner = conditional.index_select(0, chosen).index_select(1, chosen)
            inner = (inner + inner.T) * .5 + torch.eye(count, device="mps")
            factor, status = kernels.cholesky(inner)
            statuses.append(status)
            whitened = torch.linalg.solve_triangular(factor, cross.T.contiguous(), upper=False)
            conditional -= whitened.T @ whitened
            conditional = (conditional + conditional.T) * .5
            selected.index_fill_(0, chosen, True)
            order[offset:offset + count] = chosen
            offset += count
        fast.sync(features.device)
        checkpoints[checkpoint] = 1000 * (time.perf_counter() - selection_start)
    return order, checkpoints, statuses


def closed_select(features, eligible, counts, kernels, selection_start):
    covariance = features.T @ features
    matrix = (covariance + covariance.T) * .5 + torch.eye(features.shape[1], device="mps")
    factor, status = kernels.cholesky(matrix)
    whitened = torch.linalg.solve_triangular(factor, features.T.contiguous(), upper=False)
    scores = whitened.square().sum(0).masked_fill(~eligible, -torch.inf)
    order = scores.topk(max(counts), sorted=True).indices
    fast.sync(features.device)
    elapsed = 1000 * (time.perf_counter() - selection_start)
    # One ranking gives the masks of all three budgets.
    return order, {count: elapsed for count in counts}, [status]


def pipeline(cache, visual, counts, eligible_count, method, kernels):
    fast.sync(visual.device)
    start = time.perf_counter()
    features, quality, eligible, scale = fast.features_from_cache(cache, visual, .10)
    fast.sync(visual.device)
    feature_ms = 1000 * (time.perf_counter() - start)
    if method == "closed_full_ridge":
        order, timings, statuses = closed_select(features, eligible, counts, kernels, start)
    else:
        block = int(method.rsplit("B", 1)[1])
        order, timings, statuses = block_select(features, eligible, eligible_count, counts, block, kernels, start)
    return {"order": order, "timings": timings, "feature_ms": feature_ms,
            "statuses": statuses, "quality": quality, "eligible": eligible, "scale": scale}


def validate_selection(result, old_diagnostic, count):
    if any(int(status.cpu().max()) for status in result["statuses"]):
        raise RuntimeError("Metal Cholesky encountered non-SPD input; no results accepted")
    old_q = torch.tensor(old_diagnostic["quality_per_token"], dtype=torch.float64)
    expected = (old_q >= old_diagnostic["A2_gate_cutoff"]) & (old_q > 0.)
    if not torch.equal(result["eligible"].cpu(), expected):
        raise RuntimeError("Float32 magnitude gate differs from frozen A2")
    order = result["order"].cpu()
    if order.numel() != count or order.unique().numel() != count or not expected[order].all():
        raise RuntimeError("Invalid selection: duplicates, length or gated tokens")
    torch.testing.assert_close(result["scale"].cpu().double(),
        torch.tensor(old_diagnostic["A2_mean_norm_scale"], dtype=torch.float64), atol=1e-5, rtol=1e-5)
    return order


def unit_check(kernels):
    generator = torch.Generator().manual_seed(4107)
    features_cpu = torch.randn(29, 7, generator=generator, dtype=torch.float64)
    features = features_cpu.float().to("mps")
    eligible = torch.ones(29, dtype=torch.bool, device="mps")
    expected, _ = frozen.greedy(features_cpu, eligible.cpu(), 12)
    # Check several pivot updates in one dispatch against the CPU objective.
    local_gram = (features @ features.T).contiguous()
    local_pool = torch.arange(29, device="mps")
    local_order = kernels.pivots(local_gram, local_pool, 8).cpu().tolist()
    if local_order != expected[:8]:
        raise RuntimeError("Fused multi-pivot Metal kernel differs from CPU exact objective")
    for block in (1, 4, 8):
        fast.sync(features.device)
        order, _, statuses = block_select(features, eligible, 29, {12}, block, kernels, time.perf_counter())
        if any(int(s.cpu().max()) for s in statuses):
            raise RuntimeError("Unit Cholesky status failed")
        # B=1 must reproduce the sequential order. B=4 and B=8 must give valid
        # unique selections.
        if block == 1 and order.cpu().tolist() != expected:
            raise RuntimeError("Fused B=1 differs from CPU exact greedy in numerical unit test")
        if order.unique().numel() != 12:
            raise RuntimeError("Duplicate fused selections")
    order, _, statuses = closed_select(features, eligible, {12}, kernels, time.perf_counter())
    if any(int(s.cpu().max()) for s in statuses):
        raise RuntimeError("Closed-form Cholesky failed")
    covariance = features_cpu.T @ features_cpu + torch.eye(7, dtype=torch.float64)
    scores = (features_cpu * torch.linalg.solve(covariance, features_cpu.T).T).sum(-1)
    if set(order.cpu().tolist()) != set(scores.topk(12).indices.tolist()):
        raise RuntimeError("Closed ridge differs from CPU reference")
    # Run the factorization at full size before the model is loaded.
    x = torch.randn(512, 512, generator=generator)
    matrix = (x @ x.T + torch.eye(512)).to("mps")
    factor, status = kernels.cholesky(matrix)
    reconstructed = factor @ factor.T
    relative = float((reconstructed - matrix).norm().cpu() / matrix.norm().cpu())
    if int(status.cpu().max()) or relative > 1e-5:
        raise RuntimeError(f"Full-space Metal Cholesky residual failed: {relative}")
    print("PASS: fused pivot/Gram updates, closed ridge, triangular solves and 512-D Cholesky.", flush=True)


