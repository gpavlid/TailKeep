"""Image-only attention and energy baselines with one mask for all heads."""
import time
import torch
import torch.nn.functional as functional
SPEC = {"snap_window": 64}

class ImageObservation:
    """Collect eager attention weights of the image-prefix queries."""
    def __init__(self, visual, size, layers):
        self.visual, self.size, self.layers = visual, size, layers
        self.cutoff = size - SPEC["snap_window"]
        self.past_visual = visual[visual < self.cutoff]
        self.protected = visual[visual >= self.cutoff]
        self.end = torch.zeros(visual.numel(), device=visual.device)
        self.snap = torch.zeros_like(self.end)
        self.end_ms, self.snap_ms = 0., 0.
        self.visited = set()

    def hook(self, layer_index, module, positional, output):
        if layer_index in self.visited:
            raise RuntimeError("Expected one image-only attention pass per layer")
        self.visited.add(layer_index)
        weights = output[1]
        if weights is None or weights.ndim != 4 or weights.shape[-2:] != (self.size, self.size):
            raise RuntimeError("Expected eager prefix attention weights")
        torch.mps.synchronize()
        start = time.perf_counter()
        self.end += weights[0, :, -1, :].float().index_select(-1, self.visual).mean(0) / self.layers
        torch.mps.synchronize()
        self.end_ms += 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        # The weights already include the causal mask. Window rows are removed
        # before pooling.
        past = weights[0, :, -SPEC["snap_window"]:, :].float().index_select(-1, self.past_visual).mean(-2)
        pooled = functional.avg_pool1d(past[:, None, :], kernel_size=5, stride=1, padding=2)[:, 0]
        self.snap[:self.past_visual.numel()] += pooled.mean(0) / self.layers
        torch.mps.synchronize()
        self.snap_ms += 1000 * (time.perf_counter() - start)


def gpu_energy(cache, visual):
    score = torch.zeros(visual.numel(), device=visual.device)
    for k, v in cache:
        e = k[0].index_select(-2, visual).float().square().sum(-1) + v[0].index_select(-2, visual).float().square().sum(-1)
        score += (e / e.sum(-1, keepdim=True).clamp_min(1e-30)).mean(0)
    return score / len(cache)


