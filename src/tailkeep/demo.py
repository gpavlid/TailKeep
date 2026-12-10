"""Compress and query the cache of a single image."""
import math
from pathlib import Path
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache
from . import cache, selection
from .protocol import MODEL, REVISION, PROMPT
from .runtime import HF_CACHE


@torch.inference_mode()
def demo(image_path, question, eviction=.75):
    if not torch.backends.mps.is_available():
        raise RuntimeError("This implementation requires Apple Silicon MPS/Metal")
    if eviction not in (.5, .75, .85):
        raise ValueError("Use a frozen paper budget: .5, .75 or .85")
    image_path = Path(image_path).expanduser().resolve()
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    kernels = selection.Kernels()
    selection.unit_check(kernels)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION,
        cache_dir=str(HF_CACHE), local_files_only=True, use_fast=True, max_pixels=3072 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, revision=REVISION,
        cache_dir=str(HF_CACHE), local_files_only=True, dtype=torch.float32,
        attn_implementation="eager").to("mps").eval()
    prefix, _ = cache.inputs(processor, image)
    size = prefix["input_ids"].shape[1]
    visual = (prefix["input_ids"][0] == model.config.image_token_id).nonzero(as_tuple=True)[0]
    if visual.numel() < 2:
        raise ValueError("Too few visual tokens")
    state = DynamicCache()
    output = model(input_ids=prefix["input_ids"].to("mps"),
        attention_mask=torch.ones((1, size), dtype=torch.long, device="mps"),
        cache_position=torch.arange(size, device="mps"), past_key_values=state,
        pixel_values=prefix["pixel_values"].to("mps"), image_grid_thw=prefix["image_grid_thw"].to("mps"),
        use_cache=True, logits_to_keep=1)
    delta = model.model.rope_deltas.cpu().clone()
    base = [(k.cpu().clone(), v.cpu().clone()) for k, v in state]
    # The three budget checkpoints are kept even when one budget is requested.
    counts = {e: math.ceil(visual.numel() * (1. - e)) for e in (.5, .75, .85)}
    q = torch.zeros(visual.numel(), dtype=torch.float64)
    for _, values in base:
        v2 = values[0].index_select(-2, visual).double().square().sum(-1)
        q += (v2 / v2.mean(-1, keepdim=True).clamp_min(1e-30)).mean(0)
    q /= len(base)
    eligible = (q >= torch.quantile(q, .10)) & (q > 0.)
    last = base[-1][1][0].index_select(-2, visual).double()
    rms = last.square().sum(-1).mean(-1).sqrt().clamp_min(1e-12)
    y = (last / rms[:, None, None]).permute(1, 0, 2).reshape(q.numel(), -1)
    weighted = (q * eligible).sqrt()[:, None] * y
    diagnostic = {"quality_per_token": q.tolist(), "A2_gate_cutoff": float(torch.quantile(q, .10)),
        "A2_mean_norm_scale": float(weighted[eligible].square().sum(-1).mean())}
    result = selection.pipeline(state, visual.to("mps"), set(counts.values()), int(eligible.sum()), "block_B16", kernels)
    order = selection.validate_selection(result, diagnostic, max(counts.values()))
    retained = torch.ones(size, dtype=torch.bool)
    retained[visual] = False
    retained[visual[order[:counts[eviction]]]] = True
    retained = retained.nonzero(as_tuple=True)[0]
    del result, output, state
    cache.cleanup(torch.device("mps"))
    # The question is tokenized only after the mask is fixed.
    candidate, suffix = cache.inputs(processor, image, question + PROMPT)
    if not all(torch.equal(value, candidate[key]) for key, value in prefix.items()):
        raise RuntimeError("Question changed image-only prefix")
    errors = cache.verify(model, base, retained, suffix.to("mps"), size, delta, torch.device("mps"), 2)
    answer = cache.generate(model, processor.tokenizer, base, retained, suffix.to("mps"),
        size, delta, torch.device("mps"), 64)
    print(f"Visual tokens: {visual.numel()} -> {counts[eviction]}; eviction={eviction:.0%}")
    print(f"Compact/dense-masked maximum logit delta: {max(e['max_abs'] for e in errors):.6g}")
    print(answer["prediction"])
    if answer["hit_limit"]:
        print("Warning: generation reached the 64-token limit")
    return {**answer, "retained_positions": retained.tolist(),
            "visual_tokens": visual.numel(), "compact_vs_dense_masked": errors}
