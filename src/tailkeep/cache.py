"""Reference cache, continuation, generation and correctness controls."""
import gc
import math
import torch
from transformers.cache_utils import DynamicCache
from .metrics import metrics

def greedy(features, eligible, count):
    # Sherman-Morrison greedy selection with numerical checks.
    n, d = features.shape
    if count > int(eligible.sum()):
        raise RuntimeError("Not enough eligible tokens for fixed budget")
    inverse = torch.eye(d, dtype=torch.float64)
    residual = features.square().sum(-1)
    selected = torch.zeros(n, dtype=torch.bool)
    order, gains = [], []
    for step in range(count):
        index = int(residual.masked_fill(selected | ~eligible, -torch.inf).argmax())
        vector = features[index]
        projected = inverse @ vector
        quadratic = float(vector @ projected)
        if not math.isfinite(quadratic) or quadratic < -1e-8:
            raise RuntimeError("Invalid conditional marginal")
        quadratic = max(0., quadratic)
        if abs(float(residual[index]) - quadratic) > 1e-7 * max(1., quadratic):
            residual = (features @ inverse * features).sum(-1).clamp_min(0.)
            index = int(residual.masked_fill(selected | ~eligible, -torch.inf).argmax())
            vector = features[index]
            projected = inverse @ vector
            quadratic = max(0., float(vector @ projected))
        denominator = 1. + quadratic
        cross = features @ projected
        residual = (residual - cross.square() / denominator).clamp_min(0.)
        inverse -= torch.outer(projected, projected) / denominator
        selected[index] = True
        order.append(index)
        gains.append(math.log1p(quadratic))
        if (step + 1) % 64 == 0:
            inverse = (inverse + inverse.T) * .5
        if (step + 1) % 250 == 0 or step + 1 == count:
            print(f"  greedy {step + 1}/{count}", flush=True)
    return order, gains


def scale_features(features, eligible):
    scale = features[eligible].square().sum(-1).mean()
    if not torch.isfinite(scale) or scale <= 0.:
        raise RuntimeError("Degenerate feature scale")
    return features / scale.sqrt().clamp_min(1e-12), float(scale)


def inputs(processor, image, question=""):
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                               {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if text.count("<|vision_end|>") != 1:
        raise RuntimeError("Expected exactly one image")
    prefix_text = text.split("<|vision_end|>", 1)[0] + "<|vision_end|>"
    prefix = processor(text=[prefix_text], images=[image], return_tensors="pt")
    full = processor(text=[text], images=[image], return_tensors="pt")
    size = prefix["input_ids"].shape[1]
    if not torch.equal(prefix["input_ids"], full["input_ids"][:, :size]):
        raise RuntimeError("Prefix tokenization differs")
    for key in ("pixel_values", "image_grid_thw"):
        if not torch.equal(prefix[key], full[key]):
            raise RuntimeError("Image preprocessing differs")
    return prefix, full["input_ids"][:, size:]


def cleanup(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def cache_from(base, positions, device):
    cache = DynamicCache()
    for layer, (k, v) in enumerate(base):
        cache.update(k.index_select(-2, positions).to(device),
                     v.index_select(-2, positions).to(device), layer)
    if cache.get_seq_length() != positions.numel():
        raise RuntimeError("Physical cache length mismatch")
    return cache


def nbytes(base, positions):
    return sum(t.shape[0] * t.shape[1] * positions.numel() * t.shape[-1] * t.element_size()
               for layer in base for t in layer)


def continued(model, ids, cache, original_size, offset, delta, blocked=None):
    physical, length = cache.get_seq_length(), ids.shape[1]
    logical = torch.arange(original_size + offset, original_size + offset + length, device=ids.device)
    position_ids = logical.view(1, 1, -1).expand(3, 1, -1) + delta.to(ids.device).view(1, 1, 1)
    slots = torch.arange(physical, physical + length, device=ids.device)
    if blocked is None:
        mask = torch.ones((1, physical + length), dtype=torch.long, device=ids.device)
    else:
        allowed = torch.arange(physical + length, device=ids.device)[None, :] <= slots[:, None]
        allowed[:, blocked.to(ids.device)] = False
        mask = torch.zeros(allowed.shape, dtype=model.dtype, device=ids.device)
        mask.masked_fill_(~allowed, torch.finfo(model.dtype).min)
        mask = mask[None, None]
    return model(input_ids=ids, attention_mask=mask, position_ids=position_ids,
                 cache_position=slots, past_key_values=cache, use_cache=True, logits_to_keep=1)


def generate(model, tokenizer, base, retained, suffix, size, delta, device, max_new):
    cache = cache_from(base, retained, device)
    output = continued(model, suffix, cache, size, 0, delta)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    tokens, ended = [], False
    for index in range(max_new):
        token = output.logits[:, -1].argmax(-1)
        tokens.append(token.item())
        if tokens[-1] in eos:
            ended = True
            break
        if index + 1 < max_new:
            output = continued(model, token[:, None], cache, size, suffix.shape[1] + index, delta)
    result = {"prediction": tokenizer.decode(tokens, skip_special_tokens=True),
              "token_ids": tokens, "hit_limit": not ended}
    del cache, output
    return result


def verify(model, base, retained, suffix, size, delta, device, steps):
    compact = cache_from(base, retained, device)
    dense = cache_from(base, torch.arange(size), device)
    removed = torch.ones(size, dtype=torch.bool)
    removed[retained] = False
    removed = removed.nonzero(as_tuple=True)[0]
    errors = []
    ids, offset = suffix, 0
    for _ in range(steps + 1):
        a = continued(model, ids, compact, size, offset, delta).logits[:, -1].float()
        b = continued(model, ids, dense, size, offset, delta, removed).logits[:, -1].float()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise RuntimeError("Nonfinite verification logits")
        difference = a - b
        maximum = float(difference.abs().max())
        relative = float(difference.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12))
        errors.append({"max_abs": maximum, "relative_rms": relative})
        if model.dtype == torch.float32:
            torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-4)
        elif maximum > 1. or relative > .02:
            raise RuntimeError("Reduced-precision compact/masked mismatch")
        ids = b.argmax(-1)[:, None]
        offset += suffix.shape[1] if offset == 0 else 1
    del compact, dense
    return errors


