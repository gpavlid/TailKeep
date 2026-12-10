"""Evaluation of TailKeep and the baselines on a fixed cohort.

Each run gets its own registration and never writes into an earlier run.
"""
import argparse
import hashlib
import json
import math
import os
import socket
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import transformers
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache
from .runtime import ROOT, HF_CACHE
from .baselines import ImageObservation
from .baselines import gpu_energy
from . import selection as locked

EVICTIONS = [.5, .75, .85]
METHODS = ["block_B16", "end_attention", "energy", "snapkv_style_image_w64_avg5"]
SPEC = {
    "documents": 100, "minimum_questions_per_page": 2,
    "selection": "Replay a supplied frozen 100-document cohort; no reselection or correctness filtering. Historical source exclusions are documented in the paper, not recomputed here. Only the published ID manifest reproduces the paper cohort.",
    "cohort_seed": 20261211, "evictions": EVICTIONS,
    "max_visual_tokens": 3072, "min_visual_tokens_exclusive": 1500,
    "model_dtype": "float32", "attention": "eager", "max_new_tokens": 64,
    "snap_window": 64, "snap_pool": 5, "snap_pooling": "avgpool",
    "snap_scope": "image-only, common mask across heads/layers; protect observation-window visual rows inside visual budget",
    "selection_repeats": 3, "verify_steps": 2,
    "bootstrap_draws": 10000, "permutations": 100000, "statistics_seed": 20261211,
    "primary": "ALL questions, question-micro EM/ANLS; B16 vs each baseline at all budgets; Holm18",
    "secondary": "Document-macro EM/ANLS on all documents; additional Holm36; native-correct scores descriptive only",
    "prior_findings": "Equal aggregate pilot ANLS is not universal equivalence. Prior spectra were measured for A2, not B16. No matched-budget 33x-100x speedup or semantic-tail proof is presumed.",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temp.open("wb") as handle:
        handle.write(json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def page_key(doc_id):
    return hashlib.sha256(doc_id.encode()).hexdigest()[:20]


def pixel_hash(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


@contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".process_lock.json"
    if path.exists():
        old = read(path)
        if old.get("host") != socket.gethostname():
            raise RuntimeError(f"Lock belongs to another host: {old}; inspect it before removing")
        try:
            os.kill(old["pid"], 0)
        except ProcessLookupError:
            path.unlink()  # stale local process lock, never experiment data
        else:
            raise RuntimeError(f"Another process may be active: PID {old['pid']}. Do not start concurrent writers.")
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump({"pid": os.getpid(), "host": socket.gethostname()}, handle)
    try:
        yield
    finally:
        if path.exists() and read(path).get("pid") == os.getpid():
            path.unlink()


def processor_for(registration):
    p = registration["model_protocol"]
    return AutoProcessor.from_pretrained(p["model"], revision=p["model_commit"], local_files_only=True,
        cache_dir=str(HF_CACHE), use_fast=True,
        max_pixels=SPEC["max_visual_tokens"] * 28 * 28)


def conditions():
    return ["native"] + [f"{m}_evict{e:g}" for m in METHODS for e in EVICTIONS]


def prediction_path(root, doc, condition, question):
    q_key = hashlib.sha256(str(question).encode()).hexdigest()[:20]
    return root / "documents" / page_key(doc) / "predictions" / condition / f"{q_key}.json"


def checked_prediction(path, doc, condition, question, registration_hash):
    row = read(path)
    if (row["document_id"] != doc["document_id"] or row["condition"] != condition or
        str(row["question_id"]) != str(question["id"]) or row["question"] != question["question"] or
        row["answers"] != question["answers"] or row["registration_sha256"] != registration_hash):
        raise RuntimeError(f"Checkpoint identity mismatch: {path}")
    return row


def document_complete(root, doc, registration_hash):
    page = root / "documents" / page_key(doc["document_id"])
    if not (page / "COMPLETE.json").exists():
        return False
    if sha(Path(doc["image"])) != doc["image_sha256"]:
        raise RuntimeError("Completed document's frozen source image changed")
    receipt = read(page / "COMPLETE.json")
    if receipt["registration_sha256"] != registration_hash:
        raise RuntimeError("Document receipt belongs to another registration")
    for relative, expected_hash in receipt["files"].items():
        path = page / relative
        if not path.exists():
            return False
        if sha(path) != expected_hash:
            raise RuntimeError(f"Completed checkpoint changed: {path}")
    for condition in conditions():
        if condition != "native" and not (page / "verification" / f"{condition}.json").exists():
            return False
        for question in doc["questions"]:
            path = prediction_path(root, doc["document_id"], condition, question["id"])
            if not path.exists():
                return False
            checked_prediction(path, doc, condition, question, registration_hash)
    return True


def positions(size, visual, chosen_visual):
    retain = torch.ones(size, dtype=torch.bool)
    retain[visual] = False
    retain[chosen_visual] = True
    return retain.nonzero(as_tuple=True)[0]


def select_masks(locked, cache, visual_cpu, size, observation, kernels, counts):
    visual = visual_cpu.to("mps")
    # Float64 CPU reference for the energy gate and scale.
    base = [(k.cpu().clone(), v.cpu().clone()) for k, v in cache]
    q = torch.zeros(visual.numel(), dtype=torch.float64)
    for _, values in base:
        v2 = values[0].index_select(-2, visual_cpu).double().square().sum(-1)
        q += (v2 / v2.mean(-1, keepdim=True).clamp_min(1e-30)).mean(0)
    q /= len(base)
    eligible = (q >= torch.quantile(q, .10)) & (q > 0.)
    last_v = base[-1][1][0].index_select(-2, visual_cpu).double()
    rms = last_v.square().sum(-1).mean(-1).sqrt().clamp_min(1e-12)
    descriptor = (last_v / rms[:, None, None]).permute(1, 0, 2).reshape(q.numel(), -1)
    weighted = (q * eligible).sqrt()[:, None] * descriptor
    diagnostic = {"quality_per_token": q.tolist(), "A2_gate_cutoff": float(torch.quantile(q, .10)),
        "A2_mean_norm_scale": float(weighted[eligible].square().sum(-1).mean()), "A2_eligible": int(eligible.sum())}
    times, masks = [], {}
    selected_count = set(counts.values())
    cold = locked.pipeline(cache, visual, selected_count, int(eligible.sum()), "block_B16", kernels)
    order = locked.validate_selection(cold, diagnostic, max(selected_count))
    cold_times = cold["timings"]
    del cold
    observations = []
    for _ in range(SPEC["selection_repeats"]):
        trial = locked.pipeline(cache, visual, selected_count, int(eligible.sum()), "block_B16", kernels)
        if not torch.equal(locked.validate_selection(trial, diagnostic, max(selected_count)), order):
            raise RuntimeError("B16 repeated selection changed order")
        observations.append(trial["timings"])
        del trial
    (energy, energy_ms) = locked.fast.timed(visual.device, lambda: gpu_energy(cache, visual))
    baseline = {"energy": energy, "end_attention": observation.end,
                "snapkv_style_image_w64_avg5": observation.snap}
    for e, count in counts.items():
        condition = f"block_B16_evict{e:g}"
        masks[condition] = positions(size, visual_cpu, visual_cpu[order[:count]]).tolist()
        times.append({"condition": condition, "cold_selection_ms": cold_times[count],
            "warm_selection_ms_median": float(np.median([o[count] for o in observations])),
            "warm_selection_observations": [o[count] for o in observations],
            "cost_scope": "Full features + Gram/pool/Metal/Woodbury selection; CPU validation and shared native prefill excluded."})
    for method, score in baseline.items():
        if not torch.isfinite(score).all():
            raise RuntimeError(f"Nonfinite baseline score: {method}")
        for e, count in counts.items():
            def choose():
                if method.startswith("snapkv"):
                    protect = observation.protected
                    remaining = count - protect.numel()
                    if remaining < 1:
                        raise RuntimeError("Visual budget cannot hold protected observation window")
                    ranked = score[:observation.past_visual.numel()].topk(remaining).indices
                    return torch.cat([observation.past_visual[ranked], protect])
                return visual[score.topk(count).indices]
            selected, rank_ms = locked.fast.timed(visual.device, choose)
            condition = f"{method}_evict{e:g}"
            masks[condition] = positions(size, visual_cpu, selected.cpu()).tolist()
            extraction = energy_ms if method == "energy" else observation.end_ms if method == "end_attention" else observation.snap_ms
            times.append({"condition": condition, "cold_selection_ms": extraction + rank_ms,
                "score_extraction_ms": extraction, "topk_ms": rank_ms,
                "cost_scope": "One measured score extraction plus top-k. Attention/window extraction occurs in the instrumented shared prefill. Not a warmed end-to-end serving benchmark."})
    for condition, indices in masks.items():
        count = counts[float(condition.rsplit("_evict", 1)[1])]
        if len(indices) != size - visual.numel() + count:
            raise RuntimeError("Token-budget mismatch")
    return {"masks": masks, "timings": times, "diagnostic": diagnostic}, base


@torch.inference_mode()
def evaluate(args, registration, cohort, locked):
    marker = args.output / "RUN_COMPLETE.json"
    if marker.exists():
        print("RUN ALREADY COMPLETE: proceeding to analysis only", flush=True)
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError("Requires native Mac Terminal and MPS")
    p = registration["model_protocol"]
    if torch.__version__ != p["torch"] or transformers.__version__ != p["transformers"]:
        raise RuntimeError("Use exact frozen torch/transformers versions")
    registration_hash = sha(args.output / "registration.json")
    pending = [doc for doc in cohort["documents"] if not document_complete(args.output, doc, registration_hash)]
    if not pending:
        atomic(marker, {"documents": 100, "registration_sha256": registration_hash})
        return
    print(f"RESUME: {100 - len(pending)}/100 documents already complete", flush=True)
    kernels = locked.Kernels()
    locked.unit_check(kernels)
    processor = processor_for(registration)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(p["model"], revision=p["model_commit"],
        local_files_only=True, cache_dir=str(HF_CACHE),
        dtype=torch.float32, attn_implementation="eager").to("mps").eval()
    if any(t != "full_attention" for t in model.config.text_config.layer_types):
        raise RuntimeError("Sliding attention unsupported")
    frozen = locked.frozen
    for index, doc in enumerate(cohort["documents"]):
        if document_complete(args.output, doc, registration_hash):
            print(f"SKIP {index + 1}/100 {doc['document_id']} (complete)", flush=True)
            continue
        doc_id = doc["document_id"]
        page = args.output / "documents" / page_key(doc_id)
        page.mkdir(parents=True, exist_ok=True)
        print(f"EVALUATE {index + 1}/100 {doc_id}", flush=True)
        path = Path(doc["image"])
        if sha(path) != doc["image_sha256"]:
            raise RuntimeError("Frozen image changed")
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        prefix, _ = frozen.inputs(processor, image)
        size = prefix["input_ids"].shape[1]
        visual_cpu = (prefix["input_ids"][0] == model.config.image_token_id).nonzero(as_tuple=True)[0]
        if visual_cpu.numel() != doc["visual_tokens"]:
            raise RuntimeError("Frozen visual grid changed")
        counts = {e: math.ceil(visual_cpu.numel() * (1. - e)) for e in EVICTIONS}
        cache = DynamicCache()
        observation = ImageObservation(visual_cpu.to("mps"), size, model.config.text_config.num_hidden_layers)
        handles = []
        for layer_index, layer in enumerate(model.model.language_model.layers):
            handles.append(layer.self_attn.register_forward_hook(
                lambda module, positional, output, i=layer_index: observation.hook(i, module, positional, output)))
        torch.mps.synchronize()
        start = time.perf_counter()
        try:
            output = model(input_ids=prefix["input_ids"].to("mps"),
                attention_mask=torch.ones((1, size), dtype=torch.long, device="mps"),
                cache_position=torch.arange(size, device="mps"), past_key_values=cache,
                pixel_values=prefix["pixel_values"].to("mps"), image_grid_thw=prefix["image_grid_thw"].to("mps"),
                use_cache=True, logits_to_keep=1)
            torch.mps.synchronize()
            prefill_ms = 1000 * (time.perf_counter() - start)
            if output.past_key_values is not cache or len(observation.visited) != model.config.text_config.num_hidden_layers:
                raise RuntimeError("Prefill/cache/attention instrumentation incomplete")
            delta = model.model.rope_deltas.cpu().clone()
        finally:
            for handle in handles:
                handle.remove()
        bundle_path = page / "selection_bundle.json"
        if bundle_path.exists():
            bundle = read(bundle_path)
            if bundle["registration_sha256"] != registration_hash or bundle["image_sha256"] != doc["image_sha256"]:
                raise RuntimeError("Selection checkpoint changed identity")
            base = [(k.cpu().clone(), v.cpu().clone()) for k, v in cache]
        else:
            selected, base = select_masks(locked, cache, visual_cpu, size, observation, kernels, counts)
            bundle = {**selected, "registration_sha256": registration_hash, "image_sha256": doc["image_sha256"],
                "document_id": doc_id, "visual_positions": visual_cpu.tolist(),
                "prefix_tokens": size,
                "cache_bytes_per_token": sum(t.shape[0] * t.shape[1] * t.shape[-1] * t.element_size() for layer in cache for t in layer),
                "instrumented_shared_prefill_ms": prefill_ms,
                "prefill_note": "Eager native prefill with synchronized per-layer extraction timings for both attention baselines. All methods share this instrumentation; not a deployment end-to-end comparison."}
            atomic(bundle_path, bundle)
        del output, cache, observation
        frozen.cleanup(torch.device("mps"))
        # Questions are tokenized only after all masks are fixed.
        suffixes = {}
        for question in doc["questions"]:
            candidate, suffix = frozen.inputs(processor, image, question["question"] + p["prompt_suffix"])
            if not all(torch.equal(value, candidate[key]) for key, value in prefix.items()):
                raise RuntimeError("Question changed image-only prefix")
            suffixes[str(question["id"])] = suffix
        first = doc["questions"][0]
        first_suffix = suffixes[str(first["id"])].to("mps")
        # Explicit positions must match the automatic Qwen positions.
        all_positions = torch.arange(size)
        control = frozen.cache_from(base, all_positions, torch.device("mps"))
        model.model.rope_deltas = delta.to("mps")
        auto = model(input_ids=first_suffix, past_key_values=control,
            attention_mask=torch.ones((1, size + first_suffix.shape[1]), dtype=torch.long, device="mps"),
            cache_position=torch.arange(size, size + first_suffix.shape[1], device="mps"),
            use_cache=True, logits_to_keep=1).logits[:, -1].float().cpu()
        del control
        control = frozen.cache_from(base, all_positions, torch.device("mps"))
        explicit = frozen.continued(model, first_suffix, control, size, 0, delta).logits[:, -1].float().cpu()
        torch.testing.assert_close(explicit, auto, atol=1e-4, rtol=0.)
        del control, explicit, auto
        native_path = prediction_path(args.output, doc_id, "native", first["id"])
        replay = frozen.generate(model, processor.tokenizer, base, all_positions, first_suffix,
            size, delta, torch.device("mps"), SPEC["max_new_tokens"])
        if native_path.exists() and replay["token_ids"] != checked_prediction(native_path, doc, "native", first, registration_hash)["token_ids"]:
            raise RuntimeError("Native replay changed on resume")
        ordered_conditions = conditions()
        # Fixed page order, independent of the answers.
        seed = int(page_key(doc_id)[:8], 16)
        nonnative = list(np.random.default_rng(seed).permutation(ordered_conditions[1:]))
        for condition in ["native", *nonnative]:
            retained = all_positions if condition == "native" else torch.tensor(bundle["masks"][condition], dtype=torch.long)
            if condition != "native":
                e = float(condition.rsplit("_evict", 1)[1])
                if retained.numel() != size - visual_cpu.numel() + counts[e]:
                    raise RuntimeError("Resume cache budget mismatch")
                retained_set = set(retained.tolist())
                visual_set = set(visual_cpu.tolist())
                if (len(retained_set) != retained.numel() or retained.tolist() != sorted(retained_set) or
                    not set(range(size)).difference(visual_set).issubset(retained_set) or
                    len(retained_set & visual_set) != counts[e] or not retained_set.issubset(set(range(size)))):
                    raise RuntimeError("Invalid saved retained-token positions")
                exact_bytes = frozen.nbytes(base, retained)
                expected_bytes = sum(t.shape[0] * t.shape[1] * (size - visual_cpu.numel() + counts[e]) * t.shape[-1] * t.element_size()
                                     for layer in base for t in layer)
                if exact_bytes != expected_bytes:
                    raise RuntimeError("Unequal cache byte budget")
                verification_path = page / "verification" / f"{condition}.json"
                if not verification_path.exists():
                    errors = frozen.verify(model, base, retained, first_suffix, size, delta, torch.device("mps"), SPEC["verify_steps"])
                    atomic(verification_path, {"registration_sha256": registration_hash, "condition": condition,
                        "prefix_kv_bytes": exact_bytes, "physical_prefix_tokens": retained.numel(), "compact_vs_dense_masked": errors})
            for question in doc["questions"]:
                checkpoint = prediction_path(args.output, doc_id, condition, question["id"])
                if checkpoint.exists():
                    checked_prediction(checkpoint, doc, condition, question, registration_hash)
                    continue
                result = replay if condition == "native" and question["id"] == first["id"] else frozen.generate(
                    model, processor.tokenizer, base, retained, suffixes[str(question["id"])].to("mps"),
                    size, delta, torch.device("mps"), SPEC["max_new_tokens"])
                row = {"registration_sha256": registration_hash, "document_id": doc_id,
                    "question_id": str(question["id"]), "condition": condition, "question": question["question"],
                    "answers": question["answers"], **result, **frozen.metrics(result["prediction"], question["answers"])}
                atomic(checkpoint, row)
                print(f"{index + 1}/100 | {condition} | Q={question['id']} | EM={row['em']} ANLS={row['anls']:.3f}", flush=True)
            frozen.cleanup(torch.device("mps"))
        checkpoint_files = [bundle_path, *sorted((page / "verification").glob("*.json")),
                            *sorted((page / "predictions").glob("*/*.json"))]
        atomic(page / "COMPLETE.json", {"registration_sha256": registration_hash, "document_id": doc_id,
               "questions": len(doc["questions"]), "conditions": len(conditions()),
               "files": {str(path.relative_to(page)): sha(path) for path in checkpoint_files}})
        del base, suffixes
        frozen.cleanup(torch.device("mps"))
    if not all(document_complete(args.output, doc, registration_hash) for doc in cohort["documents"]):
        raise RuntimeError("Some document checkpoints incomplete")
    atomic(marker, {"registration_sha256": registration_hash, "documents": 100,
                   "questions": cohort["questions"], "conditions": len(conditions())})




def run_portable(manifest, output):
    """Register a new run on the 100-page manifest."""
    from .protocol import MODEL, REVISION, PROMPT
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    cohort = read(manifest)
    documents = cohort.get("documents", [])
    if len(documents) != 100 or len({d["document_id"] for d in documents}) != 100:
        raise ValueError("Paper protocol requires exactly 100 unique documents")
    if len({d["document_id"].rsplit("_", 1)[0] for d in documents}) != 100:
        raise ValueError("Paper protocol requires one page per source document")
    qids = []
    for doc in documents:
        if doc["visual_tokens"] <= 1500 or len(doc["questions"]) < 2:
            raise ValueError("Ineligible frozen document")
        path = Path(doc["image"])
        if not path.is_absolute():
            path = manifest.parent / path
        doc["image"] = str(path.resolve())
        if sha(path) != doc["image_sha256"]:
            raise ValueError("Frozen image hash changed")
        for q in doc["questions"]:
            if not q["answers"]:
                raise ValueError("Missing reference answers")
            qids.append(str(q["id"]))
    if len(qids) != len(set(qids)) or cohort["questions"] != len(qids):
        raise ValueError("Duplicate questions or incorrect question total")
    args = argparse.Namespace(output=output)
    # Hash every runtime module so that a changed package cannot resume a run.
    source_hashes = {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    registration = {
        "implementation": "tailkeep-portable-v0.1.0; new run, not original paper registration",
        "specification": SPEC, "source_hashes": source_hashes,
        "cohort_content_sha256": hashlib.sha256(json_bytes(cohort)).hexdigest(),
        "model_protocol": {"model": MODEL, "model_commit": REVISION,
            "prompt_suffix": PROMPT, "torch": torch.__version__, "transformers": transformers.__version__},
    }
    if torch.__version__ != "2.15.0" or transformers.__version__ != "4.57.1":
        raise RuntimeError("Paper reproduction requires torch 2.15.0 and transformers 4.57.1")
    with lock(output):
        target = output / "registration.json"
        if target.exists():
            previous = read(target)
            if {k: v for k, v in previous.items() if k != "created_utc"} != registration:
                raise RuntimeError("Registration changed: use a NEW output directory")
            registration = previous
        else:
            if any(output.iterdir()) and set(p.name for p in output.iterdir()) != {".process_lock.json"}:
                raise RuntimeError("Output must be empty or a matching portable run")
            registration["created_utc"] = datetime.now(timezone.utc).isoformat()
            atomic(target, registration)
            atomic(output / "cohort.json", cohort)
        evaluate(args, registration, cohort, locked)
    print(f"Inference complete. Analyze with: tailkeep analyze --run {output}")
