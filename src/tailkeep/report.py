"""Statistics from saved predictions, without the model or the images."""
import csv
import hashlib
import math
import json
from pathlib import Path
import numpy as np
from .metrics import metrics
from .statistics import paired, holm

METHODS = ("block_B16", "end_attention", "energy", "snapkv_style_image_w64_avg5")
EVICTIONS = (.5, .75, .85)

def analyze(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    # Results always go to a new directory.
    if output == run or run in output.parents:
        raise ValueError("Analysis output must be outside the inference run")
    if not (run / "RUN_COMPLETE.json").exists():
        raise ValueError("Missing RUN_COMPLETE.json: refuse partial run")
    paths = sorted(run.glob("documents/*/predictions/*/*.json"))
    if not paths:
        raise ValueError("No per-question prediction checkpoints")
    registration = run / "registration.json"
    registration_hash = hashlib.sha256(registration.read_bytes()).hexdigest()
    indexed = {}
    for path in paths:
        row = json.loads(path.read_text())
        if row["registration_sha256"] != registration_hash:
            raise ValueError("Mixed registrations")
        key = (row["document_id"], str(row["question_id"]), row["condition"])
        if key in indexed:
            raise ValueError("Duplicate prediction")
        checked = metrics(row["prediction"], row["answers"])
        if checked["em"] != row["em"] or abs(checked["anls"] - row["anls"]) > 1e-12:
            raise ValueError("Stored metric differs from recomputed metric")
        indexed[key] = row
    cohort = json.loads((run / "cohort.json").read_text())
    docs = cohort["documents"]
    byte_checks = 0
    for doc in docs:
        page = run / "documents" / hashlib.sha256(doc["document_id"].encode()).hexdigest()[:20]
        receipt = json.loads((page / "COMPLETE.json").read_text())
        if receipt["registration_sha256"] != registration_hash:
            raise ValueError("Document receipt belongs to a different registration")
        for relative, expected_hash in receipt["files"].items():
            path = (page / relative).resolve()
            if not path.is_relative_to(page.resolve()):
                raise ValueError("Receipt contains a path outside its document")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                raise ValueError("Completed document checkpoint changed")
        bundle = json.loads((page / "selection_bundle.json").read_text())
        for method in METHODS:
            for eviction in EVICTIONS:
                condition = f"{method}_evict{eviction:g}"
                control = json.loads((page / "verification" / f"{condition}.json").read_text())
                length = bundle["prefix_tokens"] - doc["visual_tokens"] + math.ceil(doc["visual_tokens"] * (1. - eviction))
                if (control["registration_sha256"] != registration_hash or
                    control["physical_prefix_tokens"] != length or
                    control["prefix_kv_bytes"] != length * bundle["cache_bytes_per_token"]):
                    raise ValueError("Invalid cache byte-budget control")
                errors = control["compact_vs_dense_masked"]
                if len(errors) != 3 or not all(math.isfinite(e["max_abs"]) and math.isfinite(e["relative_rms"]) for e in errors):
                    raise ValueError("Invalid saved compaction verification")
                byte_checks += 1
    if byte_checks != 1200:
        raise ValueError("Expected 1200 byte-budget controls")
    conditions = ["native"] + [f"{m}_evict{e:g}" for m in METHODS for e in EVICTIONS]
    expected = {(d["document_id"], str(q["id"]), c) for d in docs for q in d["questions"] for c in conditions}
    if set(indexed) != expected or len(docs) != 100:
        raise ValueError("Prediction coverage differs from frozen N=100 cohort")
    for d in docs:
        for q in d["questions"]:
            for c in conditions:
                row = indexed[d["document_id"], str(q["id"]), c]
                if row["question"] != q["question"] or row["answers"] != q["answers"]:
                    raise ValueError("Reference/question identity changed")
    summary = []
    for c in conditions:
        group = [r for (d, q, condition), r in indexed.items() if condition == c]
        summary.append({"condition": c, "documents": 100, "questions": len(group),
            "em_all": float(np.mean([r["em"] for r in group])),
            "anls_all": float(np.mean([r["anls"] for r in group])),
            "hit_limits": sum(r["hit_limit"] for r in group)})
    rng = np.random.default_rng(20261211)
    draws = rng.integers(0, 100, size=(10000, 100))
    signs = (rng.integers(0, 2, size=(100000, 100), dtype=np.int8) * 2 - 1).astype(float)
    reports = []
    for e in EVICTIONS:
        for baseline in METHODS[1:]:
            for metric in ("em", "anls"):
                diffs = np.array([sum(indexed[d["document_id"], str(q["id"]), f"block_B16_evict{e:g}"][metric] -
                    indexed[d["document_id"], str(q["id"]), f"{baseline}_evict{e:g}"][metric]
                    for q in d["questions"]) for d in docs], float)
                counts = np.array([len(d["questions"]) for d in docs], float)
                for estimand in ("question_micro", "document_macro"):
                    reports.append({"eviction": e, "method": "block_B16", "baseline": baseline,
                        "metric": metric, "estimand": estimand, "primary": estimand == "question_micro",
                        "documents": 100, "questions": int(counts.sum()),
                        **paired(diffs, counts, draws, signs, estimand), "p_holm18": None, "p_holm36": None})
    holm(reports, [i for i, r in enumerate(reports) if r["primary"]], "p_holm18")
    holm(reports, list(range(36)), "p_holm36")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "statistics.csv"):
        if (output / name).exists():
            raise ValueError("Analysis target already populated; choose a fresh directory")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (output / "statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    print(f"Wrote {len(reports)} paired comparisons to {output}")
