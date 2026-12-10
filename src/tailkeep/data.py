"""Downloads and reconstruction of the published cohort."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
from .protocol import MODEL, REVISION, DATASET, DATASET_CONFIG, DATASET_SPLIT, DATASET_REVISION
from .runtime import HF_CACHE, DATASET_CACHE, IMAGES, ROOT


def fetch(model=False, dataset=False):
    if not model and not dataset:
        raise ValueError("Explicitly select --model and/or --dataset; downloads can be large")
    if model:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL, revision=REVISION, cache_dir=str(HF_CACHE))
    if dataset:
        from datasets import load_dataset
        load_dataset(DATASET, DATASET_CONFIG, split=DATASET_SPLIT,
            revision=DATASET_REVISION, cache_dir=str(DATASET_CACHE))


def prepare(ids_path, output):
    """Rebuild the published cohort from the pinned DocVQA validation split.

    The decoded pixels and the visual grids of every page are checked.
    """
    from datasets import load_dataset, Image as DatasetImage
    from PIL import Image, ImageOps
    from transformers import AutoProcessor
    ids_path, output = Path(ids_path).resolve(), Path(output).resolve()
    spec = json.loads(ids_path.read_text())
    expected_dataset = {"name": DATASET, "config": DATASET_CONFIG, "split": DATASET_SPLIT, "revision": DATASET_REVISION}
    if spec["dataset"] != expected_dataset:
        raise ValueError("Dataset does not match pinned paper protocol")
    if output.exists():
        raise ValueError("Prepared cohort already exists; choose a fresh target")
    wanted = {d["document_id"]: d for d in spec["documents"]}
    if len(wanted) != 100:
        raise ValueError("Expected the frozen 100-document cohort")
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION,
        cache_dir=str(HF_CACHE), local_files_only=True, use_fast=True, max_pixels=3072 * 28 * 28)
    dataset = load_dataset(DATASET, DATASET_CONFIG, split=DATASET_SPLIT,
        revision=DATASET_REVISION, cache_dir=str(DATASET_CACHE)).cast_column("image", DatasetImage(decode=False))
    recovered = {}
    IMAGES.mkdir(parents=True, exist_ok=True)
    for row in dataset:
        key = f"{row['ucsf_document_id']}_{row['ucsf_document_page_no']}"
        if key not in wanted or str(row["questionId"]) not in wanted[key]["question_ids"]:
            continue
        if key not in recovered:
            raw = row["image"]
            source = io.BytesIO(raw["bytes"]) if raw.get("bytes") is not None else raw["path"]
            with Image.open(source) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if digest != wanted[key]["pixel_sha256"]:
                raise ValueError(f"Decoded image pixels changed: {key}")
            processed = processor.image_processor(images=[image], return_tensors="pt")
            grid = processed["image_grid_thw"][0].tolist()
            n = math.prod(grid) // processor.image_processor.merge_size ** 2
            if n != wanted[key]["visual_tokens"] or grid != wanted[key]["grid"]:
                raise ValueError(f"Processed visual grid changed: {key}")
            path = IMAGES / f"{hashlib.sha256(key.encode()).hexdigest()[:20]}.png"
            if path.exists():
                with Image.open(path) as old:
                    old_image = old.convert("RGB")
                    old_digest = hashlib.sha256(str(old_image.size).encode() + old_image.tobytes()).hexdigest()
                if old_digest != digest:
                    raise ValueError("Existing image conflicts; do not overwrite")
            else:
                image.save(path)
            recovered[key] = {"document_id": key, "image": os.path.relpath(path, output.parent),
                "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "original_image_sha256": wanted[key]["image_sha256"],
                "pixel_sha256": digest, "grid": grid, "visual_tokens": n, "questions": {}}
        qid = str(row["questionId"])
        if qid in recovered[key]["questions"]:
            raise ValueError("Duplicate dataset question ID")
        recovered[key]["questions"][qid] = {"id": qid, "question": row["question"], "answers": list(row["answers"])}
    documents = []
    for frozen in spec["documents"]:
        doc = recovered.get(frozen["document_id"])
        if doc is None or set(doc["questions"]) != set(frozen["question_ids"]):
            raise ValueError("Missing frozen cohort question(s); no silent dropping")
        doc["questions"] = [doc["questions"][qid] for qid in frozen["question_ids"]]
        documents.append(doc)
    cohort = {"dataset": spec["dataset"], "documents": documents,
        "questions": sum(len(d["questions"]) for d in documents), "selection_uses_native_predictions": False}
    if cohort["questions"] != spec["questions"]:
        raise ValueError("Incorrect frozen question total")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    temp.write_text(json.dumps(cohort, indent=2, allow_nan=False) + "\n")
    temp.replace(output)
    print(f"Prepared {len(documents)} documents / {cohort['questions']} questions: {output}")
