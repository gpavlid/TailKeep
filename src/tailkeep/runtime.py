"""Storage locations, set before torch and Hugging Face are imported."""
import os
import time
from pathlib import Path

ROOT = Path(os.environ.get("TAILKEEP_HOME", "~/.cache/tailkeep")).expanduser().resolve()
HF_CACHE = Path(os.environ.get("TAILKEEP_MODEL_CACHE", str(ROOT / "models"))).expanduser().resolve()
DATASET_CACHE = Path(os.environ.get("TAILKEEP_DATASET_CACHE", str(ROOT / "datasets"))).expanduser().resolve()
IMAGES = Path(os.environ.get("TAILKEEP_IMAGES", str(ROOT / "images"))).expanduser().resolve()
RUNS = Path(os.environ.get("TAILKEEP_RUNS", str(ROOT / "runs"))).expanduser().resolve()

def configure(online=False):
    os.environ["HF_HOME"] = str(HF_CACHE.parent)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE)
    os.environ["HF_DATASETS_CACHE"] = str(DATASET_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "0" if online else "1"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    os.environ.pop("TRANSFORMERS_CACHE", None)

def sync(device):
    import torch
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)

def timed(device, function):
    sync(device)
    start = time.perf_counter()
    result = function()
    sync(device)
    return result, 1000 * (time.perf_counter() - start)
