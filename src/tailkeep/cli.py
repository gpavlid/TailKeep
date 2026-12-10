"""Command-line interface."""
import argparse
import os
import tomllib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="TailKeep paper companion; no automatic downloads")
    parser.add_argument("--config", type=Path, help="Local TOML file, excluded from Git")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Write local paths; does not download anything")
    init.add_argument("--home", required=True, type=Path)
    init.add_argument("--output", type=Path, default=Path("tailkeep.local.toml"))
    commands.add_parser("paths", help="Print configured paths (local use only)")
    fetch = commands.add_parser("fetch", help="Explicit large downloads; model/dataset licenses apply")
    fetch.add_argument("--model", action="store_true")
    fetch.add_argument("--dataset", action="store_true")
    prep = commands.add_parser("prepare", help="Reconstruct frozen paper cohort from downloaded dataset")
    prep.add_argument("--ids", required=True, type=Path)
    prep.add_argument("--output", type=Path)
    run = commands.add_parser("run", help="MPS inference; new, resumable portable registration")
    run.add_argument("--cohort", required=True, type=Path)
    run.add_argument("--output", type=Path)
    analyze = commands.add_parser("analyze", help="Saved-output statistics, no inference/images needed")
    analyze.add_argument("--run", required=True, type=Path)
    analyze.add_argument("--output", required=True, type=Path)
    commands.add_parser("check", help="Small numerical Metal checks only; no model downloads")
    demo_parser = commands.add_parser("demo", help="One local image; no DocVQA download")
    demo_parser.add_argument("--image", type=Path, required=True)
    demo_parser.add_argument("--question", required=True)
    demo_parser.add_argument("--eviction", type=float, choices=(.5, .75, .85), default=.75)
    reproduction = commands.add_parser("reproduce", help="Frozen confirmatory run and tables; offline unless --download")
    reproduction.add_argument("--ids", required=True, type=Path)
    reproduction.add_argument("--download", action="store_true", help="Explicitly download large model and dataset files")
    args = parser.parse_args()
    if args.command == "init":
        import json
        root = args.home.expanduser().resolve()
        values = {"home": root, "model_cache": root / "models", "dataset_cache": root / "datasets",
                  "images": root / "images", "runs": root / "runs"}
        with args.output.open("x") as handle:
            handle.write("# LOCAL ONLY. Do not commit this file.\n[paths]\n")
            for k, v in values.items():
                handle.write(f"{k} = {json.dumps(str(v), ensure_ascii=False)}\n")
        print(f"Wrote {args.output}; no downloads performed")
        return
    if args.config:
        config_path = args.config.expanduser().resolve()
        with config_path.open("rb") as handle:
            paths = tomllib.load(handle).get("paths", {})
        mapping = {"home": "TAILKEEP_HOME", "model_cache": "TAILKEEP_MODEL_CACHE",
            "dataset_cache": "TAILKEEP_DATASET_CACHE", "images": "TAILKEEP_IMAGES", "runs": "TAILKEEP_RUNS"}
        unknown = set(paths) - set(mapping)
        if unknown:
            parser.error(f"Unknown path settings: {sorted(unknown)}")
        for k, v in paths.items():
            path = Path(v).expanduser()
            if not path.is_absolute():
                path = config_path.parent / path
            os.environ[mapping[k]] = str(path.resolve())
    from . import runtime
    runtime.configure(online=args.command == "fetch" or (args.command == "reproduce" and args.download))
    if args.command == "paths":
        for name in ("ROOT", "HF_CACHE", "DATASET_CACHE", "IMAGES", "RUNS"):
            print(f"{name}={getattr(runtime, name)}")
    elif args.command == "fetch":
        if not (args.model or args.dataset):
            parser.error("fetch requires --model and/or --dataset")
        from .data import fetch
        fetch(args.model, args.dataset)
    elif args.command == "prepare":
        from .data import prepare
        prepare(args.ids, args.output or runtime.ROOT / "cohort.json")
    elif args.command == "run":
        from .evaluation import run_portable
        run_portable(args.cohort, args.output or runtime.RUNS / "confirmatory-portable")
    elif args.command == "analyze":
        from .report import analyze
        analyze(args.run, args.output)
    elif args.command == "check":
        import torch
        if not torch.backends.mps.is_available():
            parser.error("Metal checks require MPS on Apple Silicon")
        from .selection import Kernels, unit_check
        with torch.inference_mode():
            unit_check(Kernels())
    elif args.command == "demo":
        from .demo import demo
        demo(args.image, args.question, args.eviction)
    elif args.command == "reproduce":
        from .reproduce import reproduce
        reproduce(args.ids, args.download)
