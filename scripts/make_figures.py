"""Accuracy against retained visual cache storage, from the committed results."""
import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--results", type=Path, default=root / "results/confirmatory/summary.json")
    parser.add_argument("--cohort", type=Path, default=root / "manifests/experiment6/cohort.json")
    parser.add_argument("--output", type=Path, default=root / "figures/generated")
    args = parser.parse_args()
    import matplotlib.pyplot as plt
    rows = json.loads(args.results.read_text())
    indexed = {r["condition"]: r for r in rows}
    cohort = json.loads(args.cohort.read_text())
    ns = [d["visual_tokens"] for d in cohort["documents"]]
    # Float32 K and V: 28 decoder layers, 4 unique heads, 128 components.
    # Storage of the kept visual K and V tensors.
    bytes_per_token = 2 * 28 * 4 * 128 * 4
    evictions = (.85, .75, .5)
    xs = [sum(math.ceil(n * (1. - e)) for n in ns) / len(ns) * bytes_per_token / 2**20 for e in evictions]
    methods = [("block_B16", "TailKeep B16"), ("end_attention", "End-Attention"),
        ("energy", "Energy (K+V)"), ("snapkv_style_image_w64_avg5", "SnapKV-style")]
    fig, ax = plt.subplots(figsize=(7.1, 4.1), constrained_layout=True)
    for key, label in methods:
        ys = [indexed[f"{key}_evict{e:g}"]["anls_all"] for e in evictions]
        ax.plot(xs, ys, marker="o", linewidth=2, label=label)
    native_x = sum(ns) / len(ns) * bytes_per_token / 2**20
    ax.scatter([native_x], [indexed["native"]["anls_all"]], marker="*", s=130, color="black", label="Native")
    ax.set(xlabel="Mean retained visual K+V tensor storage (MiB)", ylabel="ANLS (all questions)", ylim=(0, 1))
    ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("DocVQA: 100 documents / 583 questions")
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "accuracy_cache.svg")
    fig.savefig(args.output / "accuracy_cache.pdf")
    plt.close(fig)
    print(f"Wrote aggregate accuracy panel to {args.output}")


if __name__ == "__main__":
    main()
