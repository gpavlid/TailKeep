"""Reproduction of the confirmatory evaluation."""
from datetime import datetime, timezone
from pathlib import Path
from . import runtime


def reproduce(ids, download=False):
    if download:
        from .data import fetch
        fetch(model=True, dataset=True)
        runtime.configure(online=False)
    from .data import prepare
    from .evaluation import run_portable
    from .report import analyze
    manifest = runtime.ROOT / "paper-cohort.json"
    if not manifest.exists():
        prepare(ids, manifest)
    else:
        # Only the published cohort is accepted here.
        import json
        requested = json.loads(Path(ids).read_text())
        existing = json.loads(manifest.read_text())
        expected = [(d["document_id"], d["question_ids"], d["pixel_sha256"], d["visual_tokens"]) for d in requested["documents"]]
        actual = [(d["document_id"], [q["id"] for q in d["questions"]], d["pixel_sha256"], d["visual_tokens"]) for d in existing["documents"]]
        if actual != expected:
            raise ValueError("Existing paper-cohort.json differs from requested frozen IDs")
    run = runtime.RUNS / "paper-reproduction"
    run_portable(manifest, run)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = runtime.RUNS / "paper-analysis" / stamp
    analyze(run, output)
    render_table(output)


def render_table(output):
    import json
    output = Path(output)
    rows = json.loads((output / "summary.json").read_text())
    indexed = {r["condition"]: r for r in rows}
    methods = [("block_B16", "TailKeep B16"), ("end_attention", "End-Attention"),
        ("energy", "Energy (K+V)"), ("snapkv_style_image_w64_avg5", "SnapKV-style")]
    lines = [r"\begin{tabular}{lccc}", r"\hline", r"Method & 50\% & 75\% & 85\% \\", r"\hline"]
    for key, label in methods:
        values = [indexed[f"{key}_evict{e:g}"] for e in (.5, .75, .85)]
        lines.append(label + " & " + " & ".join(f"{100*r['em_all']:.2f} / {r['anls_all']:.4f}" for r in values) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (output / "main_results.tex").write_text("\n".join(lines) + "\n")
