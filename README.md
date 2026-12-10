# TailKeep

Code for the paper **TailKeep: Query-Agnostic Visual KV-Cache Compression via
Spectral-Tail Selection** by George Pavlidis, Vasileios Arampatzakis and
Vasileios Sevetlidis (Athena Research Center).

TailKeep compresses the visual part of the KV cache of a vision-language model
once, right after the image is encoded and before any question is asked. It keeps
visual tokens whose Values are both energetic and diverse, and the same compressed
cache then serves every later question about the page. One mask is applied to Keys
and Values in all decoder layers and KV heads.

## How it works

Each visual token gets an energy score, the squared norm of its Values averaged
over all layers and KV heads after normalization by the page mean. Tokens below the
10th percentile of this score are excluded. Every remaining token is described by
its last-layer Values, with each head scaled by its page RMS and the row weighted by
the square root of the energy score, which gives a 512-dimensional descriptor for
Qwen2.5-VL-7B-Instruct.

Tokens are then chosen greedily by their ridge residual against the tokens already
kept, which greedily maximizes the ridge-regularized log-determinant diversity
objective log det(I + G) over the Gram matrix of the kept descriptors. This
objective equals the sum of log(1 + σ²) over the singular values of the kept
descriptors, so an equal gain in spectral energy counts more along a weakly covered
direction than along a dominant one, and the selection encourages spectral diversity
without computing a decomposition. This view was motivated by our work on
SVD-inspired attention (SVDA). TailKeep itself uses no SVD, low-rank truncation or
spectral filtering.

The released selector, Block-B16, picks blocks of 16 tokens from a candidate pool
of 64 with a fused Metal kernel and then updates the conditional Gram matrix of the
whole page. It approximates sequential greedy selection and, on the development cohort,
matched its aggregate accuracy. Selection takes 41 to 125 ms per page on an Apple
M1 Ultra, excluding prefill, cache compaction and decoding. At eviction ratio ρ the budget is
`ceil(N(1 - ρ))` visual tokens. Non-visual tokens and the original M-RoPE positions
are kept. The exact settings are listed in [docs/METHOD.md](docs/METHOD.md).

## Results

DocVQA validation, 100 pages and 583 questions held out from development, with
Qwen2.5-VL-7B-Instruct. Entries are exact match (%) / ANLS.

| Method | 50% eviction | 75% eviction | 85% eviction |
|---|---:|---:|---:|
| TailKeep (B16) | **83.02 / .9072** | **67.75 / .8118** | **50.60 / .6802** |
| End-Attention | 81.82 / .8842 | 59.01 / .6874 | 38.25 / .4934 |
| Energy (K+V) | 71.36 / .7945 | 44.94 / .5610 | 29.16 / .4086 |
| SnapKV-style, image only | 73.93 / .8078 | 50.09 / .5925 | 30.19 / .3949 |

The full cache reaches 90.22 / .9418. Compared with End-Attention, TailKeep gains
8.75 and 12.35 points of exact match at 75% and 85% eviction, and the difference at
50% is not significant. It is better than Energy and the SnapKV-style baseline at
every budget. The statistics, with document-level bootstrap intervals, sign-flip
tests and Holm correction, are in `results/confirmatory/`.

## Installation

TailKeep needs Apple Silicon (MPS and Metal) and Python 3.12.

```bash
python3.12 -m venv "$HOME/.venvs/tailkeep"
source "$HOME/.venvs/tailkeep/bin/activate"
python -m pip install -e '.[data]'
tailkeep init --home "$HOME/tailkeep-data"
```

`tailkeep init` writes `tailkeep.local.toml` with the locations of models, datasets,
images and runs (see `tailkeep.example.toml`). Without a config file everything goes
to `~/.cache/tailkeep`, and the variables `TAILKEEP_HOME`, `TAILKEEP_MODEL_CACHE`,
`TAILKEEP_DATASET_CACHE`, `TAILKEEP_IMAGES` and `TAILKEEP_RUNS` can be used instead.
Nothing is downloaded until you ask for it.

## Quick demo

```bash
tailkeep --config tailkeep.local.toml fetch --model
tailkeep --config tailkeep.local.toml check
tailkeep --config tailkeep.local.toml demo --image page.png \
    --question "What is the total?" --eviction .75
```

## Reproducing the paper

```bash
tailkeep --config tailkeep.local.toml fetch --model
tailkeep --config tailkeep.local.toml fetch --dataset
./reproduce_paper.sh --config tailkeep.local.toml
```

The script rebuilds the 100-page cohort from `manifests/experiment6/cohort.json`,
checks the decoded pixels of every page, runs all methods at the three budgets,
recomputes the statistics and writes the main results table as LaTeX into a new
run directory. It works offline unless `--download` is given. Statistics can also be
recomputed from a finished run without loading the model:

```bash
tailkeep analyze --run path/to/run --output path/to/new-analysis
```

Tests and checksums:

```bash
python -m unittest discover -s tests -v
shasum -a 256 -c manifests/SHA256SUMS
```

## Repository

- `src/tailkeep/` descriptors, selectors, Metal kernels, cache handling and evaluation
- `manifests/` cohort IDs, image hashes and protocol settings of the experiments
- `results/confirmatory/` aggregate metrics and paired statistics
- `scripts/make_figures.py` accuracy versus retained visual cache (`make figures`)
- `docs/` method settings, validation and provenance

Model weights, DocVQA images and question texts are not included.

## Citation

```bibtex
@misc{pavlidis2026tailkeep,
  title  = {{TailKeep}: Query-Agnostic Visual {KV}-Cache Compression via Spectral-Tail Selection},
  author = {Pavlidis, George and Arampatzakis, Vasileios and Sevetlidis, Vasileios},
  year   = {2026},
  note   = {Athena Research Center}
}
```

Related work on SVD-inspired attention:

- V. Arampatzakis, G. Pavlidis, N. Mitianoudis, N. Papamarkos. Geometry meets
  attention: Interpretable transformers via SVD inspiration. IEEE Access 13,
  119077-119089, 2025. https://doi.org/10.1109/ACCESS.2025.3586739
- V. Arampatzakis, G. Pavlidis, N. Mitianoudis, N. Papamarkos. Interpretable vision
  transformers in image classification via SVDA. IEEE Access 14, 76978-76989, 2026.
  https://doi.org/10.1109/ACCESS.2026.3692081

## License

The code is released under the [Apache-2.0](LICENSE) license. Model weights, DocVQA
and other third-party software keep their own terms (see [NOTICE](NOTICE.md)).
