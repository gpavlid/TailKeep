# Method settings

These are the settings used for every result in the paper. They are fixed in
`src/tailkeep/protocol.py` and are not changed by the configuration file.

## Model and inference

- Qwen/Qwen2.5-VL-7B-Instruct at the revision given in `protocol.py`, float32,
  eager attention, MPS.
- Images up to 3072 visual tokens, greedy decoding, at most 64 new tokens, and a
  prompt asking for the shortest answer supported by the document.

## TailKeep selection

- Energy score: for every layer (28) and KV head (4), the squared norm of each
  visual token's Value divided by the mean over the visual tokens of the page,
  averaged over all layers and heads.
- Gate: tokens with a positive score at or above the 10th percentile (linear
  interpolation) are eligible.
- Descriptor: the 4 Value heads of the last layer, each divided by its page RMS,
  concatenated to 512 dimensions and multiplied by the square root of the score.
  The descriptors are then scaled so that eligible rows have unit mean squared norm.
- Objective: greedy ridge residual with ridge 1, starting from the Gram matrix of
  the descriptors.
- Block-B16: blocks of up to 16 tokens chosen with fused Metal pivots inside a pool
  of up to 4 times the block size, followed by a block Cholesky update of the
  conditional Gram matrix of the page.
- Budgets: `ceil(N(1 - rho))` tokens for rho = 0.50, 0.75 and 0.85, produced as
  nested masks from one ranking.
- The same mask is applied to Keys and Values in all layers and heads. Non-visual
  tokens and the original M-RoPE positions are kept.

## Baselines

- Energy: combined K and V squared norms, normalized per head over the visual
  tokens and averaged over heads and layers.
- End-Attention: eager attention from the vision-end token, averaged over query
  heads and layers.
- SnapKV-style: the last 64 image-prefix queries with average pooling of width 5
  and the observation window kept inside the budget, giving one mask for all heads.
  It is an adaptation to the image-only setting, not the original per-head SnapKV.

## Evaluation and statistics

- Exact match and ANLS after lowercasing and stripping, against the best reference
  (ANLS is zero when the normalized distance is 0.5 or more).
- Primary estimand: mean difference over all questions, with documents as the
  resampling unit. 10,000 percentile bootstrap resamples, 100,000 two-sided sign
  flips, seed 20261211 and Holm correction over 18 tests. The document-level means
  and a Holm correction over 36 tests are reported as secondary results.

`spectra.py` computes the spectral diagnostics of the retained tokens reported in
the paper.
