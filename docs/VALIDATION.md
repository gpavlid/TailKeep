# Validation

The package in this repository was checked on 10 December 2026 with Python 3.12 on
Apple Silicon.

- Installation with `pip install -e .` and `pip check`.
- Six unit tests on descriptors, metric boundaries, clustered statistics, Holm
  adjustment, manifests and the LaTeX table.
- SHA256 checks of the manifests and the aggregate results.
- Metal pivots, conditional Gram update, ridge and 512-dimensional Cholesky
  factorization against reference computations on synthetic data.
- Re-analysis of the saved outputs of the confirmatory run (100 documents, 583
  questions). All aggregate metrics and the 36 paired comparisons agree with the
  paper to within 1e-12.
- Inference on one page at 75% eviction, where 3024 visual tokens are reduced to
  756. The kept positions and the generated answer tokens are identical to the
  original run, and the compacted cache matches the dense masked cache with a
  largest logit difference of 2.3e-5.

The full 100-page evaluation was run with the original experiment scripts, from
which this package was assembled (see PROVENANCE.md).
