# Provenance

The package was assembled from the scripts that produced the experiments of the
paper. Experiment 3 is the development ablation, Experiments 4 and 5 developed the
fast GPU selector, and Experiment 6 is the confirmatory evaluation.

| Module | Source |
|---|---|
| features.py | Experiment 4: descriptors, sketch and sequential greedy reference |
| metal.py | Experiment 5: Metal kernels |
| selection.py | Experiment 5: block selection and its checks |
| cache.py | Experiment 3: cache compaction, continuation and generation |
| metrics.py | Experiment 3: metrics |
| baselines.py | Experiment 6: attention and energy baselines |
| evaluation.py | Experiment 6: mask selection and evaluation |
| statistics.py | Experiment 6: paired statistics and Holm correction |
| spectra.py | Experiment 5: spectral diagnostics |
| ablations.py | Experiment 3: ablation selectors |
| report.py | analysis of saved outputs |

SHA256 of the original scripts:

```text
516bc35e48ab1a887fddd7aae942f741491c891d0fcc3934b60d633e057e85ac  experiment3
9d2ccf00d7f91c8b7b97778ffaab66964a06ed8f450c94f1bb0833666cf9f16b  experiment4
091b3a8a7c80e5ec0572ae0f802fee382247423f3ca6174fc34b3a0a190843b2  experiment5
451d90f963e8fb5f88d8e5145316a4f60d5a5808c62733f54d80b3cb112366ef  experiment6
```
