# Figures

`make figures` (with the `figures` extra installed) draws accuracy against the
retained visual K and V storage from the committed results, as
`generated/accuracy_cache.svg` and PDF. Storage is the size of the kept visual
Key and Value tensors, not the peak memory of inference.
