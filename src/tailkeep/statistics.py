"""Paired document-level bootstrap, sign-flip tests and Holm correction."""
import numpy as np

def paired(diffs, counts, draws, signs, estimand):
    if estimand == "question_micro":
        observed = float(diffs.sum() / counts.sum())
        boot = diffs[draws].sum(1) / counts[draws].sum(1)
        null = (signs @ diffs) / counts.sum()
    else:
        values = diffs / counts
        observed = float(values.mean())
        boot = values[draws].mean(1)
        null = (signs @ values) / len(values)
    low, high = np.quantile(boot, [.025, .975])
    p = (int(np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12)) + 1.) / (len(signs) + 1.)
    return {"delta": observed, "ci95_low": float(low), "ci95_high": float(high),
            "delta_points": 100 * observed, "ci95_low_points": 100 * float(low),
            "ci95_high_points": 100 * float(high), "p_raw": p}


def holm(reports, indices, field):
    previous = 0.
    for rank, index in enumerate(sorted(indices, key=lambda i: reports[i]["p_raw"])):
        previous = max(previous, min(1., (len(indices) - rank) * reports[index]["p_raw"]))
        reports[index][field] = previous


