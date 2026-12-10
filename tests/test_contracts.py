"""Tests of descriptors, statistics and manifests. No downloads or inference."""
import json
import unittest
from pathlib import Path
import numpy as np
import torch
from tailkeep.features import features_from_cache
from tailkeep.metrics import metrics
from tailkeep.statistics import paired, holm


class Contracts(unittest.TestCase):
    def test_metric_boundary_and_best_reference(self):
        self.assertEqual(metrics(" ABC ", ["abc"]), {"em": 1, "anls": 1.})
        self.assertEqual(metrics("ab", ["ac"])["anls"], 0.)  # exactly .5 distance
        self.assertAlmostEqual(metrics("abc", ["xyz", "abd"])["anls"], 2 / 3)

    def test_descriptor_against_independent_float64_reference(self):
        g = torch.Generator().manual_seed(4107)
        cache = [(torch.zeros(1, 4, 23, 8), torch.randn(1, 4, 23, 8, generator=g)) for _ in range(3)]
        visual = torch.arange(2, 22)
        f, q, eligible, scale = features_from_cache(cache, visual, .10)
        vs = [v[0, :, visual].double() for k, v in cache]
        energies = torch.stack([v.square().sum(-1) for v in vs])
        expected_q = (energies / energies.mean(-1, keepdim=True)).mean((0, 1))
        gate = (expected_q >= torch.quantile(expected_q, .10)) & (expected_q > 0)
        last = vs[-1]
        y = torch.cat([last[h] / last[h].square().sum(-1).mean().sqrt() for h in range(4)], -1)
        w = expected_q.sqrt()[:, None] * gate[:, None] * y
        expected_scale = w[gate].square().sum(-1).mean()
        torch.testing.assert_close(q.double(), expected_q, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.equal(eligible, gate))
        torch.testing.assert_close(f.double(), w / expected_scale.sqrt(), atol=1e-6, rtol=1e-5)
        self.assertEqual(f.shape, (20, 32))

    def test_document_resampling_and_holm(self):
        counts = np.array([2., 4., 3.])
        draws = np.random.default_rng(7).integers(0, 3, size=(10000, 3))
        signs = np.array([[1. if mask & (1 << bit) else -1. for bit in range(3)] for mask in range(8)])
        for estimand in ("question_micro", "document_macro"):
            r = paired(counts * .25, counts, draws, signs, estimand)
            self.assertAlmostEqual(r["delta"], .25)
            self.assertAlmostEqual(r["ci95_low"], .25)
            self.assertAlmostEqual(r["ci95_high"], .25)
        reports = [{"p_raw": p} for p in [.04, .01, .03]]
        holm(reports, list(range(3)), "adjusted")
        np.testing.assert_allclose([r["adjusted"] for r in reports], [.06, .03, .06])

    def test_paper_manifest(self):
        spec = json.loads((Path(__file__).parents[1] / "results/confirmatory/cohort_ids.json").read_text())
        self.assertEqual(len(spec["documents"]), 100)
        self.assertEqual(sum(len(d["question_ids"]) for d in spec["documents"]), 583)
        self.assertFalse(spec["selection_uses_native_predictions"])
        self.assertTrue(all(d["visual_tokens"] > 1500 for d in spec["documents"]))


if __name__ == "__main__":
    unittest.main()
