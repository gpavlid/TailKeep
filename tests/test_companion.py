"""Tests of the result tables."""
import json
import tempfile
import unittest
from pathlib import Path
from tailkeep.reproduce import render_table


class Companion(unittest.TestCase):
    def test_latex_table_uses_all_three_budgets(self):
        rows = [{"condition": f"{method}_evict{eviction:g}", "em_all": .5, "anls_all": .75}
            for method in ("block_B16", "end_attention", "energy", "snapkv_style_image_w64_avg5")
            for eviction in (.5, .75, .85)]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "summary.json").write_text(json.dumps(rows))
            render_table(output)
            text = (output / "main_results.tex").read_text()
            self.assertIn("TailKeep B16 & 50.00 / 0.7500", text)
            self.assertEqual(text.count("50.00 / 0.7500"), 12)
            self.assertIn("85\\%", text)
            self.assertIn("\\end{tabular}", text)

    def test_public_manifest_has_no_image_locations(self):
        root = Path(__file__).parents[1]
        for stage in ("experiment3", "experiment5", "experiment6"):
            data = json.loads((root / "manifests" / stage / "cohort.json").read_text())
            self.assertTrue(all("image" not in d for d in data["documents"]))
            self.assertTrue(all(d["visual_tokens"] > 1500 for d in data["documents"]))
            self.assertTrue(all(len(d["pixel_sha256"]) == 64 for d in data["documents"]))
            if stage == "experiment6":
                for doc in data["documents"]:
                    grid = doc["grid"]
                    self.assertEqual(len(grid), 3)
                    self.assertTrue(all(isinstance(x, int) and x > 0 for x in grid))
                    self.assertEqual(grid[0] * grid[1] * grid[2], 4 * doc["visual_tokens"])
            else:
                self.assertIn("Not recorded", data["visual_grid_status"])
                self.assertTrue(all("grid" not in d for d in data["documents"]))


if __name__ == "__main__":
    unittest.main()
