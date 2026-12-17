"""Regression checks for the compact synthetic examples and prediction coverage."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.artifact_validation.verify_registered_artifacts import check_predictions
from validation.synthetic.verify import HERE, main, verify


class SyntheticVerificationTests(unittest.TestCase):
    def test_examples(self):
        main()

    def test_changed_bound(self):
        record = json.loads((HERE / "certificates/synthetic_K2.json").read_text())
        record["upper_grid"] += 1
        with self.assertRaises(ValueError):
            verify(record)

    def test_coverage(self):
        rows = [dict(image_id="synthetic-1", method=m, K=k, selected_indices=[])
                for k in (10, 100) for m in ("dialdet", "local")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"

            def check(records):
                path.write_text("".join(json.dumps(r) + "\n" for r in records))
                return check_predictions(path, ["synthetic-1"], {"dialdet", "local"}, {10, 100})

            self.assertIn("synthetic-1", check(rows))
            with self.assertRaisesRegex(ValueError, "Missing"):
                check(rows[:-1])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                check(rows + [rows[0]])
