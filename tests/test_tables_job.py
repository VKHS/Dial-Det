"""Commands of the tables job: dense groups with fitted decoders, offline-optimum share of Table F2."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

class TablesJobTest(unittest.TestCase):
    def test_dense_groups_receive_the_fitted_decoder_models(self):
        from dialdet.cli import dense_groups_command
        models = {"iou_calibration": object(), "seq2seq_nms": object()}
        args = SimpleNamespace(run="registered/RUN.json", output="dense",
            sizes=[2,3,4,5,6,7,8], overlap=.3, iou=.5, decoder_models="models")
        with patch("dialdet.comparison.load_decoder_models", return_value=(models, {"record": True})), \
             patch("dialdet.diagnostics.dense_group_run", return_value={"ok": True}) as dense:
            self.assertEqual(dense_groups_command(args), {"ok": True})
            dense.assert_called_once_with(args.run,args.output,tuple(args.sizes),.3,.5,models)

    def test_offline_optimum_share_counts_every_audit_image(self):
        # Counts chosen so that the two denominators differ.
        from dialdet.tables import certificate_table
        rows=[]
        for i in range(100):
            solved=i<80
            cert={"status":"certified","gate_ratio":.001,"exact_requested":True,
                  "optimum_solved":solved}
            if solved:
                cert.update(returned_optimal=i<60, true_gap_ratio=0. if i<60 else .0001,
                            optimum_proof="integer_bounds")
            rows.append({"certificate":cert,"miss_bound":{"Q":1,"C":1,"bound":0,"nonvacuous":True}})
        value=certificate_table(rows)
        self.assertEqual(value["offline_exact_solved_share"],80.)
        self.assertEqual(value["exact_optimum"],75.)
        source=Path(__file__).resolve().parents[1]/"docs/figures/make_figures.py"
        self.assertIn('certificates["offline_exact_solved_share"]',source.read_text())

if __name__=="__main__":
    unittest.main()
