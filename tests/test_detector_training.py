import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from dialdet.detector_training import (detector_config, epoch_order, flip_draw, learning_rate, load_training_config,
                                       training_items, training_targets)
from dialdet.exporter import _listed


class TrainingConfigurationTest(unittest.TestCase):
    def test_default_configuration(self):
        settings = load_training_config()
        self.assertEqual(settings["num_classes"], 2)
        self.assertEqual(sorted(settings["detectors"]), ["8k", "deployed", "fold_0", "fold_1", "fold_2", "fold_3"])
        config = detector_config(settings, "population")
        self.assertEqual((config["min_size"], config["max_size"], config["anchor_aspect_ratios"]), (800, 1333, [.5, 1., 2.]))
        self.assertEqual(config["anchor_sizes"], [[32], [64], [128], [256], [512]])

    def test_rejections(self):
        settings = load_training_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({**settings, "lr_steps": [27, 24]}))
            with self.assertRaises(ValueError):
                load_training_config(path)
            path.write_text(json.dumps({key: value for key, value in settings.items() if key != "epochs"}))
            with self.assertRaises(ValueError):
                load_training_config(path)

    def test_learning_rate_schedule(self):
        settings = load_training_config()
        self.assertAlmostEqual(learning_rate(0, 0, settings, 8), .01 * .001)
        self.assertAlmostEqual(learning_rate(400, 0, settings, 8), .01 * (.001 * .5 + .5))
        self.assertAlmostEqual(learning_rate(800, 0, settings, 8), .01)
        self.assertAlmostEqual(learning_rate(10 ** 6, 24, settings, 8), .001)
        self.assertAlmostEqual(learning_rate(10 ** 6, 27, settings, 16), .0002)


class TrainingDataTest(unittest.TestCase):
    def test_items_targets_and_draws(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation_train.odgt"
            rows = [{"ID": name, "gtboxes": [{"tag": "person", "fbox": [2, 3, 4, 10], "extra": {}},
                                             {"tag": "person", "fbox": [20, 3, 4, 10], "extra": {"ignore": 1}},
                                             {"tag": "mask", "fbox": [30, 0, 5, 5], "extra": {}}]}
                    for name in ("c", "a", "b")]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            items, split = training_items(path, ["crowdhuman:train:c", "crowdhuman:train:a"])
            self.assertEqual(([item.image_id for item in items], split), (["crowdhuman:train:a", "crowdhuman:train:c"], "train"))
            with self.assertRaises(ValueError):
                training_items(path, ["crowdhuman:train:z"])
            boxes, labels = training_targets(items[0].ground_truth)
            self.assertEqual(boxes.tolist(), [[2, 3, 6, 13], [20, 3, 24, 13], [30, 0, 35, 5]])
            self.assertEqual(labels.tolist(), [1, -1, -1])
            flipped, _ = training_targets(items[0].ground_truth, 40, True)
            self.assertEqual(flipped[0].tolist(), [34, 3, 38, 13])
        draws = [flip_draw(20261022, 3, index, .5) for index in range(200)]
        self.assertEqual(draws, [flip_draw(20261022, 3, index, .5) for index in range(200)])
        self.assertTrue(60 < sum(draws) < 140)
        order = epoch_order(10, 20261022, 2)
        self.assertEqual(sorted(order.tolist()), list(range(10)))
        self.assertEqual(order.tolist(), epoch_order(10, 20261022, 2).tolist())
        self.assertNotEqual(order.tolist(), epoch_order(10, 20261022, 3).tolist())

    def test_exporter_lists_keep_annotation_order(self):
        items = [{"id": 1}, {"id": 5}, {"id": 9}]
        self.assertEqual(_listed(items, ["9", "1"], lambda item: str(item["id"])), [{"id": 1}, {"id": 9}])
        self.assertIs(_listed(items, None, str), items)
        with self.assertRaises(ValueError):
            _listed(items, ["4"], lambda item: str(item["id"]))


if __name__ == "__main__":
    unittest.main()
