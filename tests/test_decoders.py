from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from dialdet.baselines import dpp_kernel, dpp_map, nms
from dialdet.cli import main
from dialdet.comparison import (decoder_report, development_scorer, fit_decoder_models, load_decoder_models,
                                load_decoder_tuning, tune_decoders)
from dialdet.data import CandidateRecord, bbox_iou, load_manifest
from dialdet.decoders import (COMPARISON_DECODERS, DEFAULTS, EVIDENCE_DECODERS, LEARNED_DECODERS, _qubo_exact,
                              _qubo_local, appearance_qubo, asa_nms, asa_nms_star, asa_select, cp_cluster, decode,
                              decoder_grid, diou_nms, distance_penalty, dpp_map_star, dpp_star_kernel,
                              expand_methods, psd_projection, qubo_maximize, qubo_value, validate_config)
from dialdet.demo import analytic_evidence, create_synthetic_dataset
from dialdet.learned_decoders import IoUAwareCalibration, Seq2SeqNMS, greedy_labels, jaccard_variate


def record(boxes, scores, classes=None, features=None, gt=None, ignore=None):
    boxes = np.asarray(boxes, dtype=float)
    n = len(boxes)
    gt = np.empty((0, 4)) if gt is None else np.asarray(gt, dtype=float)
    return CandidateRecord(image_id="t", ids=np.arange(n), boxes=boxes,
                           classes=np.ones(n, int) if classes is None else np.asarray(classes),
                           scores=np.asarray(scores, dtype=float),
                           features=np.eye(n, 4) + .01 if features is None else np.asarray(features, dtype=float),
                           image_size=(200, 300), gt_boxes=gt, gt_classes=np.ones(len(gt), int),
                           gt_ids=np.arange(len(gt)),
                           gt_ignore=np.zeros(len(gt), bool) if ignore is None else np.asarray(ignore))


class GridTests(unittest.TestCase):
    def test_every_decoder_has_twenty_four_valid_configurations(self):
        for name in COMPARISON_DECODERS:
            grid = decoder_grid(name)
            self.assertEqual(len(grid), 24, name)
            self.assertEqual(len({json.dumps(validate_config(name, c), sort_keys=True) for c in grid}), 24, name)
            self.assertIn(validate_config(name), [validate_config(name, c) for c in grid], name)
            self.assertEqual(set(validate_config(name)), set(DEFAULTS[name]))

    def test_configuration_and_method_validation(self):
        with self.assertRaises(ValueError):
            validate_config("nms", {"sigma": .5})
        with self.assertRaises(ValueError):
            validate_config("cp_cluster", {"iou_threshold": 1.5})
        with self.assertRaises(ValueError):
            validate_config("dpp_map_star", {"scale": 0})
        self.assertEqual(expand_methods(["all"])[:2], ["dialdet", "greedy"])
        self.assertEqual(len(expand_methods(["decoders"])), 11)
        with self.assertRaises(ValueError):
            expand_methods(["unknown"])


class RuleDecoderTests(unittest.TestCase):
    def test_diou_keeps_overlapping_boxes_with_distant_centres(self):
        boxes = [[0, 0, 100, 40], [30, 0, 130, 40]]
        overlap = bbox_iou(np.asarray(boxes, float), np.asarray(boxes, float))[0, 1]
        self.assertGreater(overlap, .5)
        self.assertEqual(nms(record(boxes, [.9, .8]), 10, .5), [0])
        self.assertEqual(diou_nms(record(boxes, [.9, .8]), 10, .5, 1.), [0, 1])
        penalty = distance_penalty(np.asarray(boxes, float))[0, 1]
        self.assertAlmostEqual(penalty, 30 ** 2 / (130 ** 2 + 40 ** 2))

    def test_diou_reduces_to_greedy_nms_when_the_distance_term_vanishes(self):
        rng = np.random.default_rng(3)
        corners = rng.uniform(0, 200, (40, 2))
        boxes = np.concatenate([corners, corners + rng.uniform(20, 60, (40, 2))], 1)
        candidate = record(boxes, rng.uniform(.05, .95, 40))
        self.assertEqual(diou_nms(candidate, 25, .5, 60.), nms(candidate, 25, .5))

    def test_cp_cluster_messages_on_two_boxes(self):
        boxes = np.asarray([[0, 0, 100, 100], [0, 0, 100, 90]], float)
        candidate = record(boxes, [.9, .6])
        selected, scores = cp_cluster(candidate, 10, .5, .8)
        strong = .9 + .5 * (1 - .9) * .6
        weak = .6 - .6 * .9
        strong, weak = strong + .5 * (1 - strong) * weak, weak - weak * .9
        np.testing.assert_allclose(scores, [strong, weak])
        self.assertEqual(selected, [0, 1])
        self.assertEqual(cp_cluster(candidate, 1)[0], [0])

    def test_cp_cluster_leaves_separate_boxes_unchanged(self):
        candidate = record([[0, 0, 10, 10], [50, 50, 60, 60]], [.7, .4])
        np.testing.assert_allclose(cp_cluster(candidate, 5)[1], [.7, .4])

    def test_asa_nms_follows_the_corner_distance_rule(self):
        boxes = [[0, 0, 100, 100], [2, 2, 102, 101], [400, 0, 500, 100]]
        self.assertEqual(asa_nms(record(boxes, [.9, .8, .5]), 10), [0, 2])
        similarity = np.exp(-(np.hypot(2, 2) + np.hypot(2, 1)) / (.1 * np.hypot(100, 100)))
        threshold = 1 - np.exp(-.1 * .9)
        self.assertGreaterEqual(.8 * similarity, threshold)
        self.assertEqual(asa_select([.9, .8], np.array([[1, .05], [.05, 1]]), np.ones(2), np.arange(2), 5, .1),
                         [0, 1])

    def test_asa_star_uses_identity_affinity_and_quality(self):
        r = np.array([[1., .9, 0.], [.9, 1., 0.], [0., 0., 1.]])
        self.assertEqual(asa_nms_star([.6, .9, .5], r, np.ones(3), np.arange(3), 5), [1, 2])
        self.assertEqual(asa_nms_star([.6, .9, .5], np.eye(3), np.ones(3), np.arange(3), 5), [1, 0, 2])

    def test_qubo_exact_matches_enumeration_and_local_search_is_locally_optimal(self):
        rng = np.random.default_rng(5)
        for size in (1, 4, 9):
            unary = rng.uniform(0, 1, size)
            penalty = rng.uniform(0, 1, (size, size)) * (rng.random((size, size)) < .6)
            penalty = np.triu(penalty, 1)
            penalty = penalty + penalty.T
            best = max(range(2 ** size), key=lambda s: qubo_value([(s >> i) & 1 for i in range(size)], unary, penalty))
            expected = qubo_value([(best >> i) & 1 for i in range(size)], unary, penalty)
            self.assertAlmostEqual(qubo_value(_qubo_exact(unary, penalty), unary, penalty), expected)
            self.assertAlmostEqual(qubo_value(qubo_maximize(unary, penalty), unary, penalty), expected)
        unary = rng.uniform(0, 1, 30)
        penalty = np.triu(rng.uniform(0, 1.5, (30, 30)), 1)
        penalty = penalty + penalty.T
        chosen = _qubo_local(unary, penalty)
        value = qubo_value(chosen, unary, penalty)
        for i in range(30):
            flipped = chosen.copy()
            flipped[i] = not flipped[i]
            self.assertLessEqual(qubo_value(flipped, unary, penalty), value + 1e-9)

    def test_appearance_gate_separates_duplicates_from_occlusions(self):
        boxes = [[0, 0, 60, 120], [3, 2, 62, 121], [30, 0, 90, 120]]
        features = [[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]]
        self.assertEqual(appearance_qubo(record(boxes, [.9, .85, .8], features=features), 10), [0, 2])
        same = [[1, 0, 0, 0]] * 3
        self.assertNotIn(1, appearance_qubo(record(boxes, [.9, .85, .8], features=same), 10))

    def test_fast_dpp_equals_the_reference_greedy_map(self):
        rng = np.random.default_rng(11)
        for size, budget in ((6, 6), (12, 5), (20, 20)):
            q = rng.uniform(.05, .99, size)
            r = rng.uniform(0, 1, (size, size)) ** 3
            r = (r + r.T) / 2
            np.fill_diagonal(r, 1)
            for scale, ridge in ((10., 1e-3), (300., 1e-2)):
                np.testing.assert_allclose(dpp_star_kernel(q, psd_projection(r), scale, ridge),
                                           dpp_kernel(q, r, scale=scale, ridge=ridge), atol=1e-10)
                self.assertEqual(dpp_map_star(q, r, budget, np.arange(size), scale, ridge),
                                 dpp_map(q, r, budget, np.arange(size), scale=scale, ridge=ridge))


class LearnedDecoderTests(unittest.TestCase):
    def test_greedy_labels_follow_score_order_and_ignore_regions(self):
        candidate = record([[0, 0, 10, 10], [0, 0, 10, 11], [50, 50, 60, 60]], [.9, .8, .7],
                           gt=[[0, 0, 10, 10], [50, 50, 60, 60]], ignore=[False, True])
        labels, weights = greedy_labels(candidate)
        np.testing.assert_array_equal(labels, [1, 0, 0])
        np.testing.assert_array_equal(weights, [1, 1, 0])
        np.testing.assert_allclose(jaccard_variate(candidate), [1, 1 - 100 / 110, 1])

    def test_calibration_gradient_and_duplicate_discount(self):
        rng = np.random.default_rng(2)
        s, j = np.exp(rng.normal(size=50)), np.exp(rng.normal(size=50))
        labels, weights = (rng.random(50) > .5).astype(float), np.ones(50)
        theta = rng.normal(0, .3, 9)
        _, gradient = IoUAwareCalibration._objective(theta, s, j, labels, weights)
        numeric = [(IoUAwareCalibration._objective(theta + e, s, j, labels, weights)[0]
                    - IoUAwareCalibration._objective(theta - e, s, j, labels, weights)[0]) / 2e-6
                   for e in np.eye(9) * 1e-6]
        np.testing.assert_allclose(gradient, numeric, atol=1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            train = load_manifest(create_synthetic_dataset(tmp), "train")
            model = IoUAwareCalibration.fit(train)
            calibrated = model.transform(train[0])
            self.assertGreater(calibrated[0], calibrated[1])
            path = model.save(Path(tmp) / "c.json")
            np.testing.assert_allclose(IoUAwareCalibration.load(path).transform(train[0]), calibrated)

    def test_seq2seq_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        network = Seq2SeqNMS(feature_dim=3, model_dim=8, heads=2, layers=2, hidden_dim=6, dropout=0., seed=3)
        tokens, overlap = rng.normal(size=(5, 12)), rng.random((5, 5))
        overlap = (overlap + overlap.T) / 2
        labels, weights = np.array([1., 0, 1, 0, 0]), np.array([1., 1, 0, 1, 1])
        logits, cache = network.forward(tokens, overlap)
        gradients = network.backward(cache, network.loss(logits, labels, weights)[1])
        for name in ("input_weight", "0.query_weight", "0.overlap_scale", "1.norm1_gain", "1.hidden_weight",
                     "score_weight", "score_bias"):
            flat = network.params[name].reshape(-1)
            for index in range(min(3, flat.size)):
                original = flat[index]
                values = []
                for delta in (1e-6, -1e-6):
                    flat[index] = original + delta
                    values.append(network.loss(network.forward(tokens, overlap)[0], labels, weights)[0])
                flat[index] = original
                self.assertAlmostEqual((values[0] - values[1]) / 2e-6, gradients[name].reshape(-1)[index], places=6)

    def test_seq2seq_learns_one_box_per_object_and_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = create_synthetic_dataset(tmp)
            network = Seq2SeqNMS(feature_dim=16, seed=1).fit(load_manifest(manifest, "train"), 12, 3e-3)
            audit = load_manifest(manifest, "audit")[0]
            scores = network.score(audit)
            self.assertTrue(np.all(scores[[0, 2, 4]] > scores[[1, 3, 5]]))
            path = network.save(Path(tmp) / "s.npz")
            np.testing.assert_allclose(Seq2SeqNMS.load(path).score(audit), scores)
            self.assertLess(network.history[-1]["mean_loss"], network.history[0]["mean_loss"])


class WorkflowTests(unittest.TestCase):
    def test_every_decoder_decodes_tunes_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = create_synthetic_dataset(Path(tmp) / "data")
            fitted = fit_decoder_models(manifest, Path(tmp) / "models", epochs=2, learning_rate=3e-3, log=lambda m: None)
            self.assertEqual(set(fitted["decoders"]), set(LEARNED_DECODERS))
            models, _ = load_decoder_models(Path(tmp) / "models")
            development = load_manifest(manifest, "dev")
            evidence = lambda item: dict(zip(("q", "r"), analytic_evidence(item)))
            for name in COMPARISON_DECODERS:
                for budget in (0, 2, 50):
                    selected, own = decode(name, development[0], budget, None, evidence(development[0]), models)
                    self.assertLessEqual(len(selected), budget)
                    self.assertEqual(len(selected), len(set(selected)))
                    if own is not None:
                        self.assertEqual(own.shape, (7,))
            scorer, metric = development_scorer(development, 100, tmp, allow_matching_proxy=True)
            tuned = tune_decoders(development, list(COMPARISON_DECODERS), 100, scorer, evidence, models,
                                  log=lambda m: None)
            self.assertEqual(metric, "mean_maximum_matches_PROXY")
            for name, entry in tuned.items():
                self.assertEqual(len(entry["grid"]), 24)
                self.assertEqual(entry["best"], validate_config(name, entry["best"]))
            with self.assertRaises(ValueError):
                decode("local", development[0], 3)
            with self.assertRaises(ValueError):
                decode("seq2seq_nms", development[0], 3)

    def test_command_line_fit_tune_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = create_synthetic_dataset(Path(tmp) / "data")
            self.assertEqual(main(["fit-decoders", "--manifest", manifest, "--output", f"{tmp}/models",
                                   "--epochs", "1"]), 0)
            native = [name for name in COMPARISON_DECODERS if name not in EVIDENCE_DECODERS]
            self.assertEqual(main(["tune-decoders", "--manifest", manifest, "--output", f"{tmp}/tuning",
                                   "--decoder-models", f"{tmp}/models", "--allow-matching-proxy",
                                   "--decoders", *native]), 0)
            configurations, document = load_decoder_tuning(f"{tmp}/tuning/DECODER_TUNING.json")
            self.assertEqual(set(configurations), set(native))
            self.assertEqual(set(document["configurations_per_decoder"].values()), {24})
            self.assertNotEqual(main(["tune-decoders", "--manifest", manifest, "--output", f"{tmp}/bad",
                                      "--decoders", "local", "--allow-matching-proxy"]), 0)
            evaluations = []
            for seed, shift in ((1, 0.), (2, .01)):
                path = Path(tmp) / f"seed{seed}" / "EVALUATION.json"
                path.parent.mkdir()
                results = {f"{method}_K{budget}": {"pooled_shortfall": .1 - shift, "mean_image_waste": .05,
                                                   "official_coco": {"metrics": {"AP": .4 + shift, "AP50": .6}}}
                           for method in ("dialdet", "nms", "soft_nms") for budget in (10, 100)}
                path.write_text(json.dumps({"results": results}))
                evaluations.append(str(path))
            tests = []
            for method in ("nms", "soft_nms"):
                path = Path(tmp) / f"{method}_stats.json"
                path.write_text(json.dumps({"method_a": "dialdet", "method_b": method, "budget": 100, "metric": "AP",
                                            "estimate": .01, "bootstrap_standard_error": .004,
                                            "normal_95_interval": [.002, .018], "n_seeds": 2}))
                tests.append(str(path))
            self.assertEqual(main(["decoder-report", "--output", f"{tmp}/report", "--evaluations", *evaluations,
                                   "--statistics", *tests]), 0)
            report = json.loads(Path(tmp, "report", "COMPARISON.json").read_text())
            self.assertEqual(len(report["rows"]), 6)
            self.assertTrue(all(test["survives_holm"] for test in report["paired_tests"]))
            self.assertIn("Soft-NMS", Path(tmp, "report", "COMPARISON.md").read_text())


def evidence_module(train_ids, dev_ids):
    module = types.ModuleType("dialdet.training")

    def load_evidence_checkpoint(path, device="cpu"):
        return None, {"model_config": {"hidden_dim": 160, "overlap_threshold": .25}, "temperature": 1., "p": 2.,
                      "quality_mode": "iou50", "train_image_ids": train_ids, "dev_image_ids": dev_ids}

    def predict_record(record, model, temperature=1., p=2., quality_mode="iou50", device="cpu", timings=None, precision="fp32"):
        q, r = analytic_evidence(record)
        n = len(q)
        return {"q": q, "r": r, "d": (r ** p).sum(axis=0), "quality_probs": np.tile(q[:, None], (1, 10)),
                "support": r > 0, "overlap": r > 0, "rescue": np.zeros((n, n), bool)}

    module.load_evidence_checkpoint, module.predict_record = load_evidence_checkpoint, predict_record
    return module


class InferenceWorkflowTests(unittest.TestCase):
    def test_all_methods_infer_and_evaluate_on_both_tracks(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = create_synthetic_dataset(Path(tmp) / "data")
            train = [item.image_id for item in load_manifest(manifest, "train")]
            dev = [item.image_id for item in load_manifest(manifest, "dev")]
            checkpoint = Path(tmp) / "evidence.pt"
            checkpoint.write_bytes(b"evidence")
            with mock.patch.dict(sys.modules, {"dialdet.training": evidence_module(train, dev)}), \
                    mock.patch("dialdet.cli._device_check"):
                self.assertEqual(main(["fit-decoders", "--manifest", manifest, "--output", f"{tmp}/models",
                                       "--epochs", "1"]), 0)
                self.assertEqual(main(["tune-decoders", "--manifest", manifest, "--output", f"{tmp}/tuning",
                                       "--checkpoint", str(checkpoint), "--decoder-models", f"{tmp}/models",
                                       "--allow-matching-proxy"]), 0)
                self.assertEqual(main(["infer", "--manifest", manifest, "--output", f"{tmp}/inference",
                                       "--checkpoint", str(checkpoint), "--decoders", "all",
                                       "--decoder-models", f"{tmp}/models",
                                       "--decoder-tuning", f"{tmp}/tuning/DECODER_TUNING.json",
                                       "--budgets", "2", "5"]), 0)
                for track in ("membership", "complete"):
                    self.assertEqual(main(["evaluate", "--manifest", manifest, "--output", f"{tmp}/{track}",
                                           "--predictions", f"{tmp}/inference", "--track", track]), 0)
            summary = json.loads(Path(tmp, "inference", "INFERENCE.json").read_text())
            self.assertEqual(len(summary["methods"]), 13)
            self.assertEqual(set(summary["decoder_configuration_sources"].values()), {"development_tuned"})
            rows = [json.loads(line) for line in Path(tmp, "inference", "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 13 * 2 * len(load_manifest(manifest, "audit")))
            for row in rows:
                self.assertLessEqual(len(row["selected_indices"]), row["K"])
                if "own_scores" in row:
                    self.assertEqual(len(row["own_scores"]), len(row["selected_indices"]))
            self.assertTrue(any(row["method"] == "soft_nms" and "own_scores" in row for row in rows))
            policy = json.loads(Path(tmp, "inference", "policies", "cp_cluster_K5.json").read_text())
            self.assertEqual(policy["definition"]["control"]["configuration_source"], "development_tuned")
            for track in ("membership", "complete"):
                evaluation = json.loads(Path(tmp, track, "EVALUATION.json").read_text())
                self.assertEqual(evaluation["track"], track)
                self.assertEqual(len(evaluation["results"]), 26)


if __name__ == "__main__":
    unittest.main()
