import json
import math
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from dialdet.candidate_export import (COCO_CATEGORY_IDS, anchor_grid, consistency, cxcywh_to_xyxy, dataset_items,
                                      distances_to_xyxy, export_candidates, ground_truth_arrays, letterbox_geometry,
                                      letterbox_to_original, read_image_list, roi_sample_mean, select_candidates)
from dialdet.data import CandidateRecord, load_manifest
from dialdet.detector_adapters import Adapter, class_rule
from dialdet.native import load_detectors, native_report, native_select

ROOT = Path(__file__).resolve().parents[1]


def bilinear(feature, y, x):
    channels, height, width = feature.shape
    if y < -1. or y > height or x < -1. or x > width:
        return np.zeros(channels)
    y, x = max(y, 0.), max(x, 0.)
    yl, xl = int(y), int(x)
    if yl >= height - 1:
        yh = yl = height - 1
        y = float(yl)
    else:
        yh = yl + 1
    if xl >= width - 1:
        xh = xl = width - 1
        x = float(xl)
    else:
        xh = xl + 1
    ly, lx = y - yl, x - xl
    hy, hx = 1 - ly, 1 - lx
    return (hy * hx * feature[:, yl, xl] + hy * lx * feature[:, yl, xh] + ly * hx * feature[:, yh, xl]
            + ly * lx * feature[:, yh, xh])


def roi_reference(feature, box, scale, pooled=7, ratio=2, aligned=False):
    offset = .5 if aligned else 0.
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64) * scale - offset
    width, height = x2 - x1, y2 - y1
    if not aligned:
        width, height = max(width, 1.), max(height, 1.)
    bin_h, bin_w = height / pooled, width / pooled
    total = np.zeros(feature.shape[0])
    for ph in range(pooled):
        for pw in range(pooled):
            for iy in range(ratio):
                y = y1 + ph * bin_h + (iy + .5) * bin_h / ratio
                for ix in range(ratio):
                    x = x1 + pw * bin_w + (ix + .5) * bin_w / ratio
                    total += bilinear(feature, y, x)
    return total / (pooled * pooled * ratio * ratio)


def write_coco(folder, sizes):
    from PIL import Image
    images, annotations = [], []
    for number, (image_id, (height, width)) in enumerate(sizes.items()):
        name = f"{image_id:012d}.png"
        Image.fromarray(np.full((height, width, 3), 40 + number, dtype=np.uint8)).save(folder / name)
        images.append({"id": image_id, "file_name": name, "height": height, "width": width})
        annotations.append({"id": 10 * image_id + 1, "image_id": image_id, "bbox": [1, 1, 9, 9],
                            "category_id": 1, "iscrowd": 0, "area": 81})
        annotations.append({"id": 10 * image_id + 2, "image_id": image_id, "bbox": [20, 5, 10, 10],
                            "category_id": 3, "iscrowd": 0, "area": 100})
    path = folder / "instances.json"
    path.write_text(json.dumps({"images": images, "annotations": annotations,
                                "categories": [{"id": c, "name": str(c)} for c in COCO_CATEGORY_IDS]}))
    return path


class FakeDetector(Adapter):
    framework = "fake"
    exporter = "fake_pre_nms"

    def __init__(self, extra=False, cap=4, strict=True):
        self.name, self.num_classes, self.person_label, self.feature_dimension = "fake", 80, 0, 3
        self.provenance, self.extra, self.cap, self.strict = {"checkpoint_sha256": "0" * 64}, extra, cap, strict

    def rule(self):
        return {"score_floor": .05, "expansion": "multilabel", "max_candidates": self.cap, "native_topk": None,
                "topk_scope": "pairs"}

    def native(self):
        return {"type": "nms", "iou": .5, "class_aware": True, "max_detections": 3}

    def description(self):
        return {"head": "fake", "preprocessing": {"rule": "identity"}, "feature": "source index and box corner"}

    def __call__(self, path, rgb):
        boxes = np.array([[1, 1, 10, 10], [2, 2, 11, 11], [20, 5, 30, 15], [5, 20, 15, 30], [0, 0, .001, 5]], float)
        scores = np.zeros((5, 80), dtype=np.float32)
        scores[0, 0], scores[1, 0], scores[2, 2], scores[3, 0], scores[3, 1], scores[4, 0] = .9, .8, .7, .3, .25, .6
        features = np.stack([np.arange(5), boxes[:, 0], boxes[:, 1]], axis=1)
        own_boxes, own_scores, own_classes = boxes[[0, 2, 3]], [.9, .7, .3], [1, 3, 1]
        if self.extra:
            own_boxes, own_scores, own_classes = np.vstack([own_boxes, [[40, 40, 50, 50]]]), own_scores + [.95], own_classes + [1]
        return {"scores": scores, "boxes": boxes, "features": features,
                "own": self.own(own_boxes, own_scores, own_classes, mapped=True), "own_strict": self.strict,
                "preprocessing": {"size": list(rgb.shape)}}


class CandidateSelectionTest(unittest.TestCase):
    def test_floor_cap_order_and_ids(self):
        scores = np.array([[.9, .2], [.5, .5], [.05, .6]])
        boxes = np.array([[0, 0, 4, 4], [1, 1, 5, 5], [2, 2, 6, 6]], float)
        chosen = select_candidates(scores, boxes, np.eye(3), score_floor=.2, max_candidates=3)
        self.assertEqual(chosen["ids"].tolist(), [0, 5, 2])
        self.assertEqual(chosen["eligible"], 4)
        self.assertEqual(chosen["features"].tolist(), [[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        mapped = select_candidates(scores, boxes, np.eye(3), score_floor=.2, class_map=[7, 9])
        self.assertEqual(mapped["classes"].tolist(), [7, 9, 7, 9])

    def test_argmax_topk_scopes(self):
        scores = np.array([[.9, .85, .1], [.2, .3, .95], [.4, .1, .1], [.88, .87, .86]])
        boxes = np.tile([0., 0, 5, 5], (4, 1))
        argmax = select_candidates(scores, boxes, np.ones((4, 1)), expansion="argmax")
        self.assertEqual(argmax["ids"].tolist(), [5, 0, 9, 6])
        pairs = select_candidates(scores, boxes, np.ones((4, 1)), native_topk=3)
        self.assertEqual(pairs["ids"].tolist(), [5, 0, 9])
        two = select_candidates(scores, boxes, np.ones((4, 1)), native_topk=2, topk_scope="sources_then_pairs")
        self.assertEqual(two["ids"].tolist(), [5, 0])
        leaders = select_candidates(scores, boxes, np.ones((4, 1)), native_topk=4, topk_scope="sources_then_pairs")
        self.assertEqual(sorted(leaders["sources"].tolist()), [0, 1, 3, 3])

    def test_float32_floor_and_filters(self):
        scores = np.array([[np.float32(.05), .3], [.4, .2]], dtype=np.float32)
        boxes = np.array([[0, 0, 4, 4], [0, 0, .001, 4]], float)
        chosen = select_candidates(scores, boxes, np.ones((2, 2)), score_floor=.05)
        self.assertEqual(chosen["ids"].tolist(), [1])
        person = select_candidates(np.array([[.9, .8]]), boxes[:1], np.ones((1, 1)), allowed_classes=[1])
        self.assertEqual(person["ids"].tolist(), [1])
        specific = select_candidates(np.array([[.9, .8]]), np.array([[[0, 0, 2, 2], [1, 1, 3, 3]]], float),
                                     np.ones((1, 1)))
        self.assertEqual(specific["boxes"].tolist(), [[0, 0, 2, 2], [1, 1, 3, 3]])

    def test_feature_callable_sees_unique_sources(self):
        seen = []

        def features(sources):
            seen.append(sources.tolist())
            return np.stack([sources, sources], axis=1)

        chosen = select_candidates(np.array([[.9, .8], [.1, .7]]), np.tile([0., 0, 3, 3], (2, 1)), features)
        self.assertEqual(seen, [[0, 1]])
        self.assertEqual(chosen["features"][:, 0].tolist(), [0, 0, 1, 1][:len(chosen["ids"])])
        self.assertEqual(chosen["features"][:, 0].tolist(), chosen["sources"].tolist())

    def test_rejections(self):
        with self.assertRaises(ValueError):
            select_candidates(np.array([[1.2]]), np.zeros((1, 4)), np.ones((1, 1)))
        with self.assertRaises(ValueError):
            select_candidates(np.array([[.5]]), np.zeros((1, 4)), np.ones((1, 1)), max_candidates=501)


class GeometryTest(unittest.TestCase):
    def test_letterbox_shapes(self):
        landscape = letterbox_geometry(480, 640)
        self.assertEqual((landscape["resized"], landscape["shape"]), ((480, 640), (512, 672)))
        self.assertEqual((landscape["top"], landscape["bottom"], landscape["left"], landscape["right"]), (16, 16, 16, 16))
        portrait = letterbox_geometry(500, 375)
        self.assertEqual((portrait["resized"], portrait["shape"]), ((640, 480), (672, 512)))
        odd = letterbox_geometry(427, 640)
        self.assertEqual((odd["shape"], odd["top"], odd["bottom"]), ((448, 672), 10, 11))
        square = letterbox_geometry(300, 300)
        self.assertEqual((square["resized"], square["shape"]), ((640, 640), (672, 672)))
        for geometry in (landscape, portrait, odd, square):
            self.assertEqual(geometry["resized"][0] + geometry["top"] + geometry["bottom"], geometry["shape"][0])
            self.assertEqual(geometry["resized"][1] + geometry["left"] + geometry["right"], geometry["shape"][1])

    def test_letterbox_inverse(self):
        geometry = letterbox_geometry(500, 375)
        box = np.array([[16 + 1.28 * 10, 16 + 1.28 * 20, 16 + 1.28 * 100, 16 + 1.28 * 200]])
        np.testing.assert_allclose(letterbox_to_original(box, geometry), [[10, 20, 100, 200]], atol=1e-9)
        clipped = letterbox_to_original(np.array([[0., 0, 900, 900]]), geometry)
        self.assertEqual(clipped.tolist(), [[0., 0., 375., 500.]])

    def test_anchors_and_distances(self):
        anchors, steps, levels = anchor_grid([(2, 3), (1, 2)], [8, 16])
        self.assertEqual(anchors[:4].tolist(), [[.5, .5], [1.5, .5], [2.5, .5], [.5, 1.5]])
        self.assertEqual(steps.tolist(), [8] * 6 + [16] * 2)
        self.assertEqual(levels.tolist(), [0] * 6 + [1] * 2)
        boxes = distances_to_xyxy(np.array([[.5, .5, 1, 2]]), anchors[:1], steps[:1])
        self.assertEqual(boxes.tolist(), [[0., 0., 12., 20.]])
        np.testing.assert_allclose(cxcywh_to_xyxy(np.array([[.5, .5, .2, .4]])), [[.4, .3, .6, .7]])

    def test_roi_mean_matches_the_bilinear_reference(self):
        rng = np.random.default_rng(3)
        feature = rng.normal(size=(4, 7, 9))
        boxes = [[3, 5, 40, 30], [-20, -10, 15, 12], [60, 40, 90, 70], [10, 10, 10.5, 10.4], [0, 0, 72, 56]]
        for aligned in (False, True):
            ours = roi_sample_mean(feature, boxes, 1 / 8, aligned=aligned)
            expected = np.stack([roi_reference(feature, box, 1 / 8, aligned=aligned) for box in boxes])
            np.testing.assert_allclose(ours, expected, atol=1e-12)


class DatasetTest(unittest.TestCase):
    def test_coco_items_follow_exporter_order_and_lists(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            annotations = write_coco(folder, {139: (40, 50), 5: (40, 50), 77: (40, 50)})
            items, description = dataset_items("coco", folder, annotations)
            self.assertEqual([item["image_id"] for item in items], ["5", "77", "139"])
            self.assertEqual(items[0]["record_path"], "records/000000000005.npz")
            listed, _ = dataset_items("coco", folder, annotations, image_ids=["139", "5"])
            self.assertEqual([item["image_id"] for item in listed], ["5", "139"])
            with self.assertRaises(ValueError):
                dataset_items("coco", folder, annotations, image_ids=["6"])
            self.assertEqual(description["num_classes"], 91)
            (folder / "list.txt").write_text("139\n5\n")
            self.assertEqual(read_image_list(folder / "list.txt"), ["139", "5"])

    def test_crowdhuman_items_and_ground_truth(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            lines = []
            for name in ("b", "a", "c"):
                Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(folder / f"{name}.jpg")
                lines.append(json.dumps({"ID": name, "gtboxes": [
                    {"tag": "person", "fbox": [1, 2, 5, 9], "extra": {}},
                    {"tag": "mask", "fbox": [10, 2, 5, 5], "extra": {"ignore": 1}}]}))
            path = folder / "annotation_train.odgt"
            path.write_text("\n".join(lines) + "\n")
            items, description = dataset_items("crowdhuman", folder, path, image_ids=["crowdhuman:train:c",
                                                                                    "crowdhuman:train:a"])
            self.assertEqual([item["image_id"] for item in items], ["crowdhuman:train:a", "crowdhuman:train:c"])
            self.assertEqual([item["record_path"] for item in items], ["records/00000000.npz", "records/00000001.npz"])
            self.assertEqual(description["document"]["dataset_split"], "train")
            boxes, classes, ids, ignore = ground_truth_arrays(items[0]["ground_truth"])
            self.assertEqual(boxes.tolist(), [[1, 2, 6, 11], [10, 2, 15, 7]])
            self.assertEqual(ignore.tolist(), [False, True])


class ExportTest(unittest.TestCase):
    def test_export_writes_contract_records_and_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            annotations = write_coco(folder, {3: (40, 50), 1: (40, 50)})
            result = export_candidates("coco", folder, annotations, folder / "export", FakeDetector())
            self.assertEqual(result["consistency"]["own_detections"], result["consistency"]["own_detections_in_export"])
            self.assertEqual(result["consistency"]["images_where_native_reproduces_own"], 2)
            records = load_manifest(folder / "export" / "manifest.json")
            self.assertEqual([record.image_id for record in records], ["1", "3"])
            record = records[0]
            self.assertEqual(record.ids.tolist(), [0, 80, 162, 240])
            self.assertEqual(record.classes.tolist(), [1, 1, 3, 1])
            self.assertEqual(record.features[:, 0].tolist(), [0, 1, 2, 3])
            self.assertEqual(record.metadata["export_contract"]["native_decoder"]["iou"], .5)
            self.assertEqual(record.metadata["eligible_candidates"], 5)
            self.assertEqual(native_select(record, 10), [0, 2, 3])
            document = json.loads((folder / "export" / "manifest.json").read_text())
            self.assertEqual(document["protocol"], "public_checkpoint_exports")
            self.assertTrue((folder / "export" / "EXPORT_CHECK.json").is_file())
            with self.assertRaises(FileExistsError):
                export_candidates("coco", folder, annotations, folder / "export", FakeDetector())
            with self.assertRaises(ValueError):
                export_candidates("coco", folder, annotations, folder / "other", FakeDetector(extra=True))
            recorded = export_candidates("coco", folder, annotations, folder / "recorded",
                                         FakeDetector(extra=True, strict=False))
            self.assertEqual(recorded["consistency"]["own_detections"] - recorded["consistency"]["own_detections_in_export"], 2)

    def test_consistency_respects_the_cap_boundary(self):
        record = CandidateRecord(image_id="x", image_size=(50, 50), ids=[0, 1], boxes=[[0, 0, 5, 5], [10, 10, 20, 20]],
                                 classes=[1, 1], scores=[.9, .5], features=np.ones((2, 1)),
                                 metadata={"eligible_candidates": 5, "native_score_floor": .05})
        own = {"boxes": [[0, 0, 5, 5], [10, 10, 20, 20], [30, 30, 40, 40]], "scores": [.9, .5, .4], "classes": [1, 1, 1]}
        result = consistency(record, own, [0, 1])
        self.assertEqual((result["own_detections"], result["own_detections_in_export"]), (1, 1))
        self.assertTrue(result["native_reproduces_own"])

    def test_native_report_runs_the_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            annotations = write_coco(folder, {2: (40, 50), 4: (40, 50)})
            export_candidates("coco", folder, annotations, folder / "export", FakeDetector())
            report = native_report(folder / "export" / "manifest.json", folder / "native", budgets=[2, 1])
            self.assertEqual(report["images"], 2)
            self.assertEqual(report["native_decoders"][0]["type"], "nms")
            self.assertEqual(report["metrics"]["2"]["matching"]["n_images"], 2)
            rows = [json.loads(line) for line in (folder / "native" / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual({len(row["selected_indices"]) for row in rows if row["K"] == 2}, {2})
            hp = native_report(folder / "export" / "manifest.json", folder / "hp", budgets=[1], stratum="high_pressure")
            self.assertEqual(hp["images"], 1)
            self.assertEqual((report["candidates"]["mean"], report["candidates"]["p99"]), (4., 4.))
            self.assertEqual(report["metrics"]["2"]["shortfall_people"], 0)
            named = native_report(folder / "export" / "manifest.json", folder / "named", budgets=[100],
                                  export="coco_yolov8n")
            self.assertEqual(named["checks"]["native_shortfall_percent"]["reference"], 5.1)
            self.assertEqual(named["checks"]["native_shortfall_percent"]["measured"], 0.)
            self.assertEqual(named["reference"]["value"], 37.25)
            self.assertNotIn("native", named["checks"])


class NativeDecoderTest(unittest.TestCase):
    def record(self, ids, boxes, classes, scores, spec):
        return CandidateRecord(image_id="n", image_size=(100, 100), ids=ids, boxes=boxes, classes=classes,
                               scores=scores, features=np.ones((len(ids), 1)), metadata={"native_decoder": spec})

    def test_nms_set_nms_and_topk(self):
        boxes = [[0, 0, 10, 10], [1, 0, 11, 10], [0, 1, 10, 11], [50, 50, 60, 60]]
        nms = self.record([0, 1, 2, 3], boxes, [1, 1, 2, 1], [.9, .8, .7, .6], {"type": "nms", "iou": .5})
        self.assertEqual(native_select(nms, 10), [0, 2, 3])
        agnostic = self.record([0, 1, 2, 3], boxes, [1, 1, 2, 1], [.9, .8, .7, .6],
                               {"type": "nms", "iou": .5, "class_aware": False, "max_detections": 2})
        self.assertEqual(native_select(agnostic, 10), [0, 3])
        sets = self.record([0, 1, 2, 3], boxes, [1, 1, 1, 1], [.9, .8, .7, .6], {"type": "set_nms", "iou": .5,
                                                                                "set_divisor": 2})
        self.assertEqual(native_select(sets, 10), [0, 1, 3])
        topk = self.record([4, 1, 2, 3], boxes, [1, 1, 1, 1], [.5, .5, .7, .6], {"type": "topk"})
        self.assertEqual(native_select(topk, 3), [2, 3, 1])
        with self.assertRaises(ValueError):
            native_select(self.record([0], boxes[:1], [1], [.5], {"type": "soft"}), 1)


class SpecificationTest(unittest.TestCase):
    def test_presets_cover_every_setting_and_table_1(self):
        detectors = load_detectors()
        roles = json.loads((ROOT / "configs" / "data_roles.json").read_text())
        self.assertEqual([row["setting"] for row in detectors["settings"]],
                         [row["setting"] for row in roles["settings"]])
        self.assertEqual([row["protocol"] for row in detectors["settings"]],
                         [row["protocol"] for row in roles["settings"]])
        self.assertEqual({row["export"] for row in detectors["settings"]}, set(detectors["exports"]))
        for name, preset in detectors["exports"].items():
            self.assertIn(preset["framework"], detectors["frameworks"], name)
            self.assertIn(preset["dataset"], ("coco", "crowdhuman", "citypersons"), name)
            if preset["framework"] == "mmdet" or "mmdet" in preset.get("frameworks", []):
                self.assertIn(preset["kind"], ("detr", "two_stage", "multi_instance"), name)
        readme = (ROOT / "README.md").read_text()
        table = readme.split("| Dataset | Detector | $r_N$ (%) | Native |")[1].split("\n\n")[0]
        rows = [row.split("|") for row in table.splitlines()[2:] if row.startswith("|")]
        self.assertEqual([float(row[4]) for row in rows], [row["native_reference"] for row in detectors["settings"]])
        self.assertEqual([float(row[3]) for row in rows],
                         [row["native_shortfall_reference"] for row in detectors["settings"]])
        focal = [row for row in detectors["settings"] if row["export"] == "crowdhuman_r50_fpn_focal"][0]
        self.assertEqual((focal["candidate_reference"]["mean"], focal["candidate_reference"]["p99"]), (312, 500))
        self.assertIn("2.85k", focal["shortfall_people_reference"]["source"])

    def test_class_rules(self):
        allowed, table, _ = class_rule("coco", 80)
        self.assertIsNone(allowed)
        self.assertEqual((len(table), table[0], table[79]), (80, 1, 90))
        self.assertEqual(len(set(COCO_CATEGORY_IDS)), 80)
        allowed, table, _ = class_rule("crowdhuman", 1, 0, 1)
        self.assertEqual((allowed, table), ([0], [1]))
        with self.assertRaises(ValueError):
            class_rule("coco", 2)

    def test_command_line(self):
        from dialdet.cli import make_parser
        parser = make_parser()
        args = parser.parse_args(["export-candidates", "--output", "o", "--detector", "coco_yolov8n", "--checkpoint",
                                  "w.pt", "--annotations", "a.json", "--images", "i", "--image-list", "l.txt"])
        self.assertEqual((args.detector, args.max_candidates, args.no_check), ("coco_yolov8n", 500, False))
        args = parser.parse_args(["native-report", "--output", "o", "--manifest", "m.json", "--detector",
                                  "coco_faster_rcnn", "--stratum", "high_pressure"])
        self.assertEqual(args.budgets, [100, 10])
        args = parser.parse_args(["train-detector", "--output", "o", "--annotations", "a.odgt", "--images", "i",
                                  "--image-list", "l.txt", "--name", "fold_0"])
        self.assertEqual((args.seed, args.workers, args.resume), (20261022, 8, False))
        args = parser.parse_args(["export-crowdhuman", "--output", "o", "--annotations", "a.odgt", "--images", "i",
                                  "--weights", "w.pt", "--image-list", "l.txt"])
        self.assertEqual(args.image_list, "l.txt")


if __name__ == "__main__":
    unittest.main()
