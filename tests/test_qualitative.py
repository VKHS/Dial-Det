"""Compare4 qualitative export on synthetic fixtures; no detector, GPU or dataset."""
from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from dialdet.baselines import nms
from dialdet.data import load_manifest
from dialdet.demo import analytic_evidence, create_synthetic_dataset
from dialdet.solver import allocate, greedy_allocate, local_rule


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("dialdet_compare4", ROOT / "qualitative" / "dialdet_compare4.py")
COMPARE4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE4)


def write_predictions(manifest, path, budgets):
    rows = []
    for record in load_manifest(manifest, "audit"):
        q, r = analytic_evidence(record)
        for budget in budgets:
            chosen = {"dialdet": allocate(q, r, budget, record.ids.tolist())["selected"],
                      "local": local_rule(q, r, budget, candidate_ids=record.ids),
                      "greedy": greedy_allocate(q, r, budget, record.ids)["selected"],
                      "nms": nms(record, budget)}
            for method, selected in chosen.items():
                rows.append({"image_id": record.image_id, "K": budget, "method": method,
                             "selected_indices": [int(i) for i in selected]})
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows))


class Compare4ExportTests(unittest.TestCase):
    def test_render_counts_panels_and_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = create_synthetic_dataset(tmp / "data")
            write_predictions(manifest, tmp / "predictions.jsonl", (2, 3))
            summary = COMPARE4.render(manifest, tmp / "predictions.jsonl", 3, tmp / "run" / "K3",
                                      topk=2, role="audit", make_montage=True, per_page=3, max_dim=100)
            records = load_manifest(manifest, "audit")
            self.assertEqual(summary["images"], len(records))
            stats = [json.loads(line) for line in (tmp / "run" / "K3" / "per_image_stats_K3.jsonl").read_text().splitlines()]
            self.assertEqual(len(stats), 4 * len(records))
            for row in stats:
                self.assertEqual(row["tp"] + row["dup"] + row["fp"] + row["ign"], row["reported"])
                self.assertEqual(row["tp"] + row["fn"], row["G"])
                self.assertEqual(row["tp"], row["C"])
                self.assertLessEqual(row["reported"], 3)
            dial = [row for row in stats if row["method"] == "dialdet"]
            self.assertTrue(all(row["tp"] == 3 and row["dup"] == 0 for row in dial))
            strip = Image.open(tmp / "run" / "K3" / "COMPARE4" / f"{records[0].image_id}__compare4.png")
            height, width = records[0].image_size
            self.assertEqual(strip.size, (4 * width + 3 * COMPARE4.GAP, height))
            pixels = np.asarray(strip.convert("RGB"))
            green = (pixels[..., 0] == 0) & (pixels[..., 1] == 255) & (pixels[..., 2] == 0)
            self.assertTrue(green[:, 3 * (width + COMPARE4.GAP):].any())
            self.assertEqual(len(list((tmp / "run" / "K3" / "COMPARE4_TOP").glob("*__compare4.png"))), 2)
            self.assertEqual(len(list((tmp / "run" / "K3" / "MONTAGE").glob("MONTAGE_*.png"))), 2)
            minimal, full = COMPARE4.pack(tmp / "run", tmp / "out", "fixture")
            with zipfile.ZipFile(minimal) as archive:
                names = archive.namelist()
                self.assertIn("K3/SUMMARY_K3.json", names)
                self.assertFalse(any(name.startswith("K3/COMPARE4/") for name in names))
            with zipfile.ZipFile(full) as archive:
                self.assertTrue(any(name.startswith("K3/COMPARE4/") for name in archive.namelist()))

    def test_missing_method_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = create_synthetic_dataset(tmp / "data")
            write_predictions(manifest, tmp / "predictions.jsonl", (3,))
            rows = [line for line in (tmp / "predictions.jsonl").read_text().splitlines()
                    if json.loads(line)["method"] != "greedy"]
            (tmp / "predictions.jsonl").write_text("\n".join(rows) + "\n")
            with self.assertRaises(ValueError):
                COMPARE4.render(manifest, tmp / "predictions.jsonl", 3, tmp / "run", role="audit",
                                make_montage=False)

    def test_selection_matches_the_job_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "images").mkdir()
            images, annotations = [], []
            for number in range(40):
                name = f"{number:012d}.jpg"
                (tmp / "images" / name).write_bytes(b"")
                images.append({"id": number, "file_name": name, "height": 10, "width": 10})
                for person in range(number % 12):
                    annotations.append({"image_id": number, "category_id": 1, "iscrowd": int(person == 0 and number % 5 == 0),
                                        "bbox": [0, 0, 1, 1], "id": len(annotations) + 1})
            coco = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "person"}]}
            (tmp / "coco.json").write_text(json.dumps(coco))
            names, available = COMPARE4.select_images(tmp / "coco.json", tmp / "images", 5, 8, 2024)
            counts = {}
            for annotation in annotations:
                if annotation["iscrowd"] == 0:
                    counts[annotation["image_id"]] = counts.get(annotation["image_id"], 0) + 1
            expected = [image["file_name"] for image in images if counts.get(image["id"], 0) >= 8]
            random.seed(2024)
            random.shuffle(expected)
            self.assertEqual(names, expected[:5])
            self.assertEqual(available, len(expected))
            kept, _ = COMPARE4.write_subset(tmp / "coco.json", names, tmp / "subset.json")
            subset = json.loads((tmp / "subset.json").read_text())
            self.assertEqual(kept, 5)
            self.assertEqual({image["file_name"] for image in subset["images"]}, set(names))
            self.assertTrue(all(a["image_id"] in {i["id"] for i in subset["images"]} for a in subset["annotations"]))


if __name__ == "__main__":
    unittest.main()
