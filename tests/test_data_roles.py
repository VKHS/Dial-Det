from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from dialdet.cli import main
from dialdet.data import CandidateRecord, atomic_json, load_manifest, make_crossfit_manifests, save_record, sha256_file
from dialdet.data_roles import (apply_roles, crossfit_roles, focal_roles, load_specification, make_roles,
                                source_image_ids, verify_roles)
from dialdet.demo import create_synthetic_dataset
from dialdet.metrics import high_pressure_ids, maximum_matching


def write_sources(folder, train=15000, val=4370, coco=5000, cities=500):
    from scipy.io import savemat
    folder = Path(folder)
    rng = np.random.default_rng(0)
    images = [{"id": int(i), "file_name": f"{i:012d}.jpg", "height": 9, "width": 9}
              for i in rng.choice(600000, coco, replace=False)]
    (folder / "instances_val2017.json").write_text(json.dumps({"images": images, "annotations": [], "categories": []}))
    for split, count in (("train", train), ("val", val)):
        lines = [json.dumps({"ID": f"{k * 7919 % 100003:06d},{split}{k:05d}", "gtboxes": []}) for k in range(count)]
        (folder / f"annotation_{split}.odgt").write_text("\n".join(lines) + "\n")
    cells = np.empty((1, cities), dtype=object)
    for index in range(cities):
        entry = np.empty((1, 1), dtype=[("cityname", "O"), ("im_name", "O"), ("bbs", "O")])
        entry[0, 0] = (("aachen", "lindau", "munster")[index % 3], f"img_{index:04d}.png", np.zeros((0, 10)))
        cells[0, index] = entry
    savemat(folder / "anno_val.mat", {"anno_val": cells})
    return {"coco_val2017": str(folder / "instances_val2017.json"),
            "crowdhuman_train": str(folder / "annotation_train.odgt"),
            "crowdhuman_val": str(folder / "annotation_val.odgt"), "citypersons_val": str(folder / "anno_val.mat")}


def candidate_pool(folder, identifiers, people):
    folder = Path(folder)
    entries = []
    for number, (identifier, count) in enumerate(zip(identifiers, people)):
        gt = np.array([[30. * k, 0., 30. * k + 20., 40.] for k in range(count)]).reshape(-1, 4)
        boxes = np.concatenate([gt, gt + 1.]) if count else np.array([[0., 0., 5., 5.]])
        n = len(boxes)
        record = CandidateRecord(image_id=identifier, ids=np.arange(n), boxes=boxes, classes=np.ones(n, int),
                                 scores=np.linspace(.9, .4, n), features=np.ones((n, 4)), image_size=(60, 400),
                                 gt_boxes=gt, gt_classes=np.ones(len(gt), int), gt_ids=np.arange(len(gt)),
                                 gt_ignore=np.zeros(len(gt), bool))
        path = save_record(record, folder / "records" / f"{number:05d}.npz")
        entries.append({"image_id": identifier, "path": f"records/{number:05d}.npz", "role": "pool",
                        "sha256": sha256_file(path)})
    manifest = folder / "manifest.json"
    atomic_json(manifest, {"schema_version": 1, "dataset": "crowdhuman", "quality_mode": "iou50",
                           "risk_eligible": False, "records": entries})
    return str(manifest)


class RoleListTests(unittest.TestCase):
    def test_every_protocol_reproduces_the_paper_counts_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            sources = write_sources(tmp)
            first = make_roles(None, sources, Path(tmp) / "a")
            second = make_roles(None, sources, Path(tmp) / "b")
            self.assertEqual(len(first["role_sets"]), 5)
            counts = {name: {role: entry["count"] for role, entry in item["lists"].items()}
                      for name, item in first["role_sets"].items()}
            self.assertEqual({k: counts["crowdhuman_focal"][k] for k in ("fit", "dev", "calibration", "audit")},
                             {"fit": 13000, "dev": 2000, "calibration": 2000, "audit": 2370})
            self.assertEqual(counts["crowdhuman_focal"]["detector/fold_2_train"], 11250)
            self.assertEqual(counts["crowdhuman_focal"]["detector/fold_2_out_of_fold"], 3750)
            self.assertEqual(counts["crowdhuman_8k"], {"detector/train": 8000, "fit": 8000, "dev": 2000, "audit": 2370})
            self.assertEqual(counts["coco_val2017_crossfit"]["fold_1/train"], 2000)
            self.assertEqual(counts["coco_val2017_crossfit"]["fold_1/dev"], 500)
            self.assertEqual(counts["crowdhuman_val_crossfit"]["fold_0/audit"], 2185)
            self.assertEqual(counts["citypersons_val_crossfit"]["fold_0/dev"], 50)
            for name, item in first["role_sets"].items():
                for role, entry in item["lists"].items():
                    self.assertEqual(entry["sha256"], second["role_sets"][name]["lists"][role]["sha256"])
                document = json.loads(Path(tmp, "a", name, "ROLES.json").read_text())
                self.assertTrue(all(check["pass"] for check in document["checks"]))
            focal = json.loads(Path(tmp, "a", "crowdhuman_focal", "ROLES.json").read_text())
            dev = Path(tmp, "a", "crowdhuman_focal", "dev.txt").read_text().splitlines()
            order = source_image_ids("crowdhuman", sources["crowdhuman_train"])
            self.assertEqual(dev, [value for value in order if value in set(dev)])
            self.assertEqual(focal["annotation_files"]["crowdhuman_val"]["sha256"], sha256_file(sources["crowdhuman_val"]))
            eight = set(Path(tmp, "a", "crowdhuman_8k", "fit.txt").read_text().split())
            self.assertTrue(eight <= set(Path(tmp, "a", "crowdhuman_focal", "fit.txt").read_text().split()))

    def test_focal_development_takes_the_same_share_of_every_fold(self):
        train = [f"t{i:03d}" for i in range(80)]
        roles = focal_roles(train, [f"v{i:03d}" for i in range(30)], 7, 4, 8, 10)
        for fold in range(4):
            self.assertEqual(len(set(roles[f"detector/fold_{fold}_out_of_fold"]) & set(roles["dev"])), 2)
        with self.assertRaises(ValueError):
            focal_roles(train, train[:30], 7, 4, 6, 10)

    def test_cross_fit_lists_equal_make_crossfit(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = create_synthetic_dataset(Path(tmp) / "data", counts=(10, 6, 8))
            records = json.loads(Path(manifest).read_text())["records"]
            lists = crossfit_roles([entry["image_id"] for entry in records], 20261022, .2)
            for fold, path in enumerate(make_crossfit_manifests(manifest, Path(tmp) / "folds")):
                document = json.loads(Path(path).read_text())
                for role in ("train", "dev", "audit"):
                    self.assertEqual({e["image_id"] for e in document["records"] if e["role"] == role},
                                     set(lists[f"fold_{fold}/{role}"]))

    def test_specification_covers_the_sixteen_settings(self):
        specification = load_specification()
        self.assertEqual(len(specification["settings"]), 16)
        self.assertEqual({s["protocol"] for s in specification["settings"]}, set(specification["protocols"]))
        for protocol in specification["protocols"].values():
            self.assertEqual(set(protocol["uses"]), {use["use"] for use in specification["uses"]})


class ApplyAndVerifyTests(unittest.TestCase):
    def test_lists_assign_manifest_roles_and_runs_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            sources = write_sources(tmp, train=48, val=40, coco=12, cities=6)
            make_roles(None, sources, Path(tmp) / "roles", ["crowdhuman_val_crossfit"])
            roles = Path(tmp) / "roles" / "crowdhuman_val_crossfit" / "ROLES.json"
            identifiers = source_image_ids("crowdhuman", sources["crowdhuman_val"])
            pool = candidate_pool(Path(tmp) / "pool", identifiers, [k % 4 for k in range(len(identifiers))])
            fold_0, fold_1 = apply_roles(roles, [pool], Path(tmp) / "manifests")
            lists = {role: Path(tmp, "roles", "crowdhuman_val_crossfit", "fold_0", f"{role}.txt").read_text().split()
                     for role in ("train", "dev", "audit")}
            for role, expected in lists.items():
                self.assertEqual([r.image_id for r in load_manifest(fold_0, role)], expected)
            training = Path(tmp) / "training"
            atomic_json(training / "populations.json", {
                role: {"records": [{"image_id": value} for value in lists[key]]} for role, key in (("train", "train"),
                                                                                              ("dev", "dev"))})
            atomic_json(Path(tmp) / "LOCAL_TUNING.json", {"development_image_ids": lists["dev"]})
            atomic_json(Path(tmp) / "evaluation" / "per_image_audits.json",
                        {"dialdet_K10": [{"image_id": value} for value in lists["audit"]]})
            result = verify_roles(roles, "fold_0", Path(tmp) / "check", training, [Path(tmp) / "LOCAL_TUNING.json"],
                                  Path(tmp) / "evaluation")
            self.assertTrue(result["pass"])
            self.assertEqual(len(result["checks"]), 4)
            atomic_json(Path(tmp) / "LOCAL_TUNING.json", {"development_image_ids": lists["dev"][1:] + lists["audit"][:1]})
            with self.assertRaises(ValueError):
                verify_roles(roles, "fold_0", Path(tmp) / "bad", None, [Path(tmp) / "LOCAL_TUNING.json"])
            failed = json.loads(Path(tmp, "bad", "ROLES_CHECK.json").read_text())
            self.assertEqual((failed["checks"][0]["missing_count"], failed["checks"][0]["unexpected_count"]), (1, 1))
            with self.assertRaises(ValueError):
                apply_roles(roles, [candidate_pool(Path(tmp) / "small", identifiers[:-1], [1] * (len(identifiers) - 1))],
                            Path(tmp) / "missing")

    def test_high_pressure_list_follows_full_pool_attainability(self):
        with tempfile.TemporaryDirectory() as tmp:
            sources = write_sources(tmp, train=48, val=40, coco=12, cities=6)
            identifiers = source_image_ids("crowdhuman", sources["crowdhuman_val"])
            people = [(7 * k) % 9 for k in range(len(identifiers))]
            pool = candidate_pool(Path(tmp) / "pool", identifiers, people)
            specification = load_specification()
            specification["protocols"]["crowdhuman_focal"].update(dev_images=8, calibration_images=15)
            path = Path(tmp) / "small.json"
            path.write_text(json.dumps(specification))
            make_roles(path, sources, Path(tmp) / "roles", ["crowdhuman_focal"], {"crowdhuman_focal": [pool]})
            focal = Path(tmp) / "roles" / "crowdhuman_focal"
            audit = focal.joinpath("audit.txt").read_text().split()
            chosen = focal.joinpath("high_pressure", "audit.txt").read_text().split()
            records = {r.image_id: r for r in load_manifest(pool)}
            expected = high_pressure_ids([{"image_id": value, "H": len(maximum_matching(records[value]))}
                                          for value in audit])
            self.assertEqual(set(chosen), set(expected))
            self.assertEqual(len(chosen), int(np.ceil(len(audit) / 5)))

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            sources = write_sources(tmp, train=48, val=40, coco=30, cities=6)
            self.assertEqual(main(["make-roles", "--output", f"{tmp}/roles", "--annotations",
                                   f"coco_val2017={sources['coco_val2017']}"]), 0)
            ledger = json.loads(Path(tmp, "roles", "DATA_ROLES.json").read_text())
            self.assertEqual(list(ledger["role_sets"]), ["coco_val2017_crossfit"])
            self.assertNotIn("crowdhuman_focal", ledger["role_sets"])
            self.assertIn("COCO Faster R-CNN, HP", Path(tmp, "roles", "DATA_ROLES.md").read_text())
            self.assertNotEqual(main(["make-roles", "--output", f"{tmp}/bad", "--annotations", "coco_val2017"]), 0)


if __name__ == "__main__":
    unittest.main()
