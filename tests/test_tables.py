from contextlib import redirect_stdout
from dataclasses import asdict
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from dialdet.baselines import local_rule
from dialdet.data import CandidateRecord, atomic_json, bbox_iou, save_record, sha256_file
from dialdet.decoders import prepare, select, validate_config
from dialdet.diagnostics import (clone_record, corrupt, decomposition, dense_group_run, dense_groups, diagnose_run,
                                 exact_optimum, exchange_robustness, identity_diagnostics, maximal_cliques)
from dialdet.evaluation_core import (CocoCurve, JaccardTable, PedestrianCurve, caltech_image, citypersons_image,
                                     coco_image, jaccard_image, metric_function)
from dialdet.mechanisms import register_run, solver_grid
from dialdet.metrics import audit_record, maximum_matching
from dialdet.objective import build_objective
from dialdet.risk import configuration_grid
from dialdet.solver import SolverConfig, allocate, greedy_allocate
from dialdet.tables import load_specification, make_tables, paper

ROOT = Path(__file__).resolve().parents[1]


class EvaluationCoreTest(unittest.TestCase):
    def setUp(self):
        self.gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60.]])
        self.dt = np.array([[0, 0, 10, 10], [20, 20, 30, 31], [100, 100, 110, 110], [0, 0, 10, 9.]])
        self.scores = np.array([.9, .8, .7, .6])

    def test_coco_ap50_matches_hand_computation(self):
        entry = coco_image(self.gt, [1, 1, 1], [False] * 3, self.dt, [1] * 4, self.scores)
        curve = CocoCurve([entry])
        recall = np.linspace(0, 1, 101)
        self.assertAlmostEqual(curve(None, [0]), float(np.mean(recall <= 2 / 3 + 1e-12)))
        self.assertAlmostEqual(CocoCurve([entry, entry])(), curve(np.array([2.])))

    def test_crowd_annotation_absorbs_detections(self):
        entry = coco_image(self.gt[:2], [1, 1], [False, True], self.dt[:2], [1, 1], self.scores[:2])
        self.assertEqual(entry[1]["positives"], 1)
        self.assertFalse(entry[1]["hit"][0, 1] or entry[1]["miss"][0, 1])

    def test_pedestrian_curves(self):
        curve = PedestrianCurve([caltech_image(self.gt, [False] * 3, self.dt, self.scores)])
        self.assertAlmostEqual(curve.average_precision(), 1 / 3)
        self.assertAlmostEqual(curve.miss_rate(), 1 / 3)
        city = citypersons_image([[0, 0, 10, 60], [20, 0, 30, 60]], [False, False], [[0, 0, 10, 60], [100, 0, 110, 60]], [.9, .8])
        self.assertAlmostEqual(PedestrianCurve([city]).citypersons_miss_rate(), .5)
        short = citypersons_image([[0, 0, 10, 60]], [False], [[0, 0, 10, 30]], [.9])
        self.assertEqual(len(short["scores"]), 0)

    def test_jaccard_and_weights(self):
        table = JaccardTable([jaccard_image(self.gt, [False] * 3, self.dt, self.scores, (200, 200))])
        self.assertAlmostEqual(table(), 2 / (3 + 2 - 2 + 1e-6), places=6)
        self.assertAlmostEqual(table.threshold(), .7)
        entries = [caltech_image(self.gt, [False] * 3, self.dt, self.scores), caltech_image(self.gt, [False] * 3, self.dt[:2], self.scores[:2])]
        function = metric_function("crowdhuman", "AP50", entries)
        doubled = metric_function("crowdhuman", "AP50", entries + entries[:1])
        self.assertAlmostEqual(function(np.array([2., 1.])), doubled())
        self.assertAlmostEqual(function(np.array([0., 1.])), metric_function("crowdhuman", "AP50", entries[1:])())


def crowd_record(rng, image_id, persons, background=2, cls=1):
    gt, boxes, scores = [], [], []
    for p in range(persons):
        x, y = rng.uniform(10, 300), rng.uniform(10, 200)
        box = np.array([x, y, x + rng.uniform(30, 60), y + rng.uniform(80, 120)])
        gt.append(box)
        for d in range(rng.integers(1, 4)):
            boxes.append(box + rng.normal(0, 2 + 3 * d, 4) * np.array([1, 1, 1, 1]))
            scores.append(float(np.clip(.9 - .15 * d - rng.uniform(0, .1), .05, 1)))
    for _ in range(background):
        x, y = rng.uniform(0, 300), rng.uniform(0, 200)
        boxes.append(np.array([x, y, x + 30, y + 60]))
        scores.append(float(rng.uniform(.05, .3)))
    boxes = np.asarray(boxes)
    boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2] + 5)
    n = len(boxes)
    return CandidateRecord(image_id=image_id, ids=np.arange(n), boxes=boxes, classes=np.full(n, cls), scores=np.asarray(scores),
                           features=rng.normal(0, 1, (n, 4)), image_size=(400, 500), gt_boxes=np.asarray(gt),
                           gt_classes=np.full(len(gt), cls), gt_ids=np.arange(len(gt)), gt_ignore=np.zeros(len(gt), dtype=bool))


def fake_evidence(record, seed):
    rng = np.random.default_rng(seed)
    iou = bbox_iou(record.boxes, record.boxes)
    best = bbox_iou(record.boxes, record.gt_boxes).max(axis=1) if len(record.gt_boxes) else np.zeros(len(record.ids))
    q = np.clip(best + rng.normal(0, .08, len(best)), 0, 1)
    support = (iou >= .25) | np.eye(len(q), dtype=bool)
    noise = rng.normal(0, .05, iou.shape)
    r = np.clip(np.sqrt(iou) + (noise + noise.T) / 2, 0, 1) * support
    np.fill_diagonal(r, 1.)
    return q, r, support


class FakeStudy:
    def __init__(self, root, records, dataset):
        self.root, self.dataset = Path(root), dataset
        entries = []
        for record in records:
            path = save_record(record, self.root / "data" / dataset / f"{record.image_id.replace(':', '_')}.npz")
            entries.append({"image_id": record.image_id, "path": str(path.relative_to(self.root / "data" / dataset)),
                            "role": "audit", "sha256": sha256_file(path)})
        self.manifest = self.root / "data" / dataset / "manifest.json"
        atomic_json(self.manifest, {"schema_version": 1, "dataset": dataset, "quality_mode": "coco" if dataset == "coco" else "iou50",
                                    "records": entries})
        self.records = records

    def infer(self, directory, seed, methods, budgets, config=None, unit_mass=False):
        directory = Path(directory)
        config = config or SolverConfig()
        rows = []
        configurations = {name: validate_config(name) for name in methods if name not in ("dialdet", "greedy")}
        for number, record in enumerate(self.records):
            q, r, support = fake_evidence(record, seed * 1000 + number)
            mass = np.ones(len(q)) if unit_mass else np.power(r, config.p).sum(axis=0)
            evidence = directory / "evidence" / f"{number:04d}.npz"
            evidence.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(evidence, q=q, r=r, d=np.power(r, config.p).sum(axis=0), candidate_ids=record.ids,
                                quality_probs=np.repeat(q[:, None], 10, 1), support=support, overlap=support,
                                rescue=np.eye(len(q), dtype=bool))
            for budget in budgets:
                for method in methods:
                    own, extra = None, {}
                    if method == "dialdet":
                        result = allocate(q, r, budget, record.ids.tolist(), config, mass)
                        chosen, own = result["selected"], q
                        certificate = directory / "certificates" / f"{number:04d}_K{budget}.json"
                        atomic_json(certificate, result["certificate"])
                        extra = {"certificate": str(certificate.relative_to(directory)), "status": result["status"],
                                 "stage_seconds": {"support": .0002, "encoder": .0015, "transfer": .0001,
                                                   "allocation": .001, "checking": .0003}}
                    elif method == "greedy":
                        chosen = greedy_allocate(q, r, budget, record.ids.tolist(), config, mass)["selected"]
                    else:
                        chosen, own = select(prepare(method, record, {"q": q, "r": r}), budget, configurations[method])
                    chosen = [int(i) for i in chosen]
                    row = {"image_id": record.image_id, "K": budget, "method": method, "selected_indices": chosen,
                           "boxes": record.boxes[chosen].tolist(), "classes": record.classes[chosen].tolist(),
                           "native_scores": record.scores[chosen].tolist(), "status": extra.get("status", method),
                           "evidence": str(evidence.relative_to(directory)), "decode_seconds": .001, "evidence_seconds": .002,
                           "mass": "unit" if unit_mass else "sum", **extra}
                    if own is not None:
                        row["own_scores"] = [float(v) for v in np.asarray(own)[chosen]]
                    rows.append(row)
        with (directory / "predictions.jsonl").open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        atomic_json(directory / "INFERENCE.json", {"solver": asdict(config), "methods": list(methods),
                                                   "decoder_configurations": configurations})
        return directory

    def native(self, directory, budgets=(100,)):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "predictions.jsonl").open("w") as stream:
            for record in self.records:
                for budget in budgets:
                    chosen = [int(i) for i in select(prepare("nms", record), budget, validate_config("nms"))[0]]
                    stream.write(json.dumps({"image_id": record.image_id, "K": budget, "method": "native",
                                             "selected_indices": chosen}) + "\n")


class DiagnosticsTest(unittest.TestCase):
    def test_exact_optimum_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for trial in range(6):
            n = 7
            q = rng.uniform(0, 1, n)
            r = rng.uniform(0, 1, (n, n)) * (rng.uniform(0, 1, (n, n)) < .5)
            r = np.maximum(r, r.T)
            np.fill_diagonal(r, 1.)
            objective = build_objective(q, r, SolverConfig())
            for budget in (1, 3):
                best = max(objective.value(c) for k in range(budget + 1) for c in itertools.combinations(range(n), k))
                self.assertEqual(exact_optimum(objective, budget)["value"], best)

    def test_decomposition_counts(self):
        record = CandidateRecord(image_id="x", ids=[0, 1, 2, 3], boxes=[[0, 0, 10, 10], [0, 0, 10, 10.5], [20, 0, 30, 10], [40, 0, 50, 10]],
                                 classes=[1] * 4, scores=[.9, .8, .7, .6], features=np.ones((4, 1)), image_size=(60, 60),
                                 gt_boxes=[[0, 0, 10, 10], [20, 0, 30, 10]], gt_classes=[1, 1], gt_ids=[0, 1], gt_ignore=[False, False])
        full = decomposition(record, [0, 1], [0, 2], 2)
        self.assertEqual((full["replacements"], full["admissions"], full["freed"], full["refilled"]), (1, 0, 1, 1))
        open_ = decomposition(record, [0], [0, 2], 3)
        self.assertEqual((open_["admissions"], open_["replacements"], open_["binding"]), (1, 0, False))

    def test_cliques_clone_and_corruption(self):
        adjacency = np.zeros((5, 5), dtype=bool)
        for i, j in ((0, 1), (1, 2), (0, 2), (2, 3)):
            adjacency[i, j] = adjacency[j, i] = True
        self.assertEqual(sorted(maximal_cliques(adjacency)), [[0, 1, 2], [2, 3], [4]])
        record = crowd_record(np.random.default_rng(1), "y", 4)
        cloned = clone_record(record, 4)
        self.assertEqual(len(cloned.ids), len(record.ids) + 3)
        self.assertEqual(len(maximum_matching(cloned)), len(maximum_matching(record)))
        q, r, support = fake_evidence(record, 2)
        evidence = {"q": q, "r": r, "support": support}
        self.assertTrue(np.array_equal(corrupt(record, evidence, 0., "fragmentation", 1), r))
        broken = corrupt(record, evidence, 1., "fragmentation", 1)
        self.assertTrue(np.allclose(broken, broken.T))
        self.assertIsInstance(dense_groups(record, {2, 3, 4}), list)

    def test_identity_and_exchanges(self):
        record = crowd_record(np.random.default_rng(5), "z", 5)
        q, r, support = fake_evidence(record, 7)
        evidence = {"q": q, "r": r, "support": support, "d": np.power(r, 2).sum(axis=0)}
        selected = allocate(q, r, 5, record.ids.tolist(), SolverConfig())["selected"]
        identity = identity_diagnostics(record, evidence, selected, SolverConfig())
        self.assertLessEqual(identity["same_joined"], identity["same_pairs"])
        self.assertLessEqual(identity["objects_fragmented"], identity["objects_multi"])
        exchanges = exchange_robustness(q, r, selected, SolverConfig(), np.power(r, 2).sum(axis=0), np.ones(len(q), dtype=bool),
                                        np.power(r, 2).sum(axis=0))
        self.assertLessEqual(exchanges["robust"], exchanges["exchanges"])
        self.assertEqual(len(solver_grid({"rho": [.02, .04], "lam": [1., 2.]})), 4)


class TablesEndToEndTest(unittest.TestCase):
    def test_study_tables_and_ledger(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            tmp = Path(tmp)
            rng = np.random.default_rng(11)
            crowd = FakeStudy(tmp, [crowd_record(rng, f"crowdhuman:val:{i}", int(rng.integers(3, 8))) for i in range(10)], "crowdhuman")
            coco = FakeStudy(tmp, [crowd_record(rng, f"{i}", int(rng.integers(2, 6)), cls=int(rng.integers(1, 3))) for i in range(10)], "coco")
            root = tmp / "runs"
            spec = json.loads((ROOT / "configs" / "tables.json").read_text())
            spec.update(seeds=[1, 2], budgets=[10, 100])
            spec["bootstrap"].update(repeats=20, regression_repeats=200)
            keep = {"crowdhuman_r50_fpn_focal", "coco_yolov8n", "coco_faster_rcnn", "coco_faster_rcnn_hp"}
            spec["settings"] = [s for s in spec["settings"] if s["key"] in keep]
            spec["table2"]["methods"] = {k: v for k, v in spec["table2"]["methods"].items() if k in ("nms", "soft_nms", "local", "dialdet")}
            spec["table2"]["own"] = ["soft_nms", "dialdet"]
            spec["table2"]["coco"] = {"coco_yolov8n": "COCO v8n"}
            spec["table2"]["coco_methods"] = list(spec["table2"]["methods"])
            spec["diagnostics"]["corruption_shares"] = [0.0, 0.2]
            spec_path = tmp / "tables.json"
            spec_path.write_text(json.dumps(spec))
            for seed in (1, 2):
                for export, study in (("crowdhuman_r50_fpn_focal", crowd), ("coco_yolov8n", coco), ("coco_faster_rcnn", coco)):
                    run = study.infer(tmp / "infer" / export / str(seed), seed + (7 if export == "coco_faster_rcnn" else 0),
                                      ("dialdet", "local", "greedy"), (10, 100))
                    register_run(study.manifest, run, root / export / f"seed{seed}" / "registered")
                for export, study in (("crowdhuman_r50_fpn_focal", crowd), ("coco_yolov8n", coco)):
                    run = study.infer(tmp / "comparison" / export / str(seed), seed, tuple(spec["table2"]["methods"]), (100,))
                    register_run(study.manifest, run, root / "comparison" / export / f"seed{seed}" / "registered")
                for number, variant in enumerate(v for v in spec["mechanisms"]["variants"] if v != "full"):
                    info = spec["mechanisms"]["variants"][variant]
                    config = SolverConfig(**info.get("solver", {}))
                    run = crowd.infer(tmp / "mechanisms" / variant / str(seed), 100 + 10 * number + seed, ("dialdet", "greedy"), (100,),
                                      config, info.get("unit_mass", False))
                    register_run(crowd.manifest, run, root / "mechanisms" / variant / f"seed{seed}" / "registered")
                for variant in spec["clone"]["variants"]:
                    differences = {"1": 0., "2": -.02, "4": -.05, "8": {"unnormalized": -.9, "no_mass_loss": -.2, "dialdet": -.05}[variant]}
                    atomic_json(root / "clone" / variant / f"seed{seed}" / "CLONE.json",
                                {"values": {k: 80 + v for k, v in differences.items()}, "differences": differences})
            for export, study in (("crowdhuman_r50_fpn_focal", crowd), ("coco_yolov8n", coco), ("coco_faster_rcnn", coco)):
                study.native(root / export / "native")
            for seed in (1, 2):
                diagnose_run(root / "crowdhuman_r50_fpn_focal" / f"seed{seed}" / "registered" / "RUN.json",
                             root / "crowdhuman_r50_fpn_focal" / f"seed{seed}" / "diagnostics", 100, exact=seed == 1,
                             oracles=seed == 1, corruption=(0.0, 0.2) if seed == 1 else (), log=lambda *a, **k: None)
            for variant in ("no_rescue", "no_transitivity", "no_mass_loss"):
                diagnose_run(root / "mechanisms" / variant / "seed1" / "registered" / "RUN.json", root / "mechanisms" / variant / "seed1" / "diagnostics",
                             100, corruption=(0.0, 0.2) if variant == "no_transitivity" else (), log=lambda *a, **k: None)
            dense_group_run(root / "comparison" / "crowdhuman_r50_fpn_focal" / "seed1" / "registered" / "RUN.json", root / "dense" / "seed1",
                            (2, 3), log=lambda *a, **k: None)
            calibration = [crowd_record(rng, f"cal{i}", int(rng.integers(3, 8))) for i in range(12)]
            policies = []
            for setting in configuration_grid():
                config = SolverConfig(rho=setting["rho"], lam=setting["lam"])
                records = []
                for number, record in enumerate(calibration):
                    q, r, _ = fake_evidence(record, 5000 + number)
                    result = allocate(q, r, 100, record.ids.tolist(), config)
                    row = audit_record(record, result["selected"], 100, status=result["status"])
                    row["role"] = "calibration"
                    records.append(row)
                policies.append({**setting, "records": records})
            atomic_json(root / "risk" / "collection" / "policy_records.json", policies)
            atomic_json(root / "risk" / "report" / "RISK_REPORT.json", {"selected": {"rho": .08, "lam": 1.25}, "n_feasible": 3})
            output = tmp / "tables"
            summary = make_tables(root, output, spec_path, 1, log=lambda *a, **k: None)
            values = json.loads((output / "tables.json").read_text())
            self.assertEqual(summary["settings"], 4)
            self.assertIn("table1", summary["tables"])
            self.assertIn("tableF4", summary["tables"])
            row = next(r for r in values["table1"]["rows"] if r["key"] == "coco_faster_rcnn_hp")
            self.assertEqual(row["images"], 2)
            self.assertIsNotNone(values["diagnostics"]["certificates"]["exact_optimum"])
            self.assertTrue((output / "latex" / "table1.tex").exists())
            sys.path.insert(0, str(ROOT / "tools"))
            import dial_values
            code = dial_values.main(["--values", str(output / "tables.json"), "--output", str(tmp / "ledger"),
                                     "--specification", str(spec_path), "--no-figures"])
            ledger = json.loads((tmp / "ledger" / "LEDGER.json").read_text())
            self.assertEqual(code, 0, [e for e in ledger["entries"] if not e["ok"] and e["kind"] == "identity"])
            self.assertTrue((tmp / "ledger" / "values.tex").exists())
            self.assertTrue((tmp / "ledger" / "data" / "table1.dat").exists())

    def test_paper_style_numbers(self):
        self.assertEqual(paper(.41), ".41")
        self.assertEqual(paper(-.06, 2, True), "−.06")
        self.assertEqual(paper(37.25), "37.25")
        self.assertEqual(len(load_specification()["settings"]), 16)


if __name__ == "__main__":
    unittest.main()
