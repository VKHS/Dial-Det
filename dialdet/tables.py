from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from .data import CandidateRecord, atomic_json, manifest_document
from .diagnostics import MILP_TOLERANCE_GRID_UNITS, run_paths
from .evaluation_core import LOWER_IS_BETTER, image_entry, metric_function
from .metrics import audit_record, high_pressure_ids, maximum_matching
from .risk import empirical_bernstein
from .statistics import crossed_bootstrap, holm

SCHEMA = "dialdet-tables-v1"
ROOT = Path(__file__).resolve().parents[1]
DATASET_NAMES = {"coco": "COCO", "crowdhuman": "CrowdHuman", "citypersons": "CityPersons"}


def load_specification(path=None):
    path = Path(path) if path else ROOT / "configs" / "tables.json"
    spec = json.loads(path.read_text())
    if spec.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} specification")
    detectors = json.loads((ROOT / spec["detectors"]).read_text())
    sources = {entry["setting"]: entry for entry in detectors["settings"]}
    for setting in spec["settings"]:
        source = sources[setting["setting"]]
        for key in ("export", "metric", "native_reference", "native_shortfall_reference"):
            setting.setdefault(key, source.get(key))
        setting.setdefault("stratum", source.get("stratum"))
    spec["by_key"] = {setting["key"]: setting for setting in spec["settings"]}
    return spec


def paper(value, digits=2, sign=False):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    if abs(value) < 1:
        text = text.replace("0.", ".", 1)
    return text.replace("-", "−")


def share(numerator, denominator):
    return 100. * numerator / denominator if denominator else None


def light_records(manifest, role="audit"):
    document = manifest_document(manifest)
    records = {}
    for entry in document["records"]:
        if entry["role"] != role:
            continue
        with np.load((Path(manifest).parent / entry["path"]).resolve(), allow_pickle=False) as values:
            count = len(values["ids"])
            record = CandidateRecord(ids=values["ids"], boxes=values["boxes"], classes=values["classes"],
                                     scores=values["scores"], features=np.zeros((count, 1), dtype=np.float32),
                                     gt_boxes=values["gt_boxes"], gt_classes=values["gt_classes"],
                                     gt_ids=values["gt_ids"], gt_ignore=values["gt_ignore"],
                                     image_id=str(values["image_id"].item()),
                                     image_size=tuple(values["image_size"].tolist()))
        records[record.image_id] = record
    return records, document["dataset"]


class Predictions:
    def __init__(self, directory, methods=None, budgets=None):
        self.directory = Path(directory)
        self.rows = {}
        with (self.directory / "predictions.jsonl").open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if methods and row["method"] not in methods or budgets and int(row["K"]) not in budgets:
                    continue
                own = row.get("own_scores")
                self.rows[(str(row["image_id"]), row["method"], int(row["K"]))] = {
                    "selected": np.asarray(row["selected_indices"], dtype=np.int64),
                    "own": None if own is None else np.asarray(own, dtype=np.float64),
                    "status": row.get("status"), "decode_seconds": row.get("decode_seconds"),
                    "evidence_seconds": row.get("evidence_seconds"), "stage_seconds": row.get("stage_seconds")}

    def get(self, image_id, method, budget):
        return self.rows.get((image_id, method, int(budget)))

    def methods(self):
        return sorted({key[1] for key in self.rows})


class Study:
    def __init__(self, spec, root):
        self.spec, self.root = spec, Path(root)
        self.records, self.heights = {}, {}

    def path(self, key, **values):
        return self.root / self.spec["layout"][key].format(**values)

    def run(self, key, **values):
        path = self.path(key, **values)
        if not path.exists():
            return None
        manifest, directory, _ = run_paths(path)
        return manifest, directory

    def population(self, export, manifest):
        if export not in self.records:
            records, dataset = light_records(manifest)
            iou = self.spec["iou"]
            heights = {image_id: len(maximum_matching(record, None, iou)) for image_id, record in records.items()}
            self.records[export], self.heights[export] = (records, dataset), heights
        return self.records[export], self.heights[export]

    def ids(self, export, manifest, stratum=None):
        (records, _), heights = self.population(export, manifest)
        ids = sorted(records)
        if stratum == "high_pressure":
            chosen = set(high_pressure_ids([{"image_id": i, "H": heights[i]} for i in ids],
                                           self.spec["high_pressure_fraction"]))
            ids = [i for i in ids if i in chosen]
        return ids


def entries(dataset, metric, records, ids, predictions, method, budget, track="membership"):
    result = []
    for image_id in ids:
        record = records[image_id]
        row = predictions.get(image_id, method, budget)
        selected = row["selected"] if row else np.zeros(0, dtype=np.int64)
        payload = {"boxes": record.boxes[selected], "classes": record.classes[selected],
                   "native_scores": record.scores[selected],
                   "own_scores": row["own"] if row and track == "complete" else None}
        result.append(image_entry(dataset, metric, record, payload, track))
    return result


def matched_counts(records, ids, predictions, method, budget, iou=.5):
    counts = []
    for image_id in ids:
        row = predictions.get(image_id, method, budget)
        selected = row["selected"].tolist() if row else []
        counts.append(len(maximum_matching(records[image_id], selected, iou)))
    return np.asarray(counts)


def pooled_shortfall(heights, ids, counts, budget):
    attainable = np.asarray([min(budget, heights[i]) for i in ids])
    return share(float((attainable - counts).sum()), float(attainable.sum()))


def normal_p(estimate, error):
    if error is None or not error > 0:
        return None
    return float(math.erfc(abs(estimate) / error / math.sqrt(2.)))


def linear_contrast(dataset, metric, terms, repeats, seed, z=1.96):
    functions = [(float(coefficient), [metric_function(dataset, metric, values) for values in by_seed])
                 for coefficient, by_seed in terms]
    count, seeds = len(terms[0][1][0]), len(terms[0][1])
    flip = -1. if metric in LOWER_IS_BETTER else 1.

    def evaluate(images, sampled):
        weights = np.bincount(np.asarray(images), minlength=count).astype(np.float64)
        multiplicity = Counter(int(s) for s in sampled)
        positive = negative = 0.
        for coefficient, by_seed in functions:
            value = sum(m * by_seed[s](weights) for s, m in multiplicity.items()) / len(sampled)
            if coefficient * flip > 0:
                positive += abs(coefficient) * value
            else:
                negative += abs(coefficient) * value
        return positive, negative

    result = crossed_bootstrap(count, seeds, evaluate, repeats, seed)
    error = result["bootstrap_standard_error"]
    means = [[f() for f in by_seed] for _, by_seed in functions]
    return {"estimate": result["estimate"], "standard_error": error, "half_width": z * error,
            "p_value": normal_p(result["estimate"], error), "term_means": [float(np.mean(m)) for m in means],
            "term_seeds": means, "images": count, "seeds": seeds, "repeats": repeats, "bootstrap_seed": seed}


def apply_holm(tests, alpha):
    valid = [test for test in tests if test.get("p_value") is not None]
    if valid:
        adjusted = holm([test["p_value"] for test in valid], alpha)
        for test, value, reject in zip(valid, adjusted["adjusted_p"], adjusted["reject"]):
            test.update(holm_p=value, survives_holm=bool(reject))
    return tests


def setting_result(spec, root, key, number=0):
    study = Study(spec, root)
    setting = spec["by_key"][key]
    export, metric, stratum = setting["export"], setting["metric"], setting.get("stratum")
    primary, small, iou = spec["primary_budget"], spec["small_budget"], spec["iou"]
    runs = [(seed, study.run("run", export=export, seed=seed)) for seed in spec["seeds"]]
    runs = [(seed, run) for seed, run in runs if run]
    if not runs:
        return None
    manifest = runs[0][1][0]
    (records, dataset), heights = study.population(export, manifest)
    ids = study.ids(export, manifest, stratum)
    budgets = set(spec["budgets"])
    predictions = [Predictions(run[1], {"dialdet", "local"}, budgets) for _, run in runs]
    result = {"key": key, "setting": setting["setting"], "label": setting["label"],
              "dataset": dataset, "metric": metric, "images": len(ids), "seeds": [seed for seed, _ in runs],
              "one_to_one": setting["one_to_one"], "budgets": {}}
    native_dir = study.path("native", export=export)
    if (native_dir / "predictions.jsonl").exists():
        native = Predictions(native_dir, {"native"}, {primary})
        counts = matched_counts(records, ids, native, "native", primary, iou)
        result["r_N"] = pooled_shortfall(heights, ids, counts, primary)
        result["native"] = metric_function(dataset, metric, entries(dataset, metric, records, ids, native, "native", primary))()
        result["native_invariants"] = invariant_violations(records, ids, heights, native, "native", primary, iou)
        # Exact integer totals; score-greedy assignment is diagnostic, not official AP matching.
        audit = []
        for image_id in ids:
            row = native.get(image_id, "native", primary)
            if row is None:
                raise ValueError(f"Missing native report for {image_id}")
            audit.append(audit_record(records[image_id], row["selected"].tolist(), primary, "native", iou_threshold=iou))
        sums = {field: sum(int(row[field]) for row in audit) for field in
                ("G", "H", "Q", "C", "C_score_greedy", "candidate_absence", "capacity_loss",
                 "allocation_shortfall", "greedy_assignment_loss")}
        sums["total_diagnostic_misses"] = sums["G"] - sums["C_score_greedy"]
        if sums["total_diagnostic_misses"] != sum(sums[name] for name in
                ("candidate_absence", "capacity_loss", "allocation_shortfall", "greedy_assignment_loss")):
            raise AssertionError("Native miss decomposition does not telescope")
        result["native_miss_decomposition"] = {**sums, "images": len(audit), "budget": primary,
                "iou": iou, "matching_convention": "class_consistent_nonignored_score_greedy_diagnostic_not_official_evaluator"}
    repeats, base = spec["bootstrap"]["repeats"], spec["bootstrap"]["seed"]
    for budget in sorted(budgets):
        ours = [entries(dataset, metric, records, ids, p, "dialdet", budget) for p in predictions]
        local = [entries(dataset, metric, records, ids, p, "local", budget) for p in predictions]
        if budget in (primary, small):
            test = linear_contrast(dataset, metric, [(1, ours), (-1, local)], repeats,
                                   base + 1000 * number + budget, spec["bootstrap"]["z"])
            entry = {"S": test["term_means"][0], "L": test["term_means"][1], "S_seeds": test["term_seeds"][0],
                     "L_seeds": test["term_seeds"][1], "delta": test["estimate"], "half_width": test["half_width"],
                     "standard_error": test["standard_error"], "p_value": test["p_value"]}
        else:
            s = [metric_function(dataset, metric, values)() for values in ours]
            l_values = [metric_function(dataset, metric, values)() for values in local]
            flip = -1. if metric in LOWER_IS_BETTER else 1.
            entry = {"S": float(np.mean(s)), "L": float(np.mean(l_values)), "S_seeds": s, "L_seeds": l_values,
                     "delta": flip * (float(np.mean(s)) - float(np.mean(l_values)))}
        if budget == primary:
            attainable = np.asarray([min(budget, heights[i]) for i in ids])
            for method, name in (("dialdet", "r_S"), ("local", "r_L")):
                counts = [matched_counts(records, ids, p, method, budget, iou) for p in predictions]
                rates = [pooled_shortfall(heights, ids, c, budget) for c in counts]
                entry[name], entry[name + "_seeds"] = float(np.mean(rates)), rates
                entry["misses_" + name[-1] + "_seeds"] = [int((attainable - c).sum()) for c in counts]
            entry["invariants"] = {method: sum(invariant_violations(records, ids, heights, p, method, budget, iou)
                                               for p in predictions) for method in ("dialdet", "local")}
        result["budgets"][str(budget)] = entry
    return result


def invariant_violations(records, ids, heights, predictions, method, budget, iou=.5):
    from .metrics import score_order_matching
    violations = 0
    for image_id in ids:
        record = records[image_id]
        row = predictions.get(image_id, method, budget)
        selected = row["selected"].tolist() if row else []
        g = int((~record.gt_ignore).sum())
        h = heights[image_id]
        q = min(budget, h)
        c = len(maximum_matching(record, selected, iou))
        cev = len(score_order_matching(record, selected, iou))
        violations += int(not (g >= h >= q >= c >= cev >= 0) or len(selected) > budget)
    return violations


def regression(results, spec):
    rows = [row for row in results if "r_N" in row and str(spec["primary_budget"]) in row["budgets"]]
    if len(rows) < 3:
        return None
    primary = str(spec["primary_budget"])
    keys = [row["key"] for row in rows]
    x = np.asarray([row["r_N"] for row in rows], dtype=np.float64)
    y = np.asarray([row["budgets"][primary]["r_L"] - row["budgets"][primary]["r_S"] for row in rows], dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (x * x).sum() == 0 or x.std() == 0 or y.std() == 0:
        return None

    def slope(xv, yv):
        return float((xv * yv).sum() / (xv * xv).sum())

    rng = np.random.default_rng(spec["bootstrap"]["seed"])
    draws = []
    for _ in range(spec["bootstrap"]["regression_repeats"]):
        index = rng.integers(0, len(x), len(x))
        if (x[index] ** 2).sum() > 0:
            draws.append(slope(x[index], y[index]))
    level = spec["regression"]["confidence"]
    result = {"settings": keys, "r_N": x.tolist(), "recovered": y.tolist(), "slope": slope(x, y),
              "interval": np.quantile(draws, [(1 - level) / 2, (1 + level) / 2]).tolist(),
              "pearson_r": float(np.corrcoef(x, y)[0, 1]), "replicates": len(draws)}
    without = spec["regression"].get("without")
    if without in keys and len(keys) > 3:
        keep = np.asarray([key != without for key in keys])
        result["without"] = {"setting": without, "slope": slope(x[keep], y[keep]),
                             "pearson_r": float(np.corrcoef(x[keep], y[keep])[0, 1])}
    predicted = spec["regression"].get("predicted")
    keep = np.asarray([key != predicted for key in keys])
    if predicted in keys and keep.sum() > 2 and (x[keep] ** 2).sum() > 0:
        from scipy.stats import t as student
        b = slope(x[keep], y[keep])
        target = keys.index(predicted)
        residual = y[keep] - b * x[keep]
        scale = math.sqrt(float((residual ** 2).sum()) / (keep.sum() - 1))
        spread = student.ppf((1 + level) / 2, keep.sum() - 1) * scale * math.sqrt(1 + x[target] ** 2 / float((x[keep] ** 2).sum()))
        estimate = b * x[target]
        result["leave_out"] = {"setting": predicted, "slope": b, "predicted": float(estimate), "observed": float(y[target]),
                               "prediction_interval": [float(estimate - spread), float(estimate + spread)],
                               "inside": bool(abs(y[target] - estimate) <= spread)}
    return result


def table1(results, spec):
    primary, small = str(spec["primary_budget"]), str(spec["small_budget"])
    alpha = spec["bootstrap"]["alpha"]
    rows = list(results)
    for budget, family in ((primary, "allocation"), (small, "budget")):
        tests = [row["budgets"][budget] for row in rows if budget in row["budgets"]]
        apply_holm(tests, alpha)
    pooled = None
    members = [row for row in rows if row["one_to_one"] and row["dataset"] == "coco" and primary in row["budgets"]]
    if members:
        deltas = [row["budgets"][primary]["delta"] for row in members]
        errors = [row["budgets"][primary]["standard_error"] for row in members]
        estimate = float(np.mean(deltas))
        error = math.sqrt(sum(e * e for e in errors)) / len(errors)
        pooled = {"settings": [row["key"] for row in members], "estimate": estimate, "standard_error": error,
                  "half_width": spec["bootstrap"]["z"] * error, "p_value": normal_p(estimate, error)}
        pooled["survives"] = pooled["p_value"] is not None and pooled["p_value"] <= alpha
    return {"rows": rows, "pooled_one_to_one": pooled}


def render_table1(data, spec):
    primary, small = str(spec["primary_budget"]), str(spec["small_budget"])
    header = ["Dataset", "Detector", "r_N %", "Native", "L", "S", "Δ100 ± w", "Holm", "Δ10", "Holm"]
    body = []
    for row in data["rows"]:
        top, low = row["budgets"].get(primary, {}), row["budgets"].get(small, {})
        body.append([DATASET_NAMES.get(row["dataset"], row["dataset"]), row["label"] + ("°" if row["one_to_one"] else ""),
                     paper(row.get("r_N"), 1), paper(row.get("native")), paper(top.get("L")), paper(top.get("S")),
                     f"{paper(top.get('delta'))} ± {paper(top.get('half_width'))}",
                     "✓" if top.get("survives_holm") else "", paper(low.get("delta")),
                     "✓" if low.get("survives_holm") else ""])
    notes = "Metrics: AP (COCO), AP50 (CrowdHuman), MR−2 (CityPersons, Δ = L − S). ° one-to-one detector."
    pooled = data.get("pooled_one_to_one")
    if pooled:
        notes += f" Pooled one-to-one COCO Δ100: {paper(pooled['estimate'])} ± {paper(pooled['half_width'])}."
    return {"id": "table1", "title": "Table 1. DIAL-Det S against the tuned local rule L on the same evidence", "header": header,
            "rows": body, "notes": notes}


def table2(spec, root):
    study, t2 = Study(spec, root), spec["table2"]
    budget, export = t2["budget"], t2["export"]
    runs = [(seed, study.run("comparison", export=export, seed=seed)) for seed in spec["seeds"]]
    runs = [(seed, run) for seed, run in runs if run]
    if not runs:
        return None
    manifest = runs[0][1][0]
    (records, dataset), _ = study.population(export, manifest)
    ids = study.ids(export, manifest)
    methods = list(t2["methods"])
    predictions = [Predictions(run[1], set(methods), {budget}) for _, run in runs]
    rows = {}
    for method in methods:
        frozen = [entries(dataset, "AP50", records, ids, p, method, budget) for p in predictions]
        values = {"AP50": float(np.mean([metric_function(dataset, "AP50", e)() for e in frozen])),
                  "MR-2": float(np.mean([metric_function(dataset, "MR-2", e)() for e in frozen])),
                  "JI": float(np.mean([metric_function(dataset, "JI", entries(dataset, "JI", records, ids, p, method, budget))()
                                       for p in predictions]))}
        if method in t2["own"]:
            values["own"] = float(np.mean([metric_function(dataset, "AP50", entries(dataset, "AP50", records, ids, p, method,
                                                                                  budget, "complete"))() for p in predictions]))
        seconds = []
        for p in predictions:
            for image_id in ids:
                row = p.get(image_id, method, budget)
                if row and row["decode_seconds"] is not None:
                    extra = row["evidence_seconds"] if method in t2["evidence_methods"] and row["evidence_seconds"] else 0.
                    seconds.append(row["decode_seconds"] + extra)
        values["ms"] = 1000. * float(np.mean(seconds)) if seconds else None
        values["frozen_entries"] = frozen
        rows[method] = values
    tests = []
    repeats, base = spec["bootstrap"]["repeats"], spec["bootstrap"]["seed"] + 50000
    for number, method in enumerate(m for m in methods if m != "dialdet"):
        test = linear_contrast(dataset, "AP50", [(1, rows["dialdet"]["frozen_entries"]), (-1, rows[method]["frozen_entries"])],
                               repeats, base + number, spec["bootstrap"]["z"])
        test.update(method=method, label=t2["methods"][method]["label"])
        tests.append(test)
    apply_holm(tests, spec["bootstrap"]["alpha"])
    for values in rows.values():
        values.pop("frozen_entries")
    for coco_export, column in t2["coco"].items():
        coco_runs = [(seed, study.run("comparison", export=coco_export, seed=seed)) for seed in spec["seeds"]]
        coco_runs = [(seed, run) for seed, run in coco_runs if run]
        if not coco_runs:
            continue
        coco_manifest = coco_runs[0][1][0]
        (coco_records, coco_dataset), _ = study.population(coco_export, coco_manifest)
        coco_ids = study.ids(coco_export, coco_manifest)
        coco_predictions = [Predictions(run[1], set(t2["coco_methods"]), {budget}) for _, run in coco_runs]
        for method in t2["coco_methods"]:
            rows[method][column] = float(np.mean([metric_function(coco_dataset, "AP", entries(
                coco_dataset, "AP", coco_records, coco_ids, p, method, budget))() for p in coco_predictions]))
    return {"rows": rows, "external": tests, "images": len(ids), "seeds": [seed for seed, _ in runs]}


def render_table2(data, spec):
    t2 = spec["table2"]
    columns = list(t2["coco"].values())
    header = ["Evidence", "Decoder", "AP50 frozen", "AP50 own", "MR−2", "JI", "ms"] + columns
    body = []
    for method, info in t2["methods"].items():
        values = data["rows"].get(method, {})
        body.append([info["group"], info["label"], paper(values.get("AP50")), paper(values.get("own")),
                     paper(values.get("MR-2")), paper(values.get("JI")), paper(values.get("ms"))]
                    + [paper(values.get(column)) for column in columns])
    survivors = sum(1 for test in data["external"] if test.get("survives_holm"))
    notes = (f"CrowdHuman focal audit, K = {t2['budget']}, {len(data['seeds'])} seeds; External family: "
             f"{survivors} of {len(data['external'])} DIAL-Det contrasts survive Holm.")
    return {"id": "table2", "title": "Table 2. Decoders on frozen candidates", "header": header, "rows": body, "notes": notes}


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def quantiles(values, points):
    values = np.asarray(values, dtype=np.float64)
    return [float(np.quantile(values, p)) for p in points] if values.size else [None] * len(points)


def certificate_table(entries_):
    statuses = Counter(entry["certificate"]["status"] for entry in entries_)
    total = len(entries_)
    ratios = [100 * e["certificate"]["gate_ratio"] for e in entries_ if e["certificate"]["status"] not in ("rounded_optimum", "fallback")]
    exact = [e for e in entries_ if e["certificate"].get("optimum_solved") is True
             and "returned_optimal" in e["certificate"]]
    requested = [e for e in entries_ if e["certificate"].get("exact_requested") is True]
    attempted = [e for e in entries_ if e["certificate"].get("offline_milp_attempted") is True]
    milp_solved = [e for e in attempted if e["certificate"].get("offline_milp_solved") is True]
    certified = [e for e in exact if e["certificate"]["status"] == "certified"]
    uncertified = [e for e in exact if e["certificate"]["status"] == "uncertified"]
    positive = [e for e in entries_ if e["miss_bound"]["Q"] > 0]
    complete = len(requested) == total
    proven = [e for e in exact if e["certificate"].get("optimum_proof") == "integer_bounds"]
    tolerant = [e for e in exact if e["certificate"].get("optimum_proof") == "milp_tolerance"]
    unproven = [e for e in requested if e["certificate"].get("optimum_solved") is not True]
    return {"images": total,
            "status": {name: share(statuses.get(name, 0), total) for name in ("rounded_optimum", "certified", "uncertified", "fallback")},
            "gate_ratio_percent": dict(zip(("p50", "p90", "p99"), quantiles(ratios, (.5, .9, .99)))),
            "exact_images": len(exact), "exact_optimum": share(sum(e["certificate"]["returned_optimal"] for e in exact), len(exact)),
            "offline_exact_solved_share": share(len(exact), total) if len(requested) == total else None,
            "offline_exact_requested": len(requested), "offline_milp_attempted": len(attempted),
            "offline_milp_solved": len(milp_solved), "offline_milp_solved_share": share(len(milp_solved), len(attempted)),
            "offline_exact_definition": "optimum of the grid objective known: proven by integer bounds, or reported optimal by the offline MILP within its absolute tolerance; denominator all audit images",
            "proven_integer_optimum": len(proven), "proven_integer_optimum_share": share(len(proven), total) if complete else None,
            "milp_optimum_within_tolerance": len(tolerant),
            "milp_optimum_within_tolerance_share": share(len(tolerant), total) if complete else None,
            "incumbent_without_proof": len(unproven), "incumbent_without_proof_share": share(len(unproven), total) if complete else None,
            "milp_tolerance_grid_units": MILP_TOLERANCE_GRID_UNITS,
            "optimum_proof_definition": "integer_bounds: a feasible set attains the certified upper bound in exact integer arithmetic; milp_tolerance: the offline MILP ended optimal and its value holds within milp_tolerance_grid_units of the grid of 2^30; incumbent_without_proof: neither",
            "certified_gap_median": quantiles([100 * e["certificate"]["gate_ratio"] for e in certified], (.5,))[0],
            "true_gap_median": quantiles([100 * e["certificate"]["true_gap_ratio"] for e in certified], (.5,))[0],
            "uncertified_optimal": share(sum(e["certificate"]["returned_optimal"] for e in uncertified), len(uncertified)),
            "miss_bound_nonvacuous": share(sum(e["miss_bound"]["nonvacuous"] for e in positive), len(positive)),
            "miss_bound_mean": float(np.mean([e["miss_bound"]["bound"] for e in entries_])) if entries_ else None,
            "realized_misses_mean": float(np.mean([e["miss_bound"]["Q"] - e["miss_bound"]["C"] for e in entries_])) if entries_ else None}


def workload_table(entries_, soft_target_ms):
    work = [e["workload"] for e in entries_]
    sizes = np.concatenate([np.asarray(w["component_sizes"]) for w in work]) if work else np.zeros(0)
    weighted = np.repeat(sizes, sizes) if sizes.size else sizes
    stages = {}
    totals = []
    for e in entries_:
        seconds = e.get("stage_seconds") or {}
        if all(seconds.get(stage) is not None for stage in ("support", "encoder", "transfer", "allocation", "checking")):
            for stage in ("support", "encoder", "transfer", "allocation", "checking"):
                stages.setdefault(stage, []).append(1000 * seconds[stage])
            totals.append(1000 * sum(seconds[stage] for stage in ("support", "encoder", "transfer", "allocation", "checking")))
    candidates = sum(w["N"] for w in work)
    solver = [w for w in work if "solver_components" in w]
    return {"images": len(work),
            "N_mean": float(np.mean([w["N"] for w in work])) if work else None,
            "N_p99": quantiles([w["N"] for w in work], (.99,))[0],
            "overlap_edges_mean": float(np.mean([w["overlap_edges"] for w in work])) if work else None,
            "rescue_edges_mean": float(np.mean([w["rescue_edges"] for w in work])) if work else None,
            "retained_per_candidate": sum(w["retained_edges"] for w in work) / candidates if candidates else None,
            "components_mean": float(np.mean([w["components"] for w in work])) if work else None,
            "component_size_weighted_median": float(np.median(weighted)) if weighted.size else None,
            "largest_median": quantiles([w["largest"] for w in work], (.5,))[0],
            "largest_p99": quantiles([w["largest"] for w in work], (.99,))[0],
            "enumerated_components": share(sum(w["enumerated_components"] for w in solver), sum(w["solver_components"] for w in solver)),
            "enumerated_candidates": share(sum(w["enumerated_candidates"] for w in solver), sum(w["N"] for w in solver)),
            "split_images": share(sum(w["split"] for w in work), len(work)),
            "lps_median": quantiles([w["lps"] for w in solver], (.5,))[0], "lps_p99": quantiles([w["lps"] for w in solver], (.99,))[0],
            "stages_ms": {stage: float(np.mean(values)) for stage, values in stages.items()},
            "total_ms": {"mean": float(np.mean(totals)) if totals else None, "p99": quantiles(totals, (.99,))[0],
                         "max": float(np.max(totals)) if totals else None},
            "above_soft_target": share(sum(t > soft_target_ms for t in totals), len(totals)),
            "timed_images": len(totals)}


def identity_table(entries_):
    identity = [e["identity"] for e in entries_]
    exchanges = [e["exchanges"] for e in entries_]
    errors = np.concatenate([np.asarray(i["log_mass_errors"], dtype=np.float64) for i in identity]) if identity else np.zeros(0)
    total = lambda name: sum(i[name] for i in identity)
    balanced = [value for i in identity for value in i["object_recall"]]
    return {"images": len(identity),
            "pair_recall": share(total("same_joined"), total("same_pairs")),
            "pair_recall_object_balanced": 100 * float(np.mean(balanced)) if balanced else None,
            "fragmentation": share(total("objects_fragmented"), total("objects_multi")),
            "bridging": share(total("bridging"), total("selected")),
            "merges": share(total("merges"), total("distinct_support")),
            "splits": share(total("splits"), total("same_support")),
            "log_mass_p50": quantiles(errors, (.5,))[0], "log_mass_p90": quantiles(errors, (.9,))[0],
            "log_mass_units": int(errors.size),
            "mass_robust": share(sum(x["robust"] for x in exchanges), sum(x["exchanges"] for x in exchanges))}


def outcome_shortfall(outcomes):
    attainable = sum(o["Q"] for o in outcomes)
    return share(sum(o["Q"] - o["C"] for o in outcomes), attainable)


def outcome_misses(outcomes):
    return int(sum(o["Q"] - o["C"] for o in outcomes))


def budget_table(entries_, budgets):
    result = {}
    for budget in budgets:
        rows = [e["budgets"][str(budget)] for e in entries_ if str(budget) in e.get("budgets", {})]
        if not rows:
            continue
        attainable = sum(r["Q"] for r in rows)
        admissions, replacements = sum(r["admissions"] for r in rows), sum(r["replacements"] for r in rows)
        result[str(budget)] = {"images": len(rows), "binding": share(sum(r["binding"] for r in rows), len(rows)),
                               "full": share(sum(r["full"] for r in rows), len(rows)),
                               "admissions": share(admissions, attainable), "replacements": share(replacements, attainable),
                               "replacement_share": share(replacements, admissions + replacements),
                               "refill": share(sum(r["refilled"] for r in rows), sum(r["freed"] for r in rows)),
                               "removals_per_image": float(np.mean([r["removals"] for r in rows]))}
    return result


def mechanism_results(spec, root):
    study, mech = Study(spec, root), spec["mechanisms"]
    export, metric, budget = mech["export"], mech["metric"], mech["budget"]
    cache = {}

    def cell(name):
        if name in cache:
            return cache[name]
        variant, method = mech["cells"][name]
        layout = mech["variants"][variant].get("layout", "mechanism")
        runs = [study.run(layout, export=export, variant=variant, seed=seed) for seed in spec["seeds"]]
        if not all(runs):
            cache[name] = None
            return None
        (records, dataset), _ = study.population(export, runs[0][0])
        ids = study.ids(export, runs[0][0])
        cache[name] = (dataset, [entries(dataset, metric, records, ids, Predictions(run[1], {method}, {budget}), method, budget)
                                 for run in runs])
        return cache[name]

    cells = {}
    for name in mech["cells"]:
        value = cell(name)
        if value:
            cells[name] = float(np.mean([metric_function(value[0], metric, e)() for e in value[1]]))
    contrasts = []
    for number, contrast in enumerate(mech["contrasts"]):
        values = [cell(name) for _, name in contrast["terms"]]
        if not all(values):
            continue
        dataset = values[0][0]
        test = linear_contrast(dataset, metric, [(c, v[1]) for (c, _), v in zip(contrast["terms"], values)],
                               spec["bootstrap"]["repeats"], spec["bootstrap"]["seed"] + 70000 + number, spec["bootstrap"]["z"])
        test.update(name=contrast["name"], label=contrast["label"], test=contrast["test"])
        test.pop("term_seeds")
        contrasts.append(test)
    apply_holm([c for c in contrasts if c["test"]], spec["bootstrap"]["alpha"])
    return {"cells": cells, "contrasts": contrasts}


def risk_results(spec, root):
    study, risk = Study(spec, root), spec["risk"]
    directory = study.path("risk")
    report_path, records_path = directory / "report" / "RISK_REPORT.json", directory / "collection" / "policy_records.json"
    if not records_path.exists():
        return None
    policies = json.loads(records_path.read_text())
    alpha, hypotheses = risk["alpha"], risk["hypotheses"]
    bound = lambda values: empirical_bernstein(values, alpha, hypotheses)
    family = []
    for policy in policies:
        waste, shortfall = bound([r["waste"] for r in policy["records"]]), bound([r["shortfall"] for r in policy["records"]])
        family.append({"rho": float(policy["rho"]), "lam": float(policy["lam"]), "waste_upper": waste["upper"],
                       "shortfall_upper": shortfall["upper"],
                       "feasible": waste["upper"] <= risk["targets"]["waste"] and shortfall["upper"] <= risk["targets"]["shortfall"]})
    status, source = None, None
    scores_path = directory / "development" / "development_scores.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        chosen, feasible, status, source = report.get("selected") or {}, report.get("n_feasible"), report.get("status"), "risk report"
    elif scores_path.exists():
        scores = {(float(e["rho"]), float(e["lam"])): float(e["score"]) for e in json.loads(scores_path.read_text())}
        candidates = [f for f in family if f["feasible"]]
        best = max(candidates, key=lambda f: (scores[(f["rho"], f["lam"])], -f["rho"], -f["lam"])) if candidates else None
        chosen, feasible, source = best or {}, len(candidates), "development scores"
    else:
        return {"family": family, "selected": None}
    if not chosen:
        return {"family": family, "selected": None, "n_feasible": feasible, "status": status}
    target = (float(chosen["rho"]), float(chosen["lam"]))
    policy = next(p for p in policies if (float(p["rho"]), float(p["lam"])) == target)
    rows = policy["records"]
    fraction = spec["high_pressure_fraction"]
    hp = set(high_pressure_ids([{"image_id": str(r["image_id"]), "H": int(r["H"])} for r in rows], fraction))
    audit = {}
    focal = spec["focal"]
    run = study.run("run", export=focal, seed=spec["deployed_seed"])
    if run:
        (records, _), heights = study.population(focal, run[0])
        predictions = Predictions(run[1], {"dialdet"}, {risk["budget"]})
        ids = sorted(records)
        audit_hp = set(high_pressure_ids([{"image_id": i, "H": heights[i]} for i in ids], fraction))
        waste, shortfall, hp_shortfall = [], [], []
        for image_id in ids:
            row = predictions.get(image_id, "dialdet", risk["budget"])
            selected = row["selected"].tolist() if row else []
            c = len(maximum_matching(records[image_id], selected, spec["iou"]))
            q = min(risk["budget"], heights[image_id])
            waste.append((len(selected) - c) / risk["budget"])
            shortfall.append((q - c) / q if q else 0.)
            if image_id in audit_hp:
                hp_shortfall.append(shortfall[-1])
        audit = {"waste": float(np.mean(waste)), "shortfall": float(np.mean(shortfall)),
                 "shortfall_hp": float(np.mean(hp_shortfall)) if hp_shortfall else None, "images": len(ids),
                 "hp_images": len(hp_shortfall)}
    return {"selected": {"rho": target[0], "lam": target[1]}, "n_feasible": feasible, "status": status,
            "selection_source": source, "family": family,
            "waste": bound([r["waste"] for r in rows]), "shortfall": bound([r["shortfall"] for r in rows]),
            "shortfall_hp": bound([r["shortfall"] for r in rows if str(r["image_id"]) in hp]),
            "targets": risk["targets"], "audit": audit}


def diagnostic_results(spec, root):
    study, d = Study(spec, root), spec["diagnostics"]
    focal, seed = spec["focal"], spec["deployed_seed"]
    deployed = read_jsonl(study.path("diagnostics", export=focal, seed=seed))
    timing = read_jsonl(study.path("timing_diagnostics", export=focal))
    result = {"certificates": certificate_table(deployed) if deployed else None,
              "workload": workload_table(timing or deployed, d["soft_target_ms"]) if (timing or deployed) else None,
              "identity": {}, "oracle": {}, "corruption": {}}
    if result["workload"] is not None and not timing:
        # Keep structural statistics but never substitute non-dedicated timing for the A100 protocol.
        result["workload"].update(stages_ms={}, total_ms={"mean": None, "p99": None, "max": None},
                                  above_soft_target=None, timed_images=0)
    # Compare rho=0 and rho=.08 only for paired, registered populations with the same model and evidence.
    price_rows = read_jsonl(study.path("mechanism_diagnostics", variant="no_price", seed=seed))
    if deployed and price_rows:
        full_run = study.path("run", export=focal, seed=seed)
        no_price_run = study.path("mechanism", variant="no_price", export=focal, seed=seed)
        fm, fp, fr = run_paths(full_run)
        pm, pp, pr = run_paths(no_price_run)
        fi = json.loads((fp / "INFERENCE.json").read_text())
        pi = json.loads((pp / "INFERENCE.json").read_text())
        if fr["manifest_sha256"] != pr["manifest_sha256"] or fi["checkpoint_sha256"] != pi["checkpoint_sha256"]:
            raise ValueError("Price comparison needs identical candidate manifest and checkpoint")
        fs, ps = dict(fi["solver"]), dict(pi["solver"])
        if fs.pop("rho") != .08 or ps.pop("rho") != 0 or fs != ps:
            raise ValueError("Price comparison changes more than rho")
        left = {str(e["image_id"]): e for e in deployed}
        right = {str(e["image_id"]): e for e in price_rows}
        if set(left) != set(right) or len(left) != len(deployed) or len(right) != len(price_rows):
            raise ValueError("Price comparison population mismatch")
        if any(a["K"] != b["K"] or a["miss_bound"]["Q"] != b["miss_bound"]["Q"]
               for a, b in ((left[k], right[k]) for k in left)):
            raise ValueError("Price comparison budgets or attainability differ")
        # Re-read per-image evidence arrays and require identical quality/affinity/mass.
        def primary(directory):
            return {str(r["image_id"]): r for r in read_jsonl(directory / "predictions.jsonl")
                    if r["method"] == "dialdet" and int(r["K"]) == spec["primary_budget"]}
        lp, rp = primary(fp), primary(pp)
        if set(lp) != set(left) or set(rp) != set(right):
            raise ValueError("Price comparison prediction coverage mismatch")
        for key in left:
            with np.load(fp / lp[key]["evidence"], allow_pickle=False) as a, np.load(pp / rp[key]["evidence"], allow_pickle=False) as b:
                if any(not np.array_equal(a[field], b[field]) for field in ("candidate_ids", "q", "r", "d")):
                    raise ValueError("Price comparison evidence differs: " + key)
        unmatched = lambda e: int(e["identity"]["selected"]) - int(e["miss_bound"]["C"])
        full_count = sum(unmatched(e) for e in left.values())
        zero_count = sum(unmatched(e) for e in right.values())
        result["price_unmatched"] = {"images": len(left), "seed": seed, "budget": spec["primary_budget"],
                "full_count": full_count, "no_price_count": zero_count,
                "difference_per_image": (zero_count-full_count)/len(left),
                "definition": "selected minus maximum matching; rho=0 minus rho=.08; fixed evidence"}
    for variant in d["identity_variants"]:
        path = (study.path("diagnostics", export=focal, seed=seed) if variant == "full"
                else study.path("mechanism_diagnostics", variant=variant, seed=seed))
        rows = read_jsonl(path)
        if rows:
            result["identity"][variant] = identity_table(rows)
    if deployed and "oracle" in deployed[0]:
        complete_oracles = [name for name in d["oracles"] if all(name in e.get("oracle", {}) for e in deployed)]
        result["oracle"] = {name: outcome_shortfall([e["oracle"][name] for e in deployed]) for name in complete_oracles}
        result["oracle_misses"] = {name: outcome_misses([e["oracle"][name] for e in deployed]) for name in complete_oracles}
        result["oracle_exact_solved_images"] = sum(e.get("oracle_exact_solved") is True for e in deployed)
    for label, variant in d["corruption_variants"].items():
        path = (study.path("diagnostics", export=focal, seed=seed) if variant == "full"
                else study.path("mechanism_diagnostics", variant=variant, seed=seed))
        rows = [e for e in read_jsonl(path) if "corruption" in e]
        if rows:
            result["corruption"][label] = {key: outcome_shortfall([e["corruption"][key] for e in rows])
                                           for key in sorted(rows[0]["corruption"])}
            result.setdefault("corruption_misses", {})[label] = {key: outcome_misses([e["corruption"][key] for e in rows])
                                                                 for key in sorted(rows[0]["corruption"])}
    pooled = []
    for s in spec["seeds"]:
        pooled += read_jsonl(study.path("diagnostics", export=focal, seed=s))
    result["budgets"] = budget_table(pooled, spec["budgets"])
    return result


def clone_results(spec, root):
    study, clone = Study(spec, root), spec["clone"]
    result = {}
    for variant, info in clone["variants"].items():
        documents = [json.loads(p.read_text()) for p in (study.path("clone", variant=variant, seed=s) for s in spec["seeds"]) if p.exists()]
        if documents:
            result[variant] = {"label": info["label"], "seeds": len(documents),
                               "differences": {str(c): float(np.mean([d["differences"][str(c)] for d in documents])) for c in clone["copies"]},
                               "values": {str(c): float(np.mean([d["values"][str(c)] for d in documents])) for c in clone["copies"]}}
    return result


def dense_results(spec, root):
    study = Study(spec, root)
    documents = [json.loads(p.read_text()) for p in (study.path("dense", seed=s) for s in spec["seeds"]) if p.exists()]
    if not documents:
        return None
    result = {}
    for size in map(str, spec["dense_groups"]["sizes"]):
        result[size] = {}
        for method in documents[0]["methods"]:
            values = [d["results"][size][method]["matched_share"] for d in documents
                      if d["results"].get(size, {}).get(method, {}).get("matched_share") is not None]
            groups = documents[0]["results"].get(size, {}).get(method, {}).get("groups", 0)
            result[size][method] = {"matched_share": 100 * float(np.mean(values)) if values else None, "groups": groups}
    return result


def table_spec_rows(spec):
    from .decoders import DECODERS, decoder_grid
    tables = []
    families = [[f["label"], str(f["size"]), f["statistic"]] for f in spec["families"].values()]
    tables.append({"id": "tableE3", "title": "Table E3. Test families; Holm at α = .05 within each family",
                   "header": ["Family", "Tests", "Members"], "rows": families, "notes": "From configs/tables.json."})
    grids = []
    for name in DECODERS:
        grid = decoder_grid(name)
        keys = sorted({key for entry in grid for key in entry})
        values = "; ".join(f"{key} ∈ {{{', '.join(paper(v, 3) if isinstance(v, float) else str(v) for v in sorted({entry[key] for entry in grid if key in entry}))}}}"
                           for key in keys)
        grids.append([DECODERS[name]["label"], str(len(grid)), values])
    tables.append({"id": "tableE2", "title": "Table E2. Development grids", "header": ["Decoder", "Configurations", "Grid"],
                   "rows": grids, "notes": "From dialdet.decoders.decoder_grid."})
    full = json.loads((ROOT / "configs" / "ablations" / "full.json").read_text())
    solver, model, training = full["solver"], full["model"], full["training"]
    b2 = [["Support", f"overlap edges at IoU ≥ {paper(model['overlap_threshold'])}; rescue: top-{model['rescue_k']} cosine neighbours inside gate ≤ {model['distance_gate']}"],
          ["Encoder", f"{model['appearance_dim']}-channel projection, {model['class_embedding_dim']}-channel class embedding; {model['layers']} layers; {model['heads']} heads"],
          ["Training", f"β = {paper(training['beta'])}, γ = {paper(training['gamma'])}; learning rate {training['learning_rate']}, weight decay {training['weight_decay']}"],
          ["Objective", f"(ρ, η, λ, p, θ) = ({paper(solver['rho'])}, {paper(solver['eta'])}, {solver['lam']}, {solver['p']:g}, {paper(solver['theta'])})"],
          ["Search", f"enumerate components with ≤ {solver['exact_limit']} candidates; width-{solver['beam_width']} beam; split above {solver['split_limit']}"],
          ["Gate", f"certified iff gap ≤ {100 * solver['cert_fraction']:g}% of max(B + ε, 1); fallback threshold {solver['fallback_threshold']}"],
          ["Budgets", f"K ∈ {{{', '.join(map(str, spec['budgets']))}}}; deployed K = {spec['primary_budget']}"],
          ["Risk", f"24 pairs; targets ({paper(spec['risk']['targets']['waste'])}, {paper(spec['risk']['targets']['shortfall'])}); α = {paper(spec['risk']['alpha'])}; J = {spec['risk']['hypotheses']}"],
          ["Statistics", f"paired crossed image–seed bootstrap, B = {spec['bootstrap']['repeats']:,}; slope interval {spec['bootstrap']['regression_repeats']:,} replicates"]]
    tables.append({"id": "tableB2", "title": "Table B2. Configuration manifest", "header": ["Stage", "Setting"], "rows": b2,
                   "notes": "From configs/ablations/full.json and configs/tables.json."})
    return tables


def certificate_record_table(spec, root):
    study = Study(spec, root)
    run = study.run("run", export=spec["focal"], seed=spec["deployed_seed"])
    if not run:
        return None
    directory = run[1]
    certificates = sorted((directory / "certificates").glob("*.json")) if (directory / "certificates").exists() else []
    if not certificates:
        return None
    document = json.loads(certificates[0].read_text())
    rows = [[key, type(value).__name__] for key, value in document.items()]
    return {"id": "tableD1", "title": "Table D1. Certificate record exported for every image", "header": ["Field", "Type"],
            "rows": rows, "notes": f"Fields of {certificates[0].name}; {len(certificates)} records in the focal audit run."}


def render_extended(results, spec):
    tables = []
    risk = results.get("risk")
    if risk and risk.get("selected"):
        targets = risk["targets"]
        audit = risk.get("audit", {})
        rows = []
        for label, key, target, audit_key in (("Waste, all", "waste", targets["waste"], "waste"),
                                              ("Shortfall, all", "shortfall", targets["shortfall"], "shortfall"),
                                              ("Shortfall, HP", "shortfall_hp", None, "shortfall_hp")):
            b = risk[key]
            rows.append([label, f"{b['n']:,}", paper(b["mean"], 3), paper(b["sample_variance"], 4), paper(b["upper"], 3),
                         paper(target), paper(audit.get(audit_key), 3)])
        tables.append({"id": "tableF1", "title": "Table F1. Risk audit, complete policy", "header": ["Risk", "n", "mean", "s²", "U", "target", "audit"],
                       "rows": rows, "notes": f"Selected (ρ, λ) = ({paper(risk['selected']['rho'])}, {risk['selected']['lam']}); feasible configurations: {risk['n_feasible']}."})
    diag = results.get("diagnostics") or {}
    cert = diag.get("certificates")
    if cert:
        s, g = cert["status"], cert["gate_ratio_percent"]
        rows = [["Rounded optimum", "audit images", f"{paper(s['rounded_optimum'], 1)}%"],
                ["Certified within the gate", "audit images", f"{paper(s['certified'], 1)}%"],
                ["Uncertified, S returned", "audit images", f"{paper(s['uncertified'], 2)}%"],
                ["Fallback to L", "audit images", f"{paper(s['fallback'], 2)}%"],
                ["Gate ratio p50 / p90 / p99", "images not rounded optima", f"{paper(g['p50'])} / {paper(g['p90'])} / {paper(g['p99'], 1)}%"],
                ["Exact optimum obtained off line by (D.1)", "audit images", f"{paper(cert['offline_exact_solved_share'], 1)}%"],
                ["Of these, proven by integer bounds", "audit images", f"{paper(cert['proven_integer_optimum_share'], 1)}%"],
                ["Of these, from the MILP within its tolerance", "audit images", f"{paper(cert['milp_optimum_within_tolerance_share'], 1)}%"],
                ["Incumbent without proof of optimality", "audit images", f"{paper(cert['incumbent_without_proof_share'], 2)}%"],
                ["Returned set optimal", "images with an exact optimum", f"{paper(cert['exact_optimum'], 1)}%"],
                ["Certified gap vs. true gap, median", "certified images", f"{paper(cert['certified_gap_median'])} vs. {paper(cert['true_gap_median'])}%"],
                ["Returned set optimal", "uncertified images", f"{paper(cert['uncertified_optimal'], 0)}%"],
                ["Miss bound (C.6) non-vacuous", "audit images with Q > 0", f"{paper(cert['miss_bound_nonvacuous'], 1)}%"],
                ["Miss bound vs. realized misses, mean", "audit images", f"{paper(cert['miss_bound_mean'], 1)} vs. {paper(cert['realized_misses_mean'])}"]]
        tables.append({"id": "tableF2", "title": "Table F2. Certificate statistics on the audit split", "header": ["Quantity", "Population", "Value"],
                       "rows": rows, "notes": ""})
    work = diag.get("workload")
    if work:
        st, total = work["stages_ms"], work["total_ms"]
        rows = [["Candidates N: mean / p99", f"{paper(work['N_mean'], 0)} / {paper(work['N_p99'], 0)}"],
                ["Support edges, overlap / rescue: mean", f"{work['overlap_edges_mean']:,.0f} / {work['rescue_edges_mean']:,.0f}"],
                ["Retained edges per candidate", paper(work["retained_per_candidate"], 1)],
                ["Components per image: mean", paper(work["components_mean"], 0)],
                ["Component size, candidate-weighted median", paper(work["component_size_weighted_median"], 0)],
                ["Largest component: median / p99", f"{paper(work['largest_median'], 0)} / {paper(work['largest_p99'], 0)}"],
                ["Enumerated: components / candidates", f"{paper(work['enumerated_components'], 1)} / {paper(work['enumerated_candidates'], 0)}%"],
                ["Images with a component split", f"{paper(work['split_images'], 1)}%"],
                ["LPs per image: median / p99", f"{paper(work['lps_median'], 0)} / {paper(work['lps_p99'], 0)}"],
                ["Support / encoder / transfer (ms, mean)", " / ".join(paper(st.get(k)) for k in ("support", "encoder", "transfer"))],
                ["Allocation / checking (ms, mean)", " / ".join(paper(st.get(k)) for k in ("allocation", "checking"))],
                ["Total (ms): mean / p99 / max", f"{paper(total['mean'])} / {paper(total['p99'])} / {paper(total['max'], 1)}"],
                [f"Share above the {spec['diagnostics']['soft_target_ms']:g} ms soft target", f"{paper(work['above_soft_target'], 1)}%"]]
        tables.append({"id": "tableF3", "title": "Table F3. Workload and latency, focal setting, audit split",
                       "header": ["Quantity", "Value"], "rows": rows, "notes": f"{work['timed_images']} timed images."})
    identity = diag.get("identity")
    if identity:
        rows = []
        for variant, label in spec["diagnostics"]["identity_variants"].items():
            v = identity.get(variant)
            if v:
                rows.append([label, paper(v["pair_recall"], 1), paper(v["fragmentation"], 1), paper(v["bridging"], 1),
                             paper(v["merges"], 1), paper(v["splits"], 1), f"{paper(v['log_mass_p50'])} / {paper(v['log_mass_p90'])}",
                             paper(v["mass_robust"], 1)])
        tables.append({"id": "tableF4", "title": "Table F4. Identity-evidence diagnostics (%, log-mass error in nats)",
                       "header": ["Model", "pair recall", "fragment.", "bridging", "merges", "splits", "|e_u| p50 / p90", "mass-robust"],
                       "rows": rows, "notes": ""})
    budgets, settings = diag.get("budgets"), {row["key"]: row for row in results.get("settings", [])}
    if budgets:
        focal, hp = settings.get(spec["focal"]), settings.get(spec["high_pressure_gain_setting"])
        rows = []
        for budget in spec["budgets"]:
            b = budgets.get(str(budget))
            if not b:
                continue
            gain = focal["budgets"].get(str(budget), {}).get("delta") if focal else None
            hp_gain = hp["budgets"].get(str(budget), {}).get("delta") if hp else None
            rows.append([str(budget), paper(b["binding"], 1), paper(b["full"], 1), paper(b["admissions"]), paper(b["replacements"]),
                         paper(b["replacement_share"], 0), paper(b["refill"], 0), paper(gain), paper(hp_gain)])
        tables.append({"id": "tableF5", "title": "Table F5. Budget sweep with evidence fixed",
                       "header": ["K", "H > K %", "|S| = K %", "admissions %", "replacements %", "replacement share %", "refill %",
                                  "ΔAP50 CrowdHuman", "ΔAP COCO-HP"], "rows": rows,
                       "notes": "Admissions and replacements as % of ΣQ; pooled over the five seeds."})
    focal = settings.get(spec["focal"])
    if focal:
        top, low = focal["budgets"][str(spec["primary_budget"])], focal["budgets"][str(spec["small_budget"])]
        rows = []
        for index, seed in enumerate(focal["seeds"]):
            rows.append([str(seed), paper(top["L_seeds"][index]), paper(top["S_seeds"][index]),
                         paper(top["S_seeds"][index] - top["L_seeds"][index]), paper(low["S_seeds"][index] - low["L_seeds"][index])])
        l, s = np.asarray(top["L_seeds"]), np.asarray(top["S_seeds"])
        d10 = np.asarray(low["S_seeds"]) - np.asarray(low["L_seeds"])
        rows.append(["mean", paper(l.mean()), paper(s.mean()), paper((s - l).mean()), paper(d10.mean())])
        if len(l) > 1:
            rows.append(["SD", paper(l.std(ddof=1)), paper(s.std(ddof=1)), paper((s - l).std(ddof=1)), paper(d10.std(ddof=1))])
        tables.append({"id": "tableF6", "title": "Table F6. Focal CrowdHuman R50-FPN by encoder seed (AP50)",
                       "header": ["Seed", "L", "S", "Δ100", "Δ10"], "rows": rows, "notes": "L is tuned per seed on development."})
    return tables


def render_mechanisms(results, spec):
    mech = results.get("mechanisms")
    tables = []
    if not mech:
        return tables
    rows = [[name, paper(value)] for name, value in mech["cells"].items()]
    tables.append({"id": "factorial_cells", "title": "Mechanism cells (focal AP50, K = 100, five-seed mean)",
                   "header": ["Cell", "AP50"], "rows": rows, "notes": "F/Q objective, S/G search, on/off mass loss."})
    rows = [[c["label"], paper(c["estimate"]), paper(c["half_width"]), "–" if not c["test"] else ("✓" if c.get("survives_holm") else "")]
            for c in mech["contrasts"]]
    tables.append({"id": "mechanism_contrasts", "title": "Mechanism family (Table E3), paired crossed bootstrap",
                   "header": ["Contrast", "ΔAP50", "w", "Holm"], "rows": rows, "notes": "– marks a reported contrast outside the family."})
    diag = results.get("diagnostics") or {}
    if diag.get("oracle"):
        rows = [[label, f"{diag['oracle_misses'].get(name):,}", paper(diag["oracle"].get(name))]
                for name, label in spec["diagnostics"]["oracles"].items()]
        tables.append({"id": "oracle", "title": "Oracle sequence: allocation shortfall Q − C", "header": ["Evidence", "Q − C", "(Q − C)/Q %"],
                       "rows": rows, "notes": "Geometry and scores fixed; deployed encoder."})
    if diag.get("corruption"):
        keys = sorted({key for values in diag["corruption"].values() for key in values})
        labels = list(spec["diagnostics"]["corruption_variants"])
        rows = [[key] + [f"{diag['corruption_misses'].get(label, {}).get(key, 0):,} ({paper(diag['corruption'].get(label, {}).get(key))}%)"
                         for label in labels] for key in keys]
        tables.append({"id": "corruption", "title": "Corruption test: Q − C (pooled shortfall %), kind@share",
                       "header": ["Corruption"] + labels, "rows": rows, "notes": ""})
    if results.get("clone"):
        copies = [str(c) for c in spec["clone"]["copies"]]
        rows = [[v["label"]] + [paper(v["differences"][c], 2, True) for c in copies] for v in results["clone"].values()]
        tables.append({"id": "clone", "title": "Clone test: ΔAP50 against one copy", "header": ["Variant"] + [f"b = {c}" for c in copies],
                       "rows": rows, "notes": ""})
    if results.get("dense_groups"):
        sizes = [str(s) for s in spec["dense_groups"]["sizes"]]
        methods = list(next(iter(results["dense_groups"].values())))
        labels = {**{m: info["label"] for m, info in spec["table2"]["methods"].items()}}
        rows = [[labels.get(m, m)] + [paper(results["dense_groups"][s][m]["matched_share"], 1) for s in sizes] for m in methods]
        rows.append(["groups"] + [str(results["dense_groups"][s][methods[0]]["groups"]) for s in sizes])
        tables.append({"id": "dense_groups", "title": "Dense-group test: share of the b persons matched, %",
                       "header": ["Method"] + [f"b = {s}" for s in sizes], "rows": rows, "notes": ""})
    reg = results.get("regression")
    if reg:
        rows = [["slope through the origin", paper(reg["slope"], 3), f"[{paper(reg['interval'][0], 3)}, {paper(reg['interval'][1], 3)}]"],
                ["Pearson r", paper(reg["pearson_r"]), ""]]
        if reg.get("without"):
            rows.append([f"without {reg['without']['setting']}", paper(reg["without"]["slope"], 3), f"r = {paper(reg['without']['pearson_r'])}"])
        if reg.get("leave_out"):
            lo = reg["leave_out"]
            rows.append([f"{lo['setting']} predicted / observed", f"{paper(lo['predicted'])} / {paper(lo['observed'])}",
                         f"[{paper(lo['prediction_interval'][0])}, {paper(lo['prediction_interval'][1])}]"])
        tables.append({"id": "heterogeneity", "title": "Heterogeneity: recovered rate r_L − r_S on r_N", "header": ["Quantity", "Value", "Interval"],
                       "rows": rows, "notes": f"{reg['replicates']:,} bootstrap replicates over settings."})
    return tables


def markdown(table):
    lines = [f"## {table['title']}", "", "| " + " | ".join(table["header"]) + " |",
             "|" + "|".join("---" if i < 2 else "---:" for i in range(len(table["header"]))) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in table["rows"]]
    if table.get("notes"):
        lines += ["", table["notes"]]
    return "\n".join(lines) + "\n"


def latex(table):
    escape = lambda text: (text.replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")
                           .replace("_", "\\_").replace("Δ", "$\\Delta$").replace("±", "$\\pm$").replace("−", "$-$")
                           .replace("✓", "$\\checkmark$").replace("≥", "$\\geq$").replace("≤", "$\\leq$").replace("°", "$^\\circ$"))
    columns = "l" * 2 + "r" * (len(table["header"]) - 2)
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(escape(h) for h in table["header"]) + " \\\\", "\\midrule"]
    lines += [" & ".join(escape(cell) for cell in row) + " \\\\" for row in table["rows"]]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


SYNTHETIC_NOTE = "Synthetic execution check: every run comes from synthetic candidates. These numbers are not detection-benchmark results."


def synthetic_runs(root):
    for path in sorted(Path(root).rglob("RUN.json")):
        if ".previous_" in str(path):
            continue
        try:
            document = json.loads(path.read_text())
        except ValueError:
            continue
        if isinstance(document, dict) and document.get("is_synthetic") is True:
            return True
    return False


def write_tables(tables, output, synthetic=False):
    output = Path(output)
    for folder in ("csv", "latex"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    for table in tables:
        with (output / "csv" / f"{table['id']}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(table["header"])
            writer.writerows(table["rows"])
        (output / "latex" / f"{table['id']}.tex").write_text(("% " + SYNTHETIC_NOTE + "\n" if synthetic else "") + latex(table))
    (output / "TABLES.md").write_text("# DIAL-Det tables\n\n" + ("> " + SYNTHETIC_NOTE + "\n\n" if synthetic else "")
                                      + "\n".join(markdown(table) for table in tables))


def _setting_worker(arguments):
    spec, root, key, number = arguments
    return setting_result(spec, root, key, number)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def make_tables(root, output, specification=None, workers=1, only=None, log=print):
    spec = load_specification(specification)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    keys = [s["key"] for s in spec["settings"] if not only or s["key"] in only]
    jobs = [(spec, str(root), key, number) for number, key in enumerate(keys)]
    if workers > 1:
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            settings = pool.map(_setting_worker, jobs)
    else:
        settings = []
        for job in jobs:
            settings.append(_setting_worker(job))
            log(f"[TABLES] setting {job[2]} done", flush=True)
    settings = [row for row in settings if row]
    synthetic = synthetic_runs(root)
    results = {"schema": "dialdet-table-values-v1", "runs": str(Path(root).resolve()), "is_synthetic": synthetic, "settings": settings}
    results["table1"] = table1(settings, spec)
    results["regression"] = regression(settings, spec)
    log("[TABLES] Table 1 and the heterogeneity regression done", flush=True)
    results["table2"] = table2(spec, root)
    log("[TABLES] Table 2 done", flush=True)
    results["mechanisms"] = mechanism_results(spec, root)
    log("[TABLES] mechanism family done", flush=True)
    results["risk"] = risk_results(spec, root)
    results["diagnostics"] = diagnostic_results(spec, root)
    results["clone"] = clone_results(spec, root)
    results["dense_groups"] = dense_results(spec, root)
    log("[TABLES] appendix tables done", flush=True)
    tables = [render_table1(results["table1"], spec)]
    if results["table2"]:
        tables.append(render_table2(results["table2"], spec))
    tables += render_extended(results, spec) + render_mechanisms(results, spec) + table_spec_rows(spec)
    record_table = certificate_record_table(spec, root)
    if record_table:
        tables.append(record_table)
    results = clean(results)
    atomic_json(output / "tables.json", results)
    write_tables(tables, output, synthetic)
    summary = {"tables": [table["id"] for table in tables], "output": str(output.resolve()),
               "settings": len(settings), "is_synthetic": synthetic}
    atomic_json(output / "TABLES.json", summary)
    return summary
