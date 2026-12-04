from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import atomic_json, bbox_iou, load_manifest, manifest_document, record_hash, sha256_file
from .metrics import high_pressure_ids, maximum_matching

NATIVE_TYPES = ("nms", "set_nms", "topk")
REPORT_SCHEMA = "dialdet-native-report-v1"
DETECTORS_FILE = Path(__file__).resolve().parents[1] / "configs" / "detectors.json"
TORCHVISION_EXPORTER = "torchvision_fasterrcnn_pre_final_nms"


def load_detectors(path=None):
    document = json.loads(Path(path or DETECTORS_FILE).read_text())
    if document.get("schema") != "dialdet-detectors-v1":
        raise ValueError("expected a dialdet-detectors-v1 specification")
    return document


def validate_native(spec):
    if not isinstance(spec, dict) or spec.get("type") not in NATIVE_TYPES:
        raise ValueError(f"a native decoder has a type in {NATIVE_TYPES}")
    if spec["type"] in ("nms", "set_nms") and not 0 < float(spec.get("iou", -1)) <= 1:
        raise ValueError("an NMS native decoder needs an IoU threshold in (0,1]")
    if spec["type"] == "set_nms" and int(spec.get("set_divisor", 0)) < 1:
        raise ValueError("a set-NMS native decoder needs a positive set_divisor")
    if "max_detections" in spec and int(spec["max_detections"]) < 1:
        raise ValueError("max_detections must be positive")
    return spec


def native_decoder(record, fallback=None):
    contract = record.metadata.get("export_contract") or {}
    spec = contract.get("native_decoder") or record.metadata.get("native_decoder") or fallback
    if spec is None and record.metadata.get("exporter") == TORCHVISION_EXPORTER:
        spec = {"type": "nms", "iou": .5, "class_aware": True, "max_detections": 100}
    if spec is None:
        raise ValueError(f"image {record.image_id}: give the export's detector to name its native decoder")
    return validate_native(spec)


def native_select(record, budget, spec=None):
    spec = validate_native(spec or native_decoder(record))
    if isinstance(budget, (bool, np.bool_)) or int(budget) < 0:
        raise ValueError("a nonnegative report cap is required")
    limit = min(int(budget), int(spec.get("max_detections", budget)))
    order = sorted(range(len(record.ids)), key=lambda k: (-float(record.scores[k]), int(record.ids[k])))
    if spec["type"] == "topk" or limit == 0 or not order:
        return order[:limit]
    overlap = bbox_iou(record.boxes, record.boxes) > float(spec["iou"])
    if spec["type"] == "nms":
        groups = record.classes if spec.get("class_aware", True) else np.zeros(len(record.ids), dtype=np.int64)
        blocks = groups[:, None] == groups[None, :]
    else:
        sets = record.ids // int(spec["set_divisor"])
        blocks = sets[:, None] != sets[None, :]
    suppressed = np.zeros(len(order), dtype=bool)
    selected = []
    for i in order:
        if suppressed[i]:
            continue
        selected.append(i)
        if len(selected) >= limit:
            break
        suppressed |= overlap[i] & blocks[i]
    return selected


def _row(record, budget, selected):
    from .provenance import candidate_semantic_hash
    return {"image_id": record.image_id, "K": int(budget), "method": "native",
            "selected_indices": [int(i) for i in selected], "selected_ids": record.ids[selected].tolist(),
            "boxes": record.boxes[selected].tolist(), "classes": record.classes[selected].tolist(),
            "native_scores": record.scores[selected].tolist(), "status": "native_decoder",
            "candidate_export_hash": record_hash(record), "candidate_semantic_hash": candidate_semantic_hash(record),
            "track": "membership_native_scores"}


def _measured(entry):
    if entry.get("official_coco"):
        return "AP", 100 * entry["official_coco"]["metrics"]["AP"]
    if entry.get("official_crowdhuman"):
        metrics = entry["official_crowdhuman"]["metrics"]
        return "AP50", None if metrics["AP50"] is None else 100 * metrics["AP50"]
    return None, None


def native_report(manifest, output, role="pool", budgets=(100, 10), export=None, specification=None,
                  coco_annotations=None, crowdhuman_annotations=None, crowdhuman_evaluator=None,
                  stratum=None, iou=.5):
    from .cli import evaluate_command
    detectors = load_detectors(specification)
    if export is not None and export not in detectors["exports"]:
        raise ValueError(f"unknown export {export}; choose one of {sorted(detectors['exports'])}")
    fallback = detectors["exports"][export].get("native_decoder") if export else None
    budgets = [int(value) for value in budgets]
    if not budgets or len(set(budgets)) != len(budgets) or min(budgets) < 1:
        raise ValueError("budgets must be unique positive integers")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = load_manifest(manifest, role)
    if not records:
        raise ValueError(f"no records with role {role}")
    population_manifest = Path(manifest).resolve()
    if stratum is not None:
        if stratum != "high_pressure":
            raise ValueError("the only stratum is high_pressure")
        fraction = .2
        chosen = set(high_pressure_ids([{"image_id": r.image_id, "H": len(maximum_matching(r, None, iou))}
                                        for r in records], fraction))
        document = manifest_document(manifest)
        entries = [dict(entry, path=str((population_manifest.parent / entry["path"]).resolve()))
                   for entry in document["records"] if str(entry["image_id"]) in chosen]
        population_manifest = output / "population.json"
        atomic_json(population_manifest, {**document, "records": entries,
                                          "population": {"stratum": stratum, "fraction": fraction,
                                                         "rule": "top ceil(n/5) by attainable H, ties by image ID",
                                                         "source_manifest_sha256": sha256_file(manifest)}})
        records = [record for record in records if record.image_id in chosen]
    decoders, rows = {}, []
    for record in records:
        spec = native_decoder(record, fallback)
        decoders[json.dumps(spec, sort_keys=True)] = spec
        for budget in budgets:
            rows.append(_row(record, budget, native_select(record, budget, spec)))
    predictions = output / "predictions.jsonl"
    with predictions.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    namespace = argparse.Namespace(manifest=str(population_manifest), role=role, predictions=str(predictions),
                                   coco_annotations=coco_annotations, crowdhuman_annotations=crowdhuman_annotations,
                                   crowdhuman_evaluator=crowdhuman_evaluator, iou=iou, track="membership",
                                   output=str(output / "evaluation"))
    evaluation = evaluate_command(namespace)
    metrics = {}
    for budget in budgets:
        entry = evaluation["results"][f"native_K{budget}"]
        name, value = _measured(entry)
        metrics[str(budget)] = {"matching": {key: entry[key] for key in
                                             ("n_images", "attainable_under_budget", "matched", "pooled_shortfall")},
                                "shortfall_percent": 100 * entry["pooled_shortfall"],
                                "shortfall_people": int(entry["attainable_under_budget"] - entry["matched"]),
                                **({"metric": name, "value": value} if name else {})}
    counts = np.array([len(record.ids) for record in records], dtype=np.float64)
    candidates = {"mean": float(counts.mean()), "p99": float(np.percentile(counts, 99)), "max": int(counts.max())}
    report = {"schema": REPORT_SCHEMA, "export": export, "manifest": str(Path(manifest).resolve()),
              "manifest_sha256": sha256_file(manifest), "role": role, "stratum": stratum,
              "images": len(records), "budgets": budgets, "native_decoders": list(decoders.values()),
              "predictions_sha256": sha256_file(predictions), "metrics": metrics, "candidates": candidates}
    if export is not None:
        rows_for_export = [row for row in detectors["settings"]
                           if row["export"] == export and row.get("stratum") == stratum]
        if rows_for_export:
            report.update(_checks(rows_for_export[0], metrics.get("100", {}), candidates))
    atomic_json(output / "NATIVE_REPORT.json", report)
    return {**report, "is_synthetic": evaluation.get("is_synthetic")}


def _compared(measured, reference, source):
    return {"measured": round(float(measured), 4), "reference": reference, "difference": round(float(measured) - reference, 4),
            "source": source}


def _checks(setting, measured, candidates):
    checks = {}
    if measured.get("value") is not None and measured.get("metric") == setting["metric"]:
        checks["native"] = _compared(measured["value"], setting["native_reference"], "Table 1, column Native, K = 100")
    if "shortfall_percent" in measured:
        checks["native_shortfall_percent"] = _compared(measured["shortfall_percent"],
                                                       setting["native_shortfall_reference"],
                                                       "Table 1, column r_N, K = 100")
    if "shortfall_people" in measured and "shortfall_people_reference" in setting:
        reference = setting["shortfall_people_reference"]
        checks["native_shortfall_people"] = _compared(measured["shortfall_people"], reference["value"],
                                                      reference["source"])
    if "candidate_reference" in setting:
        reference = setting["candidate_reference"]
        checks["candidates_mean"] = _compared(candidates["mean"], reference["mean"], reference["source"])
        checks["candidates_p99"] = _compared(candidates["p99"], reference["p99"], reference["source"])
    result = {"reference": {"setting": setting["setting"], "metric": setting["metric"],
                            "value": setting["native_reference"], "source": "Table 1, column Native, K = 100"},
              "checks": checks}
    if "native" in checks:
        result["difference"] = checks["native"]["difference"]
    return result
