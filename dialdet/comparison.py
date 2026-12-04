from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from .data import atomic_json, classify_synthetic, load_manifest, manifest_document, sha256_file
from .decoders import (COMPARISON_DECODERS, DECODERS, EVIDENCE_DECODERS, LEARNED_DECODERS, decoder_grid,
                       prepare, select, validate_config)
from .learned_decoders import IoUAwareCalibration, Seq2SeqNMS
from .metrics import coco_predictions, maximum_matching, official_coco_evaluation
from .statistics import holm

MODELS_FILE = "DECODER_MODELS.json"
MODELS_SCHEMA = "dialdet-decoder-models-v1"
TUNING_SCHEMA = "dialdet-decoder-tuning-v1"
REPORT_SCHEMA = "dialdet-decoder-comparison-v1"
GROUPS = {"native": "native scores", "own": "method's own evidence", "ours": "our (q, r)"}


def fit_decoder_models(manifest, output, decoders=LEARNED_DECODERS, seed=1, epochs=8, learning_rate=1e-4,
                       iou_threshold=.5, log=print):
    records = load_manifest(manifest, "train")
    if not records:
        raise ValueError("Fitting the learned decoders requires train records in the manifest")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files, details = {}, {}
    for name in decoders:
        if name not in LEARNED_DECODERS:
            raise ValueError(f"{name} has no fitted model; learned decoders are {', '.join(LEARNED_DECODERS)}")
        start = time.perf_counter()
        if name == "iou_calibration":
            model = IoUAwareCalibration.fit(records, iou_threshold, seed)
            path = model.save(output / "iou_calibration.json")
            details[name] = {"brier_loss": model.loss, "samples": model.samples,
                             "parameters": model.to_dict()["parameters"]}
        else:
            dimensions = {record.features.shape[1] for record in records}
            if len(dimensions) != 1:
                raise ValueError("Train records disagree on the appearance feature dimension")
            model = Seq2SeqNMS(feature_dim=dimensions.pop(), seed=seed).fit(
                records, epochs, learning_rate, iou_threshold, log=log)
            path = model.save(output / "seq2seq_nms.npz")
            details[name] = {"config": model.config, "history": model.history, "epochs": epochs,
                             "learning_rate": learning_rate}
        files[name] = {"path": Path(path).name, "sha256": sha256_file(path),
                       "seconds": round(time.perf_counter() - start, 3)}
        log(f"[FIT-DECODERS] {name}: {files[name]['seconds']} s")
    document = manifest_document(manifest)
    result = {"schema": MODELS_SCHEMA, "decoders": files, "details": details, "seed": int(seed),
              "iou_threshold": float(iou_threshold), "manifest": str(Path(manifest).resolve()),
              "manifest_sha256": sha256_file(manifest), "dataset": document["dataset"],
              "train_image_ids": sorted(record.image_id for record in records),
              "is_synthetic": classify_synthetic(document, records)}
    atomic_json(output / MODELS_FILE, result)
    return result


def load_decoder_models(directory, names=None):
    directory = Path(directory)
    document = json.loads((directory / MODELS_FILE).read_text())
    if document.get("schema") != MODELS_SCHEMA:
        raise ValueError(f"{directory / MODELS_FILE} is not a decoder-model record")
    models = {}
    for name, entry in document["decoders"].items():
        if names is not None and name not in names:
            continue
        path = directory / entry["path"]
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Decoder model file changed after fitting: {path}")
        models[name] = IoUAwareCalibration.load(path) if name == "iou_calibration" else Seq2SeqNMS.load(path)
    missing = set(names or ()) & set(LEARNED_DECODERS) - set(models)
    if missing:
        raise ValueError(f"No fitted model for {', '.join(sorted(missing))} in {directory}")
    return models, document


def in_process_scorer(records, dataset):
    from .evaluation_core import LOWER_IS_BETTER, image_entry, metric_function
    metric = {"coco": "AP", "crowdhuman": "AP50", "citypersons": "MR-2"}[dataset]
    sign = -1. if metric in LOWER_IS_BETTER else 1.

    def scorer(name, index, selections):
        entries = []
        for record, chosen in zip(records, selections):
            chosen = np.asarray(chosen, dtype=np.int64)
            row = {"boxes": record.boxes[chosen].tolist(), "classes": record.classes[chosen].tolist(),
                   "native_scores": record.scores[chosen].tolist()}
            entries.append(image_entry(dataset, metric, record, row))
        return sign * metric_function(dataset, metric, entries)()
    return scorer, f"in_process_{dataset}_{metric}" + ("_negated" if sign < 0 else "")


def development_scorer(records, budget, output, coco_annotations=None, crowdhuman_annotations=None,
                       crowdhuman_evaluator=None, allow_matching_proxy=False, dataset=None, in_process=False):
    if in_process:
        return in_process_scorer(records, dataset)
    image_ids = [record.image_id for record in records]
    if coco_annotations:
        def scorer(name, index, selections):
            predictions = [item for record, chosen in zip(records, selections)
                           for item in coco_predictions(record, chosen)]
            return official_coco_evaluation(coco_annotations, predictions, image_ids, budget)["metrics"]["AP"]
        return scorer, "official_COCO_AP"
    if crowdhuman_annotations and crowdhuman_evaluator:
        from .crowdhuman import crowdhuman_predictions, official_crowdhuman_evaluation

        def scorer(name, index, selections):
            predictions = [crowdhuman_predictions(record, chosen) for record, chosen in zip(records, selections)]
            evaluation = official_crowdhuman_evaluation(
                crowdhuman_annotations, predictions, [row["ID"] for row in predictions], budget,
                crowdhuman_evaluator, Path(output) / "crowdhuman_tuning" / f"{name}_{index:02d}")
            return evaluation["metrics"]["AP50"]
        return scorer, "official_CrowdHuman_AP50"
    if not allow_matching_proxy:
        raise ValueError("Decoder tuning needs --coco-annotations, or --crowdhuman-annotations with "
                         "--crowdhuman-evaluator; choose --allow-matching-proxy only for diagnostic tuning")

    def scorer(name, index, selections):
        return float(np.mean([len(maximum_matching(record, chosen)) for record, chosen in zip(records, selections)]))
    return scorer, "mean_maximum_matches_PROXY"


def tune_decoders(records, decoders, budget, scorer, evidence=None, models=None, log=print):
    grids = {name: decoder_grid(name) for name in decoders}
    selections = {name: [[] for _ in grids[name]] for name in decoders}
    needs_evidence = any(name in EVIDENCE_DECODERS for name in decoders)
    for number, record in enumerate(records):
        values = evidence(record) if needs_evidence else None
        for name in decoders:
            context = prepare(name, record, values, models)
            for index, config in enumerate(grids[name]):
                selections[name][index].append(select(context, budget, config)[0])
        log(f"[TUNE-DECODERS] decoded {number + 1}/{len(records)} development images")
    result = {}
    for name in decoders:
        rows = []
        for index, config in enumerate(grids[name]):
            score = scorer(name, index, selections[name][index])
            if score is None or not math.isfinite(score):
                raise ValueError("Development utility is undefined; supply development images with non-ignored targets")
            rows.append({"config": validate_config(name, config), "score": float(score)})
            log(f"[TUNE-DECODERS] {name} {index + 1}/{len(grids[name])} score={score:.6f}")
        best = max(range(len(rows)), key=lambda i: (rows[i]["score"], -i))
        result[name] = {"label": DECODERS[name]["label"], "best": rows[best]["config"],
                        "best_score": rows[best]["score"], "best_index": best, "grid": rows}
    return result


def load_decoder_tuning(path):
    document = json.loads(Path(path).read_text())
    if document.get("schema") != TUNING_SCHEMA:
        raise ValueError(f"{path} is not a decoder-tuning record")
    return {name: validate_config(name, entry["best"]) for name, entry in document["decoders"].items()}, document


def _seed_mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _metrics(entry):
    values = {"pooled_shortfall": entry.get("pooled_shortfall"), "mean_image_waste": entry.get("mean_image_waste")}
    coco = entry.get("official_coco")
    if coco:
        values.update(AP=coco["metrics"]["AP"], AP50=coco["metrics"]["AP50"])
    crowd = entry.get("official_crowdhuman")
    if crowd:
        values.update(AP50=crowd["metrics"]["AP50"], MR_minus2=crowd["metrics"]["MR_minus2"])
    return values


def _normal_p(estimate, error):
    if error is None or not error > 0:
        return None
    return float(math.erfc(abs(estimate) / error / math.sqrt(2.)))


def decoder_report(evaluations, output, complete=(), statistics=(), alpha=.05):
    membership = [json.loads(Path(path).read_text()) for path in evaluations]
    own = [json.loads(Path(path).read_text()) for path in complete]
    if not membership:
        raise ValueError("At least one membership-track EVALUATION.json is required")
    order = {name: index for index, name in enumerate(COMPARISON_DECODERS + ("greedy", "dialdet"))}
    keys = sorted(set.intersection(*(set(document["results"]) for document in membership)),
                  key=lambda key: (-int(key.rsplit("_K", 1)[1]), order.get(key.rsplit("_K", 1)[0], len(order)), key))
    rows = []
    for key in keys:
        method, budget = key.rsplit("_K", 1)
        values = [_metrics(document["results"][key]) for document in membership]
        own_values = [_metrics(document["results"][key]) for document in own if key in document["results"]]
        row = {"method": method, "label": DECODERS[method]["label"] if method in DECODERS else
               {"dialdet": "DIAL-Det S", "greedy": "Greedy G"}.get(method, method),
               "group": GROUPS[DECODERS[method]["group"]] if method in DECODERS else "our (q, r)",
               "budget": int(budget), "seeds": len(values)}
        for metric in sorted({name for item in values for name in item}):
            row[metric] = _seed_mean([item.get(metric) for item in values])
        for metric in ("AP", "AP50"):
            if own_values:
                row["own_scores_" + metric] = _seed_mean([item.get(metric) for item in own_values])
        rows.append(row)
    tests = []
    for path in statistics:
        document = json.loads(Path(path).read_text())
        error = document.get("bootstrap_standard_error")
        tests.append({"file": str(Path(path).resolve()), "method_a": document["method_a"],
                      "method_b": document["method_b"], "budget": document["budget"], "metric": document["metric"],
                      "subset": document.get("subset", "all"), "estimate": document["estimate"],
                      "standard_error": error, "interval": document["normal_95_interval"],
                      "p_value": _normal_p(document["estimate"], error), "seeds": document.get("n_seeds")})
    families = {}
    for test in tests:
        families.setdefault((test["budget"], test["metric"], test["subset"]), []).append(test)
    for family in families.values():
        valid = [test for test in family if test["p_value"] is not None]
        if valid:
            adjusted = holm([test["p_value"] for test in valid], alpha)
            for test, value, reject in zip(valid, adjusted["adjusted_p"], adjusted["reject"]):
                test.update(holm_p=value, survives_holm=reject)
    result = {"schema": REPORT_SCHEMA, "rows": rows, "paired_tests": tests, "alpha": alpha,
              "membership_evaluations": [str(Path(path).resolve()) for path in evaluations],
              "complete_evaluations": [str(Path(path).resolve()) for path in complete],
              "decoders": {name: DECODERS[name] for name in COMPARISON_DECODERS}}
    output = Path(output)
    atomic_json(output / "COMPARISON.json", result)
    (output / "COMPARISON.md").write_text(_markdown(rows, tests))
    return result


def _cell(value, scale=100., digits=2):
    return "–" if value is None else f"{value * scale:.{digits}f}"


def _markdown(rows, tests):
    metrics = [name for name in ("AP", "AP50", "MR_minus2", "own_scores_AP", "own_scores_AP50",
                                 "pooled_shortfall", "mean_image_waste") if any(name in row for row in rows)]
    lines = []
    for budget in sorted({row["budget"] for row in rows}, reverse=True):
        lines += [f"## K = {budget}", "", "| Decoder | Evidence | Seeds | " + " | ".join(metrics) + " |",
                  "|---|---|---:|" + "---:|" * len(metrics)]
        for row in [row for row in rows if row["budget"] == budget]:
            lines.append(f"| {row['label']} | {row['group']} | {row['seeds']} | "
                         + " | ".join(_cell(row.get(name)) for name in metrics) + " |")
        selected = [test for test in tests if test["budget"] == budget]
        if selected:
            lines += ["", "| Contrast | Metric | Subset | Estimate | 95% interval | Holm p | Survives |",
                      "|---|---|---|---:|---|---:|---|"]
            for test in selected:
                low, high = test["interval"]
                lines.append(f"| {test['method_a']} − {test['method_b']} | {test['metric']} | {test['subset']} | "
                             f"{_cell(test['estimate'])} | [{_cell(low)}, {_cell(high)}] | "
                             f"{'–' if test.get('holm_p') is None else format(test['holm_p'], '.4f')} | "
                             f"{'yes' if test.get('survives_holm') else 'no'} |")
        lines.append("")
    lines.append("Values are percentages; MR_minus2 is lower-better; own_scores columns use each method's output scores.")
    return "\n".join(lines) + "\n"
