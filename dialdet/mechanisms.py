from __future__ import annotations

from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path

import numpy as np

from .comparison import in_process_scorer
from .data import atomic_json, classify_synthetic, load_manifest, manifest_document, sha256_file
from .solver import SolverConfig, allocate, greedy_allocate


def solver_grid(retune):
    names = sorted(retune)
    return [dict(zip(names, values)) for values in product(*(retune[name] for name in names))]


def tune_solver(manifest, checkpoint, output, retune, base=None, fixed=None, budget=100, unit_mass=False,
                device="cpu", search="dialdet", log=print):
    from .training import load_evidence_checkpoint, predict_record
    records = load_manifest(manifest, "dev")
    if not records:
        raise ValueError("Solver tuning needs development records")
    model, metadata = load_evidence_checkpoint(checkpoint, device)
    training = metadata.get("training_config", {})
    temperature = float(metadata.get("temperature", training.get("temperature", 1.)))
    document = manifest_document(manifest)
    quality_mode = document.get("quality_mode", "iou50" if document["dataset"] != "coco" else "coco")
    base = replace(base or SolverConfig(), **(fixed or {}))
    evidence = [predict_record(record, model, temperature=temperature, p=base.p, quality_mode=quality_mode, device=device)
                for record in records]
    scorer, metric = in_process_scorer(records, document["dataset"])
    decode = greedy_allocate if search == "greedy" else allocate
    rows = []
    for index, values in enumerate(solver_grid(retune)):
        config = replace(base, **values)
        selections = []
        for record, ev in zip(records, evidence):
            q, r = np.asarray(ev["q"], dtype=np.float64), np.asarray(ev["r"], dtype=np.float64)
            mass = np.ones(len(q)) if unit_mass else None
            selections.append(decode(q, r, budget, record.ids.tolist(), config, mass)["selected"])
        score = scorer("solver", index, selections)
        rows.append({"values": values, "score": float(score)})
        log(f"[TUNE-SOLVER] {index + 1} {values} score={score:.4f}", flush=True)
    best = max(range(len(rows)), key=lambda i: (rows[i]["score"], -i))
    chosen = asdict(replace(base, **rows[best]["values"]))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "solver.json", {"solver": chosen})
    result = {"schema": "dialdet-solver-tuning-v1", "metric": metric, "budget": budget, "unit_mass": bool(unit_mass),
              "search": search, "fixed": fixed or {}, "retune": retune, "grid": rows, "best": rows[best],
              "solver": chosen, "development_images": len(records), "checkpoint_sha256": sha256_file(checkpoint),
              "manifest_sha256": sha256_file(manifest)}
    atomic_json(output / "SOLVER_TUNING.json", result)
    return result


def register_run(manifest, predictions, output):
    manifest, predictions = Path(manifest).resolve(), Path(predictions).resolve()
    if not (predictions / "predictions.jsonl").exists():
        raise FileNotFoundError(f"{predictions} holds no predictions.jsonl")
    synthetic = classify_synthetic(manifest_document(manifest)) is True
    for name in ("INFERENCE.json", "MERGE.json"):
        if (predictions / name).is_file() and json.loads((predictions / name).read_text()).get("is_synthetic") is True:
            synthetic = True
    document = {"schema": "dialdet-run-v1", "manifest": str(manifest), "predictions": str(predictions),
                "manifest_sha256": sha256_file(manifest), "predictions_sha256": sha256_file(predictions / "predictions.jsonl"),
                "is_synthetic": synthetic}
    target = Path(output) / "RUN.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, document)
    return document


def read_config(path):
    if not path:
        return None
    document = json.loads(Path(path).read_text())
    return SolverConfig(**document.get("solver", document))
