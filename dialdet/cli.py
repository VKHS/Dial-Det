"""Command-line orchestration for DIAL-Det training, allocation and evaluation."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import io
import json
from pathlib import Path
import platform
import sys
import time
import traceback
import unittest

import numpy as np

from . import __version__
from .data import (atomic_json, load_manifest, manifest_document, make_crossfit_manifests,
                   record_hash, sha256_file, canonical_dataset, dataset_quality_mode,
                   classify_synthetic)
from .metrics import audit_record, summarize_audits, coco_predictions, official_coco_evaluation
from .solver import SolverConfig, allocate, greedy_allocate
from .certificate import check_certificate
from .baselines import local_rule
from .decoders import (COMPARISON_DECODERS, DECODERS, DEFAULT_METHODS, LEARNED_DECODERS,
                       EVIDENCE_DECODERS, expand_methods, prepare as prepare_decoder,
                       select as select_decoder, validate_config)
from .artifacts import (invocation_inputs, relative_artifact, verify_run,
                        write_run_manifest)
from .provenance import (build_complete_policy, candidate_semantic_hash,
                         canonical_sha256, inspect_manifest, verify_complete_policy)


def solver_config(args):
    kwargs = {}
    if getattr(args, "config", None):
        doc = json.loads(Path(args.config).read_text())
        kwargs.update(doc.get("solver", doc))
    for key in ("rho", "eta", "lam", "p", "theta", "exact_limit", "beam_width", "split_limit",
                "lp_time_limit", "max_cliques", "fallback_threshold"):
        if getattr(args, key, None) is not None:
            kwargs[key] = getattr(args, key)
    return SolverConfig(**kwargs)


def _device_check(device):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Select --device cpu for local tests.")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def _metadata_value(metadata, key, default):
    if key in metadata:
        return metadata[key]
    return metadata.get("training_config", {}).get(key, default)


def resolve_quality_mode(args, document, fallback="coco"):
    requested = getattr(args, "quality_mode", "auto")
    if requested != "auto":
        return requested
    return (dataset_quality_mode(document["dataset"])
            or document.get("quality_mode") or fallback)


def validate_dataset_arguments(args):
    """Reject a mismatched dataset/evaluator before export or expensive training."""
    document = manifest_document(args.manifest) if getattr(args, "manifest", None) else None
    if getattr(args, "manifests", None):
        merged_datasets = {manifest_document(path)["dataset"] for path in args.manifests}
        if len(merged_datasets) != 1:
            raise ValueError("Cross-fit folds must belong to the same detection dataset")
        actual = merged_datasets.pop()
    elif document:
        actual = document["dataset"]
    elif args.command in ("export-coco", "export-crowdhuman", "export-citypersons"):
        actual = args.command.removeprefix("export-")
    elif args.command in ("smoke", "self-test"):
        actual = "synthetic"
    else:
        actual = None
    requested = getattr(args, "dataset", None)
    if requested and actual and canonical_dataset(requested) != actual:
        raise ValueError(f"--dataset {requested} does not match the {actual} data for this command")
    coco = getattr(args, "coco_annotations", None)
    crowd = getattr(args, "crowdhuman_annotations", None)
    evaluator = getattr(args, "crowdhuman_evaluator", None)
    if coco and crowd:
        raise ValueError("Choose one dataset-specific evaluation annotation file")
    if coco and actual in ("crowdhuman", "citypersons"):
        raise ValueError("COCOeval annotations cannot evaluate this pedestrian benchmark protocol")
    if crowd and actual not in (None, "crowdhuman", "generic", "synthetic"):
        raise ValueError("--crowdhuman-annotations requires a CrowdHuman detection manifest")
    if evaluator and not crowd:
        raise ValueError("--crowdhuman-evaluator requires --crowdhuman-annotations")
    development_annotations = getattr(args, "development_annotations", None)
    if development_annotations and not (coco or crowd):
        raise ValueError("--development-annotations requires a dataset-specific evaluation annotation option")
    for filename in (coco, crowd, development_annotations):
        if filename and not Path(filename).is_file():
            raise FileNotFoundError(filename)
    if evaluator and not Path(evaluator).is_dir():
        raise FileNotFoundError(evaluator)
    return actual


def train_command(args):
    from .training import train
    _device_check(args.device)
    trains, devs = load_manifest(args.manifest, "train"), load_manifest(args.manifest, "dev")
    if not trains or not devs:
        raise ValueError("Training requires disjoint train and dev records in the manifest")
    model_config = None
    training_config = {}
    if getattr(args, "config", None):
        config_doc = json.loads(Path(args.config).read_text())
        model_config = config_doc.get("model")
        training_config = config_doc.get("training", {})
    allowed_training = {"learning_rate", "weight_decay", "beta", "gamma", "assignment_iou", "gradient_clip", "num_classes"}
    if set(training_config) - allowed_training:
        raise ValueError(f"Unknown JSON training keys: {set(training_config) - allowed_training}")
    # For a known dataset the class table is fixed before looking at audit data.
    # A tiny opposite-half fitting set need not contain its largest class ID.
    document = manifest_document(args.manifest)
    dataset = document["dataset"]
    if "num_classes" in document:
        training_config.setdefault("num_classes", int(document["num_classes"]))
    elif dataset == "coco":
        training_config.setdefault("num_classes", 91)
    elif dataset in ("crowdhuman", "citypersons"):
        training_config.setdefault("num_classes", 2)
    quality_mode = resolve_quality_mode(args, document)
    effective_p = solver_config(args).p
    result = train(trains, devs, args.output, epochs=args.epochs, seed=args.seed, device=args.device,
                   resume=args.resume, quality_mode=quality_mode, model_config=model_config,
                   p=effective_p, **training_config)
    result["is_synthetic"] = classify_synthetic(document, [*trains, *devs])
    atomic_json(Path(args.output) / "TRAIN_COMMAND.json", {"manifest_sha256": sha256_file(args.manifest),
                "manifest": str(Path(args.manifest).resolve()), "dataset": dataset,
                "quality_mode": quality_mode, "result": result})
    return result


def _decoder_inputs(args, methods):
    tuned, tuning_sha = {}, None
    if getattr(args, "decoder_tuning", None):
        from .comparison import load_decoder_tuning
        tuned, _ = load_decoder_tuning(args.decoder_tuning)
        tuning_sha = sha256_file(args.decoder_tuning)
        if "local" in tuned and getattr(args, "fallback_threshold", None) is None:
            args.fallback_threshold = tuned["local"]["threshold"]
    learned = [name for name in methods if name in LEARNED_DECODERS]
    models, models_sha = {}, None
    if learned:
        if not getattr(args, "decoder_models", None):
            raise ValueError("Learned decoders need --decoder-models written by fit-decoders")
        from .comparison import MODELS_FILE, load_decoder_models
        models, _ = load_decoder_models(args.decoder_models, learned)
        models_sha = sha256_file(Path(args.decoder_models) / MODELS_FILE)
    return tuned, tuning_sha, models, models_sha


def _decoder_control(method, configuration, source, tuning_sha, models_sha):
    if method == "greedy":
        return {"objective": "same_F", "stop": "nonpositive_marginal"}
    return {"decoder": method, "label": DECODERS[method]["label"], "evidence": DECODERS[method]["evidence"],
            "configuration": configuration, "configuration_source": source, "class_consistent": True,
            "tuning_sha256": tuning_sha if source == "development_tuned" else None,
            "models_sha256": models_sha if method in LEARNED_DECODERS else None,
            "membership_track_scores": "restored_native_scores"}


def infer_command(args):
    from .training import load_evidence_checkpoint, predict_record
    _device_check(args.device)
    methods = expand_methods(getattr(args, "decoders", None) or DEFAULT_METHODS)
    tuned, tuning_sha, models, models_sha = _decoder_inputs(args, methods)
    records = load_manifest(args.manifest, args.role)
    if not records:
        raise ValueError(f"No records with role={args.role}")
    model, metadata = load_evidence_checkpoint(args.checkpoint, args.device)
    temperature = float(_metadata_value(metadata, "temperature", 1.))
    quality_mode = resolve_quality_mode(args, manifest_document(args.manifest),
                                        fallback=_metadata_value(metadata, "quality_mode", "coco"))
    config = solver_config(args)
    if config.p != float(_metadata_value(metadata, "p", 2.)):
        raise ValueError("Allocation exponent p differs from mass training; supply the matching --p or config")
    train_ids = set(map(str, metadata.get("train_image_ids", [])))
    dev_ids = set(map(str, metadata.get("dev_image_ids", [])))
    if args.role in ("audit", "calibration") and {r.image_id for r in records} & (train_ids | dev_ids):
        raise ValueError("Inference population overlaps the checkpoint's fitting/tuning images")
    configurations, sources = {}, {}
    for name in methods:
        if name == "local":
            configurations[name] = validate_config("local", {"threshold": config.fallback_threshold})
            sources[name] = "development_tuned" if "local" in tuned else "solver_fallback_threshold"
        elif name in DECODERS:
            configurations[name] = tuned.get(name, validate_config(name))
            sources[name] = "development_tuned" if name in tuned else "published_default"
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    policy_files, policies = {}, {}
    for budget in args.budgets:
        base = build_complete_policy(records, args.checkpoint, metadata, config, budget, quality_mode,
                                     matching_iou=getattr(args, "iou", .5))
        for method in methods:
            policy = copy.deepcopy(base)
            if method != "dialdet":
                policy["definition"]["method"] = method + "_control"
                policy["definition"]["control"] = _decoder_control(method, configurations.get(method),
                                                                   sources.get(method), tuning_sha, models_sha)
                policy["policy_sha256"] = canonical_sha256(policy["definition"])
                policy["binding_sha256"] = canonical_sha256({"policy_sha256": policy["policy_sha256"],
                          "population_sha256": policy["population"]["population_sha256"]})
            relative = f"policies/{method}_K{budget}.json"
            atomic_json(output / relative, policy)
            policy_files[(method, budget)], policies[(method, budget)] = relative, policy
    predictions = []
    for record in records[:max(0, int(getattr(args, "warmup", 0) or 0))]:
        predict_record(record, model, temperature=temperature, p=config.p, quality_mode=quality_mode,
                       device=args.device, precision=getattr(args, "precision", "fp32"))
    for number, record in enumerate(records):
        start = time.perf_counter()
        stages = {}
        evidence = predict_record(record, model, temperature=temperature, p=config.p,
                                  quality_mode=quality_mode, device=args.device, timings=stages,
                                  precision=getattr(args, "precision", "fp32"))
        evidence_seconds = time.perf_counter() - start
        q, r = np.asarray(evidence["q"], dtype=np.float64), np.asarray(evidence["r"], dtype=np.float64)
        unit_mass = bool(getattr(args, "unit_mass", False))
        mass = np.ones(len(q)) if unit_mass else np.power(r, config.p).sum(axis=0)
        tag = f"{number:06d}_{record_hash(record)[:12]}"
        evidence_path = output / "evidence" / f"{tag}.npz"
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(evidence_path, q=q, r=r, d=np.power(r, config.p).sum(axis=0), candidate_ids=record.ids,
                            quality_probs=evidence["quality_probs"], support=evidence["support"],
                            overlap=evidence["overlap"], rescue=evidence["rescue"])
        evidence_hash = sha256_file(evidence_path)
        semantic_hash = candidate_semantic_hash(record)
        contexts, prepared_seconds = {}, {}
        for name in methods:
            if name in DECODERS:
                start = time.perf_counter()
                contexts[name] = prepare_decoder(name, record, {"q": q, "r": r}, models)
                prepared_seconds[name] = time.perf_counter() - start
        for budget in args.budgets:
            outputs = {}
            if "dialdet" in methods:
                result = allocate(q, r, int(budget), record.ids.tolist(), config, mass,
                                  image_id=record.image_id, candidate_export_hash=record_hash(record))
                cert_path = output / "certificates" / f"{tag}_K{budget}.json"
                atomic_json(cert_path, result["certificate"])
                outputs["dialdet"] = (result["selected"], result["status"], q,
                                      result.get("timings", {}).get("total_seconds", None))
            if "greedy" in methods:
                start = time.perf_counter()
                chosen = greedy_allocate(q, r, budget, record.ids, config, mass)["selected"]
                outputs["greedy"] = (chosen, "greedy_baseline", None, time.perf_counter() - start)
            for name, context in contexts.items():
                start = time.perf_counter()
                chosen, own = select_decoder(context, budget, configurations[name])
                outputs[name] = (chosen, name + "_baseline", own,
                                 prepared_seconds[name] + time.perf_counter() - start)
            for method in methods:
                selected, status, own, seconds = outputs[method]
                row = {"image_id": record.image_id, "K": int(budget), "method": method,
                       "selected_indices": [int(i) for i in selected],
                       "selected_ids": record.ids[selected].tolist(),
                       "boxes": record.boxes[selected].tolist(), "classes": record.classes[selected].tolist(),
                       "native_scores": record.scores[selected].tolist(), "status": status,
                       "candidate_export_hash": record_hash(record), "evidence_seconds": evidence_seconds,
                       "decode_seconds": seconds, "candidate_semantic_hash": semantic_hash,
                       "track": "membership_native_scores", "evidence": str(evidence_path.relative_to(output)),
                       "mass": "unit" if unit_mass else "sum",
                       "evidence_sha256": evidence_hash, "policy": policy_files[(method, budget)],
                       "policy_sha256": policies[(method, budget)]["policy_sha256"],
                       "policy_binding_sha256": policies[(method, budget)]["binding_sha256"]}
                if own is not None:
                    row["own_scores"] = [float(value) for value in np.asarray(own)[selected]]
                if method == "dialdet":
                    row.update(objective=result["objective"], gap=result["gap"],
                               certificate=str(cert_path.relative_to(output)),
                               certificate_sha256=sha256_file(cert_path),
                               fallback_reason=result.get("fallback_reason"),
                               solver_seconds=result.get("timings", {}).get("total_seconds", None),
                               stage_seconds=_stage_seconds(stages, result.get("timings", {})))
                predictions.append(row)
        print(f"[INFER] {number+1}/{len(records)} image={record.image_id} candidates={len(record.ids)}", flush=True)
    with (output / "predictions.jsonl").open("w") as stream:
        for row in predictions:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    summary = {"images": len(records), "predictions": len(predictions), "budgets": args.budgets,
               "dataset": manifest_document(args.manifest)["dataset"],
               "output": str(output.resolve()), "checkpoint_sha256": sha256_file(args.checkpoint),
               "manifest_sha256": sha256_file(args.manifest), "solver": asdict(config),
               "quality_mode": quality_mode, "temperature": temperature, "role": args.role,
               "unit_mass": bool(getattr(args, "unit_mass", False)),
               "precision": getattr(args, "precision", "fp32"),
               "policy_schema": "dialdet-complete-policy-v1", "policies": list(policy_files.values()),
               "is_synthetic": classify_synthetic(manifest_document(args.manifest), records),
               "scores": "native detector scores preserved; own_scores hold each method's output scores",
               "methods": methods, "decoder_configurations": configurations,
               "decoder_configuration_sources": sources, "decoder_tuning_sha256": tuning_sha,
               "decoder_models_sha256": models_sha}
    atomic_json(output / "INFERENCE.json", summary)
    return summary


def _stage_seconds(stages, timings):
    total = timings.get("total_seconds", 0.)
    checking = timings.get("independent_check_seconds", 0.)
    return {"support": stages.get("support"), "encoder": stages.get("encoder"), "transfer": stages.get("transfer"),
            "allocation": total - checking, "checking": checking}


def _track_scores(record, selected, row, track):
    if track == "membership":
        return None
    if track != "complete":
        raise ValueError("--track must be membership or complete")
    scores = record.scores.astype(np.float64).copy()
    own = row.get("own_scores")
    if own is not None:
        own = np.asarray(own, dtype=np.float64)
        if own.shape != (len(selected),) or not np.isfinite(own).all() or np.any((own < 0) | (own > 1)):
            raise ValueError("own_scores must hold one probability per selected candidate")
        scores[np.asarray(selected, dtype=np.int64)] = own
    return scores


def evaluate_command(args):
    dataset = manifest_document(args.manifest)["dataset"]
    records = {r.image_id: r for r in load_manifest(args.manifest, args.role)}
    source = Path(args.predictions)
    path = source / "predictions.jsonl" if source.is_dir() else source
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    coco_annotations = getattr(args, "coco_annotations", None)
    crowd_annotations = getattr(args, "crowdhuman_annotations", None)
    crowd_evaluator = getattr(args, "crowdhuman_evaluator", None)
    export_crowd = dataset == "crowdhuman" or bool(crowd_annotations)
    groups, coco_groups, crowd_groups, seen = {}, {}, {}, set()
    checked_policies, checked_artifacts, binding_states = {}, {}, set()
    for row in rows:
        image_id = str(row["image_id"])
        if image_id not in records:
            raise ValueError(f"Prediction image is absent from requested manifest role: {image_id}")
        record = records[image_id]
        selected = row["selected_indices"]
        # Validate indices before using them in NumPy indexing.
        audit = audit_record(record, selected, row["K"], row["method"], row["status"], args.iou)
        if row["candidate_export_hash"] != record_hash(record):
            raise ValueError("The prediction was produced from a different frozen export")
        if row.get("candidate_semantic_hash") and row["candidate_semantic_hash"] != candidate_semantic_hash(record):
            raise ValueError("The prediction's semantic export metadata changed")
        bound = bool(row.get("policy"))
        binding_states.add(bound)
        if bound:
            policy_path = relative_artifact(path.parent, row["policy"])
            if policy_path not in checked_policies:
                policy = json.loads(policy_path.read_text())
                verify_complete_policy(policy)
                checked_policies[policy_path] = policy
            policy = checked_policies[policy_path]
            if (row.get("policy_sha256") != policy["policy_sha256"] or
                    row.get("policy_binding_sha256") != policy["binding_sha256"] or
                    row["K"] != policy["definition"]["budget"]):
                raise ValueError("Prediction row differs from its complete policy")
            expected_method = "DIAL-Det_ICASSP_identity_mass" if row["method"] == "dialdet" else row["method"] + "_control"
            if policy["definition"]["method"] != expected_method:
                raise ValueError("Prediction method differs from its recorded selection policy")
            if policy["definition"]["audit"]["iou"] != args.iou:
                raise ValueError("Requested matching IoU differs from the recorded policy audit")
            population = {entry["image_id"]: entry for entry in policy["population"]["records"]}
            entry = population.get(image_id)
            if (entry is None or entry["numerical_sha256"] != row["candidate_export_hash"] or
                    entry["semantic_sha256"] != row.get("candidate_semantic_hash")):
                raise ValueError("Prediction candidate hashes differ from the policy's population binding")
            if entry["role"] != args.role:
                raise ValueError("Prediction population role differs from the requested evaluation role")
            fitting = policy["definition"].get("fitting_population_ids", {})
            if args.role in ("audit", "calibration") and image_id in set(fitting.get("train", []) + fitting.get("dev", [])):
                raise ValueError("Evaluation image overlaps the policy checkpoint's fitting population")
            if row["method"] == "dialdet" and any(not row.get(k) for k in
                    ("evidence", "evidence_sha256", "certificate", "certificate_sha256")):
                raise ValueError("Policy-bound DIAL predictions require evidence and certificate artifacts")
            for artifact in ("evidence", "certificate"):
                if row.get(artifact):
                    artifact_path = relative_artifact(path.parent, row[artifact])
                    if artifact_path not in checked_artifacts:
                        checked_artifacts[artifact_path] = sha256_file(artifact_path)
                    if row.get(artifact + "_sha256") != checked_artifacts[artifact_path]:
                        raise ValueError(f"Changed or unbound {artifact} artifact")
            audit["policy_sha256"] = row["policy_sha256"]
        audit["candidate_export_hash"] = row["candidate_export_hash"]
        audit["candidate_semantic_hash"] = row.get("candidate_semantic_hash")
        audit["policy_binding_verified"] = bound
        for key, observed in (("selected_ids", record.ids[selected].tolist()),
                              ("boxes", record.boxes[selected].tolist()),
                              ("classes", record.classes[selected].tolist()),
                              ("native_scores", record.scores[selected].tolist())):
            if row[key] != observed:
                raise ValueError(f"Frozen membership interface was modified: {key}")
        key = f"{row['method']}_K{row['K']}"
        if not all(character.isalnum() or character in "_-" for character in key):
            raise ValueError("Prediction method names must be letters, numbers, underscores or hyphens")
        identity = (key, image_id)
        if identity in seen:
            raise ValueError("Duplicate image/method/budget prediction")
        seen.add(identity)
        if row["method"] == "dialdet" and row.get("evidence") and row.get("certificate"):
            from .audit_bound import matching_miss_bound
            cert = json.loads(relative_artifact(path.parent, row["certificate"]).read_text())
            with np.load(relative_artifact(path.parent, row["evidence"]), allow_pickle=False) as ev:
                if bound:
                    if not np.array_equal(ev["candidate_ids"], record.ids):
                        raise ValueError("Saved evidence candidate identities differ from the frozen export")
                    if cert is None:
                        if row["status"] != "fallback" or not row.get("fallback_reason") or row.get("gap") is not None:
                            raise ValueError("A missing certificate requires a recorded numerical fallback")
                        from .solver import local_rule as fallback_rule
                        expected_selection = fallback_rule(ev["q"], ev["r"], row["K"], candidate_ids=record.ids,
                                    threshold=policy["definition"]["solver"]["fallback_threshold"])
                        if sorted(selected) != expected_selection:
                            raise ValueError("Fallback membership differs from its registered local rule")
                    elif (cert.get("configuration") != policy["definition"]["solver"] or
                          cert.get("status") != row["status"]):
                        raise ValueError("Certificate configuration or status differs from the recorded policy")
                audit["matching_miss_bound"] = matching_miss_bound(
                    record, selected, ev["q"], ev["r"], row["K"], cert,
                    config=policy["definition"]["solver"] if bound else None,
                    mass=ev["d"], iou_threshold=args.iou)
                if bound and row["status"] != "fallback" and not audit["matching_miss_bound"]["certificate_valid"]:
                    raise ValueError("Certificate does not bind the selected set and saved evidence: " +
                                     str(audit["matching_miss_bound"]["reason"]))
        groups.setdefault(key, []).append(audit)
        scores = _track_scores(record, selected, row, getattr(args, "track", "membership"))
        if coco_annotations:
            coco_groups.setdefault(key, []).extend(coco_predictions(record, selected, scores))
        if export_crowd:
            from .crowdhuman import crowdhuman_predictions
            crowd_groups.setdefault(key, []).append(crowdhuman_predictions(record, selected, scores))
    if not groups:
        raise ValueError("No predictions to evaluate")
    if len(binding_states) != 1:
        raise ValueError("Cannot mix policy-bound and legacy unbound predictions in one evaluation")
    for group in groups.values():
        if {row["image_id"] for row in group} != set(records):
            raise ValueError("Partial prediction population: evaluation would omit images")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "per_image_audits.json", groups)
    report = {key: summarize_audits(group) for key, group in groups.items()}
    for key, group in groups.items():
        bounded = [row["matching_miss_bound"] for row in group if "matching_miss_bound" in row and row["Q"] > 0]
        if bounded:
            report[key]["matching_bound_nonvacuous_share"] = float(np.mean([r["nonvacuous"] for r in bounded]))
            report[key]["matching_bound_mean"] = float(np.mean([r["bound"] for r in bounded]))
    if coco_annotations:
        for key in groups:
            report[key]["official_coco"] = official_coco_evaluation(coco_annotations,
                         coco_groups[key], list(records), groups[key][0]["K"])
    if export_crowd:
        prediction_dir = output / "crowdhuman_predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        for key in groups:
            prediction_file = prediction_dir / f"{key}.odgt"
            from .crowdhuman import write_crowdhuman_predictions
            write_crowdhuman_predictions(prediction_file, crowd_groups[key])
            report[key]["crowdhuman_predictions"] = str(prediction_file.resolve())
            if crowd_annotations and crowd_evaluator:
                from .crowdhuman import official_crowdhuman_evaluation
                report[key]["official_crowdhuman"] = official_crowdhuman_evaluation(
                    crowd_annotations, crowd_groups[key], [row["ID"] for row in crowd_groups[key]],
                    groups[key][0]["K"], crowd_evaluator, output / "crowdhuman_evaluation" / key)
            else:
                report[key]["crowdhuman_benchmark_status"] = (
                    "Predictions exported; AP50/MR require --crowdhuman-annotations and --crowdhuman-evaluator")
    result = {"results": report, "prediction_sha256": sha256_file(path),
              "dataset": dataset,
              "policy_binding": "verified" if binding_states == {True} else "legacy_numerical_only",
              "matching_iou": args.iou, "track": getattr(args, "track", "membership"),
              "is_synthetic": classify_synthetic(manifest_document(args.manifest), records.values()),
              "note": "Pooled shortfall and mean image shortfall have different denominators. No manuscript results are filled in."}
    from .metrics import summarize_high_pressure
    result["high_pressure"] = summarize_high_pressure(groups)
    atomic_json(output / "EVALUATION.json", result)
    return result


def tune_local_command(args):
    from .training import load_evidence_checkpoint, predict_record
    from .metrics import maximum_matching
    _device_check(args.device)
    records = load_manifest(args.manifest, "dev")
    if not records:
        raise ValueError("Local-rule tuning requires development records")
    coco_annotations = getattr(args, "coco_annotations", None)
    crowd_annotations = getattr(args, "crowdhuman_annotations", None)
    crowd_evaluator = getattr(args, "crowdhuman_evaluator", None)
    official_crowd = bool(crowd_annotations and crowd_evaluator)
    in_process = bool(getattr(args, "in_process", False))
    if in_process:
        coco_annotations, official_crowd = None, False
    if not coco_annotations and not official_crowd and not in_process and not args.allow_matching_proxy:
        raise ValueError("AP tuning needs --coco-annotations, or --crowdhuman-annotations with --crowdhuman-evaluator; explicitly choose --allow-matching-proxy only for diagnostic tuning")
    model, metadata = load_evidence_checkpoint(args.checkpoint, args.device)
    if {r.image_id for r in records} & set(metadata.get("train_image_ids", [])):
        raise ValueError("Local-rule development tuning overlaps the checkpoint's training population")
    quality_mode = resolve_quality_mode(args, manifest_document(args.manifest),
                                        fallback=_metadata_value(metadata, "quality_mode", "coco"))
    evidence = [predict_record(r, model, temperature=float(_metadata_value(metadata, "temperature", 1.)),
                p=float(_metadata_value(metadata, "p", 2.)),
                quality_mode=quality_mode, device=args.device) for r in records]
    results = []
    if in_process:
        from .comparison import in_process_scorer
        in_scorer, in_metric = in_process_scorer(records, manifest_document(args.manifest)["dataset"])
    for threshold in (.3 + .025 * i for i in range(24)):
        predictions, counts, selections = [], [], []
        for record, ev in zip(records, evidence):
            chosen = local_rule(ev["q"], ev["r"], args.budget, threshold, record.ids)
            selections.append(chosen)
            counts.append(len(maximum_matching(record, chosen)))
            if coco_annotations:
                predictions.extend(coco_predictions(record, chosen))
            elif official_crowd:
                from .crowdhuman import crowdhuman_predictions
                predictions.append(crowdhuman_predictions(record, chosen))
        if coco_annotations:
            metrics = official_coco_evaluation(coco_annotations, predictions,
                                              [r.image_id for r in records], args.budget)
            score = metrics["metrics"]["AP"]
        elif official_crowd:
            from .crowdhuman import official_crowdhuman_evaluation
            metrics = official_crowdhuman_evaluation(crowd_annotations, predictions,
                        [row["ID"] for row in predictions], args.budget, crowd_evaluator,
                        Path(args.output) / "crowdhuman_tuning" / f"threshold_{len(results):02d}")
            score = metrics["metrics"]["AP50"]
        elif in_process:
            score = in_scorer("local", len(results), selections)
        else:
            score = float(np.mean(counts))
        if score is None or not np.isfinite(score):
            raise ValueError("Development AP is undefined for this population; provide development images with nonignored targets")
        results.append({"threshold": threshold, "score": score})
    best = max(results, key=lambda x: (x["score"], -x["threshold"]))
    result = {"best_threshold": best["threshold"], "grid": results, "budget": args.budget,
              "metric": ("official_COCO_AP" if coco_annotations else
                         "official_CrowdHuman_AP50" if official_crowd else
                         in_metric if in_process else "mean_maximum_matches_PROXY"),
              "quality_mode": quality_mode,
              "is_synthetic": classify_synthetic(manifest_document(args.manifest), records),
              "annotations_sha256": sha256_file(coco_annotations or crowd_annotations)
                                     if coco_annotations or crowd_annotations else None,
              "checkpoint_sha256": sha256_file(args.checkpoint),
              "development_image_ids": [r.image_id for r in records]}
    atomic_json(Path(args.output) / "LOCAL_TUNING.json", result)
    return result


def fit_decoders_command(args):
    from .comparison import fit_decoder_models
    methods = [name for name in expand_methods(args.decoders) if name in LEARNED_DECODERS]
    if not methods:
        raise ValueError("fit-decoders fits " + " and ".join(LEARNED_DECODERS))
    return fit_decoder_models(args.manifest, args.output, methods, args.seed, args.epochs, args.learning_rate,
                              args.iou, log=lambda message: print(message, flush=True))


def tune_decoders_command(args):
    from .comparison import MODELS_FILE, TUNING_SCHEMA, development_scorer, load_decoder_models, tune_decoders
    records = load_manifest(args.manifest, "dev")
    if not records:
        raise ValueError("Decoder tuning requires development records")
    methods = [name for name in expand_methods(args.decoders) if name in COMPARISON_DECODERS]
    if not methods:
        raise ValueError("Choose at least one comparison decoder to tune")
    evidence, checkpoint_sha, quality_mode = None, None, None
    if any(name in EVIDENCE_DECODERS for name in methods):
        if not getattr(args, "checkpoint", None):
            raise ValueError("Decoders on (q, r) need --checkpoint for the evidence model")
        from .training import load_evidence_checkpoint, predict_record
        _device_check(args.device)
        model, metadata = load_evidence_checkpoint(args.checkpoint, args.device)
        if {record.image_id for record in records} & set(map(str, metadata.get("train_image_ids", []))):
            raise ValueError("Decoder tuning overlaps the checkpoint's training population")
        quality_mode = resolve_quality_mode(args, manifest_document(args.manifest),
                                            fallback=_metadata_value(metadata, "quality_mode", "coco"))
        temperature = float(_metadata_value(metadata, "temperature", 1.))
        exponent = float(_metadata_value(metadata, "p", 2.))

        def evidence(record):
            values = predict_record(record, model, temperature=temperature, p=exponent,
                                    quality_mode=quality_mode, device=args.device)
            return {"q": values["q"], "r": values["r"]}
        checkpoint_sha = sha256_file(args.checkpoint)
    learned = [name for name in methods if name in LEARNED_DECODERS]
    models, models_sha = {}, None
    if learned:
        if not getattr(args, "decoder_models", None):
            raise ValueError("Learned decoders need --decoder-models written by fit-decoders")
        models, fitted = load_decoder_models(args.decoder_models, learned)
        if {record.image_id for record in records} & set(fitted["train_image_ids"]):
            raise ValueError("Development images overlap the learned decoders' training images")
        models_sha = sha256_file(Path(args.decoder_models) / MODELS_FILE)
    coco = getattr(args, "coco_annotations", None)
    crowd = getattr(args, "crowdhuman_annotations", None)
    scorer, metric = development_scorer(records, args.budget, args.output, coco, crowd,
                                        getattr(args, "crowdhuman_evaluator", None), args.allow_matching_proxy,
                                        manifest_document(args.manifest)["dataset"], getattr(args, "in_process", False))
    decoders = tune_decoders(records, methods, args.budget, scorer, evidence, models,
                             log=lambda message: print(message, flush=True))
    document = {"schema": TUNING_SCHEMA, "budget": args.budget, "metric": metric, "decoders": decoders,
                "configurations_per_decoder": {name: len(entry["grid"]) for name, entry in decoders.items()},
                "development_image_ids": [record.image_id for record in records],
                "manifest_sha256": sha256_file(args.manifest), "checkpoint_sha256": checkpoint_sha,
                "decoder_models_sha256": models_sha, "quality_mode": quality_mode,
                "annotations_sha256": sha256_file(coco or crowd) if coco or crowd else None,
                "is_synthetic": classify_synthetic(manifest_document(args.manifest), records)}
    atomic_json(Path(args.output) / "DECODER_TUNING.json", document)
    return document


def _pairs(values, label):
    result = {}
    for value in values or ():
        key, separator, path = value.partition("=")
        if not separator or not key or not path:
            raise ValueError(f"{label} entries take the form name=path")
        result.setdefault(key, []).append(path)
    return result


def export_candidates_command(args):
    from .candidate_export import export_candidates, read_image_list
    from .native import load_detectors
    detectors = load_detectors(args.specification)
    if args.detector not in detectors["exports"]:
        raise ValueError(f"unknown detector {args.detector}; choose one of {sorted(detectors['exports'])}")
    preset = detectors["exports"][args.detector]
    dataset = preset["dataset"]
    if args.dataset and canonical_dataset(args.dataset) != dataset:
        raise ValueError(f"--dataset {args.dataset} differs from the {dataset} data of {args.detector}")
    framework = args.framework or preset["framework"]
    if framework not in preset.get("frameworks", [preset["framework"]]):
        raise ValueError(f"{args.detector} is exported through {preset.get('frameworks', [preset['framework']])}")
    image_ids = read_image_list(args.image_list) if args.image_list else None
    _device_check(args.device)
    if framework == "torchvision":
        from . import exporter
        options = {"checkpoint": args.checkpoint, "limit": args.max_images, "device": args.device,
                   "score_floor": args.score_floor, "role": args.role, "image_ids": image_ids,
                   "max_candidates": args.max_candidates}
        if dataset == "coco":
            return exporter.export_coco(args.images, args.annotations, args.output, download_weights=args.download_weights,
                                        num_classes=args.num_classes or 91, **options)
        options.update(num_classes=args.num_classes or 2, person_class_id=args.person_class_id,
                       dataset_split=args.dataset_split)
        if dataset == "crowdhuman":
            return exporter.export_crowdhuman(args.images, args.annotations, args.output, **options)
        return exporter.export_citypersons(args.images, args.annotations, args.output,
                                           coordinate_origin=args.coordinate_origin, subset=args.citypersons_subset,
                                           **options)
    from .detector_adapters import build_adapter
    if not args.checkpoint:
        raise ValueError(f"{args.detector} needs --checkpoint")
    adapter = build_adapter(args.detector, {**preset, "framework": framework}, args.checkpoint, args.device,
                            args.detector_config, args.codebase, args.feature_module,
                            {"imgsz": args.imgsz, "score_floor": args.score_floor,
                             "max_candidates": args.max_candidates})
    return export_candidates(dataset, args.images, args.annotations, args.output, adapter, args.role, image_ids,
                             args.max_images, args.dataset_split, args.person_class_id, args.coordinate_origin,
                             args.citypersons_subset, not args.no_check)


def native_report_command(args):
    from .native import native_report
    return native_report(args.manifest, args.output, args.role, args.budgets, args.detector, args.specification,
                         args.coco_annotations, args.crowdhuman_annotations, args.crowdhuman_evaluator,
                         args.stratum, args.iou)


def train_detector_command(args):
    from .detector_training import train_detector
    _device_check(args.device)
    return train_detector(args.annotations, args.images, args.image_list, args.output, args.training_config,
                          args.seed, args.device, args.workers, args.resume, args.epochs, args.batch_size,
                          args.backbone_weights, args.max_images, args.dataset_split, args.name)


def make_roles_command(args):
    from .data_roles import make_roles
    annotations = {key: paths[-1] for key, paths in _pairs(args.annotations, "--annotations").items()}
    return make_roles(args.specification, annotations, args.output, args.protocols,
                      _pairs(args.hp_pools, "--hp-pools"))


def apply_roles_command(args):
    from .data_roles import apply_roles
    return {"manifests": apply_roles(args.roles, args.manifests, args.output)}


def verify_roles_command(args):
    from .data_roles import verify_roles
    return verify_roles(args.roles, args.part, args.output, args.training, args.tuning or (), args.evaluation)


def decoder_report_command(args):
    from .comparison import decoder_report
    return decoder_report(args.evaluations, args.output, args.complete or (), args.statistics or (), args.alpha)


def pipeline_command(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    training = argparse.Namespace(**vars(args))
    training.output = str(output / "training")
    trained = train_command(training)
    checkpoint = trained.get("checkpoint", trained.get("best_checkpoint"))
    if not checkpoint:
        raise RuntimeError("Training did not return a checkpoint path")
    inference = argparse.Namespace(**vars(args))
    inference.checkpoint = checkpoint
    inference.output = str(output / "inference")
    inference.role = "audit"
    tuning, fitted = None, None
    methods = expand_methods(getattr(args, "decoders", None) or DEFAULT_METHODS)
    official = bool(getattr(args, "coco_annotations", None) or getattr(args, "in_process", False) or
                    (getattr(args, "crowdhuman_annotations", None) and getattr(args, "crowdhuman_evaluator", None)))
    if tuple(methods) != DEFAULT_METHODS:
        learned = [name for name in methods if name in LEARNED_DECODERS]
        if learned:
            fitting = argparse.Namespace(**vars(args))
            fitting.output = str(output / "decoder_models")
            fitting.decoders, fitting.epochs = learned, getattr(args, "decoder_epochs", 8)
            fitting.learning_rate, fitting.iou = 1e-4, .5
            fitted = fit_decoders_command(fitting)
            inference.decoder_models = fitting.output
        if official:
            tuning_args = argparse.Namespace(**vars(args))
            tuning_args.checkpoint = checkpoint
            tuning_args.output = str(output / "tuning")
            tuning_args.budget = 100
            tuning_args.allow_matching_proxy = False
            tuning_args.decoders = [name for name in methods if name in COMPARISON_DECODERS]
            tuning_args.decoder_models = getattr(inference, "decoder_models", None)
            if getattr(args, "development_annotations", None):
                if getattr(args, "coco_annotations", None):
                    tuning_args.coco_annotations = args.development_annotations
                else:
                    tuning_args.crowdhuman_annotations = args.development_annotations
            tuning = tune_decoders_command(tuning_args)
            inference.decoder_tuning = str(output / "tuning" / "DECODER_TUNING.json")
    elif official:
        tuning_args = argparse.Namespace(**vars(args))
        tuning_args.checkpoint = checkpoint
        tuning_args.output = str(output / "tuning")
        tuning_args.budget = 100
        tuning_args.allow_matching_proxy = False
        if getattr(args, "development_annotations", None):
            if getattr(args, "coco_annotations", None):
                tuning_args.coco_annotations = args.development_annotations
            else:
                tuning_args.crowdhuman_annotations = args.development_annotations
        tuning = tune_local_command(tuning_args)
        inference.fallback_threshold = tuning["best_threshold"]
    inferred = infer_command(inference)
    evaluation = argparse.Namespace(**vars(args))
    evaluation.predictions = inference.output
    evaluation.output = str(output / "evaluation")
    evaluation.role = "audit"
    evaluated = evaluate_command(evaluation)
    result = {"training": trained, "decoder_models": fitted, "tuning": tuning, "inference": inferred,
              "evaluation": evaluated, "is_synthetic": evaluated["is_synthetic"],
              "risk_certificate": "not_requested_or_not_eligible"}
    atomic_json(output / "PIPELINE.json", result)
    return result


def smoke_command(args):
    from .demo import create_synthetic_dataset, analytic_evidence
    output = Path(args.output)
    manifest = create_synthetic_dataset(output / "synthetic")
    records = load_manifest(manifest, "audit")
    config = SolverConfig()
    diagnostic = []
    for record in records:
        q, r = analytic_evidence(record)
        for k in (1, 2, 3, 5):
            result = allocate(q, r, k, record.ids.tolist(), config,
                              image_id=record.image_id, candidate_export_hash=record_hash(record))
            checked = check_certificate(result["certificate"])
            if not checked["valid"]:
                raise AssertionError(checked)
            row = audit_record(record, result["selected"], k, status=result["status"])
            diagnostic.append(row)
            atomic_json(output / "analytic_certificates" / f"{record.image_id}_K{k}.json", result["certificate"])
    result = {"version": __version__, "synthetic_only": True, "analytic_audits": diagnostic,
              "analytical_certificates_checked": len(diagnostic), "neural_pipeline": None,
              "note": "Synthetic execution check. These numbers are not detection-benchmark results."}
    if args.neural:
        neural = argparse.Namespace(manifest=manifest, output=str(output / "neural"), epochs=2,
                  seed=1, device=args.device, resume=None, quality_mode="iou50", config=None,
                  budgets=[2, 3], coco_annotations=None, iou=.5, fallback_threshold=.5)
        result["neural_pipeline"] = pipeline_command(neural)
    atomic_json(output / "SMOKE_REPORT.json", result)
    return result


def self_test_command(args):
    tests = Path(__file__).resolve().parent.parent / "tests"
    if not tests.is_dir():
        raise RuntimeError("Self-test requires the extracted source release, which includes tests/")
    suite = unittest.TestSuite()
    neural_files = {"test_evidence.py", "test_integration.py", "test_detection_datasets.py", "test_pipeline_integrity.py"}
    patterns = [path.name for path in sorted(tests.glob("test_*.py"))
                if args.neural or path.name not in neural_files]
    for pattern in patterns:
        suite.addTests(unittest.defaultTestLoader.discover(str(tests), pattern=pattern))
    buffer = io.StringIO()
    result = unittest.TextTestRunner(stream=buffer, verbosity=2).run(suite)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "TEST_LOG.txt").write_text(buffer.getvalue())
    summary = {"tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
               "skipped": len(result.skipped), "success": result.wasSuccessful(), "neural_requested": args.neural,
               "python": platform.python_version(), "numpy": np.__version__, "package_version": __version__}
    atomic_json(output / "TEST_REPORT.json", summary)
    print(buffer.getvalue())
    if not result.wasSuccessful():
        raise RuntimeError("Verification failed; see TEST_LOG.txt")
    return summary


def verify_run_command(args):
    source = Path(args.run).resolve()
    source_dir = source if source.is_dir() else source.parent
    if Path(args.output).resolve() == source_dir:
        raise ValueError("Use a separate output directory for the verification report")
    result = verify_run(source, check_inputs=args.check_inputs)
    atomic_json(Path(args.output) / "RUN_VERIFICATION.json", result)
    if not result["valid"]:
        raise ValueError(f"Run verification failed: {result['errors']}")
    return result


def tune_solver_command(args):
    from .mechanisms import tune_solver
    _device_check(args.device)
    retune = json.loads(Path(args.retune).read_text()) if Path(args.retune).is_file() else json.loads(args.retune)
    fixed = json.loads(args.fixed) if args.fixed else None
    return tune_solver(args.manifest, args.checkpoint, args.output, retune, solver_config(args), fixed,
                       args.budget, args.unit_mass, args.device, args.search)


def diagnose_command(args):
    from .diagnostics import diagnose_run
    return diagnose_run(args.run, args.output, args.budget, args.exact, args.oracles, args.corruption or (),
                        args.iou, args.time_limit, args.limit)


def dense_groups_command(args):
    from .diagnostics import dense_group_run
    models = None
    if args.decoder_models:
        from .comparison import load_decoder_models
        models = load_decoder_models(args.decoder_models)
    return dense_group_run(args.run, args.output, tuple(args.sizes), args.overlap, args.iou, models)


def clone_test_command(args):
    from .diagnostics import clone_run
    _device_check(args.device)
    return clone_run(args.manifest, args.checkpoint, args.output, tuple(args.copies), args.budget, args.unit_mass,
                     solver_config(args), args.device, args.role)


def register_run_command(args):
    from .mechanisms import register_run
    return register_run(args.manifest, args.predictions, args.output)


def make_tables_command(args):
    from .tables import make_tables
    return make_tables(args.runs, args.output, args.specification, args.workers, args.only)


def make_parser():
    parser = argparse.ArgumentParser(description="DIAL-Det object detection: COCO, CrowdHuman and CityPersons")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p, manifest=False, device=False):
        p.add_argument("--output", required=True)
        p.add_argument("--dataset", type=canonical_dataset,
                       choices=("coco", "crowdhuman", "citypersons", "synthetic", "generic"),
                       default=None, help="Detection dataset; checked against the manifest or export command")
        if manifest:
            p.add_argument("--manifest", required=True)
        if device:
            p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    def solver(p):
        p.add_argument("--config", help="JSON config; solver field contains SolverConfig keys")
        for key in ("rho", "eta", "lam", "p", "theta", "lp-time-limit", "fallback-threshold"):
            p.add_argument("--" + key, type=float, default=None)
        for key in ("exact-limit", "beam-width", "split-limit", "max-cliques"):
            p.add_argument("--" + key, type=int, default=None)

    def decoder_options(p, default=None):
        p.add_argument("--decoders", nargs="+", default=default or list(DEFAULT_METHODS),
                       help="Methods to run: dialdet, greedy and the comparison decoders " + ", ".join(COMPARISON_DECODERS)
                            + "; 'decoders' selects every comparison decoder and 'all' adds dialdet and greedy")
        p.add_argument("--decoder-models", help="Directory written by fit-decoders")

    def evaluator(p):
        annotations = p.add_mutually_exclusive_group()
        annotations.add_argument("--coco-annotations", help="Native COCO JSON for official COCOeval AP")
        annotations.add_argument("--crowdhuman-annotations", help="Native CrowdHuman ODGT for the requested population")
        p.add_argument("--crowdhuman-evaluator", help="Official CrowdDetection checkout containing APMRToolkits")
        p.add_argument("--in-process", action="store_true",
                       help="Development metric from dialdet.evaluation_core: COCO AP, CrowdHuman AP50, CityPersons MR-2")

    for name in ("self-test", "smoke"):
        p = commands.add_parser(name)
        common(p, device=True)
        p.add_argument("--neural", action="store_true")
    for name in ("train", "pipeline"):
        p = commands.add_parser(name)
        common(p, manifest=True, device=True)
        p.add_argument("--epochs", type=int, default=30)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--resume")
        p.add_argument("--quality-mode", choices=("auto", "coco", "iou50"), default="auto",
                       help="auto: COCO ten-threshold mean; CrowdHuman/CityPersons probability at IoU 0.50")
        solver(p)
        if name == "pipeline":
            p.add_argument("--budgets", type=int, nargs="+", default=[10, 25, 50, 100, 200])
            decoder_options(p)
            p.add_argument("--decoder-epochs", type=int, default=8, help="Seq2Seq-NMS training epochs")
            evaluator(p)
            p.add_argument("--development-annotations",
                           help="Separate development JSON/ODGT for threshold tuning; defaults to the evaluation annotation file")
            p.add_argument("--iou", type=float, default=.5)
    p = commands.add_parser("infer")
    common(p, manifest=True, device=True)
    solver(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--unit-mass", action="store_true", help="Coverage weights mu = 1 (removal N)")
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32", help="Evidence precision on CUDA")
    p.add_argument("--warmup", type=int, default=0, help="Untimed evidence passes before the timed run")
    p.add_argument("--quality-mode", choices=("auto", "coco", "iou50"), default="auto")
    p.add_argument("--budgets", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    p.add_argument("--role", choices=("audit", "calibration", "dev", "pool"), default="audit")
    decoder_options(p)
    p.add_argument("--decoder-tuning", help="DECODER_TUNING.json from tune-decoders; untuned decoders use published defaults")
    p = commands.add_parser("evaluate")
    common(p, manifest=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--role", default="audit")
    evaluator(p)
    p.add_argument("--iou", type=float, default=.5)
    p.add_argument("--track", choices=("membership", "complete"), default="membership",
                   help="membership: native scores restored; complete: each method's own output scores")
    p = commands.add_parser("fit-decoders", help="Fit IoU-aware calibration and Seq2Seq-NMS on the train split")
    common(p, manifest=True)
    p.add_argument("--decoders", nargs="+", default=list(LEARNED_DECODERS), choices=LEARNED_DECODERS)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--iou", type=float, default=.5)
    p = commands.add_parser("tune-decoders", help="Score the 24 development configurations of every comparison decoder")
    common(p, manifest=True, device=True)
    p.add_argument("--checkpoint", help="Evidence checkpoint; required for decoders on (q, r)")
    p.add_argument("--quality-mode", choices=("auto", "coco", "iou50"), default="auto")
    decoder_options(p, default=["decoders"])
    evaluator(p)
    p.add_argument("--allow-matching-proxy", action="store_true")
    p.add_argument("--budget", type=int, default=100)
    p = commands.add_parser("make-roles", help="Write the image-ID list of every data role from the official annotations")
    common(p)
    p.add_argument("--specification", help="Data-role specification; default configs/data_roles.json")
    p.add_argument("--annotations", nargs="+", required=True,
                   help="source=path pairs, e.g. coco_val2017=instances_val2017.json crowdhuman_train=annotation_train.odgt")
    p.add_argument("--protocols", nargs="+", help="Build only these protocols")
    p.add_argument("--hp-pools", nargs="+", help="protocol=manifest pairs of frozen candidate pools for the HP strata")
    p = commands.add_parser("apply-roles", help="Assign manifest roles to exported candidates from the role lists")
    common(p)
    p.add_argument("--roles", required=True, help="ROLES.json written by make-roles")
    p.add_argument("--manifests", nargs="+", required=True, help="Frozen candidate pools that hold the listed images")
    p = commands.add_parser("verify-roles", help="Check that a run used exactly the images of the role lists")
    common(p)
    p.add_argument("--roles", required=True, help="ROLES.json written by make-roles")
    p.add_argument("--part", required=True, help="fold_0, fold_1 or union for cross-fitted sets; manifest otherwise")
    p.add_argument("--training", help="Training directory holding populations.json")
    p.add_argument("--tuning", nargs="+", help="LOCAL_TUNING.json or DECODER_TUNING.json files")
    p.add_argument("--evaluation", help="Evaluation directory holding per_image_audits.json")
    p = commands.add_parser("decoder-report", help="Table of every decoder from evaluations and paired statistics")
    common(p)
    p.add_argument("--evaluations", nargs="+", required=True, help="Membership-track EVALUATION.json, one per seed")
    p.add_argument("--complete", nargs="+", help="Complete-track EVALUATION.json, one per seed")
    p.add_argument("--statistics", nargs="+", help="PAIRED_STATISTICS.json files of DIAL-Det against each decoder")
    p.add_argument("--alpha", type=float, default=.05)
    p = commands.add_parser("tune-local")
    common(p, manifest=True, device=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--quality-mode", choices=("auto", "coco", "iou50"), default="auto")
    evaluator(p)
    p.add_argument("--allow-matching-proxy", action="store_true")
    p.add_argument("--budget", type=int, default=100)
    for name in ("export-coco", "export-crowdhuman", "export-citypersons"):
        p = commands.add_parser(name)
        common(p, device=True)
        p.add_argument("--annotations", required=True)
        p.add_argument("--images", required=True)
        p.add_argument("--weights", required=name != "export-coco")
        if name == "export-coco":
            p.add_argument("--download-weights", action="store_true")
        else:
            p.add_argument("--person-class-id", type=int, default=1)
            p.add_argument("--split", "--dataset-split", dest="dataset_split", default=None,
                           help="Source annotation split; inferred from canonical annotation filenames")
        if name == "export-citypersons":
            p.add_argument("--coordinate-origin", type=int, choices=(0, 1), default=0,
                           help="0 preserves official annotation coordinates; 1 explicitly subtracts one from x/y")
            p.add_argument("--citypersons-subset", choices=("all", "reasonable"), default="all",
                           help="Annotation target filter; CityPersons MR-2 of the tables uses the reasonable setup")
        p.add_argument("--num-classes", type=int, default=91 if name == "export-coco" else 2,
                       help="Frozen detector label-table size including background")
        p.add_argument("--max-images", type=int)
        p.add_argument("--image-list", help="Export only these image IDs, one per line, e.g. a role list")
        p.add_argument("--role", choices=("pool", "train", "dev", "calibration", "audit"), default="pool")
        p.add_argument("--score-floor", type=float)
    p = commands.add_parser("export-candidates",
                            help="Frozen candidates of a detector preset of configs/detectors.json")
    common(p, device=True)
    p.add_argument("--detector", required=True, help="Export preset, e.g. coco_yolov8n or crowdhuman_crowddet")
    p.add_argument("--framework", choices=("torchvision", "ultralytics", "rtdetr", "mmdet"),
                   help="Override for presets that list several frameworks")
    p.add_argument("--checkpoint", help="Detector weights; their SHA-256 enters every record")
    p.add_argument("--config", dest="detector_config", help="Detector configuration, absolute or relative to --codebase")
    p.add_argument("--codebase", help="Source tree that defines the detector")
    p.add_argument("--specification", help="Detector presets; default configs/detectors.json")
    p.add_argument("--annotations", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--image-list", help="Export only these image IDs, one per line, e.g. a role list")
    p.add_argument("--max-images", type=int)
    p.add_argument("--role", choices=("pool", "train", "dev", "calibration", "audit"), default="pool")
    p.add_argument("--split", "--dataset-split", dest="dataset_split", default=None)
    p.add_argument("--person-class-id", type=int, default=1)
    p.add_argument("--coordinate-origin", type=int, choices=(0, 1), default=0)
    p.add_argument("--citypersons-subset", choices=("all", "reasonable"), default="all")
    p.add_argument("--num-classes", type=int, help="torchvision label-table size including background")
    p.add_argument("--download-weights", action="store_true", help="torchvision COCO weights")
    p.add_argument("--score-floor", type=float, help="Override of the detector's own score floor")
    p.add_argument("--max-candidates", type=int, default=500)
    p.add_argument("--imgsz", type=int, help="Override of the Ultralytics input size")
    p.add_argument("--feature-module", help="Module whose input is the query feature, when no layer is matched")
    p.add_argument("--no-check", action="store_true", help="Skip the per-image comparison with the own detections")
    p = commands.add_parser("native-report",
                            help="Each detector's native decoder on its frozen export, through the dataset evaluator")
    common(p, manifest=True)
    p.add_argument("--role", choices=("pool", "train", "dev", "calibration", "audit"), default="pool")
    p.add_argument("--detector", help="Export preset; names the native decoder and the Table 1 reference")
    p.add_argument("--specification", help="Detector presets; default configs/detectors.json")
    p.add_argument("--stratum", choices=("high_pressure",))
    p.add_argument("--budgets", type=int, nargs="+", default=[100, 10])
    p.add_argument("--iou", type=float, default=.5)
    evaluator(p)
    p = commands.add_parser("train-detector", help="Train a CrowdHuman R50-FPN detector on a role list")
    common(p, device=True)
    p.add_argument("--annotations", required=True, help="annotation_train.odgt")
    p.add_argument("--images", required=True, help="CrowdHuman image directory")
    p.add_argument("--image-list", required=True, help="Role list of the training images")
    p.add_argument("--training-config", help="Default configs/detector_training.json")
    p.add_argument("--name", help="deployed, fold_0, ..., fold_3 or 8k")
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--backbone-weights", help="Local ImageNet ResNet-50 state dictionary")
    p.add_argument("--max-images", type=int)
    p.add_argument("--split", "--dataset-split", dest="dataset_split", default=None)
    p.add_argument("--resume", action="store_true")
    p = commands.add_parser("make-crossfit")
    common(p, manifest=True)
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--dev-fraction", type=float, default=.2)
    p = commands.add_parser("merge-crossfit")
    common(p)
    p.add_argument("--manifests", nargs=2, required=True)
    p.add_argument("--prediction-dirs", nargs=2, required=True)
    p = commands.add_parser("check-certificate")
    common(p)
    p.add_argument("--certificate", required=True)
    p = commands.add_parser("risk-report")
    common(p)
    p.add_argument("--policy-records", required=True)
    p.add_argument("--development-scores", required=True)
    p.add_argument("--provenance", required=True)
    p = commands.add_parser("collect-risk")
    common(p, manifest=True, device=True)
    solver(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--quality-mode", choices=("auto", "coco", "iou50"), default="auto")
    p.add_argument("--budget", type=int, default=100)
    p = commands.add_parser("validate-manifest", help="Inspect all candidate files and data roles before training")
    common(p, manifest=True)
    p.add_argument("--role", choices=("train", "dev", "calibration", "audit", "pool"))
    p = commands.add_parser("verify-run", help="Verify recorded output and optionally external input hashes")
    common(p)
    p.add_argument("--run", required=True)
    p.add_argument("--check-inputs", action="store_true")
    p = commands.add_parser("paired-statistics", help="Paired crossed image-seed bootstrap on complete held-out runs")
    common(p)
    p.add_argument("--specification", required=True)
    p = commands.add_parser("study", help="Plan or execute a versioned multi-seed COCO cross-fit study")
    common(p)
    p.add_argument("--specification", required=True,
                   help="Version-1 study JSON; paths resolve relative to this file")
    p.add_argument("--execute", action="store_true",
                   help="Run the recorded tasks; the default only validates and writes a plan")
    p.add_argument("--resume", action="store_true",
                   help="Verify and reuse completed tasks in an unchanged study")
    p = commands.add_parser("compare-results", help="Compare versioned reference values with verified local artifacts")
    common(p)
    p.add_argument("--generated", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--allow-partial", action="store_true")
    p = commands.add_parser("tune-solver", help="Choose solver weights on development evidence by the in-process metric")
    common(p, manifest=True, device=True)
    solver(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--retune", required=True, help="JSON object or file: parameter -> list of values")
    p.add_argument("--fixed", help="JSON object of solver values held fixed, e.g. {\"eta\": 0.0}")
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--unit-mass", action="store_true")
    p.add_argument("--search", choices=("dialdet", "greedy"), default="dialdet")
    p = commands.add_parser("diagnose", help="Per-image certificate, workload, identity, budget and oracle records")
    p.add_argument("--run", required=True, help="RUN.json written by register-run, or its directory")
    p.add_argument("--output", required=True)
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--exact", action="store_true", help="Solve (D.1) exactly for every image that is not a rounded optimum")
    p.add_argument("--oracles", action="store_true", help="Decode the oracle sequence")
    p.add_argument("--corruption", type=float, nargs="+", help="Shares of corrupted links")
    p.add_argument("--iou", type=float, default=.5)
    p.add_argument("--time-limit", type=float, default=120.)
    p.add_argument("--limit", type=int)
    p = commands.add_parser("dense-groups", help="Decode cliques of overlapping persons with K = b")
    p.add_argument("--run", required=True, help="RUN.json of an inference with every decoder")
    p.add_argument("--output", required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    p.add_argument("--overlap", type=float, default=.3)
    p.add_argument("--iou", type=float, default=.5)
    p.add_argument("--decoder-models", help="Directory written by fit-decoders")
    p = commands.add_parser("clone-test", help="Duplicate one identity b - 1 times, re-encode and decode")
    common(p, manifest=True, device=True)
    solver(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--unit-mass", action="store_true")
    p.add_argument("--role", default="audit")
    p = commands.add_parser("register-run", help="Record the manifest and predictions of one run for the tables")
    p.add_argument("--manifest", required=True)
    p.add_argument("--predictions", required=True, help="Directory holding predictions.jsonl")
    p.add_argument("--output", required=True, help="Directory that receives RUN.json")
    p = commands.add_parser("make-tables", help="Every table of the paper and appendices from the recorded runs")
    p.add_argument("--runs", required=True, help="Root of the run layout of configs/tables.json")
    p.add_argument("--output", required=True)
    p.add_argument("--specification", help="Default configs/tables.json")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--only", nargs="+", help="Setting keys to compute")
    p = commands.add_parser("score-family", help="Measure development utility for the registered 24-policy family")
    common(p, manifest=True, device=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--policy-records", required=True,
                   help="Registered complete-policy definitions; calibration losses are ignored")
    evaluator(p)
    p.add_argument("--allow-matching-proxy", action="store_true",
                   help="Diagnostic development scores only; cannot enable risk certification")
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.command == "verify-run":
        source = Path(args.run).resolve()
        if Path(args.output).resolve() == (source if source.is_dir() else source.parent):
            print("Use a separate output directory for the verification report", file=sys.stderr)
            return 2
    try:
        atomic_json(Path(args.output) / "RUN_STATUS.json", {"status": "running", "command": args.command})
        validate_dataset_arguments(args)
        if hasattr(args, "budgets") and any(k < 1 for k in args.budgets):
            raise ValueError("All CLI report budgets must be positive")
        if hasattr(args, "budgets") and len(set(args.budgets)) != len(args.budgets):
            raise ValueError("Budgets must be unique")
        handlers = {"train": train_command, "infer": infer_command, "evaluate": evaluate_command,
                    "pipeline": pipeline_command, "smoke": smoke_command, "self-test": self_test_command,
                    "tune-local": tune_local_command, "fit-decoders": fit_decoders_command,
                    "tune-decoders": tune_decoders_command, "decoder-report": decoder_report_command,
                    "make-roles": make_roles_command, "apply-roles": apply_roles_command,
                    "verify-roles": verify_roles_command, "export-candidates": export_candidates_command,
                    "native-report": native_report_command, "train-detector": train_detector_command,
                    "tune-solver": tune_solver_command, "diagnose": diagnose_command,
                    "dense-groups": dense_groups_command, "clone-test": clone_test_command,
                    "register-run": register_run_command, "make-tables": make_tables_command}
        if args.command in handlers:
            result = handlers[args.command](args)
        elif args.command == "export-coco":
            from .exporter import export_coco
            _device_check(args.device)
            from .candidate_export import read_image_list
            result = export_coco(args.images, args.annotations, args.output, checkpoint=args.weights,
                       download_weights=args.download_weights, limit=args.max_images, device=args.device,
                       score_floor=args.score_floor, role=args.role, num_classes=args.num_classes,
                       image_ids=read_image_list(args.image_list) if args.image_list else None)
        elif args.command in ("export-crowdhuman", "export-citypersons"):
            from . import exporter
            _device_check(args.device)
            export = getattr(exporter, args.command.replace("-", "_"))
            from .candidate_export import read_image_list
            options = {"checkpoint": args.weights, "limit": args.max_images, "device": args.device,
                       "score_floor": args.score_floor, "role": args.role, "num_classes": args.num_classes,
                       "person_class_id": args.person_class_id, "dataset_split": args.dataset_split,
                       "image_ids": read_image_list(args.image_list) if args.image_list else None}
            if args.command == "export-citypersons":
                options["coordinate_origin"] = args.coordinate_origin
                options["subset"] = args.citypersons_subset
            result = export(args.images, args.annotations, args.output, **options)
        elif args.command == "make-crossfit":
            # Inspect one candidate file at a time. A COCO dataset name must
            # never erase an explicit synthetic flag on an exported record.
            inspected = inspect_manifest(args.manifest)
            folds = make_crossfit_manifests(args.manifest, args.output, args.seed, args.dev_fraction)
            for filename in folds:
                fold = json.loads(Path(filename).read_text())
                fold["is_synthetic"] = inspected["is_synthetic"]
                atomic_json(filename, fold)
            result = {"manifests": folds, "is_synthetic": inspected["is_synthetic"]}
        elif args.command == "merge-crossfit":
            from .crossfit import merge_runs
            result = merge_runs(args.manifests, args.prediction_dirs, args.output)
        elif args.command == "check-certificate":
            result = check_certificate(json.loads(Path(args.certificate).read_text()))
            atomic_json(Path(args.output) / "CERTIFICATE_CHECK.json", result)
            if not result["valid"]:
                raise ValueError(f"Certificate rejected: {result.get('errors')}")
        elif args.command == "risk-report":
            from .risk import evaluate_family
            result = evaluate_family(json.loads(Path(args.policy_records).read_text()),
                     json.loads(Path(args.development_scores).read_text()), json.loads(Path(args.provenance).read_text()))
            atomic_json(Path(args.output) / "RISK_REPORT.json", result)
        elif args.command == "collect-risk":
            from .risk_runtime import collect_policy_records
            _device_check(args.device)
            result = collect_policy_records(args.manifest, args.checkpoint, args.output,
                                             args.budget, args.device, solver_config(args), args.quality_mode)
        elif args.command == "validate-manifest":
            result = inspect_manifest(args.manifest, args.role)
            atomic_json(Path(args.output) / "MANIFEST_CHECK.json", result)
        elif args.command == "verify-run":
            result = verify_run_command(args)
        elif args.command == "paired-statistics":
            from .statistical_workflow import run_paired_statistics
            result = run_paired_statistics(args.specification, args.output)
        elif args.command == "study":
            from .study import run_study
            if args.dataset not in (None, "coco"):
                raise ValueError("The study workflow requires --dataset coco, or no dataset override")
            result = run_study(args.specification, args.output,
                               execute=args.execute, resume=args.resume)
        elif args.command == "compare-results":
            from .results import compare_results
            result = compare_results(args.generated, args.reference, args.allow_partial)
            atomic_json(Path(args.output) / "RESULT_COMPARISON.json", result)
        elif args.command == "score-family":
            from .development import score_policy_family
            _device_check(args.device)
            result = score_policy_family(args.manifest, args.checkpoint, args.policy_records, args.output,
                        args.device, args.coco_annotations, args.crowdhuman_annotations,
                        args.crowdhuman_evaluator, args.allow_matching_proxy)
        else:
            raise AssertionError(args.command)
        synthetic = result.get("is_synthetic")
        if args.command in ("smoke", "self-test"):
            synthetic = True
        if getattr(args, "manifest", None):
            declared = classify_synthetic(manifest_document(args.manifest))
            if declared is True:
                synthetic = True
            elif declared is False and synthetic is not True:
                synthetic = False
        write_run_manifest(args.output, args.command, vars(args), invocation_inputs(vars(args)), synthetic=synthetic)
        completion = {"command": args.command, "status": "completed",
                      "output": str(Path(args.output).resolve())}
        if args.command == "study":
            completion["study_status"] = result.get("status")
            completion["execute_requested"] = args.execute
        print(json.dumps(completion))
        return 0
    except Exception as exc:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        atomic_json(Path(args.output) / "FAILURE.json", {"command": args.command, "type": type(exc).__name__, "message": str(exc)})
        atomic_json(Path(args.output) / "RUN_STATUS.json", {"status": "failed", "command": args.command})
        traceback.print_exc()
        return 1

