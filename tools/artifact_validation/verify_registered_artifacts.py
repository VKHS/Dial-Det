"""Read-only integrity checks. Hash agreement alone does not establish authenticity."""
import hashlib
import json
from pathlib import Path
import re

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def document(path):
    return json.loads(Path(path).read_text())

def resolve(path, maps):
    path = str(path)
    for old, new in maps:
        old = old.rstrip("/")
        if path == old or path.startswith(old + "/"):
            return Path(new) / path[len(old):].lstrip("/")
    return Path(path)

def verify(path, rows, mode, maps=(), expected_images=2370, rehearsal=False):
    """Check original registered paths, bytes, audit identities and run layout."""
    path = Path(path).resolve()
    errors = []
    info = {"diagnostics_sha256": None, "seed": None, "checkpoint_sha256": None}
    def require(ok, msg):
        if not ok:
            errors.append(msg)
    try:
        info["diagnostics_sha256"] = digest(path)
        summary = document(path.with_name("DIAGNOSTICS.json"))
        require(summary.get("schema") == "dialdet-diagnostics-v1", "wrong diagnostics summary schema")
        require(summary.get("images") == len(rows) == (len(rows) if rehearsal else expected_images) and len(rows) > 0, "population count mismatch")
        require(summary.get("K") == 100, "wrong primary budget")
        require(resolve(summary["diagnostics"], maps).resolve() == path, "summary names another diagnostics file")
        run_path = resolve(summary["run"], maps).resolve()
        run = document(run_path)
        require(run.get("schema") == "dialdet-run-v1", "wrong registration schema")
        require(run_path == path.parent.parent / "registered" / "RUN.json", "registration is not the expected sibling run")
        parts = run_path.parts
        seeds = [int(x[4:]) for x in parts if re.fullmatch(r"seed[0-9]+", x)]
        seed = seeds[-1] if seeds else None
        info["seed"] = seed
        if mode in ("full", "budgets"):
            require("crowdhuman_r50_fpn_focal" in parts and "mechanisms" not in parts and "timing" not in parts,
                    "not a focal settings run")
            require(seed in (1,2,3,4,5), "unrecognized seed")
            require(set(summary.get("budgets", [])) == {10,25,50,100,200}, "wrong registered budget family")
            if mode == "full":
                require(summary.get("exact") is True and summary.get("oracles") is True, "deployed diagnostics need exact and oracle runs")
                require(.3 in summary.get("corruption", []), "30% corruption is missing")
        elif mode == "timing":
            require("timing" in parts and "crowdhuman_r50_fpn_focal" in parts, "not a timing run")
        else:
            require("mechanisms" in parts and parts[parts.index("mechanisms")+1] == mode, "wrong ablation run")
            if mode == "no_transitivity":
                require(.3 in summary.get("corruption", []), "30% corruption is missing")
        if mode not in ("full","budgets"):
            require(set(summary.get("budgets", [])) == {100}, "expected K=100 only")
        manifest = resolve(run["manifest"], maps)
        prediction_dir = resolve(run["predictions"], maps)
        predictions = prediction_dir / "predictions.jsonl"
        info["manifest_sha256"] = digest(manifest)
        info["predictions_sha256"] = digest(predictions)
        require(info["manifest_sha256"] == run.get("manifest_sha256"), "candidate manifest hash mismatch")
        require(info["predictions_sha256"] == run.get("predictions_sha256"), "prediction hash mismatch")
        m = document(manifest)
        audit = [str(x["image_id"]) for x in m["records"] if x.get("role") == "audit"]
        require(m.get("dataset") == "crowdhuman", "wrong dataset")
        require(len(audit) == len(set(audit)), "duplicate audit manifest IDs")
        require(set(audit) == {str(r["image_id"]) for r in rows}, "audit population IDs differ")
        marked = any(m.get(k) is True for k in ("synthetic","is_synthetic","synthetic_only"))
        require(marked if rehearsal else not marked, "rehearsal needs a manifest marked synthetic" if rehearsal else "synthetic manifest")
        inf = document(prediction_dir / "INFERENCE.json")
        require(inf.get("is_synthetic") is (True if rehearsal else False), "rehearsal needs an inference summary marked synthetic" if rehearsal else "inference does not explicitly identify a nonsynthetic run")
        require(inf.get("manifest_sha256") == info["manifest_sha256"], "inference manifest hash mismatch")
        require(inf.get("role") == "audit", "wrong inference role")
        require(inf.get("solver") == summary.get("solver"), "solver configuration mismatch")
        info["checkpoint_sha256"] = inf.get("checkpoint_sha256")
        require(isinstance(info["checkpoint_sha256"], str) and len(info["checkpoint_sha256"]) == 64, "missing checkpoint hash")
        if mode == "timing":
            require(inf.get("precision") == "fp16", "timing run not FP16")
        if mode in ("full", "budgets", "no_price"):
            for name, val in {"rho":0 if mode == "no_price" else .08,"eta":.2,"lam":1.25,"p":2,"theta":.05}.items():
                require(summary.get("solver",{}).get(name) == val, "unexpected solver parameter "+name)
        methods = set(inf["methods"])
        required = {"dialdet", "local", "greedy"} if mode in ("full", "budgets") else {"dialdet"}
        require(required <= methods, "missing required decoder")
        budgets = set(summary["budgets"])
        require(set(inf["budgets"]) == budgets, "inference budgets differ")
        primary = check_predictions(predictions, audit, methods, budgets)
        require(set(primary) == set(audit), "primary prediction coverage differs")
        for r in rows:
            p = primary.get(str(r["image_id"]))
            if p is None:
                continue
            require(p.get("status") == r["status"], "prediction status differs: "+str(r["image_id"]))
            require(len(p["selected_indices"]) == r["identity"]["selected"], "selected count differs: "+str(r["image_id"]))
        # Rehash actual candidate exports, not just the list of their hashes.
        for entry in m["records"]:
            if entry.get("role") == "audit":
                recorded = Path(entry["path"])
                candidate = resolve(recorded, maps) if recorded.is_absolute() else manifest.parent / recorded
                require(bool(entry.get("sha256")) and digest(candidate) == entry.get("sha256"),
                        "candidate digest mismatch: "+str(entry["image_id"]))
        # For the standard pipeline, tie the checkpoint to its training sidecar.
        # If archived separately, use --path-map to restore original paths.
        if mode in ("timing", "no_price"):
            runs = prediction_dir.parents[2 if mode == "timing" else 3]
            deployed = runs / "crowdhuman_r50_fpn_focal" / ("seed1" if mode == "timing" else f"seed{seed}") / "run" / "training" / "training_summary.json"
            summaries = [deployed] if deployed.is_file() else []
        else:
            summaries = list(prediction_dir.parent.glob("train*/training_summary.json"))
            summaries += list(prediction_dir.parent.glob("training_summary.json"))
            summaries = sorted(set(summaries))
        require(len(summaries) == 1, "cannot uniquely locate training summary")
        if len(summaries) == 1:
            train = document(summaries[0])
            cfg = train.get("training_config", {})
            require(cfg.get("seed") == (1 if mode == "timing" else seed), "training seed does not match registered seed")
            checkpoint = resolve(train["checkpoint"], maps)
            require(digest(checkpoint) == info["checkpoint_sha256"], "checkpoint hash mismatch")
            if mode == "no_mass_loss":
                require(cfg.get("beta") == 0, "wrong mass-loss configuration")
            elif mode == "no_transitivity":
                require(cfg.get("gamma") == 0, "wrong transitivity configuration")
            elif mode == "no_rescue":
                require(train.get("model_config",{}).get("use_rescue") is False, "wrong rescue configuration")
            else:
                require(cfg.get("beta") == .1 and cfg.get("gamma") == .05, "wrong full-model loss configuration")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
        errors.append("provenance unavailable or invalid: "+str(e))
    return info, errors

def distinct_seeds(infos):
    errors = []
    if sorted(x.get("seed") or -1 for x in infos) != [1,2,3,4,5]:
        errors.append("expected exactly seeds 1 through 5")
    for key in ("diagnostics_sha256","predictions_sha256","checkpoint_sha256"):
        values = [x.get(key) for x in infos]
        if None in values or len(set(values)) != len(values):
            errors.append("missing or repeated "+key)
    if len({x.get("manifest_sha256") for x in infos}) != 1:
        errors.append("seed runs do not share the frozen candidate manifest")
    return errors

def check_predictions(path, audit, methods, budgets):
    """Distinguish a missing row from a valid empty report."""
    expected = {(image, method, k) for image in audit for method in methods for k in budgets}
    primary = {}
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row["image_id"]), row["method"], row["K"]
            if key not in expected:
                raise ValueError(f"Unexpected or duplicate prediction {key}")
            expected.remove(key)
            selected = row["selected_indices"]
            if (not isinstance(selected, list) or len(selected) > key[2]
                    or any(type(i) is not int or i < 0 for i in selected)
                    or len(set(selected)) != len(selected)):
                raise ValueError(f"Invalid selection {key}")
            if key[1:] == ("dialdet", 100):
                primary[key[0]] = row
    if expected:
        raise ValueError(f"Missing {len(expected)} predictions including {min(expected)}")
    return primary
