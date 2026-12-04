from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .data import atomic_json, crossfit_assignment, load_record, manifest_document, sha256_file
from .detection_datasets import _crowdhuman_split, load_citypersons_annotations
from .metrics import high_pressure_ids, maximum_matching

SPEC_SCHEMA = "dialdet-data-roles-spec-v1"
ROLES_SCHEMA = "dialdet-role-set-v1"
LEDGER_SCHEMA = "dialdet-data-roles-v1"
CHECK_SCHEMA = "dialdet-role-check-v1"
DEFAULT_SPECIFICATION = Path(__file__).resolve().parents[1] / "configs" / "data_roles.json"


def load_specification(path=None):
    path = Path(path or DEFAULT_SPECIFICATION)
    document = json.loads(path.read_text())
    if document.get("schema") != SPEC_SCHEMA:
        raise ValueError(f"{path} is not a data-role specification")
    for key in ("uses", "sources", "protocols", "settings"):
        if key not in document:
            raise ValueError(f"Data-role specification lacks {key}")
    for name, protocol in document["protocols"].items():
        if protocol["type"] not in ("crossfit", "focal", "replicate"):
            raise ValueError(f"{name}: unknown protocol type {protocol['type']}")
    for setting in document["settings"]:
        if setting["protocol"] not in document["protocols"]:
            raise ValueError(f"{setting['setting']}: unknown protocol {setting['protocol']}")
    return document


def source_image_ids(kind, path, split=None):
    path = Path(path)
    if kind == "coco":
        images = json.loads(path.read_text())["images"]
        values = sorted({int(item["id"]) for item in images})
        if len(values) != len(images):
            raise ValueError(f"Duplicate COCO image IDs in {path}")
        return [str(value) for value in values]
    if kind == "crowdhuman":
        split = _crowdhuman_split(path, split)
        identifiers = [json.loads(line)["ID"] for line in path.read_text().splitlines() if line.strip()]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError(f"Duplicate CrowdHuman image IDs in {path}")
        return [f"crowdhuman:{split}:{value}" for value in sorted(identifiers)]
    if kind == "citypersons":
        return [image.image_id for image in load_citypersons_annotations(path, split)[0]]
    raise ValueError(f"Unknown dataset kind {kind}")


def _stream(seed, *labels):
    return np.random.default_rng([int(seed), *labels])


def _pick(values, positions):
    return [values[int(i)] for i in sorted(int(i) for i in positions)]


def crossfit_roles(ids, seed, dev_fraction):
    roles = {}
    for fold, assignment in enumerate(crossfit_assignment(len(ids), seed, dev_fraction)):
        for role in ("train", "dev", "audit"):
            roles[f"fold_{fold}/{role}"] = _pick(ids, assignment[role])
    return roles


def focal_roles(train_ids, val_ids, seed, folds, dev_images, calibration_images):
    if dev_images % folds:
        raise ValueError("dev_images must divide evenly among the detector folds")
    if not 0 < calibration_images < len(val_ids) or not 0 < dev_images < len(train_ids):
        raise ValueError("Calibration and development counts must leave nonempty audit and fit populations")
    roles = {"detector/deployed_train": list(train_ids)}
    development = []
    for fold, members in enumerate(np.array_split(_stream(seed, 0).permutation(len(train_ids)), folds)):
        inside = set(int(i) for i in members)
        roles[f"detector/fold_{fold}_train"] = [value for i, value in enumerate(train_ids) if i not in inside]
        roles[f"detector/fold_{fold}_out_of_fold"] = _pick(train_ids, inside)
        development += [int(i) for i in _stream(seed, 1, fold).permutation(members)[:dev_images // folds]]
    held = set(development)
    roles["fit"] = [value for i, value in enumerate(train_ids) if i not in held]
    roles["dev"] = _pick(train_ids, held)
    order = _stream(seed, 2).permutation(len(val_ids))
    roles["calibration"] = _pick(val_ids, order[:calibration_images])
    roles["audit"] = _pick(val_ids, order[calibration_images:])
    return roles


def replicate_roles(base, seed, images):
    fit = base["fit"]
    if not 0 < images <= len(fit):
        raise ValueError("The replicate must draw a nonempty subset of the focal fit population")
    subset = _pick(fit, _stream(seed, 3).permutation(len(fit))[:images])
    return {"detector/train": subset, "fit": list(subset), "dev": list(base["dev"]), "audit": list(base["audit"])}


def _disjoint(roles, pairs):
    return [{"check": f"{a} ∩ {b} = ∅", "pass": not set(roles[a]) & set(roles[b])} for a, b in pairs]


def _partition(roles, parts, whole, label):
    union = [value for part in parts for value in roles[part]]
    return {"check": f"{' ∪ '.join(parts)} = {label}", "pass": len(union) == len(set(union)) and set(union) == set(whole)}


def role_checks(kind, roles, sources):
    if kind == "crossfit":
        whole = sources["evaluation"]
        checks = []
        for fold in (0, 1):
            names = [f"fold_{fold}/{role}" for role in ("train", "dev", "audit")]
            checks += _disjoint(roles, [(names[0], names[1]), (names[0], names[2]), (names[1], names[2])])
            checks.append(_partition(roles, names, whole, "evaluation split"))
        checks.append(_partition(roles, ["fold_0/audit", "fold_1/audit"], whole, "evaluation split"))
        return checks
    if kind == "focal":
        folds = sorted({name.split("_")[1] for name in roles if name.startswith("detector/fold_")})
        checks = _disjoint(roles, [("fit", "dev"), ("calibration", "audit"), ("fit", "audit"), ("dev", "audit"),
                                   ("fit", "calibration"), ("dev", "calibration"),
                                   ("detector/deployed_train", "calibration"), ("detector/deployed_train", "audit")])
        checks += _disjoint(roles, [(f"detector/fold_{k}_train", f"detector/fold_{k}_out_of_fold") for k in folds])
        checks.append(_partition(roles, [f"detector/fold_{k}_out_of_fold" for k in folds], sources["train"],
                                 "training split"))
        checks.append(_partition(roles, ["fit", "dev"], sources["train"], "training split"))
        checks.append(_partition(roles, ["calibration", "audit"], sources["val"], "validation split"))
        return checks
    return _disjoint(roles, [("fit", "dev"), ("fit", "audit"), ("dev", "audit"), ("detector/train", "dev"),
                             ("detector/train", "audit")]) + [
        {"check": "detector/train = fit", "pass": roles["detector/train"] == roles["fit"]}]


MANIFEST_ROLES = {
    "crossfit": {"fold_0": {"train": "fold_0/train", "dev": "fold_0/dev", "audit": "fold_0/audit"},
                 "fold_1": {"train": "fold_1/train", "dev": "fold_1/dev", "audit": "fold_1/audit"}},
    "focal": {"manifest": {"train": "fit", "dev": "dev", "calibration": "calibration", "audit": "audit"}},
    "replicate": {"manifest": {"train": "fit", "dev": "dev", "audit": "audit"}},
}


def attainable_rows(manifests, image_ids, iou_threshold=.5):
    entries = {}
    for manifest in manifests:
        document = manifest_document(manifest)
        for entry in document["records"]:
            entries[str(entry["image_id"])] = Path(manifest).parent / entry["path"]
    missing = [value for value in image_ids if value not in entries]
    if missing:
        raise ValueError(f"{len(missing)} images are absent from the candidate pools, e.g. {missing[0]}")
    return [{"image_id": value, "H": len(maximum_matching(load_record(entries[value]), None, iou_threshold))}
            for value in image_ids]


def _write_list(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(f"{value}\n" for value in values).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build_role_set(specification, name, annotations, output, pools=None):
    protocol = specification["protocols"][name]
    kind = protocol["type"]
    base = specification["protocols"][protocol["base"]] if kind == "replicate" else protocol
    sources, files = {}, {}
    for role, source in base["sources"].items():
        if source not in annotations:
            raise ValueError(f"{name} needs the annotation file of {source}")
        entry = specification["sources"][source]
        sources[role] = source_image_ids(entry["dataset"], annotations[source], entry.get("split"))
        files[source] = {"file": Path(annotations[source]).name, "sha256": sha256_file(annotations[source]),
                         "images": len(sources[role]), "image_id_rule": entry["image_id_rule"]}
    if kind == "crossfit":
        roles = crossfit_roles(sources["evaluation"], protocol["seed"], protocol["dev_fraction"])
    else:
        roles = focal_roles(sources["train"], sources["val"], base["seed"], base["detector_folds"],
                            base["dev_images"], base["calibration_images"])
        if kind == "replicate":
            roles = replicate_roles(roles, protocol["seed"], protocol["images"])
    checks = role_checks(kind, roles, sources)
    if not all(check["pass"] for check in checks):
        raise ValueError(f"{name}: role lists violate {[c['check'] for c in checks if not c['pass']]}")
    stratum = protocol.get("high_pressure")
    if stratum and pools and name in pools:
        for population in stratum["populations"]:
            members = set(roles["fold_0/audit"] + roles["fold_1/audit"] if population == "evaluation"
                          else roles[population])
            ordered = [value for value in sources.get("evaluation", sources.get("val", [])) if value in members]
            chosen = set(high_pressure_ids(attainable_rows(pools[name], ordered), stratum["fraction"]))
            roles[f"high_pressure/{population}"] = [value for value in ordered if value in chosen]
    folder = Path(output) / name
    lists = {}
    for role, values in roles.items():
        relative = f"{role}.txt"
        lists[role] = {"file": relative, "count": len(values), "sha256": _write_list(folder / relative, values)}
    document = {"schema": ROLES_SCHEMA, "name": name, "type": kind, "title": protocol["title"],
                "parameters": {key: value for key, value in protocol.items()
                               if key not in ("type", "title", "sources", "high_pressure", "uses")},
                "high_pressure_rule": stratum, "annotation_files": files, "lists": lists,
                "manifest_roles": MANIFEST_ROLES[kind], "uses": protocol["uses"], "checks": checks,
                "list_format": "one image ID per line in the exporter's order, UTF-8, newline-terminated"}
    atomic_json(folder / "ROLES.json", document)
    return document


def make_roles(specification_path, annotations, output, protocols=None, pools=None):
    specification = load_specification(specification_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    built, skipped = {}, {}
    for name, protocol in specification["protocols"].items():
        if protocols and name not in protocols:
            continue
        base = specification["protocols"][protocol["base"]] if protocol["type"] == "replicate" else protocol
        needed = set(base["sources"].values())
        absent = sorted(needed - set(annotations))
        if absent:
            skipped[name] = f"annotation files not supplied: {', '.join(absent)}"
            continue
        built[name] = build_role_set(specification, name, annotations, output, pools)
    settings = []
    for setting in specification["settings"]:
        row = dict(setting)
        role_set = built.get(setting["protocol"])
        row["role_set"] = f"{setting['protocol']}/ROLES.json" if role_set else None
        row["counts"] = {role: entry["count"] for role, entry in role_set["lists"].items()} if role_set else None
        settings.append(row)
    ledger = {"schema": LEDGER_SCHEMA, "specification": str(Path(specification_path or DEFAULT_SPECIFICATION).resolve()),
              "specification_sha256": sha256_file(specification_path or DEFAULT_SPECIFICATION),
              "uses": specification["uses"], "role_sets": {
                  name: {"roles_file": f"{name}/ROLES.json", "roles_sha256": sha256_file(output / name / "ROLES.json"),
                         "lists": document["lists"], "annotation_files": document["annotation_files"]}
                  for name, document in built.items()}, "not_built": skipped, "settings": settings}
    atomic_json(output / "DATA_ROLES.json", ledger)
    (output / "DATA_ROLES.md").write_text(ledger_markdown(specification, built))
    return ledger


def ledger_markdown(specification, built):
    lines = ["# Data roles", "", "| Use | Population | Rule |", "|---|---|---|"]
    lines += [f"| {use['use']} | {use['population']} | {use['rule']} |" for use in specification["uses"]]
    for name, document in built.items():
        lines += ["", f"## {document['title']} (`{name}`)", ""]
        lines += [f"Annotation file `{entry['file']}`, SHA-256 `{entry['sha256']}`, {entry['images']} images."
                  for entry in document["annotation_files"].values()]
        lines += ["", "| List | Images | SHA-256 of the list |", "|---|---:|---|"]
        lines += [f"| `{role}.txt` | {entry['count']} | `{entry['sha256']}` |" for role, entry in document["lists"].items()]
    lines += ["", "## Settings", "", "| Setting | Detector weights | Protocol | Final metric |", "|---|---|---|---|"]
    lines += [f"| {s['setting']} | {s['weights']} | `{s['protocol']}` | {s['metric']} |" for s in specification["settings"]]
    return "\n".join(lines) + "\n"


def _read_role_set(path):
    path = Path(path)
    document = json.loads(path.read_text())
    if document.get("schema") != ROLES_SCHEMA:
        raise ValueError(f"{path} is not a role-set record")
    lists = {}
    for role, entry in document["lists"].items():
        file = path.parent / entry["file"]
        if sha256_file(file) != entry["sha256"]:
            raise ValueError(f"Role list changed after it was written: {file}")
        lists[role] = [line for line in file.read_text().splitlines() if line]
    return document, lists


def apply_roles(roles_path, manifests, output):
    document, lists = _read_role_set(roles_path)
    pool, headers = {}, []
    for manifest in manifests:
        header = manifest_document(manifest)
        headers.append(header)
        for entry in header["records"]:
            image_id = str(entry["image_id"])
            resolved = dict(entry, path=str((Path(manifest).parent / entry["path"]).resolve()))
            if image_id in pool and pool[image_id]["sha256"] != entry["sha256"]:
                raise ValueError(f"{image_id} appears in two candidate pools with different records")
            pool[image_id] = resolved
    if len({header["dataset"] for header in headers}) != 1:
        raise ValueError("All candidate pools must belong to one dataset")
    output = Path(output)
    written = []
    for part, mapping in document["manifest_roles"].items():
        records = []
        for role, name in mapping.items():
            missing = [value for value in lists[name] if value not in pool]
            if missing:
                raise ValueError(f"{len(missing)} {role} images of {document['name']} are absent from the candidate "
                                 f"pools, e.g. {missing[0]}")
            records += [dict(pool[value], role=role) for value in lists[name]]
        result = {**{key: value for key, value in headers[0].items() if key not in ("records", "note")},
                  "records": records, "protocol": f"data_roles:{document['name']}", "role_set": document["name"],
                  "part": part, "risk_eligible": document["type"] == "focal",
                  "roles_file_sha256": sha256_file(roles_path),
                  "role_lists_sha256": {role: document["lists"][name]["sha256"] for role, name in mapping.items()},
                  "source_manifests": [{"path": str(Path(m).resolve()), "sha256": sha256_file(m)} for m in manifests]}
        target = output / f"{part}.json"
        atomic_json(target, result)
        written.append(str(target))
    return written


def _expected(document, lists, part):
    if part == "union":
        if document["type"] != "crossfit":
            raise ValueError("--part union applies to cross-fitted role sets")
        return {"audit": lists["fold_0/audit"] + lists["fold_1/audit"]}
    if part not in document["manifest_roles"]:
        raise ValueError(f"--part must be one of {', '.join(list(document['manifest_roles']) + ['union'])}")
    return {role: lists[name] for role, name in document["manifest_roles"][part].items()}


def _compare(label, expected, observed):
    expected, observed = set(map(str, expected)), set(map(str, observed))
    return {"check": label, "expected": len(expected), "observed": len(observed),
            "missing_count": len(expected - observed), "unexpected_count": len(observed - expected),
            "missing_examples": sorted(expected - observed)[:5], "unexpected_examples": sorted(observed - expected)[:5],
            "pass": expected == observed}


def verify_roles(roles_path, part, output, training=None, tunings=(), evaluation=None):
    document, lists = _read_role_set(roles_path)
    expected = _expected(document, lists, part)
    checks = []
    if training:
        populations = json.loads((Path(training) / "populations.json").read_text())
        checks.append(_compare("encoder fitting uses the fit list", expected["train"],
                               [row["image_id"] for row in populations["train"]["records"]]))
        checks.append(_compare("epoch selection and temperature use the dev list", expected["dev"],
                               [row["image_id"] for row in populations["dev"]["records"]]))
    for tuning in tunings:
        record = json.loads(Path(tuning).read_text())
        checks.append(_compare(f"{Path(tuning).name} tunes on the dev list", expected["dev"],
                               record["development_image_ids"]))
    if evaluation:
        groups = json.loads((Path(evaluation) / "per_image_audits.json").read_text())
        for key, rows in sorted(groups.items()):
            checks.append(_compare(f"final metrics of {key} use the audit list", expected["audit"],
                                   [row["image_id"] for row in rows]))
    if not checks:
        raise ValueError("Supply --training, --tuning or --evaluation to verify")
    result = {"schema": CHECK_SCHEMA, "role_set": document["name"], "part": part,
              "roles_file_sha256": sha256_file(roles_path), "checks": checks,
              "pass": all(check["pass"] for check in checks)}
    atomic_json(Path(output) / "ROLES_CHECK.json", result)
    if not result["pass"]:
        raise ValueError("Run populations differ from the role lists; see ROLES_CHECK.json")
    return result
