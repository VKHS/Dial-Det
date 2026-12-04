#!/usr/bin/env python3
from __future__ import annotations

import argparse
import builtins
import collections
import datetime as dt
import hashlib
import io
import json
import pickle
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

USAGE = """Audit DIAL-Det run outputs before they serve as evidence. The audit reads files and replays
certificates; checkpoints open with PyTorch's restricted loader, or with a reader that accepts tensors
and plain containers alone.

  python tools/audit_run.py --root /path/to/outputs
  python tools/audit_run.py --root ... --annotations coco_val2017=instances_val2017.json \\
      crowdhuman_train=annotation_train.odgt crowdhuman_val=annotation_val.odgt citypersons_val=anno_val.mat
  python tools/audit_run.py --root ... --pack audit_bundle.zip

--root takes one stage folder, one job folder (data roles, detectors, tables) or a folder holding several
jobs; --repo defaults to the repository that holds this script. The exit status is 1 when a check fails."""

HEX64 = re.compile(r"^[0-9a-f]{64}$")
RUN_SCHEMA = "dialdet-run-v1"
ROLES_SCHEMA = "dialdet-role-set-v1"
CHECK_SCHEMA = "dialdet-role-check-v1"
EVIDENCE_SCHEMA = "dialdet-evidence-v1"
LEDGER_SCHEMA = "dialdet-ledger-v1"
MANIFEST_KEYS = {"schema", "command", "arguments", "implementation_version", "source", "runtime", "inputs",
                 "artifacts", "provenance_status", "completed_utc", "scope", "run_sha256"}
STATUS_KEYS = {"status", "command", "run_sha256"}
TRAINING_FILES = ("training_summary.json", "history.json", "populations.json", "training_config.json",
                  "best.pt", "last.pt", "calibrated.pt")
ENCODER_NAMES = [re.compile(p) for p in (
    r"appearance_projection\.(weight|bias)$",
    r"class_embedding\.weight$",
    r"input_projection\.(weight|bias)$",
    r"layers\.\d+\.(overlap|rescue)_attention\.(left\.(weight|bias)|right\.weight|edge\.weight|value\.weight|attention)$",
    r"layers\.\d+\.(gate|output|normalization)\.(weight|bias)$",
    r"(quality|identity)_head\.[02]\.(weight|bias)$")]
CORE_NAMES = ("appearance_projection.weight", "input_projection.weight", "quality_head.2.weight",
              "identity_head.2.weight")
PACK_NAMES = {"RUN_MANIFEST.json", "RUN_STATUS.json", "RUN_VERIFICATION.json", "FAILURE.json", "ROLES.json",
              "ROLES_CHECK.json", "DATA_ROLES.json", "DATA_ROLES.md", "training_summary.json", "history.json",
              "populations.json", "training_config.json", "TRAINING.json", "EXPORT_CHECK.json",
              "NATIVE_REPORT.json", "population.json", "INFERENCE.json", "EVALUATION.json", "PIPELINE.json",
              "MERGE.json", "RUN.json", "LOCAL_TUNING.json", "DECODER_TUNING.json", "DECODER_MODELS.json",
              "COMPARISON.json", "COMPARISON.md", "RISK_COLLECTION.json", "RISK_REPORT.json", "policy_records.json",
              "DEVELOPMENT_FAMILY.json", "development_scores.json", "selections.json", "DIAGNOSTICS.json",
              "SOLVER_TUNING.json", "solver.json", "CLONE.json", "DENSE_GROUPS.json", "TABLES.json", "TABLES.md",
              "tables.json", "LEDGER.json", "LEDGER.md", "values.json", "values.tex", "SMOKE_REPORT.json"}
PACK_CHECKPOINTS = {"calibrated.pt", "best.pt", "last.pt"}
PACK_CHECKPOINT_LIMIT = 50 * 2 ** 20
DOUBLED_LIMIT = 24


class Findings:
    def __init__(self):
        self.rows = []

    def add(self, level, check, path, detail=""):
        self.rows.append({"level": level, "check": check, "path": str(path), "detail": detail})

    def ok(self, check, path, detail=""):
        self.add("PASS", check, path, detail)

    def warn(self, check, path, detail=""):
        self.add("WARN", check, path, detail)

    def fail(self, check, path, detail=""):
        self.add("FAIL", check, path, detail)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception as exc:
        return exc


def rel(path, root):
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def patterned(value):
    if any(value.count(value[i:i + 16]) > 1 for i in range(len(value) - 15)):
        return "a 16-character block repeats"
    if len(set(value)) < 10:
        return f"only {len(set(value))} distinct hex characters"
    if sum(a == b for a, b in zip(value, value[1:])) >= DOUBLED_LIMIT:
        return f"{DOUBLED_LIMIT} or more doubled characters"
    digits = [int(c, 16) for c in value]
    run, previous = 1, None
    for a, b in zip(digits, digits[1:]):
        step = (b - a) % 16
        run = run + 1 if step in (1, 15) and step == previous else 2 if step in (1, 15) else 1
        previous = step
        if run >= 12:
            return "a run of 12 consecutive hex digits"
    return None


def iter_hex64(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from iter_hex64(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_hex64(item)
    elif isinstance(value, str) and HEX64.match(value):
        yield value


class _Storage:
    def __init__(self, name):
        self.name = name


_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8,
           "ByteStorage": np.uint8, "BoolStorage": np.bool_, "BFloat16Storage": "bf16"}


def _stub(fullname):
    def init(self, *args, **kwargs):
        self.args, self.kwargs, self.state = args, kwargs, None

    def setstate(self, state):
        self.state = state
    return type("Opaque", (), {"__init__": init, "__setstate__": setstate, "fullname": fullname,
                               "__repr__": lambda self: f"<opaque {fullname}>"})


def _restricted_load(path):
    archive = zipfile.ZipFile(path)
    pickle_name = next(name for name in archive.namelist() if name.endswith("data.pkl"))
    prefix = pickle_name[:-len("data.pkl")]

    def rebuild(storage, offset, size, stride, *rest):
        _, storage_type, key, _ = storage
        buffer = archive.read(f"{prefix}data/{key}")
        dtype = _DTYPES.get(getattr(storage_type, "name", ""), np.uint8)
        if dtype == "bf16":
            flat = (np.frombuffer(buffer, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            flat = np.frombuffer(buffer, dtype)
        if len(size) == 0:
            return flat[offset:offset + 1].reshape(())
        return np.lib.stride_tricks.as_strided(flat[offset:], shape=tuple(size),
                                               strides=tuple(s * flat.itemsize for s in stride)).copy()

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return rebuild
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, *args: data
            if module == "torch" and name.endswith("Storage"):
                return _Storage(name)
            if (module, name) == ("torch", "Size"):
                return tuple
            if module == "builtins" and name in ("set", "frozenset", "list", "dict", "tuple", "int", "float",
                                                 "str", "bool", "complex"):
                return getattr(builtins, name)
            return _stub(f"{module}.{name}")

        def persistent_load(self, pid):
            return tuple(pid[:3]) + (pid[-1],)

    return Reader(io.BytesIO(archive.read(pickle_name))).load()


def _to_numpy(value):
    if hasattr(value, "detach") and hasattr(value, "numpy"):
        tensor = value.detach().cpu()
        if str(tensor.dtype) == "torch.bfloat16":
            tensor = tensor.float()
        return tensor.numpy()
    if isinstance(value, dict):
        return {key: _to_numpy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_numpy(item) for item in value)
    return value


def load_checkpoint(path):
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        return _to_numpy(torch.load(path, map_location="cpu", weights_only=True)), "torch weights_only"
    if not zipfile.is_zipfile(path):
        raise ValueError("the file is no torch.save zip archive")
    return _restricted_load(path), "restricted reader"


def scalar(value):
    try:
        return float(np.asarray(value).reshape(()))
    except Exception:
        return None


class Repository:
    def __init__(self, path):
        self.path = Path(path).resolve()
        sys.path.insert(0, str(self.path))
        from dialdet.artifacts import source_fingerprint, verify_run
        from dialdet.certificate import check_certificate
        self.verify_run, self.check_certificate = verify_run, check_certificate
        self.fingerprint = source_fingerprint(self.path)["sha256"]
        self.spec = json.loads((self.path / "configs" / "data_roles.json").read_text())


def audit_stage_records(root, repo, findings, now):
    fingerprints = collections.defaultdict(list)
    records = []
    for path in sorted(root.rglob("RUN_MANIFEST.json")):
        folder, where = path.parent, rel(path.parent, root) or "."
        record = read_json(path)
        if isinstance(record, Exception) or not isinstance(record, dict):
            findings.fail("stage record", where, f"RUN_MANIFEST.json unreadable: {record}")
            continue
        if record.get("schema") != RUN_SCHEMA:
            findings.fail("stage record", where, f"schema {record.get('schema')!r}; the pipeline writes {RUN_SCHEMA!r}")
            continue
        required = sorted(MANIFEST_KEYS - set(record))
        if required:
            findings.fail("stage record", where, f"fields required by {RUN_SCHEMA}: {', '.join(required)}")
        result = repo.verify_run(folder)
        if result["valid"]:
            findings.ok("stage record", where, f"{record.get('command')}: {result['artifacts_checked']} "
                                               "artifacts re-hash to their recorded values")
        else:
            findings.fail("stage record", where, "; ".join(result["errors"][:3]))
        if result.get("unlisted_files"):
            findings.warn("stage record", where, f"{len(result['unlisted_files'])} files outside the manifest, "
                                                 "e.g. " + ", ".join(result["unlisted_files"][:3]))
        try:
            stamp = dt.datetime.fromisoformat(str(record.get("completed_utc")).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                findings.fail("stage record", where, "completed_utc requires a time zone")
            elif stamp > now + dt.timedelta(minutes=5):
                findings.fail("stage record", where, f"completed_utc {stamp.isoformat()} lies in the future")
            else:
                records.append({"where": where, "folder": folder.name, "command": record.get("command"),
                                "completed": stamp,
                                "artifacts": collections.defaultdict(list, {}),
                                "inputs": {name: entry for name, entry in (record.get("inputs") or {}).items()
                                           if isinstance(entry, dict)}})
                for name, entry in (record.get("artifacts") or {}).items():
                    if isinstance(entry, dict) and entry.get("sha256"):
                        records[-1]["artifacts"][entry["sha256"]].append(name)
        except ValueError:
            findings.fail("stage record", where, f"completed_utc unreadable: {record.get('completed_utc')!r}")
        if record.get("synthetic"):
            findings.warn("stage record", where, "synthetic run: an execution check of the code, separate from "
                                                 "every reported number")
        if record.get("provenance_status") != "generated_by_local_run":
            findings.fail("stage record", where, f"provenance_status {record.get('provenance_status')!r}")
        fingerprints[(record.get("source") or {}).get("sha256")].append(where)
    for fingerprint, folders in fingerprints.items():
        if fingerprint == repo.fingerprint:
            findings.ok("code identity", root, f"{len(folders)} stage records were made by the checked-out code")
        else:
            findings.warn("code identity", root, f"{len(folders)} stage records were made by code with source "
                                                 f"fingerprint {fingerprint}; the checked-out code has "
                                                 f"{repo.fingerprint} (e.g. {folders[0]})")
    if len(fingerprints) > 1:
        findings.warn("code identity", root, f"{len(fingerprints)} different code revisions produced these records")
    for path in sorted(root.rglob("RUN_STATUS.json")):
        where = rel(path.parent, root) or "."
        status = read_json(path)
        if not isinstance(status, dict):
            findings.fail("stage status", where, "RUN_STATUS.json unreadable")
            continue
        extra = sorted(set(status) - STATUS_KEYS)
        if extra:
            findings.fail("stage status", where, f"fields outside the status record: {', '.join(extra)}")
        if status.get("status") == "completed" and not (path.parent / "RUN_MANIFEST.json").is_file():
            findings.fail("stage status", where, "status completed requires RUN_MANIFEST.json beside it")
        elif status.get("status") not in ("completed", None):
            findings.fail("stage status", where, f"status {status.get('status')!r}")
    return records


def audit_order(records, findings, root):
    producers = collections.defaultdict(list)
    for record in records:
        for digest, names in record["artifacts"].items():
            for name in names:
                producers[digest].append((record, name))
    pairs, late = 0, []
    for record in records:
        for name, entry in record["inputs"].items():
            path = str(entry.get("path", "")).replace("\\", "/")
            sources = [(producer, artifact) for producer, artifact in producers.get(entry.get("sha256"), [])
                       if producer is not record and path.endswith(f"{producer['folder']}/{artifact}")]
            if not sources:
                continue
            pairs += 1
            first = min(sources, key=lambda item: item[0]["completed"])
            if first[0]["completed"] > record["completed"]:
                late.append(f"{record['command']} in {record['where']} finished {record['completed'].isoformat()} "
                            f"and read {first[1]} of {first[0]['command']} in {first[0]['where']}, finished "
                            f"{first[0]['completed'].isoformat()}")
    if late:
        findings.fail("stage order", root, "; ".join(late[:3]))
    elif pairs:
        findings.ok("stage order", root, f"{pairs} files passed between stages, each read after the stage that "
                                         "wrote it finished")


def audit_digests(root, findings):
    flagged = 0
    for path in sorted(root.rglob("*.json")):
        if path.stat().st_size > 200 * 2 ** 20:
            continue
        document = read_json(path)
        if isinstance(document, Exception):
            continue
        problems = [(value, why) for value in set(iter_hex64(document)) if (why := patterned(value))]
        if problems:
            flagged += 1
            value, why = problems[0]
            findings.fail("digest plausibility", rel(path, root),
                          f"{len(problems)} hash values with a pattern a SHA-256 digest practically never shows "
                          f"({why}: {value[:24]}...)")
    if not flagged:
        findings.ok("digest plausibility", root, "every hash value in the JSON files has the structure of a "
                                                 "SHA-256 digest")


def regenerate_roles(repo, annotations, findings):
    if not annotations:
        return {}
    output = Path(tempfile.mkdtemp(prefix="dialdet_roles_"))
    command = [sys.executable, str(repo.path / "run_dialdet_arrhenius.py"), "make-roles",
               "--output", str(output), "--annotations", *annotations]
    result = subprocess.run(command, cwd=repo.path, capture_output=True, text=True)
    if result.returncode != 0:
        findings.fail("role regeneration", output, (result.stderr or result.stdout).strip()[-300:])
        return {}
    documents = {}
    for path in output.glob("*/ROLES.json"):
        document = read_json(path)
        if isinstance(document, dict):
            documents[document["name"]] = document
    findings.ok("role regeneration", output, f"make-roles rebuilt {len(documents)} role sets from the annotations")
    return documents


def audit_roles(root, repo, regenerated, findings):
    lists = {}
    for path in sorted(root.rglob("ROLES.json")):
        where = rel(path, root)
        document = read_json(path)
        if not isinstance(document, dict) or document.get("schema") != ROLES_SCHEMA:
            schema = document.get("schema") if isinstance(document, dict) else None
            findings.fail("role set", where, f"schema {schema!r}; make-roles writes {ROLES_SCHEMA!r}")
            continue
        name = document.get("name")
        protocol = repo.spec.get("protocols", {}).get(name)
        if protocol is None:
            findings.fail("role set", where, f"protocol {name!r} lies outside configs/data_roles.json")
        else:
            seed = document.get("parameters", {}).get("seed")
            if seed != protocol.get("seed"):
                findings.fail("role set", where, f"seed {seed} differs from the specification's {protocol.get('seed')}")
            else:
                findings.ok("role set", where, f"seed {seed} matches the specification")
        mismatched, elsewhere = [], []
        for role, entry in document.get("lists", {}).items():
            file = path.parent / entry["file"]
            if not file.is_file():
                elsewhere.append(role)
                continue
            values = file.read_text().splitlines()
            lists[f"{name}/{role}"] = set(values)
            if sha256_file(file) != entry["sha256"] or len(values) != entry["count"]:
                mismatched.append(role)
        if mismatched:
            findings.fail("role set", where, f"lists whose hash or count differs: {', '.join(mismatched)}")
        elif document.get("lists"):
            findings.ok("role set", where, f"{len(document['lists']) - len(elsewhere)} lists re-hash and re-count")
        if elsewhere:
            findings.warn("role set", where, f"{len(elsewhere)} of {len(document['lists'])} list files lie outside "
                                             "this folder")
        failed = [check["check"] for check in document.get("checks", []) if not check.get("pass")]
        if failed:
            findings.fail("role set", where, "checks that fail: " + ", ".join(failed))
        elif not document.get("checks"):
            findings.fail("role set", where, "the role set records zero checks")
        else:
            findings.ok("role set", where, f"{len(document['checks'])} disjointness and partition checks pass")
        if name in regenerated:
            fresh = regenerated[name]["lists"]
            differ = [role for role, entry in document["lists"].items()
                      if role in fresh and fresh[role]["sha256"] != entry["sha256"]]
            compared = sum(role in fresh for role in document["lists"])
            if differ:
                findings.fail("role set", where, f"lists differ from a fresh make-roles: {', '.join(differ)}")
            else:
                findings.ok("role set", where, f"{compared} lists regenerate bit-for-bit from the annotation files")
    for path in sorted(root.rglob("ROLES_CHECK.json")):
        where = rel(path, root)
        document = read_json(path)
        if not isinstance(document, dict) or document.get("schema") != CHECK_SCHEMA:
            findings.fail("role check", where, f"schema differs from {CHECK_SCHEMA!r} of verify-roles")
            continue
        failed = [check.get("check") for check in document.get("checks", []) if not check.get("pass")]
        if failed:
            findings.fail("role check", where, "; ".join(failed))
        else:
            findings.ok("role check", where, f"part {document.get('part')}: {len(document['checks'])} checks pass")
    return lists


def audit_state(state, where, findings):
    biases = [np.asarray(value) for name, value in state.items() if name.endswith(".bias")]
    if biases and all(not np.any(b) for b in biases):
        findings.fail("checkpoint", where, "every bias is exactly zero, as at initialization")
    spreads = collections.defaultdict(list)
    for name, value in state.items():
        value = np.asarray(value)
        if name.endswith(".weight") and value.ndim == 2 and value.size >= 64:
            spreads[value.shape[1]].append(float(value.std()))
    if len(spreads) >= 3:
        values = [s for group in spreads.values() for s in group]
        if max(values) / max(min(values), 1e-12) < 1.1:
            findings.warn("checkpoint", where, f"every layer has the same spread (std {np.mean(values):.4f}) "
                                               f"across {len(spreads)} input widths, the pattern of one random draw; "
                                               "trained weights and PyTorch's default initialization vary with "
                                               "the input width")
    names = list(state)
    foreign = [name for name in names if not any(p.match(name) for p in ENCODER_NAMES)]
    required = [name for name in CORE_NAMES if name not in state]
    if required or len(foreign) == len(names):
        findings.fail("checkpoint", where, "weights differ from the DIAL-Det encoder"
                      + (": it requires " + ", ".join(required[:4]) if required else "")
                      + (f"; names outside the encoder such as {foreign[0]}" if foreign else ""))
        return
    if foreign:
        findings.warn("checkpoint", where, f"{len(foreign)} parameter names outside the encoder, e.g. {foreign[0]}")
    quality, identity = np.asarray(state["quality_head.2.weight"]), np.asarray(state["identity_head.2.weight"])
    if quality.shape[0] != 10 or identity.shape[0] != 1:
        findings.fail("checkpoint", where, f"head outputs {quality.shape[0]} and {identity.shape[0]}, expected 10 and 1")
    norm_w = [np.asarray(v) for k, v in state.items() if k.endswith("normalization.weight")]
    norm_b = [np.asarray(v) for k, v in state.items() if k.endswith("normalization.bias")]
    if norm_w and all(np.all(w == 1) for w in norm_w) and all(not np.any(b) for b in norm_b):
        findings.fail("checkpoint", where, "layer norms sit at their initial values")
    elif norm_w:
        findings.ok("checkpoint", where, "layer norms moved away from their initial values")


def audit_checkpoint_file(path, root, findings):
    where = rel(path, root)
    try:
        payload, reader = load_checkpoint(path)
    except Exception as exc:
        findings.fail("checkpoint", where, f"unreadable: {exc}")
        return None
    if not isinstance(payload, dict):
        findings.fail("checkpoint", where, f"top level is {type(payload).__name__}; a checkpoint is a dict")
        return None
    if payload.get("schema") != EVIDENCE_SCHEMA:
        findings.fail("checkpoint", where, f"schema {payload.get('schema')!r}, expected {EVIDENCE_SCHEMA!r}; "
                                           f"keys: {', '.join(list(payload)[:6])}")
    state = payload.get("model_state") or payload.get("model_state_dict")
    if isinstance(state, dict):
        audit_state(state, where, findings)
    else:
        findings.fail("checkpoint", where, "the checkpoint requires model_state")
    optimizer = payload.get("optimizer_state") or payload.get("optimizer_state_dict")
    if isinstance(optimizer, dict) and not optimizer.get("state"):
        findings.fail("checkpoint", where, "optimizer state holds zero steps")
    return payload


def audit_training(root, role_lists, findings):
    folders = {path.parent for name in ("training_summary.json", "calibrated.pt") for path in root.rglob(name)}
    for folder in sorted(folders):
        where = rel(folder, root)
        required = [name for name in TRAINING_FILES if not (folder / name).is_file()]
        if required:
            findings.fail("evidence training", where, f"a training folder requires {', '.join(required)}")
        summary = read_json(folder / "training_summary.json")
        history = read_json(folder / "history.json")
        populations = read_json(folder / "populations.json")
        calibrated = audit_checkpoint_file(folder / "calibrated.pt", root, findings) \
            if (folder / "calibrated.pt").is_file() else None
        last = audit_checkpoint_file(folder / "last.pt", root, findings) if (folder / "last.pt").is_file() else None
        if not isinstance(summary, dict):
            continue
        problems = []
        if isinstance(history, list):
            if len(history) != summary.get("epochs_completed"):
                problems.append(f"history has {len(history)} epochs, summary says {summary.get('epochs_completed')}")
            dev = [row["dev"]["total"] for row in history if isinstance(row, dict) and "dev" in row]
            if dev:
                best = int(np.argmin(dev)) + 1
                if best != summary.get("selected_epoch"):
                    problems.append(f"lowest development loss is at epoch {best}, summary selects "
                                    f"{summary.get('selected_epoch')}")
        if calibrated is not None:
            temperature = scalar(calibrated.get("temperature"))
            fitted = scalar((summary.get("temperature_fit") or {}).get("temperature"))
            if temperature is None or fitted is None or abs(temperature - fitted) > 1e-9:
                problems.append(f"checkpoint temperature {temperature} vs summary {fitted}")
            elif not 0.05 <= temperature <= 20:
                problems.append(f"temperature {temperature} outside [0.05, 20]")
            if calibrated.get("epoch") != summary.get("selected_epoch"):
                problems.append(f"checkpoint epoch {calibrated.get('epoch')} vs selected {summary.get('selected_epoch')}")
            if isinstance(populations, dict) and calibrated.get("populations") is not None:
                if json.dumps(calibrated["populations"], sort_keys=True, default=str) != \
                        json.dumps(populations, sort_keys=True, default=str):
                    problems.append("populations.json differs from the checkpoint's populations")
        if last is not None and last.get("epoch") != summary.get("epochs_completed"):
            problems.append(f"last.pt epoch {last.get('epoch')} vs {summary.get('epochs_completed')} completed")
        if isinstance(populations, dict):
            ids = {}
            for role in ("train", "dev"):
                part = populations.get(role) or {}
                entries = part.get("records", [])
                encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
                if hashlib.sha256(encoded).hexdigest() != part.get("sha256") or len(entries) != part.get("count"):
                    problems.append(f"{role} population differs from its recorded hash or count")
                ids[role] = {str(entry.get("image_id")) for entry in entries}
            if ids.get("train") and ids.get("dev") and ids["train"] & ids["dev"]:
                problems.append("train and development populations overlap")
            for role in ("train", "dev"):
                match = [name for name, values in role_lists.items() if values and values == ids.get(role)]
                if match:
                    findings.ok("evidence training", where, f"{role} population equals the role list {match[0]}")
                elif role_lists:
                    findings.warn("evidence training", where, f"{role} population differs from every role list "
                                                              "under --root")
        if problems:
            findings.fail("evidence training", where, "; ".join(problems))
        else:
            findings.ok("evidence training", where, f"summary, history, populations and checkpoints agree "
                                                     f"(epoch {summary.get('selected_epoch')} of "
                                                     f"{summary.get('epochs_completed')})")
    for path in sorted(root.rglob("*.pt")):
        if path.parent in folders or path.name == "detector.pt" or (path.parent / "TRAINING.json").is_file():
            continue
        audit_checkpoint_file(path, root, findings)


def audit_certificates(root, repo, findings, per_folder):
    folders = {path.parent for path in root.rglob("*_K*.json")
               if path.parent.name in ("certificates", "analytic_certificates")}
    for folder in sorted(folders):
        where = rel(folder, root)
        files = sorted(folder.glob("*.json"))
        sample = files[:per_folder]
        statuses, invalid = collections.Counter(), []
        for path in sample:
            record = read_json(path)
            if not isinstance(record, dict):
                invalid.append(path.name)
                continue
            statuses[record.get("status")] += 1
            if not repo.check_certificate(record).get("valid"):
                invalid.append(path.name)
        detail = f"{len(sample)} of {len(files)} replayed; statuses " + \
                 ", ".join(f"{k} {v}" for k, v in sorted(statuses.items(), key=str))
        if invalid:
            findings.fail("certificates", where, f"{len(invalid)} fail to replay, e.g. {invalid[0]}; {detail}")
        else:
            findings.ok("certificates", where, detail)


def audit_ledger(root, findings):
    for path in sorted(root.rglob("LEDGER.json")):
        where = rel(path, root)
        document = read_json(path)
        if not isinstance(document, dict) or document.get("schema") != LEDGER_SCHEMA:
            findings.fail("value ledger", where, f"schema differs from {LEDGER_SCHEMA!r} of tools/dial_values.py")
            continue
        if document.get("identities_failed"):
            findings.fail("value ledger", where, f"{document['identities_failed']} identities fail")
        else:
            findings.ok("value ledger", where, f"{len(document.get('entries', []))} ledger entries, every identity "
                                               "holds")
        if document.get("warnings"):
            findings.warn("value ledger", where, f"{document['warnings']} reported outcomes changed")


def pack(root, bundle, findings, report, per_folder):
    taken = 0
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        role_folders = {path.parent for path in root.rglob("ROLES.json")}
        certificate_count = collections.Counter()
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            take = path.name in PACK_NAMES
            take |= path.suffix == ".txt" and any(folder in path.parents for folder in role_folders)
            take |= path.name in PACK_CHECKPOINTS and path.stat().st_size <= PACK_CHECKPOINT_LIMIT
            if path.parent.name in ("certificates", "analytic_certificates") and path.suffix == ".json":
                certificate_count[path.parent] += 1
                take = certificate_count[path.parent] <= per_folder
            if take:
                archive.write(path, rel(path, root))
                taken += 1
        archive.writestr("AUDIT_REPORT.json", json.dumps(report, indent=2) + "\n")
    findings.ok("bundle", bundle, f"{taken} files and the audit report")


def main(argv=None):
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="output folder to audit")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]),
                        help="checkout of VKHS/Dial-Det; default: the repository that holds this script")
    parser.add_argument("--annotations", nargs="*", default=[],
                        help="name=path pairs as for make-roles, to regenerate every role list")
    parser.add_argument("--certificates", type=int, default=25, help="certificates replayed per folder")
    parser.add_argument("--report", default="audit_report.json")
    parser.add_argument("--pack", help="write a zip of the files an outside verification uses")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    now = dt.datetime.now(dt.timezone.utc)
    findings = Findings()
    repo = Repository(args.repo)
    records = audit_stage_records(root, repo, findings, now)
    audit_order(records, findings, root)
    audit_digests(root, findings)
    regenerated = regenerate_roles(repo, args.annotations, findings)
    role_lists = audit_roles(root, repo, regenerated, findings)
    audit_training(root, role_lists, findings)
    audit_certificates(root, repo, findings, args.certificates)
    audit_ledger(root, findings)
    counts = collections.Counter(row["level"] for row in findings.rows)
    report = {"schema": "dialdet-audit-v1", "root": str(root), "audited_utc": now.isoformat(),
              "repository": str(repo.path), "repository_fingerprint": repo.fingerprint,
              "counts": dict(counts), "findings": findings.rows}
    if args.pack:
        pack(root, Path(args.pack).resolve(), findings, report, args.certificates)
        report["findings"], report["counts"] = findings.rows, dict(collections.Counter(r["level"] for r in findings.rows))
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    width = max((len(row["check"]) for row in findings.rows), default=10)
    for level in ("FAIL", "WARN", "PASS"):
        for row in findings.rows:
            if row["level"] == level:
                print(f"{level}  {row['check']:<{width}}  {row['path']}  {row['detail']}")
    print(f"\n{counts.get('FAIL', 0)} failed, {counts.get('WARN', 0)} warnings, {counts.get('PASS', 0)} passed. "
          f"Report: {Path(args.report).resolve()}")
    return 1 if counts.get("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
