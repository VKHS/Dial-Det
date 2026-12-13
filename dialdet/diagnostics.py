from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .audit_bound import matching_miss_bound
from .data import CandidateRecord, assignment_targets, atomic_json, bbox_iou, classify_synthetic, load_manifest, manifest_document
from .metrics import maximum_matching
from .objective import GRID_SCALE, build_objective
from .solver import SolverConfig, allocate

ORACLES = ("learned", "quality", "identity_support", "identity", "both", "both_exact")
CORRUPTIONS = ("fragmentation", "bridging")
STAGES = ("support", "encoder", "transfer", "allocation", "checking")


def run_paths(path):
    path = Path(path)
    if path.is_dir():
        path = path / "RUN.json"
    document = json.loads(path.read_text())
    return Path(document["manifest"]), Path(document["predictions"]), document


def run_synthetic(document, manifest):
    if "is_synthetic" in document:
        return document["is_synthetic"] is True
    return classify_synthetic(manifest_document(manifest)) is True


def read_rows(directory):
    text = (Path(directory) / "predictions.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def index_rows(rows):
    return {(str(row["image_id"]), str(row["method"]), int(row["K"])): row for row in rows}


def solver_settings(directory, rows):
    summary = Path(directory) / "INFERENCE.json"
    if summary.exists():
        return SolverConfig(**json.loads(summary.read_text())["solver"])
    for row in rows:
        if row.get("certificate"):
            return SolverConfig(**json.loads((Path(directory) / row["certificate"]).read_text())["configuration"])
    return SolverConfig()


def stable_seed(*values):
    digest = hashlib.sha256("|".join(map(str, values)).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def identities(record, iou=.5):
    targets = assignment_targets(record, iou_threshold=iou)
    labels = targets["assignments"]
    return labels, labels >= 0, targets


def retained_graph(r, config):
    sharpened = np.power(np.asarray(r, dtype=np.float64), config.p)
    retained = np.where(sharpened >= config.theta, sharpened, 0.)
    np.fill_diagonal(retained, 1.)
    return retained


def components_of(adjacency):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    count, labels = connected_components(csr_matrix(adjacency), directed=False)
    return count, labels


def identity_diagnostics(record, evidence, selected, config, iou=.5):
    labels, eligible, targets = identities(record, iou)
    n = len(labels)
    r = np.asarray(evidence["r"], dtype=np.float64)
    support = np.asarray(evidence["support"], dtype=bool)
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    equal = labels[:, None] == labels[None, :]
    both = eligible[:, None] & eligible[None, :]
    same, distinct = equal & both & upper, ~equal & both & upper
    retained = retained_graph(r, config)
    edges = retained > 0
    _, component = components_of(edges & ~np.eye(n, dtype=bool))
    multi, fragmented, balanced = 0, 0, []
    for obj in np.unique(labels[eligible]):
        members = np.flatnonzero(labels == obj)
        if len(members) < 2:
            continue
        multi += 1
        fragmented += int(len(np.unique(component[members])) >= 2)
        pairs = len(members) * (len(members) - 1) / 2
        balanced.append(float(np.triu(support[np.ix_(members, members)], 1).sum() / pairs))
    bridged = 0
    for i in selected:
        linked = np.flatnonzero(edges[i] & eligible)
        bridged += int(len(np.unique(labels[linked])) >= 2)
    valid = np.asarray(targets["valid_candidates"], dtype=bool)
    target = np.maximum((support & equal).sum(axis=0), 1).astype(np.float64)
    mass_valid = valid & ~(support & ~valid[:, None]).any(axis=0)
    mass = np.maximum(np.asarray(evidence["d"], dtype=np.float64), 1.)
    errors = np.abs(np.log(mass) - np.log(target))[mass_valid]
    split_level = config.theta ** (1. / config.p)
    return {"same_pairs": int(same.sum()), "same_joined": int((same & support).sum()),
            "object_recall": balanced, "objects_multi": multi, "objects_fragmented": fragmented,
            "selected": len(selected), "bridging": bridged,
            "distinct_support": int((distinct & support).sum()), "merges": int((distinct & support & (r > .5)).sum()),
            "same_support": int((same & support).sum()),
            "splits": int((same & support & (r < split_level)).sum()),
            "log_mass_errors": [round(float(value), 5) for value in errors],
            "reference_mass": np.where(mass_valid, target, mass), "mass_valid": mass_valid}


def exchange_robustness(q, r, selected, config, reference_mass, mass_valid, mass):
    q = np.asarray(q, dtype=np.float64)
    n = len(q)
    retained = retained_graph(r, config)
    weight = retained * np.minimum(q[:, None], q[None, :])
    np.fill_diagonal(weight, 0.)
    error = np.where(mass_valid, np.abs(np.log(np.maximum(mass, 1.)) - np.log(reference_mass)), 0.)
    mu = 1. / reference_mass
    _, component = components_of((retained > 0) & ~np.eye(n, dtype=bool))
    chosen = np.zeros(n, dtype=bool)
    chosen[list(selected)] = True
    total = robust = 0
    for label in np.unique(component):
        members = np.flatnonzero(component == label)
        inside, outside = members[chosen[members]], members[~chosen[members]]
        if not len(inside) or not len(outside):
            continue
        cover = q[members][:, None] * retained[np.ix_(members, members)]
        local = {int(value): index for index, value in enumerate(members)}
        rows = np.asarray([local[int(i)] for i in inside])
        full = cover[rows].max(axis=0)
        weights, slack = mu[members], mu[members] * (np.exp(error[members]) - 1.)
        for position, i in enumerate(inside):
            rest = np.delete(rows, position)
            rest_global = np.delete(inside, position)
            base = cover[rest].max(axis=0) if len(rest) else np.zeros(len(members))
            swapped = np.maximum(base[None, :], cover[[local[int(j)] for j in outside]])
            change = full[None, :] - swapped
            penalty = weight[i, rest_global].sum() - weight[np.ix_(outside, rest_global)].sum(axis=1)
            margin = (q[i] - q[outside]) + config.eta * change @ weights - config.lam * penalty
            bound = config.eta * np.abs(change) @ slack
            total += len(outside)
            robust += int((np.abs(margin) > bound).sum())
    return {"exchanges": total, "robust": robust}


def workload(record, evidence, certificate, config):
    n = len(record.ids)
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    overlap = np.asarray(evidence["overlap"], dtype=bool)
    rescue = np.asarray(evidence["rescue"], dtype=bool)
    retained = retained_graph(evidence["r"], config) > 0
    count, labels = components_of(retained & ~np.eye(n, dtype=bool))
    sizes = np.bincount(labels, minlength=count) if n else np.zeros(0, dtype=int)
    result = {"N": n, "overlap_edges": int((overlap & upper).sum()), "rescue_edges": int((rescue & ~overlap & upper).sum()),
              "retained_edges": int((retained & upper).sum()), "components": int(count),
              "component_sizes": sizes.tolist(), "largest": int(sizes.max()) if n else 0,
              "split": bool((sizes > config.split_limit).any()) if n else False}
    if certificate:
        groups = certificate["components"]
        result.update(solver_components=len(groups),
                      enumerated_components=sum(group["method"] == "enumeration" for group in groups),
                      enumerated_candidates=sum(len(group["members"]) for group in groups if group["method"] == "enumeration"),
                      lps=sum(entry.get("kind") == "lp_dual" for group in groups for entry in group["upper"]))
    return result


def gate_ratio(certificate):
    lower, upper = certificate["lower_grid"], certificate["upper_grid"]
    epsilon = certificate["epsilon_twice_grid_units"]
    gap = upper - lower + epsilon
    return 2 * gap / max(2 * upper + epsilon, 2 * GRID_SCALE)


def exact_optimum(objective, budget, time_limit=120.):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    n = objective.n
    if n == 0 or budget == 0:
        return {"selected": [], "value": 0, "optimal": True}
    bi, bu = np.nonzero(objective.b)
    ci, cj = np.nonzero(np.triu(objective.c, 1))
    nb, nc = len(bi), len(ci)
    units, unit_row = np.unique(bu, return_inverse=True)
    scale = float(GRID_SCALE)
    cost = -np.concatenate([objective.a / scale, objective.b[bi, bu] / scale, -objective.c[ci, cj] / scale])
    k, m = np.arange(nb), np.arange(nc)
    first_unit, first_pair = 1 + nb, 1 + nb + len(units)
    rows = np.concatenate([np.zeros(n, dtype=np.int64), 1 + k, 1 + k, first_unit + unit_row,
                           first_pair + m, first_pair + m, first_pair + m])
    cols = np.concatenate([np.arange(n), n + k, bi, n + k, n + nb + m, ci, cj])
    values = np.concatenate([np.ones(n), np.ones(nb), -np.ones(nb), np.ones(nb), np.ones(nc), -np.ones(nc), -np.ones(nc)])
    count = first_pair + nc
    lower = np.concatenate([[-np.inf], np.full(nb + len(units), -np.inf), np.full(nc, -1.)])
    upper = np.concatenate([[float(budget)], np.zeros(nb), np.ones(len(units)), np.full(nc, np.inf)])
    matrix = coo_matrix((values, (rows, cols)), shape=(count, n + nb + nc)).tocsr()
    result = milp(cost, constraints=LinearConstraint(matrix, lower, upper),
                  integrality=np.concatenate([np.ones(n), np.zeros(nb + nc)]), bounds=Bounds(0., 1.),
                  options={"mip_rel_gap": 0., "time_limit": float(time_limit)})
    if result.x is None:
        return {"selected": None, "value": None, "optimal": False, "message": str(result.message)}
    selected = np.flatnonzero(result.x[:n] > .5).tolist()
    return {"selected": selected, "value": int(objective.value(selected)), "optimal": bool(result.status == 0),
            "message": str(result.message)}


MILP_TOLERANCE_GRID_UNITS = int(1e-6 * GRID_SCALE) + 1


def certificate_statistics(certificate, selected, objective=None, budget=None, exact=False, time_limit=120.):
    if not certificate:
        return {"status": "fallback", "exact_requested": bool(exact), "optimum_solved": False,
                "offline_milp_attempted": False, "offline_milp_solved": False}
    result = {"status": certificate["status"], "lower": int(certificate["lower_grid"]),
              "upper": int(certificate["upper_grid"]), "gate_ratio": float(gate_ratio(certificate)),
              "exact_requested": bool(exact), "optimum_solved": False,
              "offline_milp_attempted": False, "offline_milp_solved": False}
    if exact and objective is not None:
        returned = int(objective.value(selected))
        if certificate["upper_grid"] == certificate["lower_grid"]:
            if returned != int(certificate["lower_grid"]):
                raise ValueError("Returned objective differs from the equal certificate bounds")
            result.update(optimum=returned, optimum_solved=True, returned_optimal=True, true_gap_ratio=0.,
                          optimum_source="equal_certificate_bounds", optimum_proof="integer_bounds",
                          optimum_tolerance_grid_units=0)
        else:
            result["offline_milp_attempted"] = True
            solved = exact_optimum(objective, budget, time_limit)
            result["offline_milp_solved"] = bool(solved["optimal"] and solved["value"] is not None)
            if solved["value"] is not None:
                result["offline_incumbent"] = int(solved["value"])
                if result["offline_incumbent"] > int(certificate["upper_grid"]):
                    raise ValueError("Offline incumbent exceeds the certified upper bound")
            if result["offline_milp_solved"]:
                optimum = int(solved["value"])
                if optimum < returned:
                    if returned - optimum > MILP_TOLERANCE_GRID_UNITS:
                        raise ValueError("MILP claimed optimum below a feasible returned objective")
                    optimum = returned
                scale = max(2 * certificate["upper_grid"] + certificate["epsilon_twice_grid_units"], 2 * GRID_SCALE)
                proven = optimum == int(certificate["upper_grid"])
                result.update(optimum=optimum, optimum_solved=True, returned_optimal=returned == optimum,
                              true_gap_ratio=2 * (optimum - returned) / scale, optimum_source="milp",
                              optimum_proof="integer_bounds" if proven else "milp_tolerance",
                              optimum_tolerance_grid_units=0 if proven else MILP_TOLERANCE_GRID_UNITS)
    return result


def decomposition(record, local_selected, selected, budget, iou=.5):
    local_match = maximum_matching(record, local_selected, iou)
    match = maximum_matching(record, selected, iou)
    local_set, chosen = set(map(int, local_selected)), set(map(int, selected))
    local_objects = set(local_match.values())
    recovered = [c for c, obj in match.items() if obj not in local_objects and c not in local_set]
    full_local = len(local_selected) == budget
    gt = np.flatnonzero(~record.gt_ignore)
    eligible = (bbox_iou(record.boxes, record.gt_boxes[gt]) >= iou) & (record.classes[:, None] == record.gt_classes[None, gt])
    matched_columns = np.isin(gt, list(local_objects))
    unmatched = [c for c in local_selected if int(c) not in local_match]
    duplicates = [c for c in unmatched if eligible[int(c)][matched_columns].any()]
    freed = [c for c in duplicates if int(c) not in chosen]
    added = [c for c in selected if int(c) not in local_set]
    refilled = [c for c in added if int(c) in match]
    dropped = [c for c in unmatched if int(c) not in chosen]
    full = len(maximum_matching(record, None, iou))
    return {"Q": min(budget, full), "H": full, "C": len(match), "C_local": len(local_match),
            "selected": len(selected), "full": len(selected) == budget, "binding": full > budget,
            "admissions": 0 if full_local else len(recovered), "replacements": len(recovered) if full_local else 0,
            "removals": max(0, len(dropped) - len(added)), "freed": len(freed), "refilled": min(len(freed), len(refilled))}


def oracle_evidence(record, evidence, quality_mode, iou=.5):
    labels, _, targets = identities(record, iou)
    quality = np.asarray(targets["quality_targets"], dtype=np.float64)
    true_q = quality[:, 0] if quality_mode == "iou50" else quality.mean(axis=1)
    equal = (labels[:, None] == labels[None, :]).astype(np.float64)
    support = np.asarray(evidence["support"], dtype=bool)
    in_support = np.where(support, equal, 0.)
    np.fill_diagonal(in_support, 1.)
    q, r = np.asarray(evidence["q"], dtype=np.float64), np.asarray(evidence["r"], dtype=np.float64)
    return {"learned": (q, r), "quality": (true_q, r), "identity_support": (q, in_support),
            "identity": (q, equal), "both": (true_q, equal)}


def corrupt(record, evidence, share, kind, seed, iou=.5):
    labels, eligible, _ = identities(record, iou)
    n = len(labels)
    r = np.asarray(evidence["r"], dtype=np.float64).copy()
    support = np.asarray(evidence["support"], dtype=bool)
    upper = np.triu(np.ones((n, n), dtype=bool), 1)
    equal = labels[:, None] == labels[None, :]
    both = eligible[:, None] & eligible[None, :]
    same = np.argwhere(support & equal & both & upper)
    rng = np.random.default_rng(seed)
    count = int(round(share * len(same)))
    if kind == "fragmentation":
        pairs = same[rng.choice(len(same), count, replace=False)] if count else np.zeros((0, 2), dtype=int)
        r[pairs[:, 0], pairs[:, 1]] = r[pairs[:, 1], pairs[:, 0]] = 0.
    elif kind == "bridging":
        pool = np.argwhere(~equal & both & upper & (bbox_iou(record.boxes, record.boxes) >= .1))
        count = min(count, len(pool))
        pairs = pool[rng.choice(len(pool), count, replace=False)] if count else np.zeros((0, 2), dtype=int)
        r[pairs[:, 0], pairs[:, 1]] = r[pairs[:, 1], pairs[:, 0]] = 1.
    else:
        raise ValueError("corruption kind must be fragmentation or bridging")
    return r


def _decode(record, q, r, budget, config, unit_mass):
    mass = np.ones(len(q)) if unit_mass else None
    return allocate(q, r, budget, record.ids.tolist(), config, mass)["selected"]


def _matched(record, selected, budget, iou=.5):
    full = len(maximum_matching(record, None, iou))
    return {"Q": min(budget, full), "C": len(maximum_matching(record, selected, iou))}


def diagnose_run(run, output, budget=100, exact=False, oracles=False, corruption=(), iou=.5,
                 time_limit=120., limit=None, log=print):
    manifest, directory, registered = run_paths(run)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = {record.image_id: record for record in load_manifest(manifest, "audit")}
    rows = read_rows(directory)
    table = index_rows(rows)
    config = solver_settings(directory, rows)
    quality_mode = manifest_document(manifest).get("quality_mode", "coco")
    budgets = sorted({int(row["K"]) for row in rows if row["method"] == "dialdet"})
    ids = [image_id for image_id in records if (image_id, "dialdet", budget) in table]
    if limit:
        ids = ids[:int(limit)]
    destination = output / "diagnostics.jsonl"
    with destination.open("w") as stream:
        for number, image_id in enumerate(ids):
            record, row = records[image_id], table[(image_id, "dialdet", budget)]
            evidence = dict(np.load(directory / row["evidence"]))
            q, r = evidence["q"].astype(np.float64), evidence["r"].astype(np.float64)
            selected = [int(i) for i in row["selected_indices"]]
            unit_mass = row.get("mass") == "unit"
            mass = np.ones(len(q)) if unit_mass else np.power(r, config.p).sum(axis=0)
            certificate = json.loads((directory / row["certificate"]).read_text()) if row.get("certificate") else None
            entry = {"image_id": image_id, "K": budget, "status": row["status"],
                     "stage_seconds": row.get("stage_seconds"), "evidence_seconds": row.get("evidence_seconds"),
                     "decode_seconds": row.get("decode_seconds")}
            entry["workload"] = workload(record, evidence, certificate, config)
            identity = identity_diagnostics(record, evidence, selected, config, iou)
            reference, valid = identity.pop("reference_mass"), identity.pop("mass_valid")
            entry["identity"] = identity
            entry["exchanges"] = exchange_robustness(q, r, selected, config, reference, valid, mass)
            objective = None
            if exact and certificate:
                objective = build_objective(q, r, config, np.ones(len(q)) if unit_mass else None)
            entry["certificate"] = certificate_statistics(certificate, selected, objective, budget, exact, time_limit)
            bound = matching_miss_bound(record, selected, q, r, budget, certificate, config,
                                        np.ones(len(q)) if unit_mass else None, iou)
            entry["miss_bound"] = {key: bound[key] for key in ("bound", "Q", "C", "nonvacuous")}
            entry["budgets"] = {}
            for k in budgets:
                local, ours = table.get((image_id, "local", k)), table.get((image_id, "dialdet", k))
                if local and ours:
                    entry["budgets"][str(k)] = decomposition(record, local["selected_indices"],
                                                             ours["selected_indices"], k, iou)
            if oracles:
                outcome = {}
                for name, (qv, rv) in oracle_evidence(record, evidence, quality_mode, iou).items():
                    outcome[name] = _matched(record, _decode(record, qv, rv, budget, config, unit_mass), budget, iou)
                qv, rv = oracle_evidence(record, evidence, quality_mode, iou)["both"]
                solved = exact_optimum(build_objective(qv, rv, config, np.ones(len(qv)) if unit_mass else None),
                                       budget, time_limit)
                entry["oracle_exact_solved"] = bool(solved["optimal"] and solved["selected"] is not None)
                if entry["oracle_exact_solved"]:
                    outcome["both_exact"] = _matched(record, solved["selected"], budget, iou)
                entry["oracle"] = outcome
            if corruption:
                entry["corruption"] = {}
                for share in corruption:
                    for kind in CORRUPTIONS:
                        corrupted = corrupt(record, evidence, share, kind, stable_seed(image_id, share, kind), iou)
                        chosen = _decode(record, q, corrupted, budget, config, unit_mass)
                        entry["corruption"][f"{kind}@{share:g}"] = _matched(record, chosen, budget, iou)
            stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            if (number + 1) % 100 == 0 or number + 1 == len(ids):
                log(f"[DIAGNOSE] {number + 1}/{len(ids)} images", flush=True)
    summary = {"schema": "dialdet-diagnostics-v1", "run": str(Path(run).resolve()), "images": len(ids),
               "K": budget, "budgets": budgets, "exact": bool(exact), "oracles": bool(oracles),
               "corruption": [float(value) for value in corruption], "solver": config.__dict__,
               "quality_mode": quality_mode, "diagnostics": str(destination.resolve()),
               "is_synthetic": run_synthetic(registered, manifest)}
    atomic_json(output / "DIAGNOSTICS.json", summary)
    return summary


def maximal_cliques(adjacency):
    neighbours = [set(np.flatnonzero(row).tolist()) for row in adjacency]
    found = []

    def expand(clique, candidates, excluded):
        if not candidates and not excluded:
            found.append(sorted(clique))
            return
        pivot = max(candidates | excluded, key=lambda v: len(neighbours[v] & candidates))
        for v in list(candidates - neighbours[pivot]):
            expand(clique | {v}, candidates & neighbours[v], excluded & neighbours[v])
            candidates = candidates - {v}
            excluded = excluded | {v}

    expand(set(), set(range(len(neighbours))), set())
    return found


def dense_groups(record, sizes, overlap=.3):
    persons = np.flatnonzero(~record.gt_ignore)
    if len(persons) < 2:
        return []
    adjacency = bbox_iou(record.gt_boxes[persons], record.gt_boxes[persons]) >= overlap
    np.fill_diagonal(adjacency, False)
    return [persons[clique].tolist() for clique in maximal_cliques(adjacency) if len(clique) in sizes]


def subset_record(record, indices, persons=None):
    indices = np.asarray(indices, dtype=np.int64)
    gt = np.arange(len(record.gt_boxes)) if persons is None else np.asarray(persons, dtype=np.int64)
    return CandidateRecord(record.image_id, record.ids[indices], record.boxes[indices], record.classes[indices],
                           record.scores[indices], record.features[indices], record.image_size,
                           record.gt_boxes[gt], record.gt_classes[gt], record.gt_ids[gt], record.gt_ignore[gt],
                           dict(record.metadata))


def dense_group_run(run, output, sizes=(2, 3, 4, 5, 6, 7, 8), overlap=.3, iou=.5, models=None, log=print):
    from .decoders import prepare as prepare_decoder, select as select_decoder
    manifest, directory, registered = run_paths(run)
    summary = json.loads((directory / "INFERENCE.json").read_text())
    config = SolverConfig(**summary["solver"])
    configurations = summary.get("decoder_configurations", {})
    methods = [name for name in summary["methods"] if name == "dialdet" or name in configurations]
    records = {record.image_id: record for record in load_manifest(manifest, "audit")}
    rows = read_rows(directory)
    evidence_paths = {str(row["image_id"]): row["evidence"] for row in rows if row.get("evidence")}
    results = {str(size): {method: [] for method in methods} for size in sizes}
    for number, (image_id, record) in enumerate(records.items()):
        groups = dense_groups(record, set(sizes), overlap)
        if not groups or image_id not in evidence_paths:
            continue
        evidence = dict(np.load(directory / evidence_paths[image_id]))
        gt_eligible = (bbox_iou(record.boxes, record.gt_boxes) >= iou) & (record.classes[:, None] == record.gt_classes[None, :])
        for persons in groups:
            pool = np.flatnonzero(gt_eligible[:, persons].any(axis=1))
            if not len(pool):
                for method in methods:
                    results[str(len(persons))][method].append(0.)
                continue
            sub = subset_record(record, pool, persons)
            q = evidence["q"][pool].astype(np.float64)
            r = evidence["r"][np.ix_(pool, pool)].astype(np.float64)
            budget = len(persons)
            for method in methods:
                if method == "dialdet":
                    chosen = allocate(q, r, budget, sub.ids.tolist(), config)["selected"]
                else:
                    context = prepare_decoder(method, sub, {"q": q, "r": r}, models)
                    chosen, _ = select_decoder(context, budget, configurations[method])
                matched = len(maximum_matching(sub, list(chosen), iou))
                results[str(len(persons))][method].append(matched / budget)
        if (number + 1) % 200 == 0:
            log(f"[DENSE] {number + 1}/{len(records)} images", flush=True)
    table = {size: {method: {"groups": len(values), "matched_share": float(np.mean(values)) if values else None}
                    for method, values in entries.items()} for size, entries in results.items()}
    document = {"schema": "dialdet-dense-groups-v1", "run": str(Path(run).resolve()), "overlap": overlap,
                "sizes": list(sizes), "methods": methods, "results": table,
                "is_synthetic": run_synthetic(registered, manifest)}
    atomic_json(Path(output) / "DENSE_GROUPS.json", document)
    return document


def clone_record(record, copies, iou=.5):
    if copies <= 1:
        return record
    labels, eligible, _ = identities(record, iou)
    if not eligible.any():
        return record
    best = int(np.flatnonzero(eligible)[np.argmax(record.scores[eligible])])
    extra = np.full(copies - 1, best)
    order = np.concatenate([np.arange(len(record.ids)), extra])
    ids = np.concatenate([record.ids, record.ids.max() + 1 + np.arange(copies - 1)])
    return CandidateRecord(record.image_id, ids, record.boxes[order], record.classes[order], record.scores[order],
                           record.features[order], record.image_size, record.gt_boxes, record.gt_classes,
                           record.gt_ids, record.gt_ignore, dict(record.metadata))


def clone_run(manifest, checkpoint, output, copies=(1, 2, 4, 8), budget=100, unit_mass=False, config=None,
              device="cpu", role="audit", log=print):
    from .evaluation_core import image_entry, metric_function
    from .training import load_evidence_checkpoint, predict_record
    records = [record for record in load_manifest(manifest, role) if len(record.ids) + max(copies) - 1 <= 500]
    model, metadata = load_evidence_checkpoint(checkpoint, device)
    training = metadata.get("training_config", {})
    temperature = float(metadata.get("temperature", training.get("temperature", 1.)))
    config = config or SolverConfig()
    document = manifest_document(manifest)
    dataset, quality_mode = document["dataset"], document.get("quality_mode", "coco")
    metric = "AP" if dataset == "coco" else ("MR-2" if dataset == "citypersons" else "AP50")
    values = {}
    for count in copies:
        entries = []
        for record in records:
            cloned = clone_record(record, count)
            evidence = predict_record(cloned, model, temperature=temperature, p=config.p,
                                      quality_mode=quality_mode, device=device)
            chosen = _decode(cloned, evidence["q"].astype(np.float64), evidence["r"].astype(np.float64),
                             budget, config, unit_mass)
            row = {"boxes": cloned.boxes[chosen].tolist(), "classes": cloned.classes[chosen].tolist(),
                   "native_scores": cloned.scores[chosen].tolist()}
            entries.append(image_entry(dataset, metric, cloned, row))
        values[str(count)] = metric_function(dataset, metric, entries)()
        log(f"[CLONE] copies={count} {metric}={values[str(count)]:.3f}", flush=True)
    base = values[str(copies[0])]
    result = {"schema": "dialdet-clone-test-v1", "manifest": str(Path(manifest).resolve()),
              "checkpoint": str(Path(checkpoint).resolve()), "metric": metric, "K": budget,
              "unit_mass": bool(unit_mass), "images": len(records), "values": values,
              "differences": {key: value - base for key, value in values.items()}, "solver": config.__dict__,
              "is_synthetic": classify_synthetic(manifest_document(manifest), records) is True,
              "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomic_json(Path(output) / "CLONE.json", result)
    return result
