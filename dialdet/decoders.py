from __future__ import annotations

import math

import numpy as np

from .baselines import local_rule, nms, soft_nms
from .data import bbox_iou

SCORE_FLOOR = 1e-3
NMS_THRESHOLDS = tuple(round(.30 + .05 * i, 2) for i in range(12))
DECISION_THRESHOLDS = tuple(round(.025 * i, 3) for i in range(24))
LOCAL_THRESHOLDS = tuple(.3 + .025 * i for i in range(24))
SOFT_SIGMAS = (.1, .2, .3, .4, .5, .6, .7, .8)
CP_IOU = (.4, .45, .5, .55, .6, .65)
CP_WFA = (.75, .8, .85, .9)
ASA_GAMMAS = (.05, .075, .1, .125, .15, .175)
ASA_ALPHAS = (.05, .1, .15, .2)
ASA_REFERENCE_GAMMA = .1
QUBO_UNARY = (.3, .4, .5, .6)
QUBO_OVERLAP = (.2, .3, .4)
QUBO_APPEARANCE = (.5, 1.)
DPP_SCALES = tuple(10. ** (k / 2) for k in range(1, 9))
DPP_RIDGES = (1e-4, 1e-3, 1e-2)

DECODERS = {
    "nms": {"label": "Greedy NMS", "evidence": "native scores", "group": "native", "own_scores": False,
            "rule": "keep a box unless a kept box of its class overlaps it above the IoU threshold"},
    "soft_nms": {"label": "Soft-NMS", "evidence": "native scores", "group": "native", "own_scores": True,
                 "rule": "Gaussian decay s_j exp(-IoU^2/sigma) by every kept box; rank by decayed score"},
    "diou_nms": {"label": "DIoU-NMS", "evidence": "native scores", "group": "native", "own_scores": False,
                 "rule": "suppress when IoU - (rho^2/c^2)^beta reaches the threshold"},
    "cp_cluster": {"label": "CP-Cluster", "evidence": "native scores", "group": "native", "own_scores": True,
                   "rule": "two rounds of positive (weaker-friend) and negative (stronger-neighbour) confidence messages"},
    "iou_calibration": {"label": "IoU-aware calibration", "evidence": "learned calibrator", "group": "own",
                        "own_scores": True,
                        "rule": "dependent Beta calibration of (score, 1 - max IoU with stronger boxes); threshold"},
    "seq2seq_nms": {"label": "Seq2Seq-NMS", "evidence": "learned network", "group": "own", "own_scores": True,
                    "rule": "attention network re-scores the candidate sequence; threshold"},
    "asa_nms": {"label": "ASA-NMS", "evidence": "native scores", "group": "own", "own_scores": False,
                "rule": "suppress when s_j exp(-D_mj/(gamma diag_m)) reaches 1 - exp(-alpha s_m)"},
    "appearance_qubo": {"label": "Appearance QUBO", "evidence": "appearance features", "group": "own",
                        "own_scores": False,
                        "rule": "maximize unary scores minus appearance-gated overlap penalties"},
    "local": {"label": "Local rule L", "evidence": "q, r", "group": "ours", "own_scores": False,
              "rule": "keep in decreasing q when r to every kept box is below the threshold"},
    "asa_nms_star": {"label": "ASA-NMS*", "evidence": "q, r", "group": "ours", "own_scores": False,
                     "rule": "ASA-NMS with similarity r^(0.1/gamma) and unary q"},
    "dpp_map_star": {"label": "DPP-MAP*", "evidence": "q, r", "group": "ours", "own_scores": False,
                     "rule": "greedy log-det MAP of zeta diag(q) R+ diag(q) under |S| <= K"},
}
COMPARISON_DECODERS = tuple(DECODERS)
LEARNED_DECODERS = ("iou_calibration", "seq2seq_nms")
EVIDENCE_DECODERS = ("local", "asa_nms_star", "dpp_map_star")
ALLOCATORS = ("dialdet", "greedy")
ALL_METHODS = ALLOCATORS + COMPARISON_DECODERS
DEFAULT_METHODS = ("dialdet", "local", "greedy", "nms", "soft_nms")

DEFAULTS = {
    "nms": {"iou_threshold": .5, "score_floor": SCORE_FLOOR},
    "soft_nms": {"sigma": .5, "score_floor": SCORE_FLOOR},
    "diou_nms": {"iou_threshold": .5, "distance_exponent": 1.},
    "cp_cluster": {"iou_threshold": .5, "wfa_threshold": .8},
    "iou_calibration": {"threshold": 0.},
    "seq2seq_nms": {"threshold": .1},
    "asa_nms": {"gamma": .1, "alpha": .1},
    "appearance_qubo": {"unary_weight": .4, "overlap_weight": .3, "appearance_weight": 1.},
    "local": {"threshold": .5},
    "asa_nms_star": {"gamma": .1, "alpha": .1},
    "dpp_map_star": {"scale": 100., "ridge": 1e-3},
}


def decoder_grid(name):
    grids = {
        "nms": [{"iou_threshold": t, "score_floor": f} for t in NMS_THRESHOLDS for f in (SCORE_FLOOR, .05)],
        "soft_nms": [{"sigma": s, "score_floor": f} for s in SOFT_SIGMAS for f in (SCORE_FLOOR, .01, .05)],
        "diou_nms": [{"iou_threshold": t, "distance_exponent": b} for t in NMS_THRESHOLDS for b in (.6, 1.)],
        "cp_cluster": [{"iou_threshold": t, "wfa_threshold": w} for t in CP_IOU for w in CP_WFA],
        "iou_calibration": [{"threshold": t} for t in DECISION_THRESHOLDS],
        "seq2seq_nms": [{"threshold": t} for t in DECISION_THRESHOLDS],
        "asa_nms": [{"gamma": g, "alpha": a} for g in ASA_GAMMAS for a in ASA_ALPHAS],
        "appearance_qubo": [{"unary_weight": u, "overlap_weight": o, "appearance_weight": a}
                            for u in QUBO_UNARY for o in QUBO_OVERLAP for a in QUBO_APPEARANCE],
        "local": [{"threshold": t} for t in LOCAL_THRESHOLDS],
        "asa_nms_star": [{"gamma": g, "alpha": a} for g in ASA_GAMMAS for a in ASA_ALPHAS],
        "dpp_map_star": [{"scale": s, "ridge": r} for s in DPP_SCALES for r in DPP_RIDGES],
    }
    if name not in grids:
        raise ValueError(f"Unknown comparison decoder: {name}")
    return grids[name]


def expand_methods(values):
    methods = []
    for value in values:
        for item in (ALL_METHODS if value == "all" else COMPARISON_DECODERS if value == "decoders" else (value,)):
            if item not in ALL_METHODS:
                raise ValueError(f"Unknown method {item}; choose from {', '.join(ALL_METHODS)}")
            if item not in methods:
                methods.append(item)
    return methods


def validate_config(name, config=None):
    if name not in DEFAULTS:
        raise ValueError(f"Unknown comparison decoder: {name}")
    merged = {**DEFAULTS[name], **(config or {})}
    if set(merged) != set(DEFAULTS[name]):
        raise ValueError(f"{name} accepts {sorted(DEFAULTS[name])}, not {sorted(set(merged) - set(DEFAULTS[name]))}")
    for key, value in merged.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name}.{key} must be a finite number")
        merged[key] = float(value)
    bounded = {"iou_threshold", "score_floor", "wfa_threshold", "threshold", "unary_weight", "overlap_weight",
               "appearance_weight"}
    for key, value in merged.items():
        if key in bounded and not 0 <= value <= 1:
            raise ValueError(f"{name}.{key} must lie in [0, 1]")
        if key not in bounded and value <= 0:
            raise ValueError(f"{name}.{key} must be positive")
    return merged


def _budget(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("A nonnegative integer report cap is required")
    return int(value)


def _order(values, ids):
    return sorted(range(len(values)), key=lambda k: (-float(values[k]), int(ids[k])))


def _suppress(values, ids, classes, budget, floor, suppressed_by):
    alive = np.asarray(values, dtype=np.float64) >= floor
    selected = []
    for i in _order(values, ids):
        if len(selected) >= budget:
            break
        if not alive[i]:
            continue
        selected.append(i)
        alive[i] = False
        alive &= ~((classes == classes[i]) & suppressed_by(i))
    return selected


def distance_penalty(boxes):
    centres = (boxes[:, :2] + boxes[:, 2:]) * .5
    squared = ((centres[:, None] - centres[None]) ** 2).sum(axis=-1)
    span = np.maximum(boxes[:, None, 2:], boxes[None, :, 2:]) - np.minimum(boxes[:, None, :2], boxes[None, :, :2])
    return squared / np.maximum((span ** 2).sum(axis=-1), 1e-12)


def corner_distance(boxes):
    return (np.sqrt(((boxes[:, None, :2] - boxes[None, :, :2]) ** 2).sum(axis=-1))
            + np.sqrt(((boxes[:, None, 2:] - boxes[None, :, 2:]) ** 2).sum(axis=-1)))


def diagonal(boxes):
    return np.sqrt(((boxes[:, 2:] - boxes[:, :2]) ** 2).sum(axis=-1))


def intersection_over_minimum(boxes):
    low = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    intersection = np.clip(high - low, 0., None).prod(axis=-1)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=-1)
    return intersection / np.maximum(np.minimum(area[:, None], area[None, :]), 1e-12)


def appearance_similarity(features):
    unit = np.asarray(features, dtype=np.float64)
    unit = unit / np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-12)
    return np.clip(unit @ unit.T, 0., 1.)


def diou_nms(record, budget, iou_threshold=.5, distance_exponent=1., score_floor=SCORE_FLOOR, iou=None, penalty=None):
    budget = _budget(budget)
    if not len(record.ids):
        return []
    iou = bbox_iou(record.boxes, record.boxes) if iou is None else iou
    penalty = distance_penalty(record.boxes) if penalty is None else penalty
    criterion = iou - penalty ** distance_exponent
    return _suppress(record.scores, record.ids, record.classes, budget, score_floor,
                     lambda i: criterion[i] >= iou_threshold)


def cp_cluster(record, budget, iou_threshold=.5, wfa_threshold=.8, iterations=2, step=.2, cap=2,
               min_score=SCORE_FLOOR, iou=None):
    budget = _budget(budget)
    n = len(record.ids)
    if not n:
        return [], np.empty(0, dtype=np.float64)
    scores = record.scores.astype(np.float64).copy()
    iou = bbox_iou(record.boxes, record.boxes) if iou is None else iou
    same = record.classes[:, None] == record.classes[None, :]
    np.fill_diagonal(same, False)
    counts = np.zeros((n, n), dtype=np.int64)
    columns = np.arange(n)
    theta = float(iou_threshold)
    for iteration in range(iterations):
        alpha = 1. if iteration == 0 else 0.
        stronger = same & (scores[:, None] > scores[None, :])
        weaker = same & (scores[:, None] < scores[None, :]) & (iou > wfa_threshold)
        friends = weaker.sum(axis=0)
        positive = friends / (friends + 1.) * (1. - scores) * np.where(weaker, scores[:, None], 0.).max(axis=0)
        eligible = stronger & (iou > theta) & (counts <= cap)
        transfer = np.where(eligible, alpha * scores[:, None] / np.maximum(scores[None, :], 1e-12)
                            + (1. - alpha) * iou / theta, -np.inf)
        chosen = transfer.argmax(axis=0)
        active = eligible.any(axis=0)
        negative = np.where(active, scores * iou[chosen, columns], 0.)
        counts[chosen[active], columns[active]] += 1
        scores = np.clip(scores + positive - negative, 0., 1.)
        theta += step
    return [i for i in _order(scores, record.ids) if scores[i] >= min_score][:budget], scores


def asa_select(unary, similarity, classes, ids, budget, alpha, floor=SCORE_FLOOR):
    unary = np.asarray(unary, dtype=np.float64)
    return _suppress(unary, ids, classes, _budget(budget), floor,
                     lambda i: unary * similarity[i] >= 1. - math.exp(-alpha * float(unary[i])))


def asa_similarity(boxes, gamma, distances=None, diagonals=None):
    distances = corner_distance(boxes) if distances is None else distances
    diagonals = diagonal(boxes) if diagonals is None else diagonals
    return np.exp(-distances / np.maximum(gamma * diagonals[:, None], 1e-12))


def asa_nms(record, budget, gamma=.1, alpha=.1, score_floor=SCORE_FLOOR):
    if not len(record.ids):
        return []
    return asa_select(record.scores, asa_similarity(record.boxes, gamma), record.classes, record.ids,
                      budget, alpha, score_floor)


def asa_nms_star(q, r, classes, ids, budget, gamma=.1, alpha=.1, score_floor=SCORE_FLOOR):
    if not len(q):
        return []
    similarity = np.power(np.clip(np.asarray(r, dtype=np.float64), 0., 1.), ASA_REFERENCE_GAMMA / gamma)
    return asa_select(q, similarity, np.asarray(classes), np.asarray(ids), budget, alpha, score_floor)


def _qubo_exact(unary, penalty):
    size = len(unary)
    states = ((np.arange(2 ** size)[:, None] >> np.arange(size)) & 1).astype(np.float64)
    values = states @ unary - .5 * np.einsum("si,ij,sj->s", states, penalty, states)
    return states[int(np.argmax(values))].astype(bool)


def _qubo_local(unary, penalty, max_moves=None):
    size = len(unary)
    chosen = np.zeros(size, dtype=bool)
    field = np.zeros(size, dtype=np.float64)
    for _ in range(max_moves or 100 * size):
        gain = np.where(chosen, field - unary, unary - field)
        best = int(np.argmax(gain))
        if gain[best] > 1e-12:
            chosen[best] = not chosen[best]
            field += penalty[:, best] * (1. if chosen[best] else -1.)
            continue
        inside, outside = np.flatnonzero(chosen), np.flatnonzero(~chosen)
        if not len(inside) or not len(outside):
            break
        swap = ((field[inside] - unary[inside])[:, None] + (unary[outside] - field[outside])[None, :]
                + penalty[np.ix_(inside, outside)])
        row, column = np.unravel_index(int(np.argmax(swap)), swap.shape)
        if swap[row, column] <= 1e-12:
            break
        leaving, entering = inside[row], outside[column]
        chosen[leaving], chosen[entering] = False, True
        field += penalty[:, entering] - penalty[:, leaving]
    return chosen


def qubo_components(penalty):
    size = len(penalty)
    label = -np.ones(size, dtype=np.int64)
    components = []
    for start in range(size):
        if label[start] >= 0:
            continue
        label[start] = len(components)
        stack, members = [start], []
        while stack:
            node = stack.pop()
            members.append(node)
            for neighbour in np.flatnonzero((penalty[node] > 0) & (label < 0)):
                label[neighbour] = len(components)
                stack.append(int(neighbour))
        components.append(sorted(members))
    return components


def qubo_maximize(unary, penalty, exact_limit=12):
    unary, penalty = np.asarray(unary, dtype=np.float64), np.asarray(penalty, dtype=np.float64)
    chosen = np.zeros(len(unary), dtype=bool)
    for members in qubo_components(penalty):
        members = np.asarray(members)
        local_unary, local_penalty = unary[members], penalty[np.ix_(members, members)]
        chosen[members] = (_qubo_exact(local_unary, local_penalty) if len(members) <= exact_limit
                           else _qubo_local(local_unary, local_penalty))
    return chosen


def qubo_value(chosen, unary, penalty):
    chosen = np.asarray(chosen, dtype=np.float64)
    return float(chosen @ unary - .5 * chosen @ penalty @ chosen)


def appearance_qubo(record, budget, unary_weight=.4, overlap_weight=.3, appearance_weight=1.,
                    score_floor=SCORE_FLOOR, exact_limit=12, iou=None, minimum=None, similarity=None):
    budget = _budget(budget)
    if not len(record.ids):
        return []
    scores = record.scores.astype(np.float64)
    valid = scores >= score_floor
    iou = bbox_iou(record.boxes, record.boxes) if iou is None else iou
    minimum = intersection_over_minimum(record.boxes) if minimum is None else minimum
    similarity = appearance_similarity(record.features) if similarity is None else similarity
    spatial_weight = max(0., 1. - unary_weight - overlap_weight)
    penalty = (np.outer(scores, scores) * (overlap_weight * iou + spatial_weight * minimum)
               * ((1. - appearance_weight) + appearance_weight * similarity))
    penalty = np.where((record.classes[:, None] == record.classes[None, :]) & valid[:, None] & valid[None, :],
                       penalty, 0.)
    np.fill_diagonal(penalty, 0.)
    chosen = qubo_maximize(unary_weight * scores * valid, penalty, exact_limit)
    return [i for i in _order(scores, record.ids) if chosen[i] and valid[i]][:budget]


def psd_projection(r):
    r = np.asarray(r, dtype=np.float64)
    if not len(r):
        return np.empty((0, 0), dtype=np.float64)
    values, vectors = np.linalg.eigh((r + r.T) * .5)
    return (vectors * np.maximum(values, 0.)) @ vectors.T


def dpp_star_kernel(q, projected, scale, ridge, epsilon=1e-8):
    q = np.asarray(q, dtype=np.float64)
    if not len(q):
        return np.empty((0, 0), dtype=np.float64)
    ridged = projected + float(ridge) * np.eye(len(q))
    root = np.sqrt(np.diag(ridged))
    kernel = float(scale) * (q + epsilon)[:, None] * (ridged / root[:, None] / root[None, :]) * (q + epsilon)[None, :]
    return (kernel + kernel.T) * .5


def greedy_log_det(kernel, budget, ids):
    budget = _budget(budget)
    n = len(kernel)
    names = [str(value) for value in ids]
    if len(names) != n or len(set(names)) != n:
        raise ValueError("DPP candidate IDs must be a unique vector of length N")
    gains = np.diag(kernel).astype(np.float64).copy()
    rows = np.zeros((min(budget, n), n), dtype=np.float64)
    available = np.ones(n, dtype=bool)
    selected = []
    while len(selected) < min(budget, n):
        chosen = min(np.flatnonzero(available), key=lambda k: (-gains[k], names[k]))
        if not gains[chosen] > 1.:
            break
        step = len(selected)
        row = (kernel[chosen] - rows[:step].T @ rows[:step, chosen]) / math.sqrt(gains[chosen])
        rows[step] = row
        gains = gains - row ** 2
        available[chosen] = False
        selected.append(int(chosen))
    return selected


def dpp_map_star(q, r, budget, ids, scale=100., ridge=1e-3, epsilon=1e-8, projected=None):
    projected = psd_projection(r) if projected is None else projected
    return greedy_log_det(dpp_star_kernel(q, projected, scale, ridge, epsilon), budget, ids)


def prepare(name, record, evidence=None, models=None):
    if name not in DECODERS:
        raise ValueError(f"Unknown comparison decoder: {name}")
    context = {"name": name, "record": record}
    n = len(record.ids)
    if name in EVIDENCE_DECODERS:
        if evidence is None:
            raise ValueError(f"{name} needs (q, r) evidence from the evidence checkpoint")
        context["q"] = np.asarray(evidence["q"], dtype=np.float64)
        context["r"] = np.asarray(evidence["r"], dtype=np.float64)
        if context["q"].shape != (n,) or context["r"].shape != (n, n):
            raise ValueError("Evidence shapes differ from the frozen candidate pool")
    if name in LEARNED_DECODERS:
        if not models or name not in models:
            raise ValueError(f"{name} needs its fitted model; run fit-decoders and pass --decoder-models")
        context["scores"] = (models[name].transform(record) if name == "iou_calibration"
                             else models[name].score(record))
    if not n:
        return context
    if name in ("diou_nms", "cp_cluster", "appearance_qubo"):
        context["iou"] = bbox_iou(record.boxes, record.boxes)
    if name == "diou_nms":
        context["penalty"] = distance_penalty(record.boxes)
    if name == "asa_nms":
        context["distances"], context["diagonals"] = corner_distance(record.boxes), diagonal(record.boxes)
    if name == "appearance_qubo":
        context["minimum"] = intersection_over_minimum(record.boxes)
        context["similarity"] = appearance_similarity(record.features)
    if name == "dpp_map_star":
        context["projected"] = psd_projection(context["r"])
    return context


def _thresholded(scores, ids, budget, threshold):
    return [i for i in _order(scores, ids) if scores[i] >= threshold][:_budget(budget)]


def select(context, budget, config=None):
    name, record = context["name"], context["record"]
    c = validate_config(name, config)
    if not len(record.ids):
        return [], (np.empty(0, dtype=np.float64) if DECODERS[name]["own_scores"] else None)
    if name == "nms":
        return nms(record, budget, c["iou_threshold"], c["score_floor"]), None
    if name == "soft_nms":
        return soft_nms(record, budget, c["sigma"], c["score_floor"])
    if name == "diou_nms":
        return diou_nms(record, budget, c["iou_threshold"], c["distance_exponent"],
                        iou=context["iou"], penalty=context["penalty"]), None
    if name == "cp_cluster":
        return cp_cluster(record, budget, c["iou_threshold"], c["wfa_threshold"], iou=context["iou"])
    if name in LEARNED_DECODERS:
        return _thresholded(context["scores"], record.ids, budget, c["threshold"]), context["scores"]
    if name == "asa_nms":
        similarity = asa_similarity(record.boxes, c["gamma"], context["distances"], context["diagonals"])
        return asa_select(record.scores, similarity, record.classes, record.ids, budget, c["alpha"]), None
    if name == "appearance_qubo":
        return appearance_qubo(record, budget, c["unary_weight"], c["overlap_weight"], c["appearance_weight"],
                               iou=context["iou"], minimum=context["minimum"],
                               similarity=context["similarity"]), None
    if name == "local":
        return local_rule(context["q"], context["r"], budget, c["threshold"], record.ids), None
    if name == "asa_nms_star":
        return asa_nms_star(context["q"], context["r"], record.classes, record.ids, budget,
                            c["gamma"], c["alpha"]), None
    return dpp_map_star(context["q"], context["r"], budget, record.ids, c["scale"], c["ridge"],
                        projected=context["projected"]), None


def decode(name, record, budget, config=None, evidence=None, models=None):
    return select(prepare(name, record, evidence, models), budget, config)
