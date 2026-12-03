from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .data import bbox_iou

EPSILON = 1e-6
GEOMETRY_DIM = 9


def greedy_labels(record, iou_threshold=.5):
    n = len(record.ids)
    labels = np.zeros(n, dtype=np.float64)
    weights = np.ones(n, dtype=np.float64)
    if not n or not len(record.gt_ids):
        return labels, weights
    overlap = np.where(record.classes[:, None] == record.gt_classes[None, :],
                       bbox_iou(record.boxes, record.gt_boxes), -1.)
    taken = np.zeros(len(record.gt_ids), dtype=bool)
    for i in sorted(range(n), key=lambda k: (-float(record.scores[k]), int(record.ids[k]))):
        free = np.where(~taken & ~record.gt_ignore & (overlap[i] >= iou_threshold), overlap[i], -1.)
        g = int(np.argmax(free))
        if free[g] >= iou_threshold:
            taken[g] = True
            labels[i] = 1.
        elif np.any(record.gt_ignore & (overlap[i] >= iou_threshold)):
            weights[i] = 0.
    return labels, weights


def score_rank(record):
    order = sorted(range(len(record.ids)), key=lambda k: (-float(record.scores[k]), int(record.ids[k])))
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return rank


def jaccard_variate(record):
    n = len(record.ids)
    if not n:
        return np.empty(0, dtype=np.float64)
    rank = score_rank(record)
    stronger = (rank[None, :] < rank[:, None]) & (record.classes[:, None] == record.classes[None, :])
    return 1. - np.where(stronger, bbox_iou(record.boxes, record.boxes), 0.).max(axis=1)


def _odds(values):
    clipped = np.clip(np.asarray(values, dtype=np.float64), EPSILON, 1. - EPSILON)
    return clipped / (1. - clipped)


class IoUAwareCalibration:
    NAMES = ("bias", "score_exponent", "jaccard_exponent", "log_positive_shape", "log_negative_shape",
             "log_positive_score_rate", "log_positive_jaccard_rate", "log_negative_score_rate",
             "log_negative_jaccard_rate")
    STARTS = ((0., 1., 0., 0., 0., 0., 0., 0., 0.),
              (0., 1., .1, 0., 0., 0., 0., 0., 0.),
              (0., 1., 1., 0., 0., 0., 0., 0., 0.),
              (-1., .5, .5, .5, .5, -1., -1., 1., 1.))

    def __init__(self, parameters=None, iou_threshold=.5, loss=None, samples=None):
        values = self.STARTS[0] if parameters is None else parameters
        self.parameters = np.asarray(values, dtype=np.float64)
        if self.parameters.shape != (len(self.NAMES),) or not np.isfinite(self.parameters).all():
            raise ValueError("IoU-aware calibration needs nine finite parameters")
        self.iou_threshold = float(iou_threshold)
        self.loss = loss
        self.samples = samples

    @staticmethod
    def _terms(parameters, score_odds, jaccard_odds):
        bias, a, b, ap, an, lsp, ljp, lsn, ljn = parameters
        positive = 1. + np.exp(lsp) * score_odds + np.exp(ljp) * jaccard_odds
        negative = 1. + np.exp(lsn) * score_odds + np.exp(ljn) * jaccard_odds
        logit = (bias + a * np.log(score_odds) + b * np.log(jaccard_odds)
                 - np.exp(ap) * np.log(positive) + np.exp(an) * np.log(negative))
        return logit, positive, negative

    @classmethod
    def _objective(cls, parameters, score_odds, jaccard_odds, labels, weights):
        bias, a, b, ap, an, lsp, ljp, lsn, ljn = parameters
        logit, positive, negative = cls._terms(parameters, score_odds, jaccard_odds)
        probability = 1. / (1. + np.exp(-np.clip(logit, -60., 60.)))
        total = weights.sum()
        residual = probability - labels
        loss = float((weights * residual ** 2).sum() / total)
        dz = 2. * weights * residual * probability * (1. - probability) / total
        gradient = np.array([
            dz.sum(), (dz * np.log(score_odds)).sum(), (dz * np.log(jaccard_odds)).sum(),
            -(dz * np.exp(ap) * np.log(positive)).sum(), (dz * np.exp(an) * np.log(negative)).sum(),
            -(dz * np.exp(ap) * np.exp(lsp) * score_odds / positive).sum(),
            -(dz * np.exp(ap) * np.exp(ljp) * jaccard_odds / positive).sum(),
            (dz * np.exp(an) * np.exp(lsn) * score_odds / negative).sum(),
            (dz * np.exp(an) * np.exp(ljn) * jaccard_odds / negative).sum()])
        return loss, gradient

    @staticmethod
    def variates(record):
        return _odds(record.scores), _odds(jaccard_variate(record))

    def probability(self, score_odds, jaccard_odds):
        logit, _, _ = self._terms(self.parameters, score_odds, jaccard_odds)
        return 1. / (1. + np.exp(-np.clip(logit, -60., 60.)))

    def transform(self, record):
        if not len(record.ids):
            return np.empty(0, dtype=np.float64)
        return self.probability(*self.variates(record))

    @classmethod
    def fit(cls, records, iou_threshold=.5, seed=1, max_samples=2_000_000):
        scores, jaccards, labels, weights = [], [], [], []
        for record in records:
            if not len(record.ids):
                continue
            label, weight = greedy_labels(record, iou_threshold)
            score_odds, jaccard_odds = cls.variates(record)
            keep = weight > 0
            scores.append(score_odds[keep])
            jaccards.append(jaccard_odds[keep])
            labels.append(label[keep])
            weights.append(weight[keep])
        if not scores or not sum(len(value) for value in labels):
            raise ValueError("IoU-aware calibration needs training candidates with evaluable labels")
        score_odds, jaccard_odds = np.concatenate(scores), np.concatenate(jaccards)
        label, weight = np.concatenate(labels), np.concatenate(weights)
        if label.min() == label.max():
            raise ValueError("IoU-aware calibration needs both matched and unmatched training candidates")
        if len(label) > max_samples:
            chosen = np.sort(np.random.default_rng(seed).choice(len(label), max_samples, replace=False))
            score_odds, jaccard_odds, label, weight = (score_odds[chosen], jaccard_odds[chosen],
                                                       label[chosen], weight[chosen])
        bounds = [(-100., 100.), (-50., 50.), (-50., 50.)] + [(-20., 20.)] * 6
        best = None
        for start in cls.STARTS:
            result = minimize(cls._objective, np.asarray(start, dtype=np.float64), jac=True,
                              args=(score_odds, jaccard_odds, label, weight),
                              method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
            loss, _ = cls._objective(result.x, score_odds, jaccard_odds, label, weight)
            if np.isfinite(loss) and (best is None or loss < best[0]):
                best = (loss, result.x)
        return cls(best[1], iou_threshold, float(best[0]), int(len(label)))

    def to_dict(self):
        return {"schema": "dialdet-iou-aware-calibration-v1", "iou_threshold": self.iou_threshold,
                "parameters": dict(zip(self.NAMES, map(float, self.parameters))),
                "brier_loss": self.loss, "samples": self.samples}

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n")
        return path

    @classmethod
    def load(cls, path):
        document = json.loads(Path(path).read_text())
        if document.get("schema") != "dialdet-iou-aware-calibration-v1":
            raise ValueError("Unexpected IoU-aware calibration file")
        return cls([document["parameters"][name] for name in cls.NAMES], document["iou_threshold"],
                   document.get("brier_loss"), document.get("samples"))


def token_features(record, indices):
    indices = np.asarray(indices, dtype=np.int64)
    height, width = record.image_size
    boxes = record.boxes[indices]
    w = np.maximum(boxes[:, 2] - boxes[:, 0], EPSILON)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], EPSILON)
    score = np.clip(record.scores[indices], EPSILON, 1. - EPSILON)
    geometry = np.stack([(boxes[:, 0] + boxes[:, 2]) * .5 / width, (boxes[:, 1] + boxes[:, 3]) * .5 / height,
                         w / width, h / height, np.log(w / width), np.log(h / height), np.log(w / h),
                         score, np.log(score / (1. - score))], axis=1)
    appearance = record.features[indices].astype(np.float64)
    appearance /= np.maximum(np.linalg.norm(appearance, axis=1, keepdims=True), EPSILON)
    return np.concatenate([geometry, appearance], axis=1)


def _layer_norm(x, gain, bias):
    mean = x.mean(axis=-1, keepdims=True)
    inverse = 1. / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
    normalized = (x - mean) * inverse
    return normalized * gain + bias, (normalized, inverse)


def _layer_norm_backward(gradient, cache, gain):
    normalized, inverse = cache
    width = normalized.shape[-1]
    scaled = gradient * gain
    dx = inverse / width * (width * scaled - scaled.sum(axis=-1, keepdims=True)
                            - normalized * (scaled * normalized).sum(axis=-1, keepdims=True))
    return dx, (gradient * normalized).sum(axis=0), gradient.sum(axis=0)


class Seq2SeqNMS:
    SCHEMA = "dialdet-seq2seq-nms-v1"

    def __init__(self, feature_dim, model_dim=64, heads=4, layers=2, hidden_dim=128, dropout=.025, seed=1):
        if model_dim % heads:
            raise ValueError("model_dim must be divisible by heads")
        self.config = {"feature_dim": int(feature_dim), "model_dim": int(model_dim), "heads": int(heads),
                       "layers": int(layers), "hidden_dim": int(hidden_dim), "dropout": float(dropout),
                       "seed": int(seed)}
        rng = np.random.default_rng(seed)
        input_dim = GEOMETRY_DIM + int(feature_dim)
        self.params = {"input_weight": rng.normal(0., 1. / np.sqrt(input_dim), (input_dim, model_dim)),
                       "input_bias": np.zeros(model_dim)}
        for layer in range(layers):
            for name in ("query", "key", "value", "out"):
                self.params[f"{layer}.{name}_weight"] = rng.normal(0., 1. / np.sqrt(model_dim), (model_dim, model_dim))
                self.params[f"{layer}.{name}_bias"] = np.zeros(model_dim)
            self.params[f"{layer}.overlap_scale"] = np.linspace(0., 4., heads)
            self.params[f"{layer}.norm1_gain"] = np.ones(model_dim)
            self.params[f"{layer}.norm1_bias"] = np.zeros(model_dim)
            self.params[f"{layer}.hidden_weight"] = rng.normal(0., 1. / np.sqrt(model_dim), (model_dim, hidden_dim))
            self.params[f"{layer}.hidden_bias"] = np.zeros(hidden_dim)
            self.params[f"{layer}.output_weight"] = rng.normal(0., 1. / np.sqrt(hidden_dim), (hidden_dim, model_dim))
            self.params[f"{layer}.output_bias"] = np.zeros(model_dim)
            self.params[f"{layer}.norm2_gain"] = np.ones(model_dim)
            self.params[f"{layer}.norm2_bias"] = np.zeros(model_dim)
        self.params["score_weight"] = rng.normal(0., 1. / np.sqrt(model_dim), model_dim)
        self.params["score_bias"] = np.zeros(1)
        self.history = []

    def _dropout(self, shape, rng, train):
        rate = self.config["dropout"]
        if not train or rate <= 0:
            return None
        return (rng.random(shape) >= rate) / (1. - rate)

    def forward(self, tokens, overlap, train=False, rng=None):
        p, heads = self.params, self.config["heads"]
        n, width = len(tokens), self.config["model_dim"]
        size = width // heads
        hidden = tokens @ p["input_weight"] + p["input_bias"]
        caches = []
        for layer in range(self.config["layers"]):
            key = f"{layer}."
            projected = {name: (hidden @ p[key + name + "_weight"] + p[key + name + "_bias"])
                         .reshape(n, heads, size).transpose(1, 0, 2) for name in ("query", "key", "value")}
            logits = (projected["query"] @ projected["key"].transpose(0, 2, 1) / np.sqrt(size)
                      + p[key + "overlap_scale"][:, None, None] * overlap[None])
            logits -= logits.max(axis=-1, keepdims=True)
            attention = np.exp(logits)
            attention /= attention.sum(axis=-1, keepdims=True)
            mixed = (attention @ projected["value"]).transpose(1, 0, 2).reshape(n, width)
            update = mixed @ p[key + "out_weight"] + p[key + "out_bias"]
            mask1 = self._dropout(update.shape, rng, train)
            first, norm1 = _layer_norm(hidden + (update if mask1 is None else update * mask1),
                                       p[key + "norm1_gain"], p[key + "norm1_bias"])
            pre = first @ p[key + "hidden_weight"] + p[key + "hidden_bias"]
            active = np.maximum(pre, 0.)
            feed = active @ p[key + "output_weight"] + p[key + "output_bias"]
            mask2 = self._dropout(feed.shape, rng, train)
            second, norm2 = _layer_norm(first + (feed if mask2 is None else feed * mask2),
                                        p[key + "norm2_gain"], p[key + "norm2_bias"])
            caches.append({"input": hidden, "projected": projected, "attention": attention, "mixed": mixed,
                           "mask1": mask1, "norm1": norm1, "first": first, "pre": pre, "active": active,
                           "mask2": mask2, "norm2": norm2})
            hidden = second
        logits = hidden @ p["score_weight"] + p["score_bias"][0]
        return logits, {"tokens": tokens, "overlap": overlap, "layers": caches, "output": hidden}

    def backward(self, cache, dlogits):
        p, heads = self.params, self.config["heads"]
        width = self.config["model_dim"]
        size = width // heads
        grads = {"score_weight": cache["output"].T @ dlogits, "score_bias": np.array([dlogits.sum()])}
        dhidden = np.outer(dlogits, p["score_weight"])
        for layer in reversed(range(self.config["layers"])):
            key, c = f"{layer}.", cache["layers"][layer]
            n = len(c["input"])
            dsum2, grads[key + "norm2_gain"], grads[key + "norm2_bias"] = _layer_norm_backward(
                dhidden, c["norm2"], p[key + "norm2_gain"])
            dfeed = dsum2 if c["mask2"] is None else dsum2 * c["mask2"]
            grads[key + "output_weight"] = c["active"].T @ dfeed
            grads[key + "output_bias"] = dfeed.sum(axis=0)
            dpre = (dfeed @ p[key + "output_weight"].T) * (c["pre"] > 0)
            grads[key + "hidden_weight"] = c["first"].T @ dpre
            grads[key + "hidden_bias"] = dpre.sum(axis=0)
            dfirst = dsum2 + dpre @ p[key + "hidden_weight"].T
            dsum1, grads[key + "norm1_gain"], grads[key + "norm1_bias"] = _layer_norm_backward(
                dfirst, c["norm1"], p[key + "norm1_gain"])
            dupdate = dsum1 if c["mask1"] is None else dsum1 * c["mask1"]
            grads[key + "out_weight"] = c["mixed"].T @ dupdate
            grads[key + "out_bias"] = dupdate.sum(axis=0)
            dmixed = (dupdate @ p[key + "out_weight"].T).reshape(n, heads, size).transpose(1, 0, 2)
            attention, projected = c["attention"], c["projected"]
            dattention = dmixed @ projected["value"].transpose(0, 2, 1)
            dvalue = attention.transpose(0, 2, 1) @ dmixed
            dlogit = attention * (dattention - (dattention * attention).sum(axis=-1, keepdims=True))
            grads[key + "overlap_scale"] = (dlogit * cache["overlap"][None]).sum(axis=(1, 2))
            dquery = dlogit @ projected["key"] / np.sqrt(size)
            dkey = dlogit.transpose(0, 2, 1) @ projected["query"] / np.sqrt(size)
            dinput = dsum1.copy()
            for name, value in (("query", dquery), ("key", dkey), ("value", dvalue)):
                flat = value.transpose(1, 0, 2).reshape(n, width)
                grads[key + name + "_weight"] = c["input"].T @ flat
                grads[key + name + "_bias"] = flat.sum(axis=0)
                dinput += flat @ p[key + name + "_weight"].T
            dhidden = dinput
        grads["input_weight"] = cache["tokens"].T @ dhidden
        grads["input_bias"] = dhidden.sum(axis=0)
        return grads

    @staticmethod
    def loss(logits, labels, weights):
        total = max(float(weights.sum()), 1.)
        value = float((weights * (np.logaddexp(0., logits) - labels * logits)).sum() / total)
        return value, weights * (1. / (1. + np.exp(-logits)) - labels) / total

    def groups(self, record):
        for value in np.unique(record.classes):
            indices = np.flatnonzero(record.classes == value)
            yield indices, token_features(record, indices), bbox_iou(record.boxes[indices], record.boxes[indices])

    def score(self, record):
        scores = np.zeros(len(record.ids), dtype=np.float64)
        for indices, tokens, overlap in self.groups(record):
            logits, _ = self.forward(tokens, overlap)
            scores[indices] = 1. / (1. + np.exp(-np.clip(logits, -60., 60.)))
        return scores

    def fit(self, records, epochs=8, learning_rate=1e-4, iou_threshold=.5, gradient_clip=5., log=None):
        rng = np.random.default_rng(self.config["seed"])
        first, second = {k: np.zeros_like(v) for k, v in self.params.items()}, {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        for epoch in range(epochs):
            losses = []
            for index in rng.permutation(len(records)):
                record = records[index]
                if not len(record.ids):
                    continue
                labels, weights = greedy_labels(record, iou_threshold)
                for indices, tokens, overlap in self.groups(record):
                    if weights[indices].sum() <= 0:
                        continue
                    logits, cache = self.forward(tokens, overlap, train=True, rng=rng)
                    value, dlogits = self.loss(logits, labels[indices], weights[indices])
                    grads = self.backward(cache, dlogits)
                    norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
                    factor = min(1., gradient_clip / max(norm, 1e-12))
                    step += 1
                    for name, gradient in grads.items():
                        gradient = gradient * factor
                        first[name] = .9 * first[name] + .1 * gradient
                        second[name] = .999 * second[name] + .001 * gradient ** 2
                        update = (first[name] / (1. - .9 ** step)) / (np.sqrt(second[name] / (1. - .999 ** step)) + 1e-8)
                        self.params[name] = self.params[name] - learning_rate * update
                    losses.append(value)
            mean = float(np.mean(losses)) if losses else None
            self.history.append({"epoch": epoch + 1, "mean_loss": mean, "steps": step})
            if log:
                log(f"[SEQ2SEQ-NMS] epoch {epoch + 1}/{epochs} mean_loss={mean} steps={step}")
        return self

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"schema": self.SCHEMA, "config": self.config, "history": self.history}
        with path.open("wb") as stream:
            np.savez_compressed(stream, meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
                                **{"param__" + k: v for k, v in self.params.items()})
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            meta = json.loads(str(values["meta_json"].item()))
            if meta.get("schema") != cls.SCHEMA:
                raise ValueError("Unexpected Seq2Seq-NMS model file")
            model = cls(**meta["config"])
            for name in model.params:
                stored = values["param__" + name]
                if stored.shape != model.params[name].shape:
                    raise ValueError(f"Seq2Seq-NMS parameter shape differs: {name}")
                model.params[name] = stored.astype(np.float64)
            model.history = meta.get("history", [])
        return model
