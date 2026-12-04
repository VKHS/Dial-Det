from __future__ import annotations

import numpy as np

COCO_IOU_THRESHOLDS = np.round(np.linspace(.5, .95, 10), 2)
COCO_RECALL_POINTS = np.linspace(0., 1., 101)
FPPI_REFERENCES = np.array([.0100, .0178, .0316, .0562, .1000, .1778, .3162, .5623, 1.0000])
JI_SCORE_THRESHOLDS = np.round(np.arange(10) * .1, 1)
METRICS = {"coco": ("AP", "AP50"), "crowdhuman": ("AP50", "MR-2", "JI"), "citypersons": ("MR-2",)}
LOWER_IS_BETTER = {"MR-2"}


def overlaps(a, b, union=True, eps=0.):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lower = np.maximum(a[:, None, :2], b[None, :, :2])
    upper = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(upper - lower, 0, None).prod(axis=-1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    denominator = (area_a[:, None] + area_b[None, :] - inter if union
                   else np.repeat(area_a[:, None], len(b), 1)) + eps
    return np.divide(inter, denominator, out=np.zeros_like(inter), where=denominator > 0)


def _arrays(boxes, flags, scores=None):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    flags = np.asarray(flags).reshape(-1)
    if scores is None:
        return boxes, flags
    return boxes, flags, np.asarray(scores, dtype=np.float64).reshape(-1)


def coco_image(gt_boxes, gt_classes, gt_ignore, dt_boxes, dt_classes, dt_scores, max_detections=100):
    gt_boxes, gt_ignore = _arrays(gt_boxes, np.asarray(gt_ignore, dtype=bool))
    gt_classes = np.asarray(gt_classes, dtype=np.int64).reshape(-1)
    dt_boxes, dt_classes, dt_scores = _arrays(dt_boxes, np.asarray(dt_classes, dtype=np.int64), dt_scores)
    result = {}
    for category in np.union1d(gt_classes, dt_classes):
        gi = np.flatnonzero(gt_classes == category)
        gi = gi[np.argsort(gt_ignore[gi], kind="mergesort")]
        di = np.flatnonzero(dt_classes == category)
        di = di[np.argsort(-dt_scores[di], kind="mergesort")][:max_detections]
        ignore = gt_ignore[gi]
        iou = overlaps(dt_boxes[di], gt_boxes[gi], True)
        if ignore.any() and len(di):
            iou[:, ignore] = overlaps(dt_boxes[di], gt_boxes[gi][ignore], False)
        matched = np.zeros((len(COCO_IOU_THRESHOLDS), len(di)), dtype=bool)
        skipped = np.zeros_like(matched)
        for t, threshold in enumerate(COCO_IOU_THRESHOLDS):
            taken = np.zeros(len(gi), dtype=bool)
            for d in range(len(di)):
                best, chosen = min(threshold, 1 - 1e-10), -1
                for g in range(len(gi)):
                    if taken[g] and not ignore[g]:
                        continue
                    if chosen > -1 and not ignore[chosen] and ignore[g]:
                        break
                    if iou[d, g] < best:
                        continue
                    best, chosen = iou[d, g], g
                if chosen < 0:
                    continue
                skipped[t, d] = ignore[chosen]
                matched[t, d] = True
                taken[chosen] = True
        result[int(category)] = {"scores": dt_scores[di], "hit": matched & ~skipped,
                                 "miss": ~matched & ~skipped, "positives": int((~ignore).sum())}
    return result


class CocoCurve:
    def __init__(self, images):
        self.count = len(images)
        self.categories = {}
        for category in sorted({key for image in images for key in image}):
            scores, hits, misses, owners = [], [], [], []
            positives = np.zeros(self.count)
            for number, image in enumerate(images):
                if category in image:
                    entry = image[category]
                    scores.append(entry["scores"])
                    hits.append(entry["hit"])
                    misses.append(entry["miss"])
                    owners.append(np.full(len(entry["scores"]), number))
                    positives[number] = entry["positives"]
            score = np.concatenate(scores) if scores else np.zeros(0)
            order = np.argsort(-score, kind="mergesort")
            self.categories[category] = {
                "hit": np.concatenate(hits, axis=1)[:, order] if hits else np.zeros((10, 0), dtype=bool),
                "miss": np.concatenate(misses, axis=1)[:, order] if misses else np.zeros((10, 0), dtype=bool),
                "image": np.concatenate(owners)[order] if owners else np.zeros(0, dtype=np.int64),
                "positives": positives}

    def __call__(self, weights=None, thresholds=None):
        weights = np.ones(self.count) if weights is None else np.asarray(weights, dtype=np.float64)
        rows = slice(None) if thresholds is None else thresholds
        values = []
        for entry in self.categories.values():
            positives = float(entry["positives"] @ weights)
            if positives == 0:
                continue
            weight = weights[entry["image"]]
            keep = weight > 0
            weight = weight[keep]
            hit, miss = entry["hit"][rows][:, keep], entry["miss"][rows][:, keep]
            tp = np.cumsum(hit * weight, axis=1)
            fp = np.cumsum(miss * weight, axis=1)
            recall = tp / positives
            precision = tp / np.maximum(tp + fp, np.spacing(1))
            if precision.shape[1]:
                precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
            sampled = np.zeros((len(recall), len(COCO_RECALL_POINTS)))
            for t in range(len(recall)):
                index = np.searchsorted(recall[t], COCO_RECALL_POINTS, side="left")
                valid = index < precision.shape[1]
                sampled[t, valid] = precision[t, index[valid]]
            values.append(sampled.mean())
        return float(np.mean(values)) if values else 0.


def caltech_image(gt_boxes, gt_ignore, dt_boxes, dt_scores, threshold=.5):
    gt_boxes, gt_ignore = _arrays(gt_boxes, np.asarray(gt_ignore, dtype=bool))
    dt_boxes, _, dt_scores = _arrays(dt_boxes, np.zeros(len(np.asarray(dt_scores).reshape(-1))), dt_scores)
    order = np.argsort(-dt_scores, kind="mergesort")
    gt_order = np.argsort(gt_ignore, kind="mergesort")
    boxes, ignore = gt_boxes[gt_order], gt_ignore[gt_order]
    iou = overlaps(dt_boxes[order], boxes, True, 1e-6)
    ioa = overlaps(dt_boxes[order], boxes, False, 1e-6)
    taken = np.zeros(len(boxes), dtype=bool)
    state = np.zeros(len(order), dtype=np.int64)
    for d in range(len(order)):
        chosen, best = -1, threshold
        for g in range(len(boxes)):
            if taken[g]:
                continue
            if not ignore[g]:
                if iou[d, g] > best:
                    best, chosen = iou[d, g], g
            else:
                if chosen >= 0:
                    break
                if ioa[d, g] > threshold:
                    best, chosen = ioa[d, g], g
        if chosen < 0:
            continue
        if ignore[chosen]:
            state[d] = -1
        else:
            state[d] = 1
            taken[chosen] = True
    return {"scores": dt_scores[order], "state": state, "positives": int((~gt_ignore).sum())}


def citypersons_image(gt_boxes, gt_ignore, dt_boxes, dt_scores, min_height=50., expand=1.25, threshold=.5):
    gt_boxes, gt_ignore = _arrays(gt_boxes, np.asarray(gt_ignore, dtype=bool))
    dt_boxes, _, dt_scores = _arrays(dt_boxes, np.zeros(len(np.asarray(dt_scores).reshape(-1))), dt_scores)
    keep = dt_boxes[:, 3] - dt_boxes[:, 1] >= min_height / expand
    order = np.argsort(-dt_scores[keep], kind="mergesort")
    boxes = dt_boxes[keep][order]
    gt_order = np.argsort(gt_ignore, kind="mergesort")
    targets, ignore = gt_boxes[gt_order], gt_ignore[gt_order]
    iou = overlaps(boxes, targets, True)
    if ignore.any() and len(boxes):
        iou[:, ignore] = overlaps(boxes, targets[ignore], False)
    taken = np.zeros(len(targets), dtype=bool)
    state = np.zeros(len(boxes), dtype=np.int64)
    for d in range(len(boxes)):
        best, chosen, kind = min(threshold, 1 - 1e-10), -1, 0
        for g in range(len(targets)):
            if taken[g]:
                continue
            if kind != 0 and ignore[g]:
                break
            if iou[d, g] < best:
                continue
            best, chosen, kind = iou[d, g], g, (-1 if ignore[g] else 1)
        if chosen < 0:
            continue
        state[d] = kind
        if kind == 1:
            taken[chosen] = True
    return {"scores": dt_scores[keep][order], "state": state, "positives": int((~gt_ignore).sum())}


class PedestrianCurve:
    def __init__(self, images):
        self.count = len(images)
        scores = [image["scores"][image["state"] >= 0] for image in images]
        states = [image["state"][image["state"] >= 0] for image in images]
        owners = [np.full(len(value), number) for number, value in enumerate(scores)]
        score = np.concatenate(scores) if scores else np.zeros(0)
        order = np.argsort(-score, kind="mergesort")
        self.state = np.concatenate(states)[order] if states else np.zeros(0, dtype=np.int64)
        self.image = np.concatenate(owners)[order] if owners else np.zeros(0, dtype=np.int64)
        self.positives = np.asarray([image["positives"] for image in images], dtype=np.float64)

    def _curve(self, weights, expand=False):
        weights = np.ones(self.count) if weights is None else np.asarray(weights, dtype=np.float64)
        weight = weights[self.image]
        keep = weight > 0
        weight, state = weight[keep], self.state[keep]
        if expand and np.array_equal(weight, np.round(weight)):
            state, weight = np.repeat(state, weight.astype(np.int64)), np.ones(int(weight.sum()))
        tp = np.cumsum(np.where(state == 1, weight, 0.))
        fp = np.cumsum(np.where(state == 0, weight, 0.))
        return tp, fp, float(self.positives @ weights), float(weights.sum())

    def average_precision(self, weights=None):
        tp, fp, positives, _ = self._curve(weights, expand=True)
        if positives == 0 or not tp.size:
            return 0.
        recall = tp / positives
        precision = tp / np.maximum(tp + fp, np.spacing(1))
        return float(np.sum((recall[1:] - recall[:-1]) * (precision[1:] + precision[:-1]) / 2))

    def miss_rate(self, weights=None):
        tp, fp, positives, count = self._curve(weights)
        if positives == 0 or not tp.size:
            return 1.
        fppi, miss = fp / count, 1. - tp / positives
        points = []
        for reference in FPPI_REFERENCES:
            hits = np.flatnonzero(fppi >= reference)
            points.append(miss[hits[0]] if hits.size else miss[-1])
        return float(np.exp(np.log(np.maximum(points, 1e-12)).mean()))

    def citypersons_miss_rate(self, weights=None):
        tp, fp, positives, count = self._curve(weights)
        if positives == 0:
            return 1.
        recall = np.zeros(len(FPPI_REFERENCES))
        if tp.size:
            index = np.searchsorted(fp / count, FPPI_REFERENCES, side="right") - 1
            recall = (tp / positives)[index]
        miss = 1. - recall
        miss = miss[miss < 2]
        return float(np.exp(np.log(np.maximum(miss, 1e-12)).mean()))


def clip_boxes(boxes, height, width):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return boxes


def jaccard_image(gt_boxes, gt_ignore, dt_boxes, dt_scores, image_size, threshold=.5):
    from scipy.optimize import linear_sum_assignment
    height, width = image_size
    gt = clip_boxes(gt_boxes, height, width)
    gt_ignore = np.asarray(gt_ignore, dtype=bool).reshape(-1)
    dt = clip_boxes(dt_boxes, height, width)
    scores = np.asarray(dt_scores, dtype=np.float64).reshape(-1)
    targets, regions = gt[~gt_ignore], gt[gt_ignore]
    rows = []
    for cut in JI_SCORE_THRESHOLDS:
        boxes = dt[scores > cut]
        matched_dt, matched_gt = np.zeros(len(boxes), dtype=bool), np.zeros(len(targets), dtype=bool)
        if len(boxes) and len(targets):
            iou = overlaps(boxes, targets, True, 1e-6)
            weight = np.where(iou > threshold, iou, 0.)
            left, right = linear_sum_assignment(-weight)
            good = weight[left, right] > 0
            matched_dt[left[good]], matched_gt[right[good]] = True, True
        k = int(matched_dt.sum())
        ignored_dt = ignored_gt = 0
        if len(regions):
            ignored_dt = int((overlaps(boxes[~matched_dt], regions, False, 1e-6) > threshold).any(axis=1).sum())
            ignored_gt = int((overlaps(targets[~matched_gt], regions, False, 1e-6) > threshold).any(axis=1).sum())
        m, n = len(targets) - ignored_gt, len(boxes) - ignored_dt
        rows.append(k / (m + n - k + 1e-6))
    return np.asarray(rows)


class JaccardTable:
    def __init__(self, images):
        self.table = np.stack(images) if len(images) else np.zeros((0, len(JI_SCORE_THRESHOLDS)))

    def __call__(self, weights=None):
        weights = np.ones(len(self.table)) if weights is None else np.asarray(weights, dtype=np.float64)
        means = weights @ self.table / max(float(weights.sum()), 1e-12)
        return float(means.max())

    def threshold(self, weights=None):
        weights = np.ones(len(self.table)) if weights is None else np.asarray(weights, dtype=np.float64)
        return float(JI_SCORE_THRESHOLDS[int((weights @ self.table).argmax())])


def prediction_arrays(row, track="membership"):
    boxes = np.asarray(row["boxes"], dtype=np.float64).reshape(-1, 4)
    classes = np.asarray(row["classes"], dtype=np.int64).reshape(-1)
    own = row.get("own_scores")
    scores = np.asarray(own if track == "complete" and own is not None else row["native_scores"],
                        dtype=np.float64).reshape(-1)
    return boxes, classes, scores


def image_entry(dataset, metric, record, row, track="membership"):
    boxes, classes, scores = prediction_arrays(row, track)
    if dataset == "coco":
        return coco_image(record.gt_boxes, record.gt_classes, record.gt_ignore, boxes, classes, scores)
    if dataset == "citypersons":
        return citypersons_image(record.gt_boxes, record.gt_ignore, boxes, scores)
    if metric == "JI":
        return jaccard_image(record.gt_boxes, record.gt_ignore, boxes, scores, record.image_size)
    return caltech_image(record.gt_boxes, record.gt_ignore, boxes, scores)


def metric_function(dataset, metric, entries):
    if dataset == "coco":
        curve = CocoCurve(entries)
        if metric == "AP50":
            return lambda weights=None: 100. * curve(weights, [0])
        return lambda weights=None: 100. * curve(weights)
    if metric == "JI":
        table = JaccardTable(entries)
        return lambda weights=None: 100. * table(weights)
    curve = PedestrianCurve(entries)
    if dataset == "citypersons":
        return lambda weights=None: 100. * curve.citypersons_miss_rate(weights)
    if metric == "MR-2":
        return lambda weights=None: 100. * curve.miss_rate(weights)
    return lambda weights=None: 100. * curve.average_precision(weights)
