from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from .data import CandidateRecord, ROLES, atomic_json, save_record, sha256_file
from .detection_datasets import image_path, load_citypersons_annotations, load_crowdhuman_annotations

CONTRACT_SCHEMA = "dialdet-candidate-contract-v1"
COCO_CATEGORY_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                     27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51,
                     52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77,
                     78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90)
EXPANSIONS = ("multilabel", "argmax")
TOPK_SCOPES = ("pairs", "sources_then_pairs")
CANDIDATE_ORDER = "descending_native_score_then_source_candidate_id"
CANDIDATE_ID_DEFINITION = "source_index * detector_num_classes + class_index"


def read_image_list(path):
    values = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not values:
        raise ValueError(f"{path} lists no image IDs")
    if len(values) != len(set(values)):
        raise ValueError(f"{path} lists an image ID twice")
    return values


def _ranked(values, ids, count):
    order = np.lexsort((np.asarray(ids), -np.asarray(values, dtype=np.float64)))
    return order[:count]


def select_candidates(scores, boxes, features, score_floor=0., expansion="multilabel", max_candidates=500,
                      native_topk=None, topk_scope="pairs", allowed_classes=None, class_map=None,
                      min_size=1e-2):
    native = np.asarray(scores)
    if native.ndim != 2 or native.shape[1] < 1:
        raise ValueError("scores must have shape [sources, classes]")
    if native.dtype not in (np.float32, np.float64):
        native = native.astype(np.float64)
    sources, classes = native.shape
    values = native.reshape(-1).astype(np.float64)
    if not np.isfinite(values).all() or values.min(initial=0.) < 0 or values.max(initial=0.) > 1:
        raise ValueError("native scores must be finite probabilities")
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.shape == (sources, 4):
        pair_boxes = np.repeat(boxes, classes, axis=0)
    elif boxes.shape == (sources, classes, 4):
        pair_boxes = boxes.reshape(-1, 4)
    else:
        raise ValueError("boxes must have shape [sources, 4] or [sources, classes, 4]")
    if expansion not in EXPANSIONS:
        raise ValueError(f"expansion must be one of {EXPANSIONS}")
    if topk_scope not in TOPK_SCOPES:
        raise ValueError(f"topk_scope must be one of {TOPK_SCOPES}")
    if isinstance(max_candidates, bool) or not 1 <= int(max_candidates) <= 500:
        raise ValueError("max_candidates must be in [1,500]")
    if not 0 <= float(score_floor) <= 1:
        raise ValueError("score_floor must lie in [0,1]")
    pair_ids = np.arange(sources * classes, dtype=np.int64)
    keep = np.ones(pair_ids.size, dtype=bool)
    if expansion == "argmax":
        best = np.zeros(pair_ids.size, dtype=bool)
        best[np.arange(sources) * classes + native.argmax(axis=1)] = True
        keep &= best
    if native_topk is not None:
        count = int(native_topk)
        if count < 1:
            raise ValueError("native_topk must be positive")
        if topk_scope == "sources_then_pairs":
            leaders = _ranked(native.max(axis=1), np.arange(sources), count)
            pool = (leaders[:, None] * classes + np.arange(classes)[None, :]).reshape(-1)
        else:
            pool = pair_ids
        pool = pool[keep[pool]]
        chosen = np.zeros(pair_ids.size, dtype=bool)
        chosen[pool[_ranked(values[pool], pool, count)]] = True
        keep &= chosen
    keep &= native.reshape(-1) > native.dtype.type(score_floor)
    class_index = pair_ids % classes
    if allowed_classes is not None:
        keep &= np.isin(class_index, np.asarray(list(allowed_classes), dtype=np.int64))
    sizes = pair_boxes[:, 2:] - pair_boxes[:, :2]
    keep &= np.isfinite(pair_boxes).all(axis=1) & (sizes[:, 0] >= min_size) & (sizes[:, 1] >= min_size)
    eligible = pair_ids[keep]
    order = eligible[_ranked(values[eligible], eligible, int(max_candidates))]
    source_index = order // classes
    if callable(features):
        unique, inverse = np.unique(source_index, return_inverse=True)
        table = np.asarray(features(unique), dtype=np.float32) if unique.size else None
        chosen_features = table[inverse] if unique.size else None
    else:
        table = np.asarray(features, dtype=np.float32)
        if table.ndim != 2 or table.shape[0] != sources or table.shape[1] < 1:
            raise ValueError("features must have shape [sources, D]")
        chosen_features = table[source_index]
    detector_classes = class_index[order]
    mapped = detector_classes if class_map is None else np.asarray(class_map, dtype=np.int64)[detector_classes]
    return {"ids": order.astype(np.int64), "boxes": pair_boxes[order], "classes": mapped.astype(np.int64),
            "scores": values[order], "features": chosen_features, "sources": source_index.astype(np.int64),
            "detector_classes": detector_classes.astype(np.int64), "eligible": int(eligible.size)}


def cxcywh_to_xyxy(boxes):
    boxes = np.asarray(boxes, dtype=np.float64)
    half = boxes[..., 2:] / 2
    return np.concatenate([boxes[..., :2] - half, boxes[..., :2] + half], axis=-1)


def letterbox_geometry(height, width, imgsz=640, stride=32, pad=.5):
    height, width = int(height), int(width)
    if min(height, width) < 1:
        raise ValueError("image dimensions must be positive")
    scale = imgsz / max(height, width)
    if scale != 1:
        resized = (min(math.ceil(height * scale), imgsz), min(math.ceil(width * scale), imgsz))
    else:
        resized = (height, width)
    aspect = height / width
    relative = (aspect, 1.) if aspect < 1 else (1., 1. / aspect) if aspect > 1 else (1., 1.)
    shape = tuple(int(math.ceil(value * imgsz / stride + pad)) * stride for value in relative)
    if shape[0] < resized[0] or shape[1] < resized[1]:
        raise ValueError("letterbox shape is smaller than the resized image")
    dh, dw = (shape[0] - resized[0]) / 2, (shape[1] - resized[1]) / 2
    top, bottom = int(round(dh - .1)), int(round(dh + .1))
    left, right = int(round(dw - .1)), int(round(dw + .1))
    return {"original": (height, width), "resized": resized, "shape": shape, "scale": scale,
            "gain": resized[0] / height, "top": top, "bottom": bottom, "left": left, "right": right}


def letterbox_to_original(boxes, geometry):
    boxes = np.asarray(boxes, dtype=np.float64).copy()
    boxes[..., [0, 2]] -= geometry["left"]
    boxes[..., [1, 3]] -= geometry["top"]
    boxes /= geometry["gain"]
    height, width = geometry["original"]
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, width)
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, height)
    return boxes


def anchor_grid(shapes, strides, offset=.5):
    points, steps, levels = [], [], []
    for level, ((height, width), stride) in enumerate(zip(shapes, strides)):
        ys, xs = np.meshgrid(np.arange(height) + offset, np.arange(width) + offset, indexing="ij")
        points.append(np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1))
        steps.append(np.full(height * width, float(stride)))
        levels.append(np.full(height * width, level, dtype=np.int64))
    return np.concatenate(points), np.concatenate(steps), np.concatenate(levels)


def distances_to_xyxy(distances, anchors, strides):
    distances = np.asarray(distances, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)
    strides = np.asarray(strides, dtype=np.float64)[:, None]
    return np.concatenate([anchors - distances[:, :2], anchors + distances[:, 2:]], axis=1) * strides


def _axis_weights(coordinates, size):
    weights = np.zeros(size, dtype=np.float64)
    inside = (coordinates >= -1.) & (coordinates <= size)
    values = np.maximum(coordinates[inside], 0.)
    low = np.floor(values).astype(np.int64)
    top = low >= size - 1
    low[top] = size - 1
    values[top] = low[top]
    high = np.where(top, low, low + 1)
    fraction = values - low
    np.add.at(weights, low, 1. - fraction)
    np.add.at(weights, high, fraction)
    return weights


def roi_sample_mean(feature, boxes, spatial_scale, output_size=7, sampling_ratio=2, aligned=False):
    feature = np.asarray(feature, dtype=np.float64)
    if feature.ndim != 3:
        raise ValueError("feature maps have shape [channels, height, width]")
    channels, height, width = feature.shape
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    samples = int(output_size) * int(sampling_ratio)
    offset = .5 if aligned else 0.
    grid = (np.arange(samples) + .5) / samples
    result = np.zeros((len(boxes), channels), dtype=np.float64)
    for number, (x1, y1, x2, y2) in enumerate(boxes):
        sx, sy = x1 * spatial_scale - offset, y1 * spatial_scale - offset
        roi_w, roi_h = x2 * spatial_scale - offset - sx, y2 * spatial_scale - offset - sy
        if not aligned:
            roi_w, roi_h = max(roi_w, 1.), max(roi_h, 1.)
        wy = _axis_weights(sy + grid * roi_h, height)
        wx = _axis_weights(sx + grid * roi_w, width)
        rows, cols = np.flatnonzero(wy), np.flatnonzero(wx)
        if rows.size and cols.size:
            r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            result[number] = np.einsum("h,chw,w->c", wy[r0:r1], feature[:, r0:r1, c0:c1], wx[c0:c1])
    return result / samples ** 2


def ground_truth_arrays(ground_truth):
    annotations = sorted(ground_truth or [], key=lambda annotation: int(annotation["id"]))
    boxes, classes, ids, ignore = [], [], [], []
    for annotation in annotations:
        x, y, width, height = (float(value) for value in annotation["bbox"])
        if width <= 0 or height <= 0:
            raise ValueError(f"nonpositive annotation box for annotation {annotation['id']}")
        boxes.append([x, y, x + width, y + height])
        classes.append(int(annotation["category_id"]))
        ids.append(int(annotation["id"]))
        ignore.append(bool(annotation.get("iscrowd", False) or annotation.get("ignore", False)))
    return (np.asarray(boxes, dtype=np.float64).reshape(-1, 4), np.asarray(classes, dtype=np.int64),
            np.asarray(ids, dtype=np.int64), np.asarray(ignore, dtype=bool))


def dataset_items(dataset, image_root, annotations_file, image_ids=None, limit=None, dataset_split=None,
                  person_class_id=1, coordinate_origin=0, subset="all"):
    image_root, annotations_file = Path(image_root).resolve(), Path(annotations_file).resolve()
    items = []
    if dataset == "coco":
        document = json.loads(annotations_file.read_text())
        if not {"images", "annotations", "categories"} <= document.keys():
            raise ValueError("COCO-format image, annotation and category arrays are required")
        by_image = defaultdict(list)
        for annotation in document["annotations"]:
            by_image[int(annotation["image_id"])].append(annotation)
        for info in sorted(document["images"], key=lambda value: int(value["id"])):
            path = (image_root / info["file_name"]).resolve()
            if image_root not in path.parents:
                raise ValueError("image filename escapes the supplied image directory")
            items.append({"image_id": str(info["id"]), "path": path, "ground_truth": by_image[int(info["id"])],
                          "metadata": {}, "size": (int(info["height"]), int(info["width"])),
                          "record_path": f"records/{int(info['id']):012d}.npz", "entry": {}})
        description = {"dataset": "coco", "num_classes": 91, "quality_mode": "coco",
                       "protocol": "public_checkpoint_exports", "document": {}, "metadata": {}}
    elif dataset in ("crowdhuman", "citypersons"):
        if dataset == "crowdhuman":
            images, split = load_crowdhuman_annotations(annotations_file, dataset_split, person_class_id)
            document = {"dataset_split": split, "person_class_id": person_class_id,
                        "annotation_format": "crowdhuman_odgt"}
            metadata = {"dataset_split": split, "person_class_id": person_class_id,
                        "exported_category_ids": [person_class_id], "annotation_box_type": "fbox",
                        "gt_ignore_convention": "tag=mask or extra.ignore=1; head_attr.ignore is head-only"}
        else:
            images, split = load_citypersons_annotations(annotations_file, dataset_split, person_class_id,
                                                         coordinate_origin, subset)
            document = {"dataset_split": split, "person_class_id": person_class_id,
                        "coordinate_origin": int(coordinate_origin), "citypersons_subset": subset,
                        "annotation_format": "citypersons_mat"}
            metadata = {"dataset_split": split, "person_class_id": person_class_id,
                        "exported_category_ids": [person_class_id], "annotation_box_type": "aligned_full_body",
                        "coordinate_origin": int(coordinate_origin), "citypersons_subset": subset}
        for item in images:
            items.append({"image_id": item.image_id, "path": item.file_name, "ground_truth": item.ground_truth,
                          "metadata": item.metadata, "size": None, "record_path": None,
                          "entry": {"original_image_id": item.original_image_id}})
        description = {"dataset": dataset, "num_classes": 2, "quality_mode": "iou50",
                       "protocol": "frozen_detector_exports", "document": document, "metadata": metadata}
    else:
        raise ValueError("dataset must be coco, crowdhuman or citypersons")
    if image_ids is not None:
        wanted = [str(value) for value in image_ids]
        present = {item["image_id"] for item in items}
        missing = [value for value in wanted if value not in present]
        if missing:
            raise ValueError(f"{len(missing)} listed images are outside the annotation file, e.g. {missing[0]}")
        wanted = set(wanted)
        items = [item for item in items if item["image_id"] in wanted]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        items = items[:limit]
    if not items:
        raise ValueError("no images to export")
    for number, item in enumerate(items):
        if item["record_path"] is None:
            item["path"] = image_path(image_root, item["path"])
            item["record_path"] = f"records/{number:08d}.npz"
    description["annotations_file"] = str(annotations_file)
    description["image_root"] = str(image_root)
    return items, description


def read_rgb(path):
    from PIL import Image
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8)


def _box_tolerance(boxes):
    return 1e-2 + 1e-4 * np.abs(boxes).max(axis=-1)


def consistency(record, own, native_selected):
    boxes = np.asarray(own["boxes"], dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(own["scores"], dtype=np.float64).reshape(-1)
    classes = np.asarray(own["classes"], dtype=np.int64).reshape(-1)
    full = int(record.metadata.get("eligible_candidates", len(record.ids))) > len(record.ids)
    boundary = float(record.scores.min()) if full and len(record.ids) else -np.inf
    threshold = max(boundary, float(record.metadata.get("native_score_floor", 0.))) + 1e-6
    sizes = boxes[:, 2:] - boxes[:, :2]
    considered = (scores > threshold) & (sizes[:, 0] >= 1e-2) & (sizes[:, 1] >= 1e-2)
    boxes, scores, classes = boxes[considered], scores[considered], classes[considered]
    found = np.zeros(len(scores), dtype=bool)
    if len(scores) and len(record.ids):
        same_class = classes[:, None] == record.classes[None, :]
        box_close = (np.abs(boxes[:, None, :] - record.boxes[None, :, :]).max(axis=-1)
                     <= _box_tolerance(boxes)[:, None])
        score_close = np.abs(scores[:, None] - record.scores[None, :]) <= 1e-5 + 1e-4 * scores[:, None]
        found = (same_class & box_close & score_close).any(axis=1)
    native = np.asarray(native_selected, dtype=np.int64)
    native = native[record.scores[native] > threshold] if native.size else native
    reproduced = False
    if len(native) == len(scores):
        if not len(scores):
            reproduced = True
        else:
            own_order = np.lexsort((boxes[:, 0], classes, -scores))
            mine = np.lexsort((record.boxes[native, 0], record.classes[native], -record.scores[native]))
            reproduced = bool(np.array_equal(classes[own_order], record.classes[native][mine])
                              and np.all(np.abs(scores[own_order] - record.scores[native][mine])
                                         <= 1e-5 + 1e-4 * scores[own_order])
                              and np.all(np.abs(boxes[own_order] - record.boxes[native][mine]).max(axis=-1)
                                         <= _box_tolerance(boxes[own_order])))
    return {"own_detections": int(len(scores)), "own_detections_in_export": int(found.sum()),
            "native_detections": int(len(native)), "native_reproduces_own": reproduced,
            "score_boundary": None if not np.isfinite(boundary) else boundary}


def export_candidates(dataset, image_root, annotations_file, output_dir, detector, role="pool", image_ids=None,
                      limit=None, dataset_split=None, person_class_id=1, coordinate_origin=0, subset="all",
                      check=True):
    from .native import native_select
    if role not in ROLES:
        raise ValueError(f"role must be one of {sorted(ROLES)}")
    output_dir = Path(output_dir).resolve()
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"{manifest_path} already exists; choose a new export directory")
    items, description = dataset_items(dataset, image_root, annotations_file, image_ids, limit, dataset_split,
                                       person_class_id, coordinate_origin, subset)
    detector.prepare(dataset, person_class_id)
    contract = {"schema": CONTRACT_SCHEMA, **detector.contract}
    selection = detector.selection
    base = {**detector.provenance, **description["metadata"], "dataset": dataset, "role": role,
            "annotations_file": description["annotations_file"],
            "annotations_sha256": sha256_file(description["annotations_file"]),
            "image_root": description["image_root"], "exporter": contract["exporter"],
            "detector": contract["detector"], "detector_num_classes": int(detector.num_classes),
            "native_score_floor": float(selection["score_floor"]),
            "score_floor_relation": "strict greater-than", "max_candidates": int(selection["max_candidates"]),
            "query_class_expansion": selection["expansion"], "candidate_id_definition": CANDIDATE_ID_DEFINITION,
            "candidate_order": CANDIDATE_ORDER, "appearance_feature": contract["feature"],
            "final_detection_nms_applied": False, "native_decoder": contract["native_decoder"],
            "export_contract": contract}
    if "class_mapping" in contract:
        base["class_mapping"] = contract["class_mapping"]
    output_dir.mkdir(parents=True, exist_ok=True)
    entries, checks = [], []
    for item in items:
        rgb = read_rgb(item["path"])
        if item["size"] is not None and rgb.shape[:2] != item["size"]:
            raise ValueError(f"image dimensions disagree with annotations: {item['image_id']}")
        raw = detector(item["path"], rgb)
        chosen = select_candidates(raw["scores"], raw["boxes"], raw["features"], selection["score_floor"],
                                   selection["expansion"], selection["max_candidates"], selection.get("native_topk"),
                                   selection.get("topk_scope", "pairs"), selection.get("allowed_classes"),
                                   selection.get("class_map"))
        gt_boxes, gt_classes, gt_ids, gt_ignore = ground_truth_arrays(item["ground_truth"])
        features = chosen["features"]
        if features is None:
            features = np.zeros((0, int(detector.feature_dimension)), dtype=np.float32)
        metadata = {**base, **item["metadata"], "image_file": str(item["path"]),
                    "preprocessing": raw["preprocessing"], "eligible_candidates": chosen["eligible"]}
        record = CandidateRecord(image_id=item["image_id"], image_size=rgb.shape[:2], ids=chosen["ids"],
                                 boxes=chosen["boxes"], classes=chosen["classes"], scores=chosen["scores"],
                                 features=features, gt_boxes=gt_boxes, gt_classes=gt_classes, gt_ids=gt_ids,
                                 gt_ignore=gt_ignore, metadata=metadata)
        result = None
        if check and raw.get("own") is not None:
            budget = int(contract["native_decoder"].get("max_detections", max(len(record.ids), 1)))
            result = consistency(record, raw["own"], native_select(record, budget))
            if raw.get("own_strict", True) and result["own_detections_in_export"] != result["own_detections"]:
                raise ValueError(f"image {item['image_id']}: {result['own_detections'] - result['own_detections_in_export']}"
                                 " of the detector's own detections are outside the exported candidates")
            checks.append(result)
            record.metadata["consistency"] = result
        saved = save_record(record, output_dir / item["record_path"])
        entries.append({"image_id": item["image_id"], **item["entry"], "path": item["record_path"],
                        "role": role, "sha256": sha256_file(saved)})
        print(json.dumps({"stage": "frozen_export", "dataset": dataset, "detector": contract["detector"],
                          "image_id": item["image_id"], "candidates": int(len(record.ids)),
                          "native_reproduces_own": None if result is None else result["native_reproduces_own"]}),
              flush=True)
    summary = {"images": len(entries), "checked_images": len(checks),
               "own_detections": int(sum(value["own_detections"] for value in checks)),
               "own_detections_in_export": int(sum(value["own_detections_in_export"] for value in checks)),
               "images_where_native_reproduces_own": int(sum(value["native_reproduces_own"] for value in checks))}
    document = {"schema_version": 1, "dataset": dataset, "protocol": description["protocol"],
                "num_classes": description["num_classes"], "quality_mode": description["quality_mode"],
                "risk_eligible": False, "records": entries, "provenance": base,
                "annotations_file": description["annotations_file"], **description["document"],
                "export_contract": contract, "consistency": summary}
    atomic_json(manifest_path, document)
    atomic_json(output_dir / "EXPORT_CHECK.json", {"detector": contract["detector"], "dataset": dataset,
                                                   "contract": contract, **summary})
    return {"manifest": str(manifest_path), "manifest_path": str(manifest_path), "images": len(entries),
            "status": "FROZEN_EXPORT_COMPLETE", "dataset": dataset, "risk_eligible": False,
            "detector": contract["detector"], "consistency": summary}


def same_boxes(a, b):
    a, b = np.asarray(a, dtype=np.float64).reshape(-1, 4), np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if a.shape != b.shape:
        return False
    return bool(np.all(np.abs(a - b).max(axis=-1) <= _box_tolerance(a)))
