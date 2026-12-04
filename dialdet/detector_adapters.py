from __future__ import annotations

import hashlib
import importlib
import inspect
from pathlib import Path
import sys

import numpy as np

from .candidate_export import (COCO_CATEGORY_IDS, anchor_grid, cxcywh_to_xyxy, distances_to_xyxy,
                               letterbox_geometry, letterbox_to_original, roi_sample_mean)
from .data import sha256_file

TRANSFORM_OPS = ("Resize", "ConvertPILImage", "Normalize")
BOX_ONLY_OPS = ("ConvertBoxes", "SanitizeBoundingBoxes")


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def class_rule(dataset, num_classes, person_label=0, person_class_id=1):
    if dataset == "coco":
        if num_classes == 80:
            return None, list(COCO_CATEGORY_IDS), "detector class i -> COCO category id, the 80-entry COCO table"
        if num_classes == 91:
            return None, list(range(91)), "detector class index equals the COCO category id"
        raise ValueError(f"a COCO export takes an 80- or 91-class detector, not {num_classes} classes")
    if not 0 <= int(person_label) < num_classes:
        raise ValueError("person_label must index a detector class")
    table = list(range(num_classes))
    table[int(person_label)] = int(person_class_id)
    return [int(person_label)], table, f"detector class {person_label} -> person class {person_class_id}; other classes are dropped"


def _checked_file(path, label):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label}: {path}")
    return path


def _softmax(values, axis=-1):
    shifted = values - values.max(axis=axis, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=axis, keepdims=True)


def _sigmoid(values):
    return 1. / (1. + np.exp(-values))


class Adapter:
    framework = ""

    def prepare(self, dataset, person_class_id=1):
        allowed, table, mapping = class_rule(dataset, self.num_classes, self.person_label, person_class_id)
        self.allowed, self.table = allowed, np.asarray(table, dtype=np.int64)
        self.selection = {**self.rule(), "allowed_classes": allowed, "class_map": table}
        self.contract = {"exporter": self.exporter, "detector": self.name, "framework": self.framework,
                         **self.description(), "class_mapping": mapping,
                         "native_decoder": self.native(),
                         "candidates": {key: self.selection[key] for key in
                                        ("score_floor", "expansion", "max_candidates", "native_topk", "topk_scope")},
                         "checks": "every own detection of the detector above the exported score boundary is an exported "
                                   "candidate; the native decoder on the export is compared with the own detections"}
        return self

    def own(self, boxes, scores, detector_classes, mapped=False):
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        detector_classes = np.asarray(detector_classes, dtype=np.int64).reshape(-1)
        if mapped:
            return {"boxes": boxes, "scores": scores, "classes": detector_classes}
        keep = np.ones(len(scores), dtype=bool) if self.allowed is None else np.isin(detector_classes, self.allowed)
        return {"boxes": boxes[keep], "scores": scores[keep], "classes": self.table[detector_classes[keep]]}


class UltralyticsDetector(Adapter):
    framework = "ultralytics"

    def __init__(self, name, checkpoint, device="cpu", head="o2m", imgsz=640, score_floor=.001, iou=.7,
                 max_det=None, pad=.5, max_candidates=500, person_label=0):
        import torch
        import ultralytics
        from ultralytics import YOLO
        if head not in ("o2m", "o2o"):
            raise ValueError("head is o2m or o2o")
        checkpoint = _checked_file(checkpoint, "checkpoint")
        self.torch, self.name, self.device, self.kind = torch, name, device, head
        self.model = YOLO(str(checkpoint)).model.float().to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.head = self.model.model[-1]
        if head == "o2o" and not hasattr(self.head, "one2one_cv2"):
            raise ValueError(f"{checkpoint.name} has no one-to-one head")
        self.branches = ((self.head.one2one_cv2, self.head.one2one_cv3) if head == "o2o"
                         else (self.head.cv2, self.head.cv3))
        self.num_classes = int(self.head.nc)
        self.strides = [float(value) for value in self.head.stride.tolist()]
        self.imgsz, self.pad, self.iou, self.score_floor = int(imgsz), float(pad), float(iou), float(score_floor)
        self.max_det = int(max_det if max_det is not None else getattr(self.head, "max_det", 300))
        self.max_candidates, self.person_label = int(max_candidates), int(person_label)
        self.exporter = "ultralytics_one_to_many_pre_nms" if head == "o2m" else "ultralytics_one_to_one_pre_topk"
        self.feature_dimension = None
        self.maps = None
        self.head.register_forward_pre_hook(self._capture)
        self.provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
                           "framework_version": str(ultralytics.__version__), "torch_version": str(torch.__version__),
                           "detector_state_sha256": state_digest(self.model), "export_precision": "float32"}

    def _capture(self, module, args):
        self.maps = [value.detach() for value in args[0]]

    def rule(self):
        if self.kind == "o2m":
            return {"score_floor": self.score_floor, "expansion": "multilabel", "max_candidates": self.max_candidates,
                    "native_topk": None, "topk_scope": "pairs"}
        return {"score_floor": self.score_floor, "expansion": "multilabel", "max_candidates": self.max_candidates,
                "native_topk": self.max_det, "topk_scope": "sources_then_pairs"}

    def native(self):
        if self.kind == "o2m":
            return {"type": "nms", "iou": self.iou, "class_aware": True, "max_detections": self.max_det}
        return {"type": "topk", "max_detections": self.max_det}

    def description(self):
        return {"head": "one-to-many" if self.kind == "o2m" else "one-to-one",
                "preprocessing": {"rule": "long side resized to imgsz, padded to ceil(side*imgsz/stride+pad)*stride, "
                                          "image centred", "imgsz": self.imgsz, "stride": int(max(self.strides)),
                                  "pad": self.pad, "border_value": 114,
                                  "interpolation": "cv2 INTER_AREA when shrinking, INTER_LINEAR when enlarging",
                                  "channels": "RGB scaled to [0,1]", "precision": "float32"},
                "feature": "spatial mean of RoIAlign (7x7, sampling ratio 2) on the pyramid level of the anchor that "
                           "predicted the box, placed in that level's channel block of the concatenated levels"}

    def __call__(self, path, rgb):
        import cv2
        torch = self.torch
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        height, width = bgr.shape[:2]
        geometry = letterbox_geometry(height, width, self.imgsz, int(max(self.strides)), self.pad)
        if geometry["resized"] != (height, width):
            interpolation = cv2.INTER_LINEAR if geometry["scale"] > 1 else cv2.INTER_AREA
            bgr = cv2.resize(bgr, (geometry["resized"][1], geometry["resized"][0]), interpolation=interpolation)
        padded = cv2.copyMakeBorder(bgr, geometry["top"], geometry["bottom"], geometry["left"], geometry["right"],
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = torch.from_numpy(np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)))
        tensor = tensor.to(self.device).float().div(255.)[None]
        with torch.inference_mode():
            previous = getattr(self.head, "end2end", None)
            if previous is not None:
                self.head.end2end = self.kind == "o2o"
            try:
                output = self.model(tensor)
            finally:
                if previous is not None:
                    self.head.end2end = previous
            maps = self.maps
            box = torch.cat([self.branches[0][i](value).flatten(2) for i, value in enumerate(maps)], 2)
            logits = torch.cat([self.branches[1][i](value).flatten(2) for i, value in enumerate(maps)], 2)
            distances = self.head.dfl(box)[0].transpose(0, 1).float().cpu().numpy()
            scores = logits.sigmoid()[0].transpose(0, 1).float().cpu().numpy()
            arrays = [value[0].float().cpu().numpy() for value in maps]
            prediction = output[0] if isinstance(output, (tuple, list)) else output
            prediction = prediction.float()
            if self.kind == "o2m":
                from ultralytics.utils import ops
                kept = ops.non_max_suppression(prediction, conf_thres=self.score_floor, iou_thres=self.iou,
                                               multi_label=True, max_det=self.max_det)[0].float().cpu().numpy()
            else:
                kept = prediction[0].cpu().numpy()
            prediction = prediction[0].cpu().numpy()
        anchors, steps, levels = anchor_grid([array.shape[1:] for array in arrays], self.strides)
        boxes_input = distances_to_xyxy(distances, anchors, steps)
        if self.kind == "o2m":
            centre = (boxes_input[:, :2] + boxes_input[:, 2:]) / 2
            xywh = np.concatenate([centre, boxes_input[:, 2:] - boxes_input[:, :2]], axis=1)
            if prediction.shape != (4 + self.num_classes, len(scores)):
                raise ValueError("the head's own output does not cover one row per anchor")
            reference = prediction[:4].T
            gap = min(np.abs(reference - xywh).max(), np.abs(reference - boxes_input).max())
            if gap > 1e-2 + 1e-4 * np.abs(boxes_input).max() or np.abs(prediction[4:].T - scores).max() > 1e-4:
                raise ValueError("decoded anchors differ from the detector's own head output")
        offsets = np.cumsum([0] + [array.shape[0] for array in arrays])
        self.feature_dimension = int(offsets[-1])

        def features(sources):
            table = np.zeros((len(sources), offsets[-1]), dtype=np.float32)
            for level, array in enumerate(arrays):
                rows = np.flatnonzero(levels[sources] == level)
                if rows.size:
                    table[rows, offsets[level]:offsets[level + 1]] = roi_sample_mean(
                        array, boxes_input[sources[rows]], 1. / self.strides[level])
            return table

        own = self.own(letterbox_to_original(kept[:, :4], geometry), kept[:, 4], kept[:, 5].astype(np.int64))
        preprocessing = {"original_size": [height, width], "resized": list(geometry["resized"]),
                         "letterbox": list(geometry["shape"]), "top": geometry["top"], "left": geometry["left"],
                         "gain": geometry["gain"]}
        return {"scores": scores, "boxes": letterbox_to_original(boxes_input, geometry), "features": features,
                "own": own, "own_strict": self.kind == "o2o", "preprocessing": preprocessing}


class QueryFeatures:
    def __init__(self, torch, model, widths, module_name=None):
        self.torch, self.calls = torch, []
        modules = dict(model.named_modules())
        if module_name is not None:
            if module_name not in modules:
                raise ValueError(f"the model has no module {module_name}")
            chosen = [modules[module_name]]
        else:
            chosen = [module for module in modules.values()
                      if isinstance(module, torch.nn.Linear) and module.out_features in widths]
        if not chosen:
            raise ValueError("the model has no linear classification layer of the detector's class width")
        self.free = module_name is not None
        for module in chosen:
            module.register_forward_hook(self._record)

    def _record(self, module, inputs, output):
        self.calls.append((inputs[0].detach(), output.detach() if hasattr(output, "detach") else None))

    def reset(self):
        self.calls = []

    def match(self, logits):
        torch = self.torch
        target = logits.reshape(-1, logits.shape[-1]).float()
        for value, result in reversed(self.calls):
            flat = value.reshape(-1, value.shape[-1]).float()
            if self.free and flat.shape[0] == target.shape[0]:
                return flat.cpu().numpy()
            if result is None:
                continue
            out = result.reshape(-1, result.shape[-1]).float()
            if out.shape[1] != target.shape[1] or out.shape[0] < target.shape[0]:
                continue
            for start in sorted({0, out.shape[0] - target.shape[0]}):
                piece = out[start:start + target.shape[0]]
                if torch.allclose(piece, target, atol=1e-5, rtol=1e-4):
                    return flat[start:start + target.shape[0]].cpu().numpy()
        raise ValueError("no classification layer output equals the detector's final class logits")


class RTDETRDetector(Adapter):
    framework = "rtdetr"
    exporter = "rtdetr_family_final_queries"

    def __init__(self, name, codebase, config, checkpoint, device="cpu", max_candidates=500, person_label=0,
                 feature_module=None):
        import torch
        root = Path(codebase).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"codebase: {root}")
        config_path = Path(config) if Path(config).is_absolute() else root / config
        config_path = _checked_file(config_path, "config")
        checkpoint = _checked_file(checkpoint, "checkpoint")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        loader = None
        for module_name in ("engine.core", "src.core"):
            try:
                loader = importlib.import_module(module_name).YAMLConfig
                break
            except (ImportError, AttributeError):
                continue
        if loader is None:
            raise ImportError(f"{root} provides YAMLConfig in neither engine.core nor src.core")
        settings = loader(str(config_path))
        for value in settings.yaml_cfg.values():
            if isinstance(value, dict) and "pretrained" in value:
                value["pretrained"] = False
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "ema" in payload:
            state = payload["ema"]["module"]
        elif isinstance(payload, dict) and "model" in payload:
            state = payload["model"]
        else:
            state = payload
        model = settings.model
        model.load_state_dict(state)
        model = model.deploy() if hasattr(model, "deploy") else model
        self.torch, self.name, self.device = torch, name, device
        self.model = model.to(device).eval()
        self.postprocessor = settings.postprocessor.to(device).eval()
        self.num_classes = int(getattr(self.postprocessor, "num_classes", 80))
        self.num_top = int(getattr(self.postprocessor, "num_top_queries", 300))
        self.focal = bool(getattr(self.postprocessor, "use_focal_loss", True))
        self.remap = bool(getattr(self.postprocessor, "remap_mscoco_category", False))
        self.ops = [dict(op) for op in settings.yaml_cfg["val_dataloader"]["dataset"]["transforms"]["ops"]]
        for op in self.ops:
            if op.get("type") not in TRANSFORM_OPS + BOX_ONLY_OPS:
                raise ValueError(f"validation transform {op.get('type')} is outside {TRANSFORM_OPS + BOX_ONLY_OPS}")
        self.features = QueryFeatures(torch, self.model, {self.num_classes, self.num_classes + 1}, feature_module)
        self.max_candidates, self.person_label = int(max_candidates), int(person_label)
        self.feature_dimension = None
        self.provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
                           "config": str(config_path), "config_sha256": sha256_file(config_path),
                           "codebase": str(root), "torch_version": str(torch.__version__),
                           "detector_state_sha256": state_digest(self.model), "export_precision": "float32"}

    def rule(self):
        return {"score_floor": 0., "expansion": "multilabel" if self.focal else "argmax",
                "max_candidates": self.max_candidates, "native_topk": self.num_top, "topk_scope": "pairs"}

    def native(self):
        return {"type": "topk", "max_detections": self.num_top}

    def description(self):
        return {"head": "final decoder layer",
                "preprocessing": {"rule": "validation transforms of the configuration", "ops": self.ops,
                                  "precision": "float32"},
                "feature": "final decoder query embedding, the input of the classification layer that gives the "
                           "final logits"}

    def _tensor(self, path):
        from PIL import Image
        from torchvision.transforms.v2 import functional as F
        with Image.open(path) as opened:
            value = opened.convert("RGB")
        width, height = value.size
        for op in self.ops:
            if op["type"] == "Resize":
                value = F.resize(value, list(op["size"]))
            elif op["type"] == "ConvertPILImage":
                value = F.pil_to_tensor(value)
                if op.get("dtype", "float32") == "float32":
                    value = value.float()
                if op.get("scale", True):
                    value = value / 255.
            elif op["type"] == "Normalize":
                value = F.normalize(value, mean=list(op["mean"]), std=list(op["std"]))
        return value, width, height

    def __call__(self, path, rgb):
        torch = self.torch
        tensor, width, height = self._tensor(path)
        self.features.reset()
        with torch.inference_mode():
            outputs = self.model(tensor[None].to(self.device))
            own = self.postprocessor(outputs, torch.tensor([[width, height]], device=self.device))
            logits = outputs["pred_logits"][0]
            queries = self.features.match(logits)
            logits = logits.float().cpu().numpy().astype(np.float64)
            boxes = outputs["pred_boxes"][0].float().cpu().numpy()
            if isinstance(own, (list, tuple)) and own and isinstance(own[0], dict):
                own = own[0]
                labels, kept, values = own["labels"], own["boxes"], own["scores"]
            else:
                labels, kept, values = own[0][0], own[1][0], own[2][0]
            labels = labels.cpu().numpy().astype(np.int64)
            kept = kept.float().cpu().numpy()
            values = values.float().cpu().numpy()
        scores = _sigmoid(logits) if self.focal else _softmax(logits)[:, :-1]
        self.feature_dimension = int(queries.shape[1])
        xyxy = cxcywh_to_xyxy(boxes) * np.array([width, height, width, height], dtype=np.float64)
        mapped = self.remap and self.allowed is None
        return {"scores": scores.astype(np.float32), "boxes": xyxy, "features": queries,
                "own": self.own(kept, values, labels, mapped),
                "preprocessing": {"original_size": [height, width], "input_size": list(tensor.shape[-2:])}}


class MMDetDetector(Adapter):
    framework = "mmdet"
    KINDS = ("detr", "two_stage", "multi_instance")

    def __init__(self, name, config, checkpoint, device="cpu", kind="detr", codebase=None, max_candidates=500,
                 person_label=0, feature_module=None):
        import torch
        if kind not in self.KINDS:
            raise ValueError(f"kind is one of {self.KINDS}")
        root = None
        if codebase is not None:
            root = Path(codebase).resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"codebase: {root}")
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
        config_path = Path(config)
        if not config_path.is_absolute() and root is not None:
            config_path = root / config_path
        config_path = _checked_file(config_path, "config")
        checkpoint = _checked_file(checkpoint, "checkpoint")
        import mmdet
        from mmdet.apis import init_detector
        self.torch, self.name, self.device, self.kind = torch, name, device, kind
        self.model = init_detector(str(config_path), str(checkpoint), device=device)
        self.model.eval()
        test_cfg = self.model.cfg.model.get("test_cfg") or {}
        if kind == "detr":
            self.head = self.model.bbox_head
            self.max_det = int(test_cfg.get("max_per_img", 100))
            self.num_classes = int(self.head.num_classes)
            self.sigmoid = bool(getattr(self.head.loss_cls, "use_sigmoid", True))
            self.features = QueryFeatures(torch, self.model, {int(self.head.cls_out_channels)}, feature_module)
            self.exporter = "mmdet_detr_final_queries"
        else:
            self.head = self.model.roi_head.bbox_head
            rcnn = test_cfg.get("rcnn") or self.model.roi_head.test_cfg
            self.score_thr = float(rcnn["score_thr"])
            self.iou = float(rcnn["nms"]["iou_threshold"])
            self.max_det = int(rcnn["max_per_img"])
            self.num_classes = int(self.head.num_classes)
            self.instances = int(getattr(self.head, "num_instance", 1)) if kind == "multi_instance" else 1
            self.pooled = []
            self.model.roi_head.bbox_roi_extractor.register_forward_hook(
                lambda module, inputs, output: self.pooled.append(output.detach()))
            self.exporter = "mmdet_two_stage_pre_nms" if kind == "two_stage" else "mmdet_multi_instance_pre_set_nms"
        original = self.head.predict_by_feat
        signature = inspect.signature(original)

        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            self.bound = dict(bound.arguments)
            return original(*args, **kwargs)

        self.head.predict_by_feat = wrapped
        self.bound = None
        self.max_candidates, self.person_label = int(max_candidates), int(person_label)
        self.feature_dimension = None
        self.provenance = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
                           "config": str(config_path), "config_sha256": sha256_file(config_path),
                           "framework_version": str(mmdet.__version__), "torch_version": str(torch.__version__),
                           "detector_state_sha256": state_digest(self.model), "export_precision": "float32"}

    def rule(self):
        if self.kind == "detr":
            return {"score_floor": 0., "expansion": "multilabel" if self.sigmoid else "argmax",
                    "max_candidates": self.max_candidates, "native_topk": self.max_det, "topk_scope": "pairs"}
        return {"score_floor": self.score_thr, "expansion": "multilabel", "max_candidates": self.max_candidates,
                "native_topk": None, "topk_scope": "pairs"}

    def native(self):
        if self.kind == "detr":
            return {"type": "topk", "max_detections": self.max_det}
        if self.kind == "two_stage":
            return {"type": "nms", "iou": self.iou, "class_aware": True, "max_detections": self.max_det}
        return {"type": "set_nms", "iou": self.iou, "set_divisor": self.instances * self.num_classes,
                "max_detections": self.max_det}

    def description(self):
        if self.kind == "detr":
            return {"head": "final decoder layer", "preprocessing": {"rule": "test pipeline of the configuration",
                                                                    "precision": "float32"},
                    "feature": "final decoder query embedding, the input of the classification layer that gives the "
                               "final logits"}
        return {"head": "RoI head" if self.kind == "two_stage" else f"RoI head, {self.instances} instances per proposal",
                "preprocessing": {"rule": "test pipeline of the configuration", "precision": "float32"},
                "feature": "spatial mean of the RoI extractor output of the proposal; instances and classes of a "
                           "proposal share it",
                **({"set_id_definition": "candidate_id // (instances * detector_num_classes) is the proposal"}
                   if self.kind == "multi_instance" else {})}

    def __call__(self, path, rgb):
        from mmdet.apis import inference_detector
        torch = self.torch
        self.bound = None
        if self.kind == "detr":
            self.features.reset()
        else:
            self.pooled = []
        with torch.no_grad():
            sample = inference_detector(self.model, str(path))
            if self.bound is None:
                raise ValueError("the detector head did not reach predict_by_feat")
            values = list(self.bound.values())
            meta = self.bound["batch_img_metas"][0]
            rescale = bool(self.bound.get("rescale", True))
            instances = sample.pred_instances
            own_boxes = instances.bboxes.float().cpu().numpy()
            own_scores = instances.scores.float().cpu().numpy()
            own_labels = instances.labels.cpu().numpy().astype(np.int64)
            img_h, img_w = meta["img_shape"][:2]
            scale = np.tile(np.asarray(meta.get("scale_factor", (1., 1.)), dtype=np.float64)[:2], 2)
            if self.kind == "detr":
                logits = values[0][-1][0]
                queries = self.features.match(logits)
                logits = logits.float().cpu().numpy().astype(np.float64)
                boxes = cxcywh_to_xyxy(values[1][-1][0].float().cpu().numpy())
                boxes *= np.array([img_w, img_h, img_w, img_h], dtype=np.float64)
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img_w)
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img_h)
                scores = _sigmoid(logits) if self.sigmoid else _softmax(logits)[:, :-1]
                features = queries
            else:
                rois = self.bound["rois"][0]
                logits = self.bound["cls_scores"][0]
                deltas = self.bound["bbox_preds"][0]
                coder = self.head.bbox_coder
                width = int(getattr(coder, "encode_size", 4))
                if self.kind == "multi_instance":
                    logits = logits.reshape(-1, self.num_classes + 1)
                    probabilities = torch.softmax(logits.float(), dim=-1)[:, 1:]
                    decoded = coder.decode(rois[:, 1:].repeat_interleave(self.instances, dim=0),
                                           deltas.reshape(-1, width), max_shape=meta["img_shape"])
                    shape = (-1, 4)
                else:
                    probabilities = torch.softmax(logits.float(), dim=-1)[:, :self.num_classes]
                    copies = 1 if getattr(self.head, "reg_class_agnostic", False) else self.num_classes
                    decoded = coder.decode(rois[:, 1:].repeat_interleave(copies, dim=0),
                                           deltas.reshape(-1, width), max_shape=meta["img_shape"])
                    shape = (-1, 4) if copies == 1 else (-1, copies, 4)
                decoded = getattr(decoded, "tensor", decoded)
                boxes = decoded.float().cpu().numpy().astype(np.float64).reshape(shape)
                scores = probabilities.cpu().numpy()
                pooled = [value for value in self.pooled if value.shape[0] == rois.shape[0]]
                if not pooled:
                    raise ValueError("the RoI extractor output does not align with the proposals")
                features = pooled[-1].float().mean(dim=(-1, -2)).cpu().numpy()
                if self.kind == "multi_instance":
                    features = np.repeat(features, self.instances, axis=0)
        if rescale:
            boxes = boxes / (scale if boxes.ndim == 2 else scale[None, :])
        self.feature_dimension = int(features.shape[1])
        return {"scores": scores.astype(np.float32), "boxes": boxes, "features": features,
                "own": self.own(own_boxes, own_scores, own_labels),
                "preprocessing": {"original_size": list(meta.get("ori_shape", (0, 0))[:2]),
                                  "input_size": [int(img_h), int(img_w)],
                                  "scale_factor": [float(value) for value in scale[:2]]}}


def build_adapter(name, preset, checkpoint, device="cpu", config=None, codebase=None, feature_module=None,
                  overrides=None):
    overrides = {key: value for key, value in (overrides or {}).items() if value is not None}
    framework = preset["framework"]
    person_label = int(preset.get("person_label", 0))
    if framework == "ultralytics":
        return UltralyticsDetector(name, checkpoint, device, preset["head"], overrides.get("imgsz", preset["imgsz"]),
                                   overrides.get("score_floor", preset["score_floor"]),
                                   preset["native_decoder"].get("iou", .7),
                                   preset["native_decoder"].get("max_detections"), preset.get("pad", .5),
                                   overrides.get("max_candidates", 500), person_label)
    if framework == "rtdetr":
        if codebase is None:
            raise ValueError(f"{name} loads through its codebase; give --codebase")
        return RTDETRDetector(name, codebase, config or preset["config"], checkpoint, device,
                              overrides.get("max_candidates", 500), person_label, feature_module)
    if framework == "mmdet":
        if config is None:
            raise ValueError(f"{name} loads through an mmdetection configuration; give --config")
        return MMDetDetector(name, config, checkpoint, device, preset["kind"], codebase,
                             overrides.get("max_candidates", 500), person_label, feature_module)
    raise ValueError(f"framework {framework} is exported by export-coco, export-crowdhuman or export-citypersons")
