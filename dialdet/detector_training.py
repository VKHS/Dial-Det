from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .candidate_export import read_image_list
from .data import atomic_json, sha256_file
from .detection_datasets import image_path, load_crowdhuman_annotations

TRAINING_SCHEMA = "dialdet-detector-training-v1"
RECORD_SCHEMA = "dialdet-detector-training-record-v1"
DEFAULT_TRAINING = Path(__file__).resolve().parents[1] / "configs" / "detector_training.json"
REQUIRED = ("architecture", "initialization", "num_classes", "anchor_sizes", "anchor_aspect_ratios", "min_size",
            "max_size", "trainable_backbone_layers", "epochs", "lr_steps", "lr_gamma", "batch_size",
            "base_learning_rate", "base_batch_size", "momentum", "weight_decay", "warmup_iterations",
            "warmup_factor", "horizontal_flip", "ignore_iof", "amp", "log_every")


def load_training_config(path=None):
    path = Path(path or DEFAULT_TRAINING)
    document = json.loads(path.read_text())
    if document.get("schema") != TRAINING_SCHEMA:
        raise ValueError(f"{path} is not a {TRAINING_SCHEMA} configuration")
    missing = [key for key in REQUIRED if key not in document]
    if missing:
        raise ValueError(f"{path} lacks {missing}")
    if int(document["num_classes"]) != 2:
        raise ValueError("the CrowdHuman detector has background and person")
    if not document["anchor_sizes"] or not document["anchor_aspect_ratios"]:
        raise ValueError("anchor sizes and aspect ratios are required")
    if sorted(document["lr_steps"]) != list(document["lr_steps"]) or max(document["lr_steps"]) >= document["epochs"]:
        raise ValueError("lr_steps must increase and fall before the last epoch")
    if not 0 <= float(document["horizontal_flip"]) <= 1 or not 0 < float(document["ignore_iof"]) <= 1:
        raise ValueError("horizontal_flip lies in [0,1] and ignore_iof in (0,1]")
    for key in ("epochs", "batch_size", "base_batch_size", "warmup_iterations", "log_every", "min_size", "max_size"):
        if int(document[key]) < 1:
            raise ValueError(f"{key} must be positive")
    return document


def training_items(annotations_file, image_ids, dataset_split=None):
    images, split = load_crowdhuman_annotations(annotations_file, dataset_split, 1)
    present = {item.image_id for item in images}
    missing = [value for value in image_ids if value not in present]
    if missing:
        raise ValueError(f"{len(missing)} listed images are outside the annotation file, e.g. {missing[0]}")
    wanted = set(image_ids)
    return [item for item in images if item.image_id in wanted], split


def training_targets(ground_truth, width=None, flip=False):
    boxes, labels = [], []
    for annotation in sorted(ground_truth, key=lambda value: int(value["id"])):
        x, y, w, h = (float(value) for value in annotation["bbox"])
        box = [x, y, x + w, y + h]
        if flip:
            box = [width - box[2], box[1], width - box[0], box[3]]
        boxes.append(box)
        labels.append(-1 if annotation.get("ignore") else 1)
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(labels, dtype=np.int64)


def flip_draw(seed, epoch, index, probability):
    return bool(np.random.default_rng([int(seed), int(epoch), int(index)]).random() < probability)


def epoch_order(count, seed, epoch):
    return np.random.default_rng([int(seed), int(epoch), 7]).permutation(count)


def learning_rate(iteration, epoch, settings, batch_size):
    rate = float(settings["base_learning_rate"]) * batch_size / float(settings["base_batch_size"])
    rate *= float(settings["lr_gamma"]) ** sum(epoch >= step for step in settings["lr_steps"])
    if iteration < int(settings["warmup_iterations"]):
        alpha = iteration / float(settings["warmup_iterations"])
        rate *= float(settings["warmup_factor"]) * (1 - alpha) + alpha
    return rate


def detector_config(settings, population):
    return {"architecture": settings["architecture"], "num_classes": int(settings["num_classes"]),
            "anchor_sizes": [list(map(int, level)) for level in settings["anchor_sizes"]],
            "anchor_aspect_ratios": [float(value) for value in settings["anchor_aspect_ratios"]],
            "min_size": int(settings["min_size"]), "max_size": int(settings["max_size"]),
            "training_population": population}


def _iof(boxes, regions):
    import torch
    lower = torch.max(boxes[:, None, :2], regions[None, :, :2])
    upper = torch.min(boxes[:, None, 2:], regions[None, :, 2:])
    inter = (upper - lower).clamp(min=0).prod(dim=2)
    area = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(dim=1)
    return inter / area.clamp(min=1e-6)[:, None]


def install_ignore_handling(model, threshold):
    anchors_original = model.rpn.assign_targets_to_anchors
    proposals_original = model.roi_heads.assign_targets_to_proposals

    def assign_anchors(anchors, targets):
        people = [{"boxes": target["boxes"][target["labels"] > 0], "labels": target["labels"][target["labels"] > 0]}
                  for target in targets]
        labels, matched = anchors_original(anchors, people)
        for number, (points, target) in enumerate(zip(anchors, targets)):
            regions = target["boxes"][target["labels"] < 0]
            if regions.numel() and points.numel():
                labels[number][_iof(points, regions).amax(dim=1) > threshold] = -1.
        return labels, matched

    def assign_proposals(proposals, gt_boxes, gt_labels):
        matched, labels = proposals_original(proposals, gt_boxes, gt_labels)
        for number, (boxes, truth, classes) in enumerate(zip(proposals, gt_boxes, gt_labels)):
            regions = truth[classes < 0]
            if regions.numel() and boxes.numel():
                labels[number][_iof(boxes, regions).amax(dim=1) > threshold] = -1
        return matched, labels

    model.rpn.assign_targets_to_anchors = assign_anchors
    model.roi_heads.assign_targets_to_proposals = assign_proposals
    return model


def build_training_detector(settings, backbone_weights=None):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.ops import misc
    sizes = tuple(tuple(int(value) for value in level) for level in settings["anchor_sizes"])
    ratios = tuple(float(value) for value in settings["anchor_aspect_ratios"])
    backbone = resnet50(weights=None, norm_layer=misc.FrozenBatchNorm2d)
    if backbone_weights is None:
        state = ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=False)
    else:
        state = torch.load(str(backbone_weights), map_location="cpu", weights_only=True)
    backbone.load_state_dict(state)
    backbone = _resnet_fpn_extractor(backbone, int(settings["trainable_backbone_layers"]))
    return FasterRCNN(backbone, num_classes=int(settings["num_classes"]), min_size=int(settings["min_size"]),
                      max_size=int(settings["max_size"]),
                      rpn_anchor_generator=AnchorGenerator(sizes, (ratios,) * len(sizes)))


class CrowdHumanTraining:
    def __init__(self, items, paths, probability, seed):
        self.items, self.paths, self.probability, self.seed, self.epoch = items, paths, probability, seed, 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        import torch
        from PIL import Image
        with Image.open(self.paths[index]) as opened:
            array = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        flip = flip_draw(self.seed, self.epoch, index, self.probability)
        if flip:
            array = array[:, ::-1]
        boxes, labels = training_targets(self.items[index].ground_truth, array.shape[1], flip)
        image = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float().div(255.)
        return image, {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(labels)}


def _collate(batch):
    return [image for image, _ in batch], [target for _, target in batch]


def _save(path, value):
    import torch
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train_detector(annotations_file, image_root, image_list, output_dir, config=None, seed=20261022, device="cuda",
                   workers=8, resume=False, epochs=None, batch_size=None, backbone_weights=None, limit=None,
                   dataset_split=None, name=None):
    import torch
    import torchvision
    settings = load_training_config(config)
    config_path = Path(config or DEFAULT_TRAINING).resolve()
    image_list = Path(image_list).resolve()
    listed = read_image_list(image_list)
    items, split = training_items(annotations_file, listed, dataset_split)
    if limit is not None:
        items = items[:int(limit)]
    paths = [image_path(image_root, item.file_name) for item in items]
    epochs = int(epochs or settings["epochs"])
    batch = int(batch_size or settings["batch_size"])
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    final, last = output / "detector.pt", output / "last.pt"
    if final.exists():
        raise FileExistsError(f"{final} exists; this detector is trained")
    list_sha = sha256_file(image_list)
    ids_sha = hashlib.sha256("".join(f"{item.image_id}\n" for item in items).encode()).hexdigest()
    torch.manual_seed(seed)
    model = build_training_detector(settings, backbone_weights).to(device)
    install_ignore_handling(model, float(settings["ignore_iof"]))
    optimizer = torch.optim.SGD([value for value in model.parameters() if value.requires_grad],
                                lr=learning_rate(0, 0, settings, batch), momentum=float(settings["momentum"]),
                                weight_decay=float(settings["weight_decay"]))
    amp = bool(settings["amp"]) and str(device).startswith("cuda")
    scaler_class = getattr(getattr(torch, "amp", None), "GradScaler", None)
    scaler = scaler_class("cuda", enabled=amp) if scaler_class is not None else torch.cuda.amp.GradScaler(enabled=amp)
    start, iteration, history = 0, 0, []
    if last.exists():
        if not resume:
            raise FileExistsError(f"{last} exists; pass --resume to continue it")
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["image_ids_sha256"] != ids_sha or int(state["seed"]) != int(seed) or int(state["batch_size"]) != batch:
            raise ValueError("last.pt belongs to another image list, seed or batch size")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, iteration, history = int(state["epoch"]), int(state["iteration"]), list(state["history"])
    dataset = CrowdHumanTraining(items, paths, float(settings["horizontal_flip"]), seed)
    began = time.time()
    print(json.dumps({"stage": "detector_training", "name": name, "images": len(items), "epochs": epochs,
                      "batch_size": batch, "start_epoch": start, "device": str(device)}), flush=True)
    for epoch in range(start, epochs):
        dataset.epoch = epoch
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch, sampler=epoch_order(len(items), seed, epoch).tolist(),
                                             num_workers=int(workers), collate_fn=_collate,
                                             pin_memory=str(device).startswith("cuda"))
        model.train()
        sums, count, epoch_began = defaultdict(float), 0, time.time()
        for images, targets in loader:
            rate = learning_rate(iteration, epoch, settings, batch)
            for group in optimizer.param_groups:
                group["lr"] = rate
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            with torch.autocast(device_type="cuda" if amp else "cpu", dtype=torch.float16, enabled=amp):
                losses = model(images, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at iteration {iteration}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            for key, value in losses.items():
                sums[key] += float(value)
            sums["loss"] += float(loss)
            count += 1
            iteration += 1
            if iteration % int(settings["log_every"]) == 0:
                print(json.dumps({"stage": "detector_training", "name": name, "epoch": epoch + 1,
                                  "iteration": iteration, "learning_rate": rate,
                                  **{key: round(float(value), 5) for key, value in losses.items()}}), flush=True)
        history.append({"epoch": epoch + 1, "iterations": iteration, "learning_rate": rate,
                        "seconds": round(time.time() - epoch_began, 1),
                        **{key: value / max(count, 1) for key, value in sums.items()}})
        _save(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "epoch": epoch + 1, "iteration": iteration, "history": history, "seed": int(seed),
                     "batch_size": batch, "image_ids_sha256": ids_sha})
        print(json.dumps({"stage": "detector_training_epoch", "name": name, **history[-1]}), flush=True)
    population = f"{len(items)} images of {image_list.name}, image-ID SHA-256 {ids_sha}"
    _save(final, {"model": model.state_dict(), "detector_config": detector_config(settings, population)})
    record = {"schema": RECORD_SCHEMA, "name": name, "annotations_file": str(Path(annotations_file).resolve()),
              "annotations_sha256": sha256_file(annotations_file), "dataset_split": split,
              "image_list": str(image_list), "image_list_sha256": list_sha, "images": len(items),
              "image_ids_sha256": ids_sha, "configuration": settings, "configuration_file": str(config_path),
              "configuration_sha256": sha256_file(config_path), "seed": int(seed), "epochs": epochs,
              "batch_size": batch, "learning_rate_at_batch": learning_rate(10 ** 9, 0, settings, batch),
              "device": str(device), "history": history, "checkpoint": str(final),
              "checkpoint_sha256": sha256_file(final), "torch_version": str(torch.__version__),
              "torchvision_version": str(torchvision.__version__), "seconds": round(time.time() - began, 1),
              "backbone_weights": str(backbone_weights) if backbone_weights else "torchvision ResNet50_Weights.IMAGENET1K_V1"}
    atomic_json(output / "TRAINING.json", record)
    return {"status": "DETECTOR_TRAINED", "checkpoint": str(final), "images": len(items), "epochs": epochs,
            "checkpoint_sha256": record["checkpoint_sha256"]}
