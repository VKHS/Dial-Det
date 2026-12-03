#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dialdet.data import bbox_iou, load_manifest
from dialdet.metrics import audit_record, maximum_matching

METHODS = ("nms", "local", "greedy", "dialdet")
LABELS = {"nms": "Native (NMS)", "local": "Local rule L", "greedy": "Greedy G", "dialdet": "DIAL-Det S"}
GREEN = (0, 255, 0)
RED = (255, 0, 0)
GREY = (170, 170, 170)
GAP = 10
LINE = 3


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def select_images(coco_json, image_dir, count=100, min_person=8, seed=2024):
    with open(coco_json, "r") as handle:
        coco = json.load(handle)
    person_ids = [c["id"] for c in coco.get("categories", []) if c.get("name") == "person"]
    person_id = person_ids[0] if person_ids else 1
    persons = {}
    for annotation in coco.get("annotations", []):
        if annotation.get("category_id") == person_id and annotation.get("iscrowd", 0) == 0:
            image_id = annotation.get("image_id")
            persons[image_id] = persons.get(image_id, 0) + 1
    candidates = []
    for image in coco.get("images", []):
        image_id = image.get("id")
        if persons.get(image_id, 0) >= min_person:
            name = image.get("file_name")
            if name and os.path.isfile(os.path.join(image_dir, name)):
                candidates.append(name)
    random.seed(seed)
    random.shuffle(candidates)
    return candidates[:count], len(candidates)


def write_subset(coco_json, names, out_json):
    with open(coco_json, "r") as handle:
        coco = json.load(handle)
    wanted = set(names)
    images = [image for image in coco["images"] if image.get("file_name") in wanted]
    ids = {image["id"] for image in images}
    subset = {key: value for key, value in coco.items() if key not in ("images", "annotations")}
    subset["images"] = images
    subset["annotations"] = [a for a in coco["annotations"] if a.get("image_id") in ids]
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as handle:
        json.dump(subset, handle)
    return len(images), len(subset["annotations"])


def read_list(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def load_predictions(path, budget):
    path = Path(path)
    if path.is_dir():
        path = path / "predictions.jsonl"
    selections = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if int(row["K"]) == int(budget):
                selections[(str(row["image_id"]), row["method"])] = [int(i) for i in row["selected_indices"]]
    if not selections:
        raise ValueError(f"No predictions with K={budget} in {path}")
    return selections


def classify(record, selected, iou_threshold):
    selected = [int(i) for i in selected]
    matching = maximum_matching(record, selected, iou_threshold) if selected else {}
    valid = np.flatnonzero(~record.gt_ignore)
    ignored = np.flatnonzero(record.gt_ignore)
    matched_objects = set(matching.values())
    status, ious = {}, []
    for index in selected:
        if index in matching:
            status[index] = "tp"
            ious.append(float(bbox_iou(record.boxes[index], record.gt_boxes[matching[index]])[0, 0]))
            continue
        same_class = record.gt_classes == record.classes[index]
        overlaps = bbox_iou(record.boxes[index], record.gt_boxes)[0] if len(record.gt_boxes) else np.zeros(0)
        hits = [int(g) for g in valid if same_class[g] and overlaps[g] >= iou_threshold]
        if any(g in matched_objects for g in hits):
            status[index] = "dup"
        elif any(same_class[g] and overlaps[g] >= iou_threshold for g in ignored):
            status[index] = "ign"
        else:
            status[index] = "fp"
    counts = {name: sum(1 for value in status.values() if value == name) for name in ("tp", "dup", "fp", "ign")}
    counts["fn"] = int(len(valid) - counts["tp"])
    counts["mean_iou"] = float(np.mean(ious)) if ious else None
    counts["reported"] = len(selected)
    return status, counts


def load_image(record):
    height, width = record.image_size
    path = record.metadata.get("image_file")
    if path and Path(path).is_file():
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height))
        return image
    return Image.new("RGB", (width, height), (236, 238, 240))


def draw_panel(image, record, status):
    panel = image.copy()
    draw = ImageDraw.Draw(panel)
    order = sorted(status, key=lambda i: {"fp": 0, "dup": 0, "ign": 1, "tp": 2}[status[i]])
    for index in order:
        colour = {"tp": GREEN, "ign": GREY}.get(status[index], RED)
        x0, y0, x1, y1 = [float(v) for v in record.boxes[index]]
        draw.rectangle([round(x0), round(y0), round(x1), round(y1)], outline=colour, width=LINE)
    return panel


def compose(panels):
    width = sum(panel.width for panel in panels) + GAP * (len(panels) - 1)
    height = max(panel.height for panel in panels)
    strip = Image.new("RGB", (width, height), (255, 255, 255))
    x = 0
    for panel in panels:
        strip.paste(panel, (x, 0))
        x += panel.width + GAP
    return strip


def font(size):
    for name in ("DejaVuSans.ttf", "Inter-Regular.ttf", "FiraSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def metrics_card(name, budget, iou_threshold, rows):
    columns = ("decoder", "|S|", "TP", "DUP", "FP", "FN", "mean IoU", "Q-C")
    widths = (250, 80, 80, 80, 80, 80, 130, 80)
    scale, line = font(22), 40
    width = sum(widths) + 40
    height = line * (len(rows) + 3)
    card = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(card)
    draw.text((20, 12), f"{name}   K = {budget}   matching IoU {iou_threshold:g}", fill=(25, 25, 25), font=scale)
    y = 12 + line
    x = 20
    for column, column_width in zip(columns, widths):
        draw.text((x, y), column, fill=(95, 99, 104), font=scale)
        x += column_width
    draw.line([(20, y + line - 6), (width - 20, y + line - 6)], fill=(194, 194, 194), width=2)
    for row in rows:
        y += line
        values = (row["label"], row["reported"], row["tp"], row["dup"], row["fp"], row["fn"],
                  "-" if row["mean_iou"] is None else f"{row['mean_iou']:.3f}", row["allocation_shortfall"])
        x = 20
        for value, column_width in zip(values, widths):
            draw.text((x, y), str(value), fill=(25, 25, 25), font=scale)
            x += column_width
    return card


def rank_key(rows_by_method, name):
    first, last = rows_by_method["nms"], rows_by_method["dialdet"]
    return (-(last["tp"] - first["tp"]), -((first["fp"] + first["dup"]) - (last["fp"] + last["dup"])), name)


def montage(strips, out_dir, per_page, max_dim, extension):
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    for start in range(0, len(strips), per_page):
        chunk = strips[start:start + per_page]
        scaled = []
        for name, path in chunk:
            with Image.open(path) as opened:
                strip = opened.convert("RGB")
            panel_height = strip.height
            factor = min(1.0, max_dim / max(panel_height, (strip.width - 3 * GAP) / 4))
            if factor < 1.0:
                strip = strip.resize((max(1, round(strip.width * factor)), max(1, round(strip.height * factor))))
            label = Image.new("RGB", (strip.width, 34), (255, 255, 255))
            ImageDraw.Draw(label).text((6, 6), name, fill=(25, 25, 25), font=font(20))
            scaled.append((label, strip))
        width = max(strip.width for _, strip in scaled)
        height = sum(label.height + strip.height + 12 for label, strip in scaled)
        page = Image.new("RGB", (width, height), (255, 255, 255))
        y = 0
        for label, strip in scaled:
            page.paste(label, (0, y))
            y += label.height
            page.paste(strip, (0, y))
            y += strip.height + 12
        path = out_dir / f"MONTAGE_{start // per_page + 1:03d}.{extension}"
        page.save(path)
        pages.append(str(path))
    return pages


def render(manifest, predictions, budget, out_dir, iou_threshold=.5, topk=10, role=None, make_montage=True,
           per_page=25, max_dim=320, extension="png"):
    out_dir = Path(out_dir)
    panels_dir, top_dir = out_dir / "COMPARE4", out_dir / "COMPARE4_TOP"
    panels_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)
    selections = load_predictions(predictions, budget)
    records = load_manifest(manifest, role)
    stats_path = out_dir / f"per_image_stats_K{budget}.jsonl"
    totals = {method: {"tp": 0, "dup": 0, "fp": 0, "ign": 0, "fn": 0, "reported": 0, "Q": 0,
                       "allocation_shortfall": 0, "iou_sum": 0.0} for method in METHODS}
    ranking, strips = [], {}
    with stats_path.open("w") as stream:
        for record in records:
            name = Path(record.metadata.get("image_file", record.image_id)).stem
            missing = [m for m in METHODS if (record.image_id, m) not in selections]
            if missing:
                raise ValueError(f"Image {record.image_id} lacks predictions for {missing} at K={budget}")
            image = load_image(record)
            panels, rows = [], {}
            for method in METHODS:
                selected = selections[(record.image_id, method)]
                status, counts = classify(record, selected, iou_threshold)
                audit = audit_record(record, selected, int(budget), method=method, iou_threshold=iou_threshold)
                row = {"image": name, "image_id": record.image_id, "K": int(budget), "method": method,
                       "label": LABELS[method], **counts, "G": audit["G"], "H": audit["H"], "Q": audit["Q"],
                       "C": audit["C"], "allocation_shortfall": audit["allocation_shortfall"],
                       "candidate_absence": audit["candidate_absence"], "capacity_loss": audit["capacity_loss"],
                       "selected_indices": [int(i) for i in selected]}
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                rows[method] = row
                total = totals[method]
                for key in ("tp", "dup", "fp", "ign", "fn", "reported", "Q", "allocation_shortfall"):
                    total[key] += row[key]
                if row["mean_iou"] is not None:
                    total["iou_sum"] += row["mean_iou"] * row["tp"]
                panels.append(draw_panel(image, record, status))
            strip_path = panels_dir / f"{name}__compare4.{extension}"
            compose(panels).save(strip_path)
            metrics_card(name, budget, iou_threshold, [rows[m] for m in METHODS]).save(
                panels_dir / f"{name}__metrics.{extension}")
            strips[name] = strip_path
            ranking.append((rank_key(rows, name), name, rows))
    ranking.sort(key=lambda item: item[0])
    chosen = ranking[:max(0, int(topk))]
    for position, (_, name, _) in enumerate(chosen, start=1):
        for suffix in ("compare4", "metrics"):
            source = panels_dir / f"{name}__{suffix}.{extension}"
            target = top_dir / f"{position:02d}_{name}__{suffix}.{extension}"
            target.write_bytes(source.read_bytes())
    pages = []
    if make_montage and ranking:
        pages = montage([(name, strips[name]) for _, name, _ in ranking], out_dir / "MONTAGE", per_page, max_dim,
                        extension)
    summary = {"created_utc": utc_now(), "K": int(budget), "matching_iou": iou_threshold, "images": len(records),
               "methods": {m: LABELS[m] for m in METHODS},
               "colours": {"green": "matched in the maximum class-consistent matching",
                           "red": "unmatched: duplicate of a matched object or false positive",
                           "grey": "unmatched box inside an ignore region"},
               "ranking": "decreasing TP(DIAL-Det) - TP(native), then decreasing reduction of FP + DUP, then name",
               "top": [name for _, name, _ in chosen], "montage_pages": pages,
               "totals": {}}
    for method, total in totals.items():
        summary["totals"][method] = {
            "label": LABELS[method], "reported": total["reported"], "tp": total["tp"], "dup": total["dup"],
            "fp": total["fp"], "ignored_region": total["ign"], "fn": total["fn"],
            "mean_iou": total["iou_sum"] / total["tp"] if total["tp"] else None,
            "pooled_shortfall": total["allocation_shortfall"] / total["Q"] if total["Q"] else 0.0}
    write_json(out_dir / f"SUMMARY_K{budget}.json", summary)
    return summary


def run_cli(arguments):
    from dialdet.cli import main as dialdet_main
    print("[dialdet]", " ".join(str(a) for a in arguments), flush=True)
    dialdet_main([str(a) for a in arguments])


def paperfig4(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = read_list(args.select_list)
    subset_json = out_dir / "annotations_selected.json"
    images, annotations = write_subset(args.coco_json, names, subset_json)
    print(f"[SELECT] images={images} annotations={annotations}", flush=True)
    export_dir = out_dir / "EXPORT"
    manifest = export_dir / "manifest.json"
    if not manifest.is_file():
        export = ["export-coco", "--output", export_dir, "--images", args.img_dir, "--annotations", subset_json,
                  "--device", args.device, "--role", "audit", "--num-classes", args.num_classes, "--dataset", "coco"]
        export += ["--weights", args.weights] if args.weights else ["--download-weights"]
        if args.score_floor is not None:
            export += ["--score-floor", args.score_floor]
        run_cli(export)
    infer_dir = out_dir / "INFER"
    if not (infer_dir / "predictions.jsonl").is_file():
        infer = ["infer", "--output", infer_dir, "--manifest", manifest, "--checkpoint", args.checkpoint,
                 "--budgets", *args.budgets, "--role", "audit", "--device", args.device, "--dataset", "coco",
                 "--fallback-threshold", args.local_threshold]
        if args.config:
            infer += ["--config", args.config]
        run_cli(infer)
    summaries = {}
    for budget in args.budgets:
        summaries[str(budget)] = render(manifest, infer_dir, budget, out_dir / f"K{budget}", args.iou, args.topk,
                                        "audit", args.montage, args.montage_max_per_page, args.montage_max_dim,
                                        args.fig_ext)
    write_json(out_dir / "RUN.json", {"created_utc": utc_now(), "select_list": str(Path(args.select_list).resolve()),
                                      "coco_json": str(Path(args.coco_json).resolve()),
                                      "img_dir": str(Path(args.img_dir).resolve()),
                                      "checkpoint": str(Path(args.checkpoint).resolve()),
                                      "budgets": [int(b) for b in args.budgets], "matching_iou": args.iou,
                                      "local_threshold": args.local_threshold, "config": args.config,
                                      "summaries": {k: v["totals"] for k, v in summaries.items()}})
    return summaries


def pack(run_dir, out_dir, tag):
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    minimal_path, full_path = out_dir / f"{tag}_minimal.zip", out_dir / f"{tag}_full.zip"
    minimal_parts = ("SUMMARY_", "per_image_stats_", "RUN.json", "COMPARE4_TOP", "MONTAGE", ".txt", "JOB_")
    with zipfile.ZipFile(minimal_path, "w", zipfile.ZIP_DEFLATED) as minimal, \
            zipfile.ZipFile(full_path, "w", zipfile.ZIP_DEFLATED) as full:
        for path in sorted(run_dir.rglob("*")):
            if not path.is_file() or path in (minimal_path, full_path):
                continue
            relative = path.relative_to(run_dir)
            full.write(path, relative)
            text = str(relative)
            if any(part in text for part in minimal_parts) and "EXPORT" not in relative.parts \
                    and "INFER" not in relative.parts:
                minimal.write(path, relative)
    return str(minimal_path), str(full_path)


def parser():
    root = argparse.ArgumentParser(description="DIAL-Det compare4 qualitative export")
    commands = root.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select")
    select.add_argument("--coco_json", required=True)
    select.add_argument("--img_dir", required=True)
    select.add_argument("--out_list", required=True)
    select.add_argument("--n", type=int, default=100)
    select.add_argument("--min_person", type=int, default=8)
    select.add_argument("--seed", type=int, default=2024)
    draw = commands.add_parser("render")
    draw.add_argument("--manifest", required=True)
    draw.add_argument("--predictions", required=True)
    draw.add_argument("--budget", type=int, default=100)
    draw.add_argument("--out_dir", required=True)
    draw.add_argument("--role", default=None)
    figure = commands.add_parser("paperfig4")
    figure.add_argument("--img_dir", required=True)
    figure.add_argument("--coco_json", required=True)
    figure.add_argument("--select_list", required=True)
    figure.add_argument("--weights", default=None)
    figure.add_argument("--checkpoint", required=True)
    figure.add_argument("--config", default=None)
    figure.add_argument("--budgets", type=int, nargs="+", default=[100])
    figure.add_argument("--local_threshold", type=float, default=.5)
    figure.add_argument("--num_classes", type=int, default=91)
    figure.add_argument("--score_floor", type=float, default=None)
    figure.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    figure.add_argument("--out_dir", required=True)
    for command in (draw, figure):
        command.add_argument("--iou", type=float, default=.5)
        command.add_argument("--topk", type=int, default=10)
        command.add_argument("--montage", action="store_true")
        command.add_argument("--montage_max_per_page", type=int, default=25)
        command.add_argument("--montage_max_dim", type=int, default=320)
        command.add_argument("--fig_ext", choices=("png", "jpg"), default="png")
    archive = commands.add_parser("pack")
    archive.add_argument("--run_dir", required=True)
    archive.add_argument("--out_dir", required=True)
    archive.add_argument("--tag", required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "select":
        names, available = select_images(args.coco_json, args.img_dir, args.n, args.min_person, args.seed)
        Path(args.out_list).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_list).write_text("".join(name + "\n" for name in names))
        print(f"[COCO{args.n}] candidates={available} selected={len(names)} list={args.out_list}", flush=True)
    elif args.command == "render":
        summary = render(args.manifest, args.predictions, args.budget, args.out_dir, args.iou, args.topk, args.role,
                         args.montage, args.montage_max_per_page, args.montage_max_dim, args.fig_ext)
        print(json.dumps(summary["totals"], indent=2), flush=True)
    elif args.command == "paperfig4":
        summaries = paperfig4(args)
        print(json.dumps({k: v["totals"] for k, v in summaries.items()}, indent=2), flush=True)
    elif args.command == "pack":
        minimal, full = pack(args.run_dir, args.out_dir, args.tag)
        print(f"[ZIP] {minimal}\n[ZIP] {full}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
