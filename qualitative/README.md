# Compare4 qualitative export

This folder renders the four-decoder comparison of the paper's Fig. 2 for any set of COCO images: one 1×4 panel per image with **Native**, **local rule L**, **greedy G** and **DIAL-Det S** reports on identical frozen candidates, plus a metric card per image, per-image records, summaries and montage pages.

<p align="center"><img src="../docs/figures/fig19_qualitative_pipeline.png" width="100%" alt="Five-stage qualitative job: select, export, infer, render, pack"></p>

| File | Role |
|---|---|
| [`dialdet_compare4.py`](dialdet_compare4.py) | Python entry point with four subcommands: `select`, `paperfig4`, `render`, `pack` |
| [`dialdet_compare4_arrhenius.sh`](dialdet_compare4_arrhenius.sh) | Arrhenius (GH200) Slurm job: every stage chained in one script, logs in `<base>/logs`, two zip files in `<base>/outputs` |
| [`dialdet_compare4_alvis.sh`](dialdet_compare4_alvis.sh) | The same export in the Alvis (A100) job layout |

## What each stage does

1. **`select`** reads `instances_val2017.json`, counts non-crowd `person` annotations per image, keeps images with at least 8 that exist on disk, shuffles them with `random.seed(2024)` and writes the first 100 file names. The rule is identical to the inline selection of the Alvis job, so both jobs draw the same list.
2. **`paperfig4`** writes an annotation subset for the list, then runs the repository's own stages through `dialdet.cli`: `export-coco` (frozen Faster R-CNN candidates, role `audit`) and `infer` (evidence, certificates and the four decoders at every requested budget). It then renders each budget.
3. **`render`** reads a manifest and an `infer` output directory. For every image and decoder it computes the maximum class-consistent matching at IoU 0.5 and colours each reported box: **green** matched, **red** duplicate or false positive, **grey** inside an ignore region. Boxes are drawn on the original image with native coordinates, three pixels wide, with 10-pixel white gaps between panels and no text on the panels.
4. **`pack`** writes `<tag>_minimal.zip` (summaries, per-image records, top-k panels, montages, selection list) and `<tag>_full.zip` (the whole run, including the frozen export and the inference records).

The evidence checkpoint must not have been fitted or tuned on the selected images; `infer` refuses an `audit` population that overlaps the checkpoint's recorded training or development images.

## Run on Arrhenius

```bash
sbatch qualitative/dialdet_compare4_arrhenius.sh
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_compare4_coco100_<jobid>.out
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_compare4_coco100_<jobid>.err
```

The job reads the repository from `<base>/code/dialdet_reconstruction` and the Python environment from `<base>/code/venv_arrhenius_gh200`, the same layout as `run_dialdet_arrhenius.sh`. Settings are environment variables:

| Variable | Default |
|---|---|
| `EVIDENCE_CKPT` | `<base>/ckpt/dialdet_evidence_coco.pt` |
| `DETECTOR_WEIGHTS` | `<base>/ckpt/fasterrcnn_resnet50_fpn_coco.pth` |
| `COCO_ROOT` | `<base>/coco`, then `<base>/data/coco` |
| `SOLVER_JSON` | `configs/paper_defaults.json` |
| `LOCAL_THRESHOLD` | `0.5` (set the development-tuned value of `tune-local`) |
| `BUDGETS` | `100 10` |
| `N_IMAGES`, `MIN_PERSON`, `SEED`, `TOPK` | `100`, `8`, `2024`, `10` |

Example: `EVIDENCE_CKPT=/path/model.pt LOCAL_THRESHOLD=0.45 sbatch qualitative/dialdet_compare4_arrhenius.sh`.

## Run locally or on an existing inference run

```bash
python qualitative/dialdet_compare4.py select --coco_json /coco/annotations/instances_val2017.json \
  --img_dir /coco/val2017 --out_list run/coco100.txt
python qualitative/dialdet_compare4.py paperfig4 --img_dir /coco/val2017 \
  --coco_json /coco/annotations/instances_val2017.json --select_list run/coco100.txt \
  --weights /models/fasterrcnn_resnet50_fpn_coco.pth --checkpoint /models/evidence.pt \
  --config configs/paper_defaults.json --budgets 100 10 --device cuda --montage --out_dir run/COCO100
python qualitative/dialdet_compare4.py pack --run_dir run --out_dir outputs --tag compare4
```

`render` alone turns any completed `infer` directory into panels:

```bash
python qualitative/dialdet_compare4.py render --manifest /run/export/manifest.json \
  --predictions /run/infer --budget 100 --out_dir /run/compare4_K100 --montage
```

## Outputs

```
RUN_<jobid>_<time>/
├── coco100_person8_seed2024.txt
└── COCO100/
    ├── annotations_selected.json
    ├── EXPORT/   manifest.json, records/*.npz            (frozen candidates)
    ├── INFER/    predictions.jsonl, evidence/, certificates/, policies/
    ├── K100/     COMPARE4/<image>__compare4.png, <image>__metrics.png
    │             COMPARE4_TOP/NN_<image>__compare4.png, MONTAGE/MONTAGE_###.png
    │             per_image_stats_K100.jsonl, SUMMARY_K100.json
    ├── K10/      (same layout)
    └── RUN.json
```

Per decoder and image, `per_image_stats_K*.jsonl` records the reported count, **TP** (matched boxes), **DUP** (unmatched boxes that reach IoU 0.5 with an object already matched), **FP** (other unmatched boxes), boxes inside ignore regions, **FN** (unmatched non-ignored objects), the mean IoU of matched pairs and the terms of Eq. (1): $G$, $H$, $Q$, $C$ and the allocation shortfall $Q-C$. `TP + DUP + FP + ignored = |S|` and `TP + FN = G` hold for every row. `COMPARE4_TOP` ranks images by the TP gain of DIAL-Det over native, then by the reduction of FP + DUP; every image keeps its panel in `COMPARE4`.

[`tests/test_qualitative.py`](../tests/test_qualitative.py) checks selection, rendering, the count identities and both archives on synthetic records.
