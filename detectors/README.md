# Detectors and frozen candidates

Every setting starts from a frozen candidate pool. [`configs/detectors.json`](../configs/detectors.json) holds one export preset per detector of the sixteen settings, and three commands work from it: `export-candidates` reads each detector through its own framework and writes the candidate contract, `train-detector` trains the CrowdHuman R50-FPN detectors on the role lists, and `native-report` measures each export's native decoder with the dataset evaluator next to the Native column of Table 1.

<p align="center"><img src="../docs/figures/fig23_detectors.png" width="100%" alt="Detector frameworks, the candidate contract, the per-image checks and the Arrhenius job"></p>

## The candidate contract

| Rule | Value (Appendix B.1, Table B2) |
|---|---|
| Candidate | $(id, b, c, s_{det}, f)$: source candidate ID, box, class, native score, frozen feature |
| Score floor | the detector's own, strict greater-than |
| Count | at most $N=500$, kept by native score, ties by candidate ID; no padding |
| Candidate ID | source index × detector classes + class index; class expansions of one source share its feature |
| Feature | RoIAlign on the detector's pyramid level for two-stage and YOLO models; the final decoder query for DETR-type models |
| Recorded in every record | query–class expansion, ignore masks, preprocessing, checkpoint and configuration SHA-256, native decoder, framework and torch versions |
| Checked on every image | every own detection of the detector above the exported score boundary is an exported candidate, and the export stops otherwise (for the Ultralytics one-to-many head the stopping check compares the decoded boxes and scores with the head's own output on every anchor); the native decoder applied to the exported candidates is compared with the own detections and the result is stored with the record |

The score boundary is the export's floor, or the lowest exported score when the 500-candidate cap binds. `EXPORT_CHECK.json` sums the checks over the images.

## The sixteen settings

| Setting | Preset | Framework | Candidates | Feature | Native decoder | Native | $r_N$ (%) |
|---|---|---|---|---|---|---:|---:|
| COCO YOLOv8n | `coco_yolov8n` | Ultralytics, one-to-many head | anchor–class pairs above .001 before NMS | RoIAlign mean on the anchor's level | NMS, IoU .7, 300 | 37.25 | 5.1 |
| COCO YOLOv12-L | `coco_yolov12l` | Ultralytics, one-to-many head | anchor–class pairs above .001 before NMS | RoIAlign mean on the anchor's level | NMS, IoU .7, 300 | 53.61 | 4.3 |
| COCO YOLO26s O2M | `coco_yolo26s_o2m` | Ultralytics, one-to-many head | anchor–class pairs above .001 before NMS | RoIAlign mean on the anchor's level | NMS, IoU .7, 300 | 48.42 | 4.6 |
| COCO Faster R-CNN | `coco_faster_rcnn` | torchvision or mmdetection 3.x | proposal–class pairs above the RoI head's floor before the final NMS | RoIAlign mean of the proposal | class-wise NMS of the RoI head | 40.05 | 6.0 |
| COCO Faster R-CNN, HP | `coco_faster_rcnn`, `--stratum high_pressure` | as above | as above | as above | as above | 33.05 | 11.8 |
| COCO D-FINE-L ◦ | `coco_dfine_l` | D-FINE codebase | the postprocessor's top query–class pairs | final decoder query | top-$K$ | 53.78 | 2.3 |
| COCO DEIM-L ◦ | `coco_deim_l` | DEIM codebase | the postprocessor's top query–class pairs | final decoder query | top-$K$ | 54.49 | 2.4 |
| COCO DEIMv2-S ◦ | `coco_deimv2_s` | DEIMv2 codebase | the postprocessor's top query–class pairs | final decoder query | top-$K$ | 50.71 | 2.5 |
| COCO DINO-R50 ◦ | `coco_dino_r50` | mmdetection 3.x | the head's top query–class pairs | final decoder query | top-$K$ | 50.62 | 2.6 |
| COCO YOLO26s O2O ◦ | `coco_yolo26s_o2o` | Ultralytics, one-to-one head | the head's own top 300 anchor–class pairs | RoIAlign mean on the anchor's level | top-$K$ | 47.66 | 1.9 |
| CrowdHuman R50-FPN (focal) | `crowdhuman_r50_fpn_focal` | torchvision, trained by `train-detector` | proposals above the RoI head's floor before the final NMS | RoIAlign mean of the proposal | NMS, IoU .5, 100 | 86.90 | 5.6 |
| CrowdHuman R50-FPN, 8k | `crowdhuman_r50_fpn_8k` | torchvision, trained by `train-detector` | as above | as above | NMS, IoU .5, 100 | 86.10 | 6.2 |
| CrowdHuman DINO-R50 ◦ | `crowdhuman_dino_r50` | mmdetection 3.x | the head's top query–class pairs | final decoder query | top-$K$ | 92.18 | 3.1 |
| CrowdHuman CrowdDet | `crowdhuman_crowddet` | mmdetection 3.x, multi-instance RoI head | every instance prediction of every proposal above the floor before Set-NMS | RoIAlign mean of the proposal | Set-NMS of the RoI head | 90.55 | 3.6 |
| CrowdHuman DDQ-DETR ◦ | `crowdhuman_ddq_detr` | mmdetection 3.x | the head's top query–class pairs after DDQ's internal query NMS | final decoder query | top-$K$ | 93.65 | 2.2 |
| CityPersons R50-FPN | `citypersons_r50_fpn` | torchvision or mmdetection 3.x | proposals above the RoI head's floor before the final NMS | RoIAlign mean of the proposal | class-wise NMS of the RoI head | 12.90 | 5.4 |

◦: one-to-one detector. Native and $r_N$ are the columns of Table 1 at $K=100$: Native is COCO AP on val2017, CrowdHuman AP$_{50}$ on the audit split (focal and 8k) or on CrowdHuman val, and CityPersons MR$^{-2}$; $r_N$ is the pooled native shortfall $(Q-C)/Q$. For the focal detector, Table F3 adds the candidates per audit image (mean 312, 99th percentile 500) and Sec. 1 the 2.85k attainable people its native decoder leaves unreported. COCO detectors with 80 classes map class $i$ to the $i$-th COCO category ID; pedestrian detectors keep their person class as class 1.

## How each framework is read

**torchvision** (`export-coco`, `export-crowdhuman`, `export-citypersons`, or `export-candidates` with a torchvision preset). The R50-FPN runs its own transform, backbone and RPN; the export takes the RoI head's softmax scores and class-specific boxes before the final class-wise NMS. Checkpoints written by `train-detector` carry their anchor and input-size configuration, which the export rebuilds.

**Ultralytics** (`--checkpoint` only). Images follow the validator: the long side is resized to 640 (area interpolation when shrinking, bilinear when enlarging), the image is centred in a rectangle of $\lceil s\cdot 640/32+0.5\rceil\cdot 32$ pixels per side with value 114, and channels are RGB in $[0,1]$. The pyramid maps entering the detection head feed both branches of the chosen head; distances pass through the head's own DFL. On the one-to-many head the decoded boxes and scores are compared with the head's own output on every anchor, and the own detections are Ultralytics' NMS at score .001, IoU .7, 300 detections. The one-to-one head keeps its top 300 anchors by best class score and then its top 300 anchor–class pairs, as its own post-processing does.

**D-FINE, DEIM, DEIMv2** (`--codebase` the source tree, `--checkpoint`, `--config` relative to the codebase; the preset names the configuration of each model). Weights come from `ema.module`, else `model`. Images pass through the validation transforms of the configuration. The export takes `pred_logits` and `pred_boxes` of the final decoder layer and keeps the postprocessor's `num_top_queries` query–class pairs; the own detections are the postprocessor's output. The query feature is the input of the classification layer whose output equals `pred_logits`; `--feature-module` names the layer explicitly.

**mmdetection 3.x** (`--config`, absolute or relative to `--codebase`, and `--checkpoint`). The detector runs through `inference_detector` with the test pipeline of its configuration, and the export reads the arguments of the head's `predict_by_feat`, which are the tensors its own post-processing receives:

| Head | Candidates | Native decoder |
|---|---|---|
| DETR heads (DINO, DDQ-DETR) | final-layer query–class pairs, top `max_per_img` | top-$K$ |
| RoI heads (Faster R-CNN) | proposal–class pairs above `rcnn.score_thr`, boxes from the head's box coder | class-wise NMS at `rcnn.nms.iou_threshold`, `rcnn.max_per_img` |
| Multi-instance RoI heads (CrowdDet) | every instance of every proposal above `rcnn.score_thr` | Set-NMS: candidates of one proposal, `candidate_id // (instances × classes)`, never suppress each other |

## CrowdHuman detectors

`train-detector` trains torchvision R50-FPN detectors with the values of [`configs/detector_training.json`](../configs/detector_training.json):

| Item | Value |
|---|---|
| Model | Faster R-CNN ResNet-50-FPN, frozen batch normalization, ImageNet ResNet-50 initialization, three trainable backbone stages |
| Anchors | torchvision's defaults: sizes 32, 64, 128, 256, 512; height/width ratios 0.5, 1, 2 |
| Input | shorter side 800, longer side at most 1333; horizontal flip with probability .5 |
| Optimization | SGD, momentum .9, weight decay $10^{-4}$, .02 per 16 images (batch 8: .01), 800 linear warm-up iterations from .001, 30 epochs, ×.1 at epochs 24 and 27, mixed precision |
| Targets | full-body boxes as class 1; `mask` boxes and `extra.ignore=1` are ignore regions: an anchor or proposal whose intersection over its own area with one exceeds .5 is neither positive nor negative |
| Order | images in a permutation drawn from seed 20261022 and the epoch; flips drawn from seed, epoch and image |

Architecture, anchors and input size are those of the model `export-crowdhuman` builds, so every checkpoint exports through it unchanged.

| Detector | Trains on | Exports |
|---|---|---|
| `deployed` | `crowdhuman_focal/detector/deployed_train` (15,000) | every val image (4,370) |
| `fold_0` … `fold_3` | `crowdhuman_focal/detector/fold_k_train` (11,250 each) | `crowdhuman_focal/detector/fold_k_out_of_fold` (3,750 each) |
| `8k` | `crowdhuman_8k/detector/train` (8,000) | `fit` and `dev` of `crowdhuman_8k` (train split) and its `audit` (val split) |

Each run writes `last.pt` after every epoch (`--resume` continues it), `detector.pt` with the weights and the detector configuration, and `TRAINING.json` with the image-list and annotation SHA-256, the configuration, the seed, the per-epoch losses and the checkpoint SHA-256. `apply-roles` then joins the exports into the role manifests of the focal and 8k protocols ([data roles](../data_roles/README.md)).

## Commands

```bash
python run_dialdet_arrhenius.py export-candidates --detector coco_yolov8n --checkpoint yolov8n.pt \
  --images coco/val2017 --annotations coco/annotations/instances_val2017.json --device cuda --output exports/coco_yolov8n

python run_dialdet_arrhenius.py export-candidates --detector coco_dfine_l --codebase /path/D-FINE \
  --checkpoint /path/weights.pth --images coco/val2017 --annotations coco/annotations/instances_val2017.json \
  --device cuda --output exports/coco_dfine_l

python run_dialdet_arrhenius.py export-candidates --detector crowdhuman_crowddet --codebase /path/mmdetection \
  --config /path/crowddet_config.py --checkpoint /path/weights.pth --images CrowdHuman/Images \
  --annotations CrowdHuman/annotation_val.odgt --device cuda --output exports/crowdhuman_crowddet

python run_dialdet_arrhenius.py train-detector --name fold_0 --annotations CrowdHuman/annotation_train.odgt \
  --images CrowdHuman/Images --image-list roles/crowdhuman_focal/detector/fold_0_train.txt \
  --device cuda --output detectors/fold_0

python run_dialdet_arrhenius.py export-candidates --detector crowdhuman_r50_fpn_focal \
  --checkpoint detectors/fold_0/detector.pt --images CrowdHuman/Images \
  --annotations CrowdHuman/annotation_train.odgt \
  --image-list roles/crowdhuman_focal/detector/fold_0_out_of_fold.txt --device cuda --output exports/fold_0

python run_dialdet_arrhenius.py native-report --manifest exports/coco_yolov8n/manifest.json \
  --detector coco_yolov8n --coco-annotations coco/annotations/instances_val2017.json --output native/coco_yolov8n
```

`--image-list` also works on `export-coco`, `export-crowdhuman` and `export-citypersons`; images keep the order of the annotation file. `native-report` writes the native predictions at every `--budgets` value, evaluates them with `evaluate` (COCO AP through pycocotools, CrowdHuman AP$_{50}$ and MR$^{-2}$ through the upstream evaluator, matching diagnostics on every dataset), and stores `NATIVE_REPORT.json` with the checks of the setting: the measured native metric against Table 1's Native, the pooled native shortfall against $r_N$, and for the focal detector the candidates per image (mean, 99th percentile) against Table F3 and the unreported attainable people against the 2.85k of Sec. 1. `--stratum high_pressure` measures the top fifth of the images by attainable $H$.

## On Arrhenius

[`dialdet_detectors_arrhenius.sh`](dialdet_detectors_arrhenius.sh) chains the six stages of the figure in one job: role lists, the six CrowdHuman detectors, their exports and role manifests, the public-checkpoint exports, the native reports and two archives. Resubmitting keeps finished detectors and exports and resumes an interrupted training.

```bash
sbatch detectors/dialdet_detectors_arrhenius.sh
STAGES="public native pack" CHECKPOINTS=/path/detector_checkpoints.json sbatch detectors/dialdet_detectors_arrhenius.sh
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_detectors_<jobid>.out
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_detectors_<jobid>.err
```

`CHECKPOINTS` maps presets to their files; `python` selects the interpreter of an environment that holds the detector's framework:

```json
{
  "coco_yolov8n": {"checkpoint": "/path/yolov8n.pt", "python": "/path/venv_ultralytics/bin/python"},
  "coco_dfine_l": {"checkpoint": "/path/weights.pth", "codebase": "/path/D-FINE", "python": "/path/venv_rtdetr/bin/python"},
  "coco_dino_r50": {"checkpoint": "/path/weights.pth", "codebase": "/path/mmdetection", "python": "/path/venv_mmdet/bin/python"},
  "coco_faster_rcnn": {"checkpoint": "/path/weights.pth", "config": "/path/faster_rcnn_config.py", "framework": "mmdet",
                       "python": "/path/venv_mmdet/bin/python"}
}
```

| Variable | Default |
|---|---|
| `STAGES` | `roles train crowdhuman public native pack` |
| `DETECTORS` | `deployed fold_0 fold_1 fold_2 fold_3 8k` |
| `CROWDHUMAN_IMAGES`, `CROWDHUMAN_TRAIN_ODGT`, `CROWDHUMAN_VAL_ODGT` | `data/CrowdHuman/Images`, `annotation_train.odgt`, `annotation_val.odgt` under the storage root |
| `CROWDHUMAN_EVALUATOR` | `code/CrowdDetection` under the storage root |
| `COCO_IMAGES`, `COCO_VAL_ANNOTATIONS` | `data/coco/val2017`, `data/coco/annotations/instances_val2017.json` |
| `CITYPERSONS_IMAGES`, `CITYPERSONS_VAL_MAT` | `data/CityPersons/leftImg8bit/val`, `data/CityPersons/annotations/anno_val.mat` |
| `CHECKPOINTS` | `code/detector_checkpoints.json` under the storage root |
| `ROLES_DIR` | `roles` inside the run directory |
| `BACKBONE_WEIGHTS` | torchvision's ImageNet ResNet-50 weights; a path selects a local state dictionary |
| `WORKERS`, `SEED`, `RUN_NAME` | `12`, `20261022`, `detectors` |

The table of measured and Table 1 values (Native, $r_N$) with the candidates per image lands in `outputs/dialdet_detectors/<RUN_NAME>/NATIVE_SUMMARY.md`. `<tag>_minimal.zip` holds every `TRAINING.json`, `EXPORT_CHECK.json`, manifest, `NATIVE_REPORT.json`, the role lists' `ROLES.json` and the logs; `<tag>_full.zip` adds the detector checkpoints and every candidate record.

[`tests/test_candidate_export.py`](../tests/test_candidate_export.py) checks the selection rules, the letterbox geometry, the RoIAlign means against a direct bilinear reference, the dataset order, the export with its per-image checks, the native decoders and the agreement of the presets with Table 1; [`tests/test_detector_training.py`](../tests/test_detector_training.py) checks the training configuration, schedule, targets and draws.
