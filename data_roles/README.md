# Data roles

For every setting, each image has exactly one role per encoder fit, and the role fixes what the image may serve: detector training, encoder fitting, epoch selection, temperature calibration, local-rule and decoder tuning, $(\rho,\lambda)$ selection, risk bounds or final metrics. [`configs/data_roles.json`](../configs/data_roles.json) states every rule, seed and count; `make-roles` turns the official annotation files into the exact image-ID list of each role; `apply-roles` builds the run manifests from those lists; `verify-roles` checks that a finished run used them.

<p align="center"><img src="../docs/figures/fig22_data_roles.png" width="100%" alt="Uses against populations in the three protocols, with the split of every dataset"></p>

## Uses and populations

| Use | Population | Rule |
|---|---|---|
| Detector training | detector lists | focal: the deployed R50-FPN on all 15,000 training images, four fold detectors on 11,250 each; 8k: one detector on the 8,000 replicate images; public checkpoints arrive trained |
| Encoder fitting | fit | evidence encoder, 30 epochs per seed, five seeds |
| Epoch selection | dev | the saved encoder is the epoch with the lowest development evidence loss |
| Temperature calibration | dev | positive identity-logit temperature fitted on development pairs |
| Local-rule tuning | dev | 24 thresholds .300–.875, development AP at $K=100$; the tuned rule is also the numerical fallback |
| Decoder tuning | dev | 24 configurations per comparison decoder (Table E2), development AP at $K=100$ |
| $(\rho,\lambda)$ selection | dev and calibration | focal setting: the development-AP maximizer among the 24 configurations whose calibration bounds meet both targets; every other setting keeps the deployed constants |
| Risk bounds | calibration | focal setting: empirical-Bernstein bounds of Eq. (9), $J=48$, $\alpha=.05$ |
| Final metrics | audit | every reported number; for cross-fitted settings the union of the two audit halves |

## The three protocols

All permutations use NumPy's `default_rng` with the protocol seed, 20261022, and the stream labels below, so every list follows from the annotation file and the specification alone. Lists keep the exporter's image order: COCO by integer image id, CrowdHuman by `ID`, CityPersons by `citypersons:<split>:<city>:<name>`.

### CrowdHuman focal R50-FPN — `crowdhuman_focal`

| Population | Images | Annotation file | Candidates from | Serves |
|---|---:|---|---|---|
| `detector/deployed_train` | 15,000 | `annotation_train.odgt` | – | training the deployed detector |
| `detector/fold_k_train`, $k=0..3$ | 11,250 each | `annotation_train.odgt` | – | training fold detector $k$ |
| `detector/fold_k_out_of_fold` | 3,750 each | `annotation_train.odgt` | – | images whose candidates fold detector $k$ exports |
| `fit` | 13,000 | `annotation_train.odgt` | the fold detector that never saw the image | encoder fitting |
| `dev` | 2,000 | `annotation_train.odgt` | the fold detector that never saw the image | epoch selection, temperature, local-rule and decoder tuning, development AP of $(\rho,\lambda)$ |
| `calibration` | 2,000 | `annotation_val.odgt` | deployed detector | risk bounds and the feasibility of $(\rho,\lambda)$ |
| `audit` | 2,370 | `annotation_val.odgt` | deployed detector | every reported CrowdHuman number |
| `high_pressure/calibration`, `high_pressure/audit` | 400, 474 | `annotation_val.odgt` | deployed detector | the monitored HP stratum |

Folds: the 15,000 training IDs permuted with stream (seed, 0), cut into four folds of 3,750. Development: per fold $k$, the first 500 of the fold permuted with stream (seed, 1, $k$). Fit: the remaining 13,000. Calibration and audit: the 4,370 val IDs permuted with stream (seed, 2), the first 2,000 calibrating. HP: the top $\lceil n/5\rceil$ images of each population by $H$, the maximum class-consistent matching of the deployed detector's full candidate pool at IoU .5, ties by image ID.

### CrowdHuman 8k replicate — `crowdhuman_8k`

| Population | Images | Candidates from | Serves |
|---|---:|---|---|
| `detector/train` = `fit` | 8,000 | the 8k detector, which trained on them | training the 8k detector and the encoder |
| `dev` | 2,000 | the 8k detector, which never saw them | as in the focal setting |
| `audit` | 2,370 | the 8k detector | final metrics |

The 8,000 images are the first 8,000 of the focal fit list permuted with stream (seed, 3); development and audit are the focal lists. The 8k setting keeps the deployed constants and carries no risk bound.

### Public checkpoints — `coco_val2017_crossfit`, `crowdhuman_val_crossfit`, `citypersons_val_crossfit`

| Evaluation split | Images | Per fold $f$: `fold_f/audit` | `fold_f/train` | `fold_f/dev` |
|---|---:|---:|---:|---:|
| COCO val2017 (`instances_val2017.json`) | 5,000 | 2,500 | 2,000 | 500 |
| CrowdHuman val (`annotation_val.odgt`) | 4,370 | 2,185 | 1,748 | 437 |
| CityPersons val (`anno_val.mat`) | 500 | 250 | 200 | 50 |

The evaluation IDs are permuted with the seed and cut into two halves. Fold $f$ audits half $f$; inside the opposite half the first round(20%) form `dev` and the rest `train`. The encoder of fold $f$ trains on `fold_f/train`; its epoch, temperature, local rule and decoders are chosen on `fold_f/dev`; metrics are computed once on the union of both audit halves, so every image is audited once per encoder seed. All detectors of one dataset share these lists. COCO-HP is the top 1,000 images of the union by $H$ of the Faster R-CNN R50-FPN pool. These settings keep the deployed constants and carry no risk bound. `make-crossfit` produces the same assignment from a candidate manifest; both call one split function.

## The sixteen settings

| Setting | Detector weights | Protocol | Final metric |
|---|---|---|---|
| COCO YOLOv8n, YOLOv12-L, YOLO26s O2M | public COCO checkpoints | `coco_val2017_crossfit` | AP, pycocotools COCOeval with the global cap $K$ |
| COCO Faster R-CNN | public torchvision checkpoint | `coco_val2017_crossfit` | AP |
| COCO Faster R-CNN, HP | public torchvision checkpoint | `coco_val2017_crossfit`, stratum `high_pressure/evaluation` | AP on the HP images of the union |
| COCO D-FINE-L ◦, DEIM-L ◦, DEIMv2-S ◦, DINO-R50 ◦, YOLO26s O2O ◦ | public COCO checkpoints | `coco_val2017_crossfit` | AP |
| CrowdHuman R50-FPN (focal) | trained here: deployed on 15,000, fold detectors on 11,250 | `crowdhuman_focal` | AP50, MR⁻², JI on the audit list |
| CrowdHuman R50-FPN, 8k | trained here on the 8,000 replicate images | `crowdhuman_8k` | AP50 on the audit list |
| CrowdHuman DINO-R50 ◦, CrowdDet, DDQ-DETR ◦ | public CrowdHuman checkpoints | `crowdhuman_val_crossfit` | AP50 |
| CityPersons R50-FPN | public CityPersons checkpoint | `citypersons_val_crossfit` | MR⁻², reasonable subset |

◦: one-to-one detector. The annotation file of every role is the official file of its split, restricted to the role's image IDs; the evaluators restrict themselves to those IDs.

## Files

| File | Contents |
|---|---|
| [`configs/data_roles.json`](../configs/data_roles.json) | uses, annotation sources, the five protocols with seeds, counts and rules, the sixteen settings |
| `<protocol>/<role>.txt` | one image ID per line, exporter order, UTF-8, newline-terminated |
| `<protocol>/ROLES.json` | per list its count and SHA-256; per annotation file its name, SHA-256 and image count; the rules; the manifest-role mapping; the disjointness and partition checks |
| `DATA_ROLES.json`, `DATA_ROLES.md` | ledger of every protocol built, with the hash of the specification and the table of settings |
| `fold_0.json`, `fold_1.json` or `manifest.json` | manifests written by `apply-roles`, each with the SHA-256 of the lists it used |
| `ROLES_CHECK.json` | `verify-roles` result: expected and observed counts, missing and unexpected IDs, pass or fail per check |

## Commands

```bash
python run_dialdet_arrhenius.py make-roles --output roles --annotations \
  coco_val2017=instances_val2017.json crowdhuman_train=annotation_train.odgt \
  crowdhuman_val=annotation_val.odgt citypersons_val=anno_val.mat \
  --hp-pools coco_val2017_crossfit=frcnn_val2017/manifest.json crowdhuman_focal=deployed_val/manifest.json

python run_dialdet_arrhenius.py apply-roles --roles roles/coco_val2017_crossfit/ROLES.json \
  --manifests frcnn_val2017/manifest.json --output manifests/coco_frcnn
python run_dialdet_arrhenius.py apply-roles --roles roles/crowdhuman_focal/ROLES.json \
  --manifests out_of_fold_train/manifest.json deployed_val/manifest.json --output manifests/crowdhuman_focal

python run_dialdet_arrhenius.py verify-roles --roles roles/coco_val2017_crossfit/ROLES.json --part fold_0 \
  --training run/fold_0/training --tuning run/fold_0/tuning/DECODER_TUNING.json \
  --evaluation run/fold_0/evaluation --output checks/fold_0
```

`--part` is `fold_0`, `fold_1` or `union` for cross-fitted sets and `manifest` for the focal and 8k sets. `apply-roles` refuses a pool that lacks a listed image; `verify-roles` writes its report and exits with an error when a population differs from its list.

## On Arrhenius

[`dialdet_data_roles_arrhenius.sh`](dialdet_data_roles_arrhenius.sh) runs every stage in one job: annotation files, role lists and HP strata, role manifests for the pools given, checks of the runs given, and two archives.

```bash
sbatch data_roles/dialdet_data_roles_arrhenius.sh
HP_POOLS="coco_val2017_crossfit=/path/frcnn_val2017/manifest.json" \
APPLY="coco_val2017_crossfit=/path/frcnn_val2017/manifest.json" \
VERIFY_RUNS="coco_val2017_crossfit:fold_0:/path/seed_1/fold_0 coco_val2017_crossfit:fold_1:/path/seed_1/fold_1" \
  sbatch data_roles/dialdet_data_roles_arrhenius.sh
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_data_roles_<jobid>.out
tail -f /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/dialdet_data_roles_<jobid>.err
```

| Variable | Default |
|---|---|
| `COCO_VAL_ANNOTATIONS` | `data/coco/annotations/instances_val2017.json` under the storage root |
| `CROWDHUMAN_TRAIN_ODGT`, `CROWDHUMAN_VAL_ODGT` | `data/CrowdHuman/annotation_train.odgt`, `annotation_val.odgt` |
| `CITYPERSONS_VAL_MAT` | `data/CityPersons/annotations/anno_val.mat` |
| `HP_POOLS` | `protocol=manifest` entries for the HP strata |
| `APPLY` | `protocol=manifest[,manifest]` entries to turn into role manifests |
| `VERIFY_RUNS` | `protocol:part:run_directory` entries; a run directory holds `training/`, `tuning/` and `evaluation/` as written by `pipeline` |
| `SPECIFICATION`, `RUN_NAME` | `configs/data_roles.json`, `roles` |

`make-roles` builds every protocol whose annotation files it is given. The table lands in `outputs/dialdet_data_roles/<RUN_NAME>/roles/DATA_ROLES.md`; `<tag>_minimal.zip` holds the ledger, every `ROLES.json`, the role manifests and the checks, and `<tag>_full.zip` adds every list.

## Enforced in every run

- Training records the fit and development populations in `training/populations.json`, one SHA-256 per record and one per list, and in the checkpoint metadata.
- `infer` and `evaluate` refuse calibration or audit images that fitted or tuned the checkpoint.
- `tune-local` and `tune-decoders` refuse development images that trained the encoder and record the development IDs they used.
- The risk workflow reads only the `calibration` role.
- `evaluate` accepts a prediction only when its image carries the requested role and its candidate hash equals the frozen export; a policy-bound prediction must also appear with the same hashes and role in the policy's population.

[`tests/test_data_roles.py`](../tests/test_data_roles.py) builds every protocol from annotation files of the real sizes and checks the counts above, determinism, disjointness, agreement with `make-crossfit`, the HP rule, manifest assignment and run verification.
