#!/bin/bash -l
#SBATCH -A naiss2025-5-643-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH -t 3-00:00:00
#SBATCH -J dialdet_detectors
#SBATCH -o /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.out
#SBATCH -e /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.err

# Detectors and frozen candidate pools of the sixteen settings, chained in one job:
#   1. role lists of the two CrowdHuman protocols (make-roles), unless ROLES_DIR holds them
#   2. train-detector: deployed CrowdHuman R50-FPN, fold detectors 0-3 and the 8k detector
#   3. CrowdHuman exports of the trained detectors and their role manifests (apply-roles)
#   4. exports of every public checkpoint listed in CHECKPOINTS
#   5. native-report of every export against the Native column of Table 1
#   6. two zip files in the outputs folder: <tag>_minimal.zip and <tag>_full.zip
# Monitor:  tail -f <logs>/dialdet_detectors_<jobid>.out   and   .err
# Resubmitting continues the run: finished detectors and exports are kept, an interrupted training resumes.

set -euo pipefail
umask 0027

BASE="${DIAL_BASE:-/nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls}"
CODE_DIR="${DIAL_CODE_DIR:-$BASE/code/dialdet_reconstruction}"
VENV_DIR="${DIAL_VENV_DIR:-$BASE/code/venv_arrhenius_gh200}"
PYTHON="${DIAL_PYTHON:-$VENV_DIR/bin/python}"
OUT_BASE="$BASE/outputs"
LOG_DIR="$BASE/logs"
RUNNER="$CODE_DIR/run_dialdet_arrhenius.py"

STAGES="${STAGES:-roles train crowdhuman public native pack}"
DETECTORS="${DETECTORS:-deployed fold_0 fold_1 fold_2 fold_3 8k}"
TRAINING_CONFIG="${TRAINING_CONFIG:-$CODE_DIR/configs/detector_training.json}"
DETECTOR_SPECIFICATION="${DETECTOR_SPECIFICATION:-$CODE_DIR/configs/detectors.json}"
ROLES_SPECIFICATION="${ROLES_SPECIFICATION:-$CODE_DIR/configs/data_roles.json}"
CROWDHUMAN_IMAGES="${CROWDHUMAN_IMAGES:-$BASE/data/CrowdHuman/Images}"
CROWDHUMAN_TRAIN_ODGT="${CROWDHUMAN_TRAIN_ODGT:-$BASE/data/CrowdHuman/annotation_train.odgt}"
CROWDHUMAN_VAL_ODGT="${CROWDHUMAN_VAL_ODGT:-$BASE/data/CrowdHuman/annotation_val.odgt}"
CROWDHUMAN_EVALUATOR="${CROWDHUMAN_EVALUATOR:-$BASE/code/CrowdDetection}"
COCO_IMAGES="${COCO_IMAGES:-$BASE/data/coco/val2017}"
COCO_VAL_ANNOTATIONS="${COCO_VAL_ANNOTATIONS:-$BASE/data/coco/annotations/instances_val2017.json}"
CITYPERSONS_IMAGES="${CITYPERSONS_IMAGES:-$BASE/data/CityPersons/leftImg8bit/val}"
CITYPERSONS_VAL_MAT="${CITYPERSONS_VAL_MAT:-$BASE/data/CityPersons/annotations/anno_val.mat}"
CHECKPOINTS="${CHECKPOINTS:-$BASE/code/detector_checkpoints.json}"
BACKBONE_WEIGHTS="${BACKBONE_WEIGHTS:-}"
WORKERS="${WORKERS:-12}"
SEED="${SEED:-20261022}"

OUT_TAG="dialdet_detectors"
RUN_NAME="${RUN_NAME:-detectors}"
RUN_ID="${SLURM_JOB_ID:-manual}"
RUN_DIR="$OUT_BASE/$OUT_TAG/$RUN_NAME"
ROLES_DIR="${ROLES_DIR:-$RUN_DIR/roles}"
mkdir -p "$RUN_DIR" "$LOG_DIR"

echo "[JOB]  ${SLURM_JOB_NAME:-manual} id=${RUN_ID} host=$(hostname) start=$(date -Is)"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_detectors}_${RUN_ID}.out"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_detectors}_${RUN_ID}.err"
echo "[RUN]  RUN_DIR=$RUN_DIR  STAGES=$STAGES"

module purge
module load "${DIAL_GPU_MODULE:-GPU/buildenv-nvhpc/25.9-cu13.0}"
module load "${DIAL_PYTHON_MODULE:-GPU/Python/3.13.5-bare-gcc-2025b-eb}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset PYTHONPATH || true

[ -x "$PYTHON" ] || { echo "[ERROR] Python not found: $PYTHON (see setup_dialdet_arrhenius.sh)" >&2; exit 66; }
[ -f "$RUNNER" ] || { echo "[ERROR] Missing $RUNNER" >&2; exit 66; }

stage() {
  case " $STAGES " in
    *" $1 "*) return 0 ;;
    *) return 1 ;;
  esac
}

dial() {
  echo "[CMD]  $*"
  "$PYTHON" -u "$RUNNER" "$@"
}

retire() {
  if [ -e "$1" ]; then
    mv "$1" "$1.previous_$(date +%Y%m%d_%H%M%S)"
    echo "[MOVE] previous $1 retired"
  fi
}

require() {
  [ -e "$1" ] || { echo "[ERROR] $2: $1" >&2; exit 2; }
}

training_list() {
  case "$1" in
    deployed) echo "$ROLES_DIR/crowdhuman_focal/detector/deployed_train.txt" ;;
    fold_[0-3]) echo "$ROLES_DIR/crowdhuman_focal/detector/${1}_train.txt" ;;
    8k) echo "$ROLES_DIR/crowdhuman_8k/detector/train.txt" ;;
    *) echo "[ERROR] detector names are deployed, fold_0..fold_3 and 8k" >&2; exit 2 ;;
  esac
}

export_once() {
  local output="$1"
  shift
  if [ -f "$output/manifest.json" ]; then
    echo "[KEEP] $output"
    return 0
  fi
  retire "$output"
  dial export-candidates "$@" --device cuda --output "$output"
}

echo "[STAGE 1/6] role lists"
if stage roles; then
  if [ -f "$ROLES_DIR/crowdhuman_focal/ROLES.json" ] && [ -f "$ROLES_DIR/crowdhuman_8k/ROLES.json" ]; then
    echo "[KEEP] $ROLES_DIR"
  else
    require "$CROWDHUMAN_TRAIN_ODGT" "CrowdHuman training annotations"
    require "$CROWDHUMAN_VAL_ODGT" "CrowdHuman validation annotations"
    retire "$ROLES_DIR"
    dial make-roles --specification "$ROLES_SPECIFICATION" --protocols crowdhuman_focal crowdhuman_8k \
      --annotations "crowdhuman_train=$CROWDHUMAN_TRAIN_ODGT" "crowdhuman_val=$CROWDHUMAN_VAL_ODGT" \
      --output "$ROLES_DIR"
  fi
fi

echo "[STAGE 2/6] CrowdHuman detectors"
if stage train; then
  for name in $DETECTORS; do
    output="$RUN_DIR/detectors/$name"
    if [ -f "$output/detector.pt" ]; then
      echo "[KEEP] $output/detector.pt"
      continue
    fi
    list="$(training_list "$name")"
    require "$list" "role list of detector $name"
    args=(--annotations "$CROWDHUMAN_TRAIN_ODGT" --images "$CROWDHUMAN_IMAGES" --image-list "$list"
          --training-config "$TRAINING_CONFIG" --name "$name" --seed "$SEED" --workers "$WORKERS"
          --device cuda --output "$output")
    if [ -f "$output/last.pt" ]; then
      args+=(--resume)
    fi
    if [ -n "$BACKBONE_WEIGHTS" ]; then
      args+=(--backbone-weights "$BACKBONE_WEIGHTS")
    fi
    dial train-detector "${args[@]}"
  done
fi

echo "[STAGE 3/6] CrowdHuman exports and role manifests"
if stage crowdhuman; then
  focal="$RUN_DIR/exports/crowdhuman_focal"
  pools=()
  for k in 0 1 2 3; do
    require "$RUN_DIR/detectors/fold_$k/detector.pt" "fold detector $k (stage train)"
    export_once "$focal/fold_$k" --detector crowdhuman_r50_fpn_focal \
      --checkpoint "$RUN_DIR/detectors/fold_$k/detector.pt" --annotations "$CROWDHUMAN_TRAIN_ODGT" \
      --images "$CROWDHUMAN_IMAGES" --image-list "$ROLES_DIR/crowdhuman_focal/detector/fold_${k}_out_of_fold.txt"
    pools+=("$focal/fold_$k/manifest.json")
  done
  require "$RUN_DIR/detectors/deployed/detector.pt" "deployed detector (stage train)"
  export_once "$focal/deployed_val" --detector crowdhuman_r50_fpn_focal \
    --checkpoint "$RUN_DIR/detectors/deployed/detector.pt" --annotations "$CROWDHUMAN_VAL_ODGT" \
    --images "$CROWDHUMAN_IMAGES"
  pools+=("$focal/deployed_val/manifest.json")
  retire "$RUN_DIR/manifests/crowdhuman_focal"
  dial apply-roles --roles "$ROLES_DIR/crowdhuman_focal/ROLES.json" --manifests "${pools[@]}" \
    --output "$RUN_DIR/manifests/crowdhuman_focal"

  replicate="$RUN_DIR/exports/crowdhuman_8k"
  require "$RUN_DIR/detectors/8k/detector.pt" "8k detector (stage train)"
  mkdir -p "$replicate"
  cat "$ROLES_DIR/crowdhuman_8k/fit.txt" "$ROLES_DIR/crowdhuman_8k/dev.txt" > "$replicate/train_images.txt"
  export_once "$replicate/train" --detector crowdhuman_r50_fpn_8k --checkpoint "$RUN_DIR/detectors/8k/detector.pt" \
    --annotations "$CROWDHUMAN_TRAIN_ODGT" --images "$CROWDHUMAN_IMAGES" --image-list "$replicate/train_images.txt"
  export_once "$replicate/val" --detector crowdhuman_r50_fpn_8k --checkpoint "$RUN_DIR/detectors/8k/detector.pt" \
    --annotations "$CROWDHUMAN_VAL_ODGT" --images "$CROWDHUMAN_IMAGES" \
    --image-list "$ROLES_DIR/crowdhuman_8k/audit.txt"
  retire "$RUN_DIR/manifests/crowdhuman_8k"
  dial apply-roles --roles "$ROLES_DIR/crowdhuman_8k/ROLES.json" \
    --manifests "$replicate/train/manifest.json" "$replicate/val/manifest.json" \
    --output "$RUN_DIR/manifests/crowdhuman_8k"
fi

echo "[STAGE 4/6] public checkpoints"
if stage public; then
  require "$CHECKPOINTS" "checkpoint list (preset -> checkpoint, config, codebase, python)"
  "$PYTHON" - "$CHECKPOINTS" "$DETECTOR_SPECIFICATION" > "$RUN_DIR/public_exports.list" <<'PY'
import json
import sys
entries = json.load(open(sys.argv[1]))
presets = json.load(open(sys.argv[2]))["exports"]
for name, entry in entries.items():
    if name not in presets:
        raise SystemExit(f"{name} is not a preset of {sys.argv[2]}")
    fields = [name, presets[name]["dataset"], entry.get("checkpoint", ""), entry.get("config", ""),
              entry.get("codebase", ""), entry.get("python", ""), entry.get("framework", ""),
              "1" if entry.get("download_weights") else "0"]
    print("|".join(fields))
PY
  while IFS='|' read -r name dataset checkpoint config codebase python framework download; do
    case "$dataset" in
      coco) args=(--detector "$name" --images "$COCO_IMAGES" --annotations "$COCO_VAL_ANNOTATIONS") ;;
      crowdhuman) args=(--detector "$name" --images "$CROWDHUMAN_IMAGES" --annotations "$CROWDHUMAN_VAL_ODGT") ;;
      citypersons) args=(--detector "$name" --images "$CITYPERSONS_IMAGES" --annotations "$CITYPERSONS_VAL_MAT" --citypersons-subset reasonable) ;;
    esac
    if [ -n "$checkpoint" ]; then
      args+=(--checkpoint "$checkpoint")
    fi
    if [ -n "$config" ]; then
      args+=(--config "$config")
    fi
    if [ -n "$codebase" ]; then
      args+=(--codebase "$codebase")
    fi
    if [ -n "$framework" ]; then
      args+=(--framework "$framework")
    fi
    if [ "$download" = "1" ]; then
      args+=(--download-weights)
    fi
    output="$RUN_DIR/exports/$name"
    if [ -f "$output/manifest.json" ]; then
      echo "[KEEP] $output"
      continue
    fi
    retire "$output"
    interpreter="${python:-$PYTHON}"
    echo "[CMD]  $interpreter $RUNNER export-candidates ${args[*]}"
    "$interpreter" -u "$RUNNER" export-candidates "${args[@]}" --device cuda --output "$output"
  done < "$RUN_DIR/public_exports.list"
fi

echo "[STAGE 5/6] native reports"
if stage native; then
  report() {
    local name="$1" manifest="$2" role="$3" dataset="$4"
    shift 4
    local target="$RUN_DIR/native/$name"
    local args=(--manifest "$manifest" --role "$role" --output "$target")
    if [ "$dataset" = "coco" ]; then
      args+=(--coco-annotations "$COCO_VAL_ANNOTATIONS")
    elif [ "$dataset" = "crowdhuman" ]; then
      args+=(--crowdhuman-annotations "$CROWDHUMAN_VAL_ODGT")
      if [ -d "$CROWDHUMAN_EVALUATOR" ]; then
        args+=(--crowdhuman-evaluator "$CROWDHUMAN_EVALUATOR")
      fi
    fi
    retire "$target"
    dial native-report "${args[@]}" "$@"
  }
  if [ -f "$RUN_DIR/manifests/crowdhuman_focal/manifest.json" ]; then
    report crowdhuman_r50_fpn_focal "$RUN_DIR/manifests/crowdhuman_focal/manifest.json" audit crowdhuman \
      --detector crowdhuman_r50_fpn_focal
  fi
  if [ -f "$RUN_DIR/manifests/crowdhuman_8k/manifest.json" ]; then
    report crowdhuman_r50_fpn_8k "$RUN_DIR/manifests/crowdhuman_8k/manifest.json" audit crowdhuman \
      --detector crowdhuman_r50_fpn_8k
  fi
  if [ -f "$RUN_DIR/public_exports.list" ]; then
    while IFS='|' read -r name dataset _; do
      manifest="$RUN_DIR/exports/$name/manifest.json"
      [ -f "$manifest" ] || continue
      report "$name" "$manifest" pool "$dataset" --detector "$name"
      if [ "$name" = "coco_faster_rcnn" ]; then
        report coco_faster_rcnn_hp "$manifest" pool coco --detector coco_faster_rcnn --stratum high_pressure
      fi
    done < "$RUN_DIR/public_exports.list"
  fi
  "$PYTHON" - "$RUN_DIR" > "$RUN_DIR/NATIVE_SUMMARY.md" <<'PY'
import json
import sys
from pathlib import Path
print("| Setting | Export | Metric | Measured | Table 1 | Difference | r_N measured | r_N Table 1 | N mean / p99 |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|")
for path in sorted(Path(sys.argv[1], "native").glob("*/NATIVE_REPORT.json")):
    if ".previous_" in path.parent.name:
        continue
    report = json.loads(path.read_text())
    reference = report.get("reference", {})
    checks = report.get("checks", {})
    measured = report["metrics"].get("100", {})
    value, table = measured.get("value"), reference.get("value")
    shortfall = checks.get("native_shortfall_percent", {})
    cells = [reference.get("setting", path.parent.name), str(report.get("export")), reference.get("metric", ""),
             "" if value is None else f"{value:.2f}", "" if table is None else f"{table:.2f}",
             "" if "native" not in checks else f"{checks['native']['difference']:+.2f}",
             "" if "shortfall_percent" not in measured else f"{measured['shortfall_percent']:.1f}",
             "" if "reference" not in shortfall else f"{shortfall['reference']:.1f}",
             f"{report['candidates']['mean']:.0f} / {report['candidates']['p99']:.0f}"]
    print("| " + " | ".join(cells) + " |")
PY
  cat "$RUN_DIR/NATIVE_SUMMARY.md"
fi

echo "[STAGE 6/6] pack"
if stage pack; then
  TAG="${OUT_TAG}_${RUN_NAME}_${RUN_ID}"
  MINIMAL="$RUN_DIR/minimal"
  retire "$MINIMAL"
  mkdir -p "$MINIMAL"
  (
    cd "$RUN_DIR"
    for file in NATIVE_SUMMARY.md public_exports.list detectors/*/TRAINING.json exports/*/EXPORT_CHECK.json \
                exports/*/*/EXPORT_CHECK.json exports/*/manifest.json exports/*/*/manifest.json manifests/*/*.json \
                native/*/NATIVE_REPORT.json roles/*/ROLES.json roles/DATA_ROLES.json roles/DATA_ROLES.md; do
      case "$file" in
        *.previous_*) continue ;;
      esac
      if [ -f "$file" ]; then
        cp --parents "$file" "$MINIMAL/"
      fi
    done
  )
  for log in "$LOG_DIR/${SLURM_JOB_NAME:-dialdet_detectors}_${RUN_ID}.out" "$LOG_DIR/${SLURM_JOB_NAME:-dialdet_detectors}_${RUN_ID}.err"; do
    if [ -f "$log" ]; then
      cp "$log" "$MINIMAL/"
    fi
  done
  (cd "$RUN_DIR" && "$PYTHON" -m zipfile -c "$OUT_BASE/${TAG}_minimal.zip" minimal)
  (cd "$OUT_BASE/$OUT_TAG" && "$PYTHON" -m zipfile -c "$OUT_BASE/${TAG}_full.zip" "$RUN_NAME")
  echo "[DONE] zips: $OUT_BASE/${TAG}_minimal.zip  $OUT_BASE/${TAG}_full.zip"
fi
echo "[DONE] native table: $RUN_DIR/NATIVE_SUMMARY.md"
echo "[DONE] end=$(date -Is)"
