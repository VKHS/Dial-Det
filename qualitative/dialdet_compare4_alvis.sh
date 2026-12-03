#!/bin/bash
#SBATCH -A naiss2025-5-643
#SBATCH -p alvis
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --gpus-per-node=A100:1
#SBATCH -t 08:00:00
#SBATCH -J dialdet_compare4_coco100
#SBATCH -o /mimer/NOBACKUP/groups/naiss2025-6-428/icml/logs/%x_%j.out
#SBATCH -e /mimer/NOBACKUP/groups/naiss2025-6-428/icml/logs/%x_%j.err

# Clean qualitative export (DIAL-Det):
#   - Generates one 1x4 full-frame panel (Native / Local L / Greedy G / DIAL-Det S) with bounding boxes only (no text overlay).
#   - Writes a separate per-image PNG containing the tabulated metrics (TP/DUP/FP/FN/meanIoU/Q-C).
#   - Samples 100 crowded COCO val2017 images (>=8 persons) for objective qualitative study.

set -euo pipefail
umask 0027

echo "Monitor: https://job.c3se.chalmers.se/alvis/${SLURM_JOB_ID}"

# ---------------------------
# Paths (baseline layout)
# ---------------------------
BASE="/mimer/NOBACKUP/groups/naiss2025-6-428/icml"
CODE_DIR="$BASE/code"
REPO_DIR="$CODE_DIR/Dial-Det"
VENV_DIR="$CODE_DIR/venv_yolo"
OUT_BASE="$BASE/outputs"
LOG_DIR="$BASE/logs"

# Python entry (repository qualitative exporter)
PY_SCRIPT="$REPO_DIR/qualitative/dialdet_compare4.py"

# Checkpoints (edit if your paths differ)
DETECTOR_WEIGHTS="$BASE/ckpt/fasterrcnn_resnet50_fpn_coco.pth"
EVIDENCE_CKPT_DEFAULT="$BASE/ckpt/dialdet_evidence_coco.pt"
SOLVER_JSON_DEFAULT="$REPO_DIR/configs/paper_defaults.json"

# Output tag (one run folder per job-id)
OUT_TAG="dialdet_compare4_coco100"
RUN_ID="${SLURM_JOB_ID:-manual}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$OUT_BASE/$OUT_TAG/RUN_${RUN_ID}_${TS}"
mkdir -p "$RUN_DIR" "$LOG_DIR"

# ---------------------------
# System / env (match your proven scripts)
# ---------------------------
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1

source "$VENV_DIR/bin/activate"

# Thread caps (fix numexpr + avoid oversubscription)
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export NUMEXPR_MAX_THREADS=8
export NUMEXPR_NUM_THREADS=8
export PYTHONUNBUFFERED=1

nvidia-smi || true

# ---------------------------
# COCO paths
# ---------------------------
if [ -n "${COCO_ROOT:-}" ] && [ -d "$COCO_ROOT" ]; then
  COCO_ROOT="$COCO_ROOT"
elif [ -d "/mimer/NOBACKUP/Datasets/Microsoft-COCO" ]; then
  COCO_ROOT="/mimer/NOBACKUP/Datasets/Microsoft-COCO"
elif [ -d "$BASE/coco" ]; then
  COCO_ROOT="$BASE/coco"
else
  echo "[ERROR] Could not find COCO_ROOT. Set COCO_ROOT=/path/to/coco" >&2
  exit 1
fi

VAL_IMG="$COCO_ROOT/val2017"
VAL_JSON="$COCO_ROOT/annotations/instances_val2017.json"

echo "[DATA] COCO_ROOT=$COCO_ROOT"
echo "[DATA] val images: $VAL_IMG"
echo "[DATA] val anno:   $VAL_JSON"
echo "[RUN]  RUN_DIR=$RUN_DIR"

# ---------------------------
# Locate checkpoints + solver json
# ---------------------------
EVIDENCE_CKPT="${EVIDENCE_CKPT:-$EVIDENCE_CKPT_DEFAULT}"
SOLVER_JSON="${SOLVER_JSON:-$SOLVER_JSON_DEFAULT}"

if [ ! -f "$EVIDENCE_CKPT" ]; then
  echo "[ERROR] EVIDENCE_CKPT not found: $EVIDENCE_CKPT" >&2
  echo "        Set EVIDENCE_CKPT=/path/to/dialdet_evidence.pt" >&2
  exit 2
fi
if [ ! -f "$SOLVER_JSON" ]; then
  echo "[ERROR] SOLVER_JSON not found: $SOLVER_JSON" >&2
  echo "        Set SOLVER_JSON=/path/to/paper_defaults.json" >&2
  exit 3
fi
if [ ! -f "$DETECTOR_WEIGHTS" ]; then
  echo "[ERROR] DETECTOR_WEIGHTS not found: $DETECTOR_WEIGHTS" >&2
  exit 3
fi

echo "[CKPT] DETECTOR_WEIGHTS=$DETECTOR_WEIGHTS"
echo "[CKPT] EVIDENCE_CKPT=$EVIDENCE_CKPT"
echo "[CKPT] SOLVER_JSON=$SOLVER_JSON"

# ---------------------------
# Build COCO100 (crowded) list: >=8 persons
# ---------------------------
COCO100_LIST="$RUN_DIR/coco100_person8_seed2024.txt"
COCO100_DIR="$RUN_DIR/COCO100"

export VAL_IMG VAL_JSON COCO100_LIST
python - <<'PY'
import json, os, random
val_json = os.environ["VAL_JSON"]
val_img = os.environ["VAL_IMG"]
out_list = os.environ["COCO100_LIST"]
n = 100
min_person = 8
seed = 2024

with open(val_json, "r") as f:
    coco = json.load(f)

# COCO 'person' category id (usually 1); resolve robustly
person_ids = [c["id"] for c in coco.get("categories", []) if c.get("name") == "person"]
if not person_ids:
    person_ids = [1]
person_id = person_ids[0]

cnt = {}
for ann in coco.get("annotations", []):
    if ann.get("category_id") == person_id and ann.get("iscrowd", 0) == 0:
        img_id = ann.get("image_id")
        cnt[img_id] = cnt.get(img_id, 0) + 1

cands = []
for im in coco.get("images", []):
    img_id = im.get("id")
    if cnt.get(img_id, 0) >= min_person:
        fn = im.get("file_name")
        if fn and os.path.isfile(os.path.join(val_img, fn)):
            cands.append(fn)

random.seed(seed)
random.shuffle(cands)
sel = cands[:n]

os.makedirs(os.path.dirname(out_list), exist_ok=True)
with open(out_list, "w") as g:
    for fn in sel:
        g.write(fn + "\n")

print(f"[COCO100] candidates={len(cands)} selected={len(sel)} list={out_list}")
PY


if [ ! -s "$COCO100_LIST" ]; then
  echo "[ERROR] COCO100_LIST is empty: $COCO100_LIST" >&2
  exit 4
fi

mkdir -p "$COCO100_DIR"

# ---------------------------
# paperfig4 (frozen export -> evidence inference -> four decoders -> compare4 panels; metrics sidecar PNGs)
# ---------------------------
echo "[STEP] paperfig4 on COCO100 (top-10 compare4)"
python -u "$PY_SCRIPT" paperfig4   --img_dir "$VAL_IMG"   --coco_json "$VAL_JSON"   --select_list "$COCO100_LIST"   --weights "$DETECTOR_WEIGHTS"   --checkpoint "$EVIDENCE_CKPT"   --config "$SOLVER_JSON"   --budgets 100 10   --local_threshold "${LOCAL_THRESHOLD:-0.5}"   --device cuda   --topk 10   --montage   --montage_max_per_page 25   --montage_max_dim 640   --fig_ext png   --out_dir "$COCO100_DIR"

echo "[DONE] paperfig4 COCO100 outputs: $COCO100_DIR"
echo "       Compare4 folders: $COCO100_DIR/K*/COMPARE4 (panel images) + per-image __metrics.png sidecars"

# ---------------------------
# Convenience zips (minimal + full)
# ---------------------------
python -u "$PY_SCRIPT" pack --run_dir "$RUN_DIR" --out_dir "$RUN_DIR" --tag "COCO100_COMPARE4"
echo "[DONE] Zipped: $RUN_DIR/COCO100_COMPARE4_minimal.zip  $RUN_DIR/COCO100_COMPARE4_full.zip"
echo "[DONE] All outputs in: $RUN_DIR"
