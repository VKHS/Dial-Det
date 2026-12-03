#!/bin/bash -l
#SBATCH -A naiss2025-5-643-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --gpus=1
#SBATCH -t 06:00:00
#SBATCH -J dialdet_compare4_coco100
#SBATCH -o /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.out
#SBATCH -e /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.err

# DIAL-Det compare4 qualitative export on Arrhenius (GH200), all stages in one job:
#   1. select 100 crowded COCO val2017 images (>= 8 non-crowd persons, seed 2024)
#   2. export frozen Faster R-CNN candidates for those images
#   3. evidence inference + Native / Local L / Greedy G / DIAL-Det S at every budget
#   4. 1x4 compare4 panels (boxes only), per-image metric cards, per-image JSONL, summaries, montages
#   5. two zip files in the outputs folder: <tag>_minimal.zip and <tag>_full.zip
# Monitor:  tail -f <logs>/dialdet_compare4_coco100_<jobid>.out   and   .err

set -euo pipefail
umask 0027

# ---------------------------
# Paths (Arrhenius layout)
# ---------------------------
BASE="${DIAL_BASE:-/nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls}"
CODE_DIR="${DIAL_CODE_DIR:-$BASE/code/dialdet_reconstruction}"
VENV_DIR="${DIAL_VENV_DIR:-$BASE/code/venv_arrhenius_gh200}"
PYTHON="${DIAL_PYTHON:-$VENV_DIR/bin/python}"
OUT_BASE="$BASE/outputs"
LOG_DIR="$BASE/logs"
PY_SCRIPT="$CODE_DIR/qualitative/dialdet_compare4.py"

# Inputs (override through the environment)
DETECTOR_WEIGHTS="${DETECTOR_WEIGHTS:-$BASE/ckpt/fasterrcnn_resnet50_fpn_coco.pth}"
EVIDENCE_CKPT="${EVIDENCE_CKPT:-$BASE/ckpt/dialdet_evidence_coco.pt}"
SOLVER_JSON="${SOLVER_JSON:-$CODE_DIR/configs/paper_defaults.json}"
LOCAL_THRESHOLD="${LOCAL_THRESHOLD:-0.5}"
BUDGETS="${BUDGETS:-100 10}"
N_IMAGES="${N_IMAGES:-100}"
MIN_PERSON="${MIN_PERSON:-8}"
SEED="${SEED:-2024}"
TOPK="${TOPK:-10}"

OUT_TAG="dialdet_compare4_coco${N_IMAGES}"
RUN_ID="${SLURM_JOB_ID:-manual}"
TS="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$OUT_BASE/$OUT_TAG/RUN_${RUN_ID}_${TS}"
mkdir -p "$RUN_DIR" "$LOG_DIR"

echo "[JOB]  ${SLURM_JOB_NAME:-manual} id=${RUN_ID} host=$(hostname)"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_compare4_coco100}_${RUN_ID}.out"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_compare4_coco100}_${RUN_ID}.err"
echo "[RUN]  RUN_DIR=$RUN_DIR"

# ---------------------------
# System / env (Arrhenius GH200)
# ---------------------------
module purge
module load "${DIAL_GPU_MODULE:-GPU/buildenv-nvhpc/25.9-cu13.0}"
module load "${DIAL_PYTHON_MODULE:-GPU/Python/3.13.5-bare-gcc-2025b-eb}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_MAX_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export TORCH_HOME="$BASE/cache/torch"
unset PYTHONPATH || true

nvidia-smi || true
[ -x "$PYTHON" ] || { echo "[ERROR] Python not found: $PYTHON (see setup_dialdet_arrhenius.sh)" >&2; exit 66; }
[ -f "$PY_SCRIPT" ] || { echo "[ERROR] Missing $PY_SCRIPT" >&2; exit 66; }

# ---------------------------
# COCO paths
# ---------------------------
if [ -n "${COCO_ROOT:-}" ] && [ -d "$COCO_ROOT" ]; then
  COCO_ROOT="$COCO_ROOT"
elif [ -d "$BASE/coco" ]; then
  COCO_ROOT="$BASE/coco"
elif [ -d "$BASE/data/coco" ]; then
  COCO_ROOT="$BASE/data/coco"
else
  echo "[ERROR] Could not find COCO_ROOT. Set COCO_ROOT=/path/to/coco" >&2
  exit 1
fi
VAL_IMG="$COCO_ROOT/val2017"
VAL_JSON="$COCO_ROOT/annotations/instances_val2017.json"
echo "[DATA] COCO_ROOT=$COCO_ROOT"

for required in "$VAL_JSON" "$EVIDENCE_CKPT" "$SOLVER_JSON"; do
  [ -f "$required" ] || { echo "[ERROR] Not found: $required" >&2; exit 2; }
done
WEIGHT_ARGS=(--weights "$DETECTOR_WEIGHTS")
[ -f "$DETECTOR_WEIGHTS" ] || { echo "[ERROR] DETECTOR_WEIGHTS not found: $DETECTOR_WEIGHTS" >&2; exit 3; }
echo "[CKPT] detector=$DETECTOR_WEIGHTS"
echo "[CKPT] evidence=$EVIDENCE_CKPT"
echo "[CONF] solver=$SOLVER_JSON local_threshold=$LOCAL_THRESHOLD budgets=$BUDGETS"

# ---------------------------
# 1. Select crowded COCO images
# ---------------------------
SELECT_LIST="$RUN_DIR/coco${N_IMAGES}_person${MIN_PERSON}_seed${SEED}.txt"
echo "[STEP 1/3] select"
"$PYTHON" -u "$PY_SCRIPT" select \
  --coco_json "$VAL_JSON" --img_dir "$VAL_IMG" --out_list "$SELECT_LIST" \
  --n "$N_IMAGES" --min_person "$MIN_PERSON" --seed "$SEED"
[ -s "$SELECT_LIST" ] || { echo "[ERROR] Empty selection: $SELECT_LIST" >&2; exit 4; }

# ---------------------------
# 2. Export, inference, decoders and compare4 rendering
# ---------------------------
echo "[STEP 2/3] export -> infer -> compare4"
read -r -a BUDGET_ARRAY <<< "$BUDGETS"
"$PYTHON" -u "$PY_SCRIPT" paperfig4 \
  --img_dir "$VAL_IMG" --coco_json "$VAL_JSON" --select_list "$SELECT_LIST" \
  "${WEIGHT_ARGS[@]}" --checkpoint "$EVIDENCE_CKPT" --config "$SOLVER_JSON" \
  --budgets "${BUDGET_ARRAY[@]}" --local_threshold "$LOCAL_THRESHOLD" --device cuda \
  --topk "$TOPK" --montage --montage_max_per_page 25 --montage_max_dim 320 --fig_ext png \
  --out_dir "$RUN_DIR/COCO${N_IMAGES}"

# ---------------------------
# 3. Two zip files in the outputs folder
# ---------------------------
echo "[STEP 3/3] pack"
"$PYTHON" -u "$PY_SCRIPT" pack --run_dir "$RUN_DIR" --out_dir "$OUT_BASE" --tag "${OUT_TAG}_${RUN_ID}"

echo "[DONE] compare4 panels: $RUN_DIR/COCO${N_IMAGES}/K*/COMPARE4"
echo "[DONE] zips: $OUT_BASE/${OUT_TAG}_${RUN_ID}_minimal.zip  $OUT_BASE/${OUT_TAG}_${RUN_ID}_full.zip"
