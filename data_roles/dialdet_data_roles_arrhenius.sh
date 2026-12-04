#!/bin/bash -l
#SBATCH -A naiss2025-5-643-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -J dialdet_data_roles
#SBATCH -o /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.out
#SBATCH -e /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.err

# Image-ID list of every data role in every setting, written from the official annotation files:
#   1. make-roles: lists, per-protocol ROLES.json, DATA_ROLES.json and DATA_ROLES.md
#   2. HP strata from frozen candidate pools, when given
#   3. apply-roles: manifests whose roles come from the lists, for every pool given
#   4. verify-roles: every run directory given is checked against the lists
#   5. two zip files in the outputs folder: <tag>_minimal.zip and <tag>_full.zip
# Monitor:  tail -f <logs>/dialdet_data_roles_<jobid>.out   and   .err
# The job needs a few minutes of CPU; it also runs as  bash data_roles/dialdet_data_roles_arrhenius.sh

set -euo pipefail
umask 0027

BASE="${DIAL_BASE:-/nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls}"
CODE_DIR="${DIAL_CODE_DIR:-$BASE/code/dialdet_reconstruction}"
VENV_DIR="${DIAL_VENV_DIR:-$BASE/code/venv_arrhenius_gh200}"
PYTHON="${DIAL_PYTHON:-$VENV_DIR/bin/python}"
OUT_BASE="$BASE/outputs"
LOG_DIR="$BASE/logs"
RUNNER="$CODE_DIR/run_dialdet_arrhenius.py"

SPECIFICATION="${SPECIFICATION:-$CODE_DIR/configs/data_roles.json}"
COCO_VAL_ANNOTATIONS="${COCO_VAL_ANNOTATIONS:-$BASE/data/coco/annotations/instances_val2017.json}"
CROWDHUMAN_TRAIN_ODGT="${CROWDHUMAN_TRAIN_ODGT:-$BASE/data/CrowdHuman/annotation_train.odgt}"
CROWDHUMAN_VAL_ODGT="${CROWDHUMAN_VAL_ODGT:-$BASE/data/CrowdHuman/annotation_val.odgt}"
CITYPERSONS_VAL_MAT="${CITYPERSONS_VAL_MAT:-$BASE/data/CityPersons/annotations/anno_val.mat}"
HP_POOLS="${HP_POOLS:-}"
APPLY="${APPLY:-}"
VERIFY_RUNS="${VERIFY_RUNS:-}"

OUT_TAG="dialdet_data_roles"
RUN_NAME="${RUN_NAME:-roles}"
RUN_ID="${SLURM_JOB_ID:-manual}"
RUN_DIR="$OUT_BASE/$OUT_TAG/$RUN_NAME"
mkdir -p "$RUN_DIR" "$LOG_DIR"

echo "[JOB]  ${SLURM_JOB_NAME:-manual} id=${RUN_ID} host=$(hostname) start=$(date -Is)"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_data_roles}_${RUN_ID}.out"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_data_roles}_${RUN_ID}.err"
echo "[RUN]  RUN_DIR=$RUN_DIR"

module purge
module load "${DIAL_GPU_MODULE:-GPU/buildenv-nvhpc/25.9-cu13.0}"
module load "${DIAL_PYTHON_MODULE:-GPU/Python/3.13.5-bare-gcc-2025b-eb}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset PYTHONPATH || true

[ -x "$PYTHON" ] || { echo "[ERROR] Python not found: $PYTHON (see setup_dialdet_arrhenius.sh)" >&2; exit 66; }
[ -f "$RUNNER" ] || { echo "[ERROR] Missing $RUNNER" >&2; exit 66; }
[ -f "$SPECIFICATION" ] || { echo "[ERROR] Missing specification $SPECIFICATION" >&2; exit 66; }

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

echo "[STAGE 1/5] annotation files"
ANNOTATIONS=()
for pair in "coco_val2017=$COCO_VAL_ANNOTATIONS" "crowdhuman_train=$CROWDHUMAN_TRAIN_ODGT" \
            "crowdhuman_val=$CROWDHUMAN_VAL_ODGT" "citypersons_val=$CITYPERSONS_VAL_MAT"; do
  file="${pair#*=}"
  if [ -f "$file" ]; then
    echo "[DATA] ${pair%%=*}: $file ($(sha256sum "$file" | cut -c1-16)…)"
    ANNOTATIONS+=("$pair")
  fi
done
[ "${#ANNOTATIONS[@]}" -gt 0 ] || { echo "[ERROR] make-roles needs at least one annotation file" >&2; exit 2; }
echo "[DATA] make-roles builds the protocols of these ${#ANNOTATIONS[@]} annotation files"

echo "[STAGE 2/5] role lists and HP strata"
retire "$RUN_DIR/roles"
ROLE_ARGS=(--specification "$SPECIFICATION" --annotations "${ANNOTATIONS[@]}")
if [ -n "$HP_POOLS" ]; then
  read -r -a HP_ARRAY <<< "$HP_POOLS"
  ROLE_ARGS+=(--hp-pools "${HP_ARRAY[@]}")
fi
dial make-roles "${ROLE_ARGS[@]}" --output "$RUN_DIR/roles"
cat "$RUN_DIR/roles/DATA_ROLES.md"

echo "[STAGE 3/5] manifests from the role lists"
if [ -n "$APPLY" ]; then
  for entry in $APPLY; do
    protocol="${entry%%=*}"
    IFS=, read -r -a pools <<< "${entry#*=}"
    retire "$RUN_DIR/manifests/$protocol"
    dial apply-roles --roles "$RUN_DIR/roles/$protocol/ROLES.json" --manifests "${pools[@]}" \
      --output "$RUN_DIR/manifests/$protocol"
  done
else
  echo "[INFO] APPLY empty: give protocol=pool_manifest[,pool_manifest] entries to write role manifests"
fi

echo "[STAGE 4/5] runs checked against the lists"
if [ -n "$VERIFY_RUNS" ]; then
  for entry in $VERIFY_RUNS; do
    IFS=: read -r protocol part run <<< "$entry"
    target="$RUN_DIR/checks/${protocol}_${part}_$(basename "$run")"
    retire "$target"
    args=(--roles "$RUN_DIR/roles/$protocol/ROLES.json" --part "$part" --output "$target")
    if [ -f "$run/training/populations.json" ]; then
      args+=(--training "$run/training")
    fi
    tunings=()
    for file in "$run"/tuning/LOCAL_TUNING.json "$run"/tuning/DECODER_TUNING.json; do
      if [ -f "$file" ]; then
        tunings+=("$file")
      fi
    done
    if [ "${#tunings[@]}" -gt 0 ]; then
      args+=(--tuning "${tunings[@]}")
    fi
    if [ -f "$run/evaluation/per_image_audits.json" ]; then
      args+=(--evaluation "$run/evaluation")
    fi
    dial verify-roles "${args[@]}"
  done
else
  echo "[INFO] VERIFY_RUNS empty: give protocol:part:run_directory entries to check runs"
fi

echo "[STAGE 5/5] pack"
TAG="${OUT_TAG}_${RUN_NAME}_${RUN_ID}"
MINIMAL="$RUN_DIR/minimal"
rm -rf "$MINIMAL"
mkdir -p "$MINIMAL"
(
  cd "$RUN_DIR"
  for file in roles/DATA_ROLES.json roles/DATA_ROLES.md roles/*/ROLES.json checks/*/ROLES_CHECK.json manifests/*/*.json; do
    if [ -f "$file" ]; then
      cp --parents "$file" "$MINIMAL/"
    fi
  done
)
for log in "$LOG_DIR/${SLURM_JOB_NAME:-dialdet_data_roles}_${RUN_ID}.out" "$LOG_DIR/${SLURM_JOB_NAME:-dialdet_data_roles}_${RUN_ID}.err"; do
  if [ -f "$log" ]; then
    cp "$log" "$MINIMAL/"
  fi
done
(cd "$RUN_DIR" && "$PYTHON" -m zipfile -c "$OUT_BASE/${TAG}_minimal.zip" minimal)
(cd "$OUT_BASE/$OUT_TAG" && "$PYTHON" -m zipfile -c "$OUT_BASE/${TAG}_full.zip" "$RUN_NAME")

echo "[DONE] table: $RUN_DIR/roles/DATA_ROLES.md"
echo "[DONE] zips: $OUT_BASE/${TAG}_minimal.zip  $OUT_BASE/${TAG}_full.zip"
echo "[DONE] end=$(date -Is)"
