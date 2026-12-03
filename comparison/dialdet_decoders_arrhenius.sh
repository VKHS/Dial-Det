#!/bin/bash -l
#SBATCH -A naiss2025-5-643-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH -t 3-00:00:00
#SBATCH -J dialdet_decoders
#SBATCH -o /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.out
#SBATCH -e /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.err

# DIAL-Det against the eleven comparison decoders of Table 2, all stages in one job:
#   1. frozen candidates (export or reuse) and manifest validation
#   2. public-checkpoint cross-fit halves
#   3. per encoder seed and half: train encoder -> fit IoU-aware calibration and Seq2Seq-NMS
#      -> tune every decoder over its 24 development configurations -> decode the audit half
#      with all 13 methods -> evaluate
#   4. per seed: merge both halves, evaluate the union on the membership and own-score tracks
#   5. paired statistics of DIAL-Det against every method, Holm-adjusted comparison table
#   6. two zip files in the outputs folder: <tag>_minimal.zip and <tag>_full.zip
# Monitor:  tail -f <logs>/dialdet_decoders_<jobid>.out   and   .err
# Resubmitting with the same RUN_NAME resumes after the last completed stage.

set -euo pipefail
umask 0027

BASE="${DIAL_BASE:-/nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls}"
CODE_DIR="${DIAL_CODE_DIR:-$BASE/code/dialdet_reconstruction}"
VENV_DIR="${DIAL_VENV_DIR:-$BASE/code/venv_arrhenius_gh200}"
PYTHON="${DIAL_PYTHON:-$VENV_DIR/bin/python}"
OUT_BASE="$BASE/outputs"
LOG_DIR="$BASE/logs"
RUNNER="$CODE_DIR/run_dialdet_arrhenius.py"

DATASET="${DATASET:-coco}"
POOL_MANIFEST="${POOL_MANIFEST:-}"
DETECTOR_WEIGHTS="${DETECTOR_WEIGHTS:-$BASE/ckpt/fasterrcnn_resnet50_fpn_coco.pth}"
SOLVER_JSON="${SOLVER_JSON:-$CODE_DIR/configs/paper_defaults.json}"
SEEDS="${SEEDS:-1 2 3 4 5}"
SPLIT_SEED="${SPLIT_SEED:-20261022}"
DEV_FRACTION="${DEV_FRACTION:-0.2}"
EPOCHS="${EPOCHS:-30}"
DECODER_EPOCHS="${DECODER_EPOCHS:-8}"
BUDGETS="${BUDGETS:-100 10}"
STATS_METRICS="${STATS_METRICS:-mean_image_shortfall pooled_shortfall}"
STATS_REPEATS="${STATS_REPEATS:-2000}"
STATS_AP="${STATS_AP:-0}"
STATS_AP_REPEATS="${STATS_AP_REPEATS:-200}"
METHODS="dialdet greedy nms soft_nms diou_nms cp_cluster iou_calibration seq2seq_nms asa_nms appearance_qubo local asa_nms_star dpp_map_star"

OUT_TAG="dialdet_decoders_${DATASET}"
RUN_NAME="${RUN_NAME:-split${SPLIT_SEED}}"
RUN_ID="${SLURM_JOB_ID:-manual}"
RUN_DIR="$OUT_BASE/$OUT_TAG/$RUN_NAME"
mkdir -p "$RUN_DIR" "$LOG_DIR"

echo "[JOB]  ${SLURM_JOB_NAME:-manual} id=${RUN_ID} host=$(hostname) start=$(date -Is)"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_decoders}_${RUN_ID}.out"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_decoders}_${RUN_ID}.err"
echo "[RUN]  RUN_DIR=$RUN_DIR"
echo "[CONF] dataset=$DATASET seeds=($SEEDS) split_seed=$SPLIT_SEED epochs=$EPOCHS decoder_epochs=$DECODER_EPOCHS budgets=($BUDGETS)"

module purge
module load "${DIAL_GPU_MODULE:-GPU/buildenv-nvhpc/25.9-cu13.0}"
module load "${DIAL_PYTHON_MODULE:-GPU/Python/3.13.5-bare-gcc-2025b-eb}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_MAX_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export TORCH_HOME="$BASE/cache/torch"
unset PYTHONPATH || true

nvidia-smi || true
[ -x "$PYTHON" ] || { echo "[ERROR] Python not found: $PYTHON (see setup_dialdet_arrhenius.sh)" >&2; exit 66; }
[ -f "$RUNNER" ] || { echo "[ERROR] Missing $RUNNER" >&2; exit 66; }
[ -f "$SOLVER_JSON" ] || { echo "[ERROR] Missing solver configuration $SOLVER_JSON" >&2; exit 66; }
"$PYTHON" -c "import dialdet, numpy, scipy, torch; print('[ENV] dialdet', dialdet.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

dial() {
  echo "[CMD]  $*"
  "$PYTHON" -u "$RUNNER" "$@"
}

stage_done() {
  if [ -f "$1" ]; then
    echo "[SKIP] $1 exists"
    return 0
  fi
  return 1
}

retire() {
  if [ -e "$1" ]; then
    mv "$1" "$1.incomplete_$(date +%Y%m%d_%H%M%S)"
    echo "[MOVE] incomplete $1 retired"
  fi
}

case "$DATASET" in
  coco)
    COCO_ROOT="${COCO_ROOT:-$BASE/coco}"
    [ -d "$COCO_ROOT" ] || COCO_ROOT="$BASE/data/coco"
    EVAL_ANNOTATIONS="${EVAL_ANNOTATIONS:-$COCO_ROOT/annotations/instances_val2017.json}"
    IMAGES="${IMAGES:-$COCO_ROOT/val2017}"
    EVAL_ARGS=(--coco-annotations "$EVAL_ANNOTATIONS")
    STATS_COCO="\"coco_annotations\": \"$EVAL_ANNOTATIONS\","
    ;;
  crowdhuman)
    CROWDHUMAN_ROOT="${CROWDHUMAN_ROOT:-$BASE/data/CrowdHuman}"
    EVAL_ANNOTATIONS="${EVAL_ANNOTATIONS:-$CROWDHUMAN_ROOT/annotation_val.odgt}"
    IMAGES="${IMAGES:-$CROWDHUMAN_ROOT/Images}"
    CROWDHUMAN_EVALUATOR="${CROWDHUMAN_EVALUATOR:-$BASE/code/CrowdDetection}"
    [ -d "$CROWDHUMAN_EVALUATOR" ] || { echo "[ERROR] CROWDHUMAN_EVALUATOR not found: $CROWDHUMAN_EVALUATOR" >&2; exit 2; }
    EVAL_ARGS=(--crowdhuman-annotations "$EVAL_ANNOTATIONS" --crowdhuman-evaluator "$CROWDHUMAN_EVALUATOR")
    STATS_COCO=""
    ;;
  synthetic)
    [ -n "$POOL_MANIFEST" ] || { echo "[ERROR] DATASET=synthetic needs POOL_MANIFEST" >&2; exit 2; }
    EVAL_ANNOTATIONS="" EVAL_ARGS=() STATS_COCO=""
    ;;
  *)
    echo "[ERROR] DATASET must be coco, crowdhuman or synthetic" >&2; exit 2 ;;
esac
DEV_ANNOTATIONS="${DEV_ANNOTATIONS:-$EVAL_ANNOTATIONS}"
DEV_ARGS=()
if [ -n "$EVAL_ANNOTATIONS" ]; then
  [ -f "$EVAL_ANNOTATIONS" ] || { echo "[ERROR] Annotations not found: $EVAL_ANNOTATIONS" >&2; exit 2; }
  DEV_ARGS=(--development-annotations "$DEV_ANNOTATIONS")
fi
echo "[DATA] annotations=${EVAL_ANNOTATIONS:-none} development=${DEV_ANNOTATIONS:-none}"
read -r -a BUDGET_ARRAY <<< "$BUDGETS"
read -r -a SEED_ARRAY <<< "$SEEDS"
read -r -a METHOD_ARRAY <<< "$METHODS"

echo "[STAGE 1/6] frozen candidates"
if [ -z "$POOL_MANIFEST" ]; then
  POOL_MANIFEST="$RUN_DIR/frozen/manifest.json"
  if ! stage_done "$POOL_MANIFEST"; then
    retire "$RUN_DIR/frozen"
    [ -f "$DETECTOR_WEIGHTS" ] || { echo "[ERROR] DETECTOR_WEIGHTS not found: $DETECTOR_WEIGHTS" >&2; exit 3; }
    dial "export-$DATASET" --images "$IMAGES" --annotations "$EVAL_ANNOTATIONS" --weights "$DETECTOR_WEIGHTS" \
      --device cuda --role pool --output "$RUN_DIR/frozen"
  fi
fi
[ -f "$POOL_MANIFEST" ] || { echo "[ERROR] POOL_MANIFEST not found: $POOL_MANIFEST" >&2; exit 2; }
if ! stage_done "$RUN_DIR/validation/MANIFEST_CHECK.json"; then
  dial validate-manifest --manifest "$POOL_MANIFEST" --output "$RUN_DIR/validation"
fi

echo "[STAGE 2/6] cross-fit halves"
FOLDS="$RUN_DIR/folds"
if ! stage_done "$FOLDS/fold_1.json"; then
  retire "$FOLDS"
  dial make-crossfit --manifest "$POOL_MANIFEST" --dataset "$DATASET" --seed "$SPLIT_SEED" \
    --dev-fraction "$DEV_FRACTION" --output "$FOLDS"
fi

echo "[STAGE 3/6] encoder, learned decoders, tuning and decoding per seed and half"
for seed in "${SEED_ARRAY[@]}"; do
  for fold in 0 1; do
    target="$RUN_DIR/seed_$seed/fold_$fold"
    if stage_done "$target/PIPELINE.json"; then continue; fi
    retire "$target"
    echo "[SEED $seed | HALF $fold] $(date -Is)"
    dial pipeline --manifest "$FOLDS/fold_$fold.json" --dataset "$DATASET" --device cuda \
      --seed "$seed" --epochs "$EPOCHS" --quality-mode auto --config "$SOLVER_JSON" \
      --budgets "${BUDGET_ARRAY[@]}" --decoders all --decoder-epochs "$DECODER_EPOCHS" \
      "${EVAL_ARGS[@]}" "${DEV_ARGS[@]}" --output "$target"
  done
done

echo "[STAGE 4/6] union of both halves, membership and own-score tracks"
for seed in "${SEED_ARRAY[@]}"; do
  root="$RUN_DIR/seed_$seed"
  if ! stage_done "$root/union/MERGE.json"; then
    retire "$root/union"
    dial merge-crossfit --dataset "$DATASET" --manifests "$FOLDS/fold_0.json" "$FOLDS/fold_1.json" \
      --prediction-dirs "$root/fold_0/inference" "$root/fold_1/inference" --output "$root/union"
  fi
  for track in membership complete; do
    if ! stage_done "$root/evaluation_$track/EVALUATION.json"; then
      retire "$root/evaluation_$track"
      dial evaluate --dataset "$DATASET" --manifest "$root/union/manifest.json" --predictions "$root/union" \
        --role audit --track "$track" "${EVAL_ARGS[@]}" --output "$root/evaluation_$track"
    fi
  done
done

echo "[STAGE 5/6] paired statistics and comparison table"
STATS="$RUN_DIR/statistics"
mkdir -p "$STATS"
STAT_FILES=()
if [ "${#SEED_ARRAY[@]}" -ge 2 ]; then
  metrics=($STATS_METRICS)
  if [ "$DATASET" = coco ] && [ "$STATS_AP" = 1 ]; then
    metrics+=(AP)
  fi
  for metric in "${metrics[@]}"; do
    repeats="$STATS_REPEATS"
    if [ "$metric" = AP ]; then
      repeats="$STATS_AP_REPEATS"
    fi
    for budget in "${BUDGET_ARRAY[@]}"; do
      for method in "${METHOD_ARRAY[@]}"; do
        if [ "$method" = dialdet ]; then
          continue
        fi
        name="dialdet_vs_${method}_K${budget}_${metric}"
        result="$STATS/$name/PAIRED_STATISTICS.json"
        if ! stage_done "$result"; then
          runs=""
          for seed in "${SEED_ARRAY[@]}"; do
            if [ -n "$runs" ]; then
              runs="$runs,"
            fi
            runs="$runs{\"seed\": $seed, \"audits\": \"$RUN_DIR/seed_$seed/evaluation_membership/per_image_audits.json\", \"predictions\": \"$RUN_DIR/seed_$seed/union\"}"
          done
          printf '{"schema_version": 1, "method_a": "dialdet", "method_b": "%s", "budget": %s, "metric": "%s", "repeats": %s, "seed": 1, %s "runs": [%s]}\n' \
            "$method" "$budget" "$metric" "$repeats" "$STATS_COCO" "$runs" > "$STATS/$name.json"
          retire "$STATS/$name"
          dial paired-statistics --specification "$STATS/$name.json" --output "$STATS/$name"
        fi
        STAT_FILES+=("$result")
      done
    done
  done
else
  echo "[INFO] one encoder seed: paired statistics need at least two seeds"
fi
EVALUATIONS=() COMPLETE=()
for seed in "${SEED_ARRAY[@]}"; do
  EVALUATIONS+=("$RUN_DIR/seed_$seed/evaluation_membership/EVALUATION.json")
  COMPLETE+=("$RUN_DIR/seed_$seed/evaluation_complete/EVALUATION.json")
done
REPORT_ARGS=(--evaluations "${EVALUATIONS[@]}" --complete "${COMPLETE[@]}")
if [ "${#STAT_FILES[@]}" -gt 0 ]; then
  REPORT_ARGS+=(--statistics "${STAT_FILES[@]}")
fi
retire "$RUN_DIR/report"
dial decoder-report "${REPORT_ARGS[@]}" --output "$RUN_DIR/report"
cat "$RUN_DIR/report/COMPARISON.md"

echo "[STAGE 6/6] pack"
TAG="${OUT_TAG}_${RUN_NAME}_${RUN_ID}"
MINIMAL="$RUN_DIR/minimal"
rm -rf "$MINIMAL"
mkdir -p "$MINIMAL"
(
  cd "$RUN_DIR"
  for file in report/COMPARISON.md report/COMPARISON.json folds/fold_0.json folds/fold_1.json \
              seed_*/evaluation_*/EVALUATION.json seed_*/fold_*/PIPELINE.json seed_*/fold_*/tuning/DECODER_TUNING.json \
              seed_*/fold_*/decoder_models/DECODER_MODELS.json seed_*/fold_*/inference/INFERENCE.json \
              statistics/*/PAIRED_STATISTICS.json statistics/*.json; do
    if [ -f "$file" ]; then
      cp --parents "$file" "$MINIMAL/"
    fi
  done
)
for log in "$LOG_DIR/${SLURM_JOB_NAME:-dialdet_decoders}_${RUN_ID}.out" "$LOG_DIR/${SLURM_JOB_NAME:-dialdet_decoders}_${RUN_ID}.err"; do
  if [ -f "$log" ]; then
    cp "$log" "$MINIMAL/"
  fi
done
(cd "$RUN_DIR" && "$PYTHON" -m zipfile -c "$OUT_BASE/${TAG}_minimal.zip" minimal)
(cd "$OUT_BASE/$OUT_TAG" && "$PYTHON" -m zipfile -c "$OUT_BASE/${TAG}_full.zip" "$RUN_NAME")

echo "[DONE] table: $RUN_DIR/report/COMPARISON.md"
echo "[DONE] zips: $OUT_BASE/${TAG}_minimal.zip  $OUT_BASE/${TAG}_full.zip"
echo "[DONE] end=$(date -Is)"
