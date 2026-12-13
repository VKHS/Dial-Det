#!/bin/bash
#SBATCH -A naiss2025-5-643-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --gpus=1
#SBATCH -t 7-00:00:00
#SBATCH -J dialdet_tables
#SBATCH -o /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.out
#SBATCH -e /nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls/logs/%x_%j.err
#
# Every table and result figure of the paper and its appendices, chained in one job:
#    1. manifests:   role manifests of every export (apply-roles); focal and 8k manifests of the detector run
#    2. settings:    per export and encoder seed, encoder training, local-rule tuning and inference at
#                    K in {10, 25, 50, 100, 200}; the two cross-fitted halves merged into one audit run
#    3. native:      native decoder of every export on its audit population
#    4. mechanisms:  factorial cells and removals R, T, N, P, A, M on the focal setting
#    5. comparison:  every decoder of Table 2 on the focal, COCO YOLOv8n and COCO Faster R-CNN encoders
#    6. risk:        24-policy collection on the calibration split, development scores, risk report
#    7. timing:      FP16 evidence and one pinned core on the focal audit split
#    8. diagnostics: certificates, workload, identity evidence, budgets, exact optimum, oracles, corruption
#    9. clone:       clone test of three objectives
#   10. dense:       dense-group test of every decoder
#   11. tables:      make-tables writes every table as Markdown, CSV and LaTeX
#   12. ledger:      tools/dial_values.py checks identities and orderings, writes values.tex, data blocks and figures
#   13. pack:        two zip files in the outputs folder: <tag>_minimal.zip and <tag>_full.zip
# Monitor:  tail -f <logs>/dialdet_tables_<jobid>.out   and   .err
# Resubmitting continues the run: finished trainings, inferences and diagnostics are kept.

set -euo pipefail
umask 0027

BASE="${DIAL_BASE:-/nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls}"
CODE_DIR="${DIAL_CODE_DIR:-$BASE/code/dialdet_reconstruction}"
VENV_DIR="${DIAL_VENV_DIR:-$BASE/code/venv_arrhenius_gh200}"
PYTHON="${DIAL_PYTHON:-$VENV_DIR/bin/python}"
OUT_BASE="$BASE/outputs"
LOG_DIR="$BASE/logs"
RUNNER="$CODE_DIR/run_dialdet_arrhenius.py"

STAGES="${STAGES:-manifests settings native mechanisms comparison risk timing diagnostics clone dense tables ledger pack}"
SEEDS="${SEEDS:-1 2 3 4 5}"
DEPLOYED_SEED="${DEPLOYED_SEED:-1}"
EPOCHS="${EPOCHS:-30}"
BUDGETS="${BUDGETS:-10 25 50 100 200}"
CORRUPTION="${CORRUPTION:-0 0.05 0.1 0.2 0.3}"
EXPORTS="${EXPORTS:-}"
TABLE_WORKERS="${TABLE_WORKERS:-8}"
WARMUP="${WARMUP:-20}"
TABLES_SPECIFICATION="${TABLES_SPECIFICATION:-$CODE_DIR/configs/tables.json}"
DETECTOR_SPECIFICATION="${DETECTOR_SPECIFICATION:-$CODE_DIR/configs/detectors.json}"
ROLES_SPECIFICATION="${ROLES_SPECIFICATION:-$CODE_DIR/configs/data_roles.json}"
DEPLOYED_CONFIG="${DEPLOYED_CONFIG:-$CODE_DIR/configs/ablations/full.json}"
DETECTORS_RUN="${DETECTORS_RUN:-$OUT_BASE/dialdet_detectors/detectors}"
ROLES_DIR="${ROLES_DIR:-$OUT_BASE/dialdet_data_roles/roles/roles}"
CROWDHUMAN_TRAIN_ODGT="${CROWDHUMAN_TRAIN_ODGT:-$BASE/data/CrowdHuman/annotation_train.odgt}"
CROWDHUMAN_EVALUATOR="${CROWDHUMAN_EVALUATOR:-$BASE/code/CrowdDetection}"
RISK_PROVENANCE="${RISK_PROVENANCE:-}"

OUT_TAG="dialdet_tables"
RUN_NAME="${RUN_NAME:-tables}"
RUN_ID="${SLURM_JOB_ID:-manual}"
RUN_DIR="$OUT_BASE/$OUT_TAG/$RUN_NAME"
RUNS="$RUN_DIR/runs"
mkdir -p "$RUN_DIR" "$RUNS" "$LOG_DIR"

echo "[JOB]  ${SLURM_JOB_NAME:-manual} id=${RUN_ID} host=$(hostname) start=$(date -Is)"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_tables}_${RUN_ID}.out"
echo "[LOGS] tail -f $LOG_DIR/${SLURM_JOB_NAME:-dialdet_tables}_${RUN_ID}.err"
echo "[RUN]  RUN_DIR=$RUN_DIR  STAGES=$STAGES  SEEDS=$SEEDS"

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

pinned() {
  echo "[PIN]  one CPU core, one BLAS thread"
  if command -v taskset > /dev/null 2>&1; then
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c "${PIN_CORE:-0}" "$PYTHON" -u "$RUNNER" "$@"
  else
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PYTHON" -u "$RUNNER" "$@"
  fi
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

"$PYTHON" - "$TABLES_SPECIFICATION" "$ROLES_SPECIFICATION" "$DETECTOR_SPECIFICATION" > "$RUN_DIR/exports.list" <<'PY'
import json
import sys
tables, roles, detectors = (json.load(open(path)) for path in sys.argv[1:4])
kinds = {name: entry["type"] for name, entry in roles["protocols"].items()}
sources = {entry["setting"]: entry for entry in detectors["settings"]}
seen = []
for setting in tables["settings"]:
    source = sources[setting["setting"]]
    if source["export"] not in seen:
        seen.append(source["export"])
        print("|".join([source["export"], source["protocol"], kinds[source["protocol"]], setting["dataset"]]))
PY
"$PYTHON" - "$TABLES_SPECIFICATION" > "$RUN_DIR/variants.list" <<'PY'
import json
import sys
spec = json.load(open(sys.argv[1]))
for name, variant in spec["mechanisms"]["variants"].items():
    print("|".join([name, variant.get("training", ""), variant.get("encoder", ""), json.dumps(variant.get("solver", {})),
                    "1" if variant.get("unit_mass") else "0", json.dumps(variant["retune"]) if "retune" in variant else ""]))
PY
FOCAL_EXPORT="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["focal"])' "$TABLES_SPECIFICATION")"
COMPARISON_EXPORTS="$("$PYTHON" -c 'import json,sys; t=json.load(open(sys.argv[1]))["table2"]; print(" ".join([t["export"]] + list(t["coco"])))' "$TABLES_SPECIFICATION")"
echo "[RUN]  focal=$FOCAL_EXPORT  comparison=$COMPARISON_EXPORTS"

selected() {
  [ -z "$EXPORTS" ] && return 0
  case " $EXPORTS " in
    *" $1 "*) return 0 ;;
    *) return 1 ;;
  esac
}

parts() {
  if [ -f "$RUN_DIR/manifests/$1/manifest.json" ]; then echo run; else echo fold_0 fold_1; fi
}

part_manifest() {
  if [ "$2" = run ]; then echo "$RUN_DIR/manifests/$1/manifest.json"; else echo "$RUN_DIR/manifests/$1/$2.json"; fi
}

register() {
  local root="$1" export="$2" source="$3"
  if [ "$(parts "$export")" = run ]; then
    dial register-run --manifest "$(part_manifest "$export" run)" --predictions "$root/run/$source" --output "$root/registered"
  else
    retire "$root/union"
    dial merge-crossfit --manifests "$(part_manifest "$export" fold_0)" "$(part_manifest "$export" fold_1)" \
      --prediction-dirs "$root/fold_0/$source" "$root/fold_1/$source" --output "$root/union"
    dial register-run --manifest "$root/union/manifest.json" --predictions "$root/union" --output "$root/registered"
  fi
}

checkpoint() {
  local variant="$1" seed="$2"
  if [ "$variant" = full ]; then
    echo "$RUNS/$FOCAL_EXPORT/seed$seed/run/training/calibrated.pt"
  else
    echo "$RUNS/mechanisms/$variant/seed$seed/run/training/calibrated.pt"
  fi
}

FOCAL="$RUN_DIR/manifests/$FOCAL_EXPORT/manifest.json"

echo "[STAGE 1/13] role manifests of every export"
if stage manifests; then
  while IFS='|' read -r export protocol kind dataset; do
    selected "$export" || continue
    target="$RUN_DIR/manifests/$export"
    if [ -f "$target/manifest.json" ] || [ -f "$target/fold_1.json" ]; then
      echo "[KEEP] $target"
      continue
    fi
    mkdir -p "$target"
    case "$kind" in
      focal|replicate)
        source="$DETECTORS_RUN/manifests/$protocol/manifest.json"
        require "$source" "role manifest of $export (detector job)"
        cp "$source" "$target/manifest.json"
        ;;
      crossfit)
        require "$ROLES_DIR/$protocol/ROLES.json" "role lists of $protocol (data-roles job)"
        require "$DETECTORS_RUN/exports/$export/manifest.json" "candidate pool of $export (detector job)"
        dial apply-roles --roles "$ROLES_DIR/$protocol/ROLES.json" --manifests "$DETECTORS_RUN/exports/$export/manifest.json" \
          --output "$target"
        ;;
    esac
  done < "$RUN_DIR/exports.list"
fi

echo "[STAGE 2/13] encoders, tuning and inference of the sixteen settings"
if stage settings; then
  while IFS='|' read -r export protocol kind dataset; do
    selected "$export" || continue
    for seed in $SEEDS; do
      root="$RUNS/$export/seed$seed"
      for part in $(parts "$export"); do
        if [ -f "$root/$part/PIPELINE.json" ]; then
          echo "[KEEP] $root/$part"
          continue
        fi
        retire "$root/$part"
        # shellcheck disable=SC2086
        dial pipeline --manifest "$(part_manifest "$export" "$part")" --seed "$seed" --epochs "$EPOCHS" --device cuda \
          --budgets $BUDGETS --decoders dialdet local greedy --in-process --output "$root/$part" < /dev/null
      done
      [ -f "$root/registered/RUN.json" ] || register "$root" "$export" inference < /dev/null
    done
  done < "$RUN_DIR/exports.list"
fi

echo "[STAGE 3/13] native decoders"
if stage native; then
  while IFS='|' read -r export protocol kind dataset; do
    selected "$export" || continue
    target="$RUNS/$export/native"
    if [ -f "$target/NATIVE_REPORT.json" ]; then
      echo "[KEEP] $target"
      continue
    fi
    manifest="$(part_manifest "$export" run)"
    [ "$(parts "$export")" = run ] || manifest="$RUNS/$export/seed$DEPLOYED_SEED/union/manifest.json"
    require "$manifest" "audit manifest of $export (stage settings)"
    retire "$target"
    dial native-report --manifest "$manifest" --role audit --detector "$export" --specification "$DETECTOR_SPECIFICATION" \
      --budgets 100 10 --output "$target" < /dev/null
  done < "$RUN_DIR/exports.list"
fi

echo "[STAGE 4/13] mechanisms on the focal setting"
if stage mechanisms; then
  require "$FOCAL" "focal manifest (stage manifests)"
  for seed in $SEEDS; do
    while IFS='|' read -r variant training encoder solver unit retune; do
      [ "$variant" = full ] && continue
      out="$RUNS/mechanisms/$variant/seed$seed"
      if [ -f "$out/registered/RUN.json" ]; then
        echo "[KEEP] $out"
        continue
      fi
      if [ -n "$training" ]; then
        if [ ! -f "$out/run/PIPELINE.json" ]; then
          retire "$out/run"
          dial pipeline --manifest "$FOCAL" --seed "$seed" --epochs "$EPOCHS" --device cuda --config "$CODE_DIR/$training" \
            --budgets 100 --decoders dialdet local greedy --in-process --output "$out/run" < /dev/null
        fi
        dial register-run --manifest "$FOCAL" --predictions "$out/run/inference" --output "$out/registered" < /dev/null
        continue
      fi
      model="$(checkpoint "$encoder" "$seed")"
      require "$model" "encoder $encoder, seed $seed"
      mass=()
      if [ "$unit" = 1 ]; then mass=(--unit-mass); fi
      if [ -n "$retune" ]; then
        if [ ! -f "$out/tuning/SOLVER_TUNING.json" ]; then
          retire "$out/tuning"
          dial tune-solver --manifest "$FOCAL" --checkpoint "$model" --config "$DEPLOYED_CONFIG" --retune "$retune" \
            --fixed "$solver" "${mass[@]}" --budget 100 --device cuda --output "$out/tuning" < /dev/null
        fi
        config="$out/tuning/solver.json"
      else
        mkdir -p "$out"
        config="$out/solver.json"
        recorded="$(dirname "$(dirname "$model")")/inference/INFERENCE.json"
        require "$recorded" "inference record of encoder $encoder, seed $seed"
        "$PYTHON" -c 'import json,sys; s=json.load(open(sys.argv[1]))["solver"]; s.update(json.loads(sys.argv[2])); json.dump({"solver": s}, open(sys.argv[3], "w"), indent=2)' \
          "$recorded" "$solver" "$config" < /dev/null
      fi
      retire "$out/inference"
      dial infer --manifest "$FOCAL" --checkpoint "$model" --config "$config" "${mass[@]}" --budgets 100 \
        --decoders dialdet greedy --role audit --device cuda --output "$out/inference" < /dev/null
      dial register-run --manifest "$FOCAL" --predictions "$out/inference" --output "$out/registered" < /dev/null
    done < "$RUN_DIR/variants.list"
  done
fi

echo "[STAGE 5/13] decoders of Table 2"
if stage comparison; then
  for export in $COMPARISON_EXPORTS; do
    for seed in $SEEDS; do
      root="$RUNS/comparison/$export/seed$seed"
      for part in $(parts "$export"); do
        out="$root/$part"
        if [ -f "$out/inference/INFERENCE.json" ]; then
          echo "[KEEP] $out"
          continue
        fi
        model="$RUNS/$export/seed$seed/$part/training/calibrated.pt"
        manifest="$(part_manifest "$export" "$part")"
        require "$model" "encoder of $export seed $seed $part (stage settings)"
        retire "$out"
        dial fit-decoders --manifest "$manifest" --seed "$seed" --output "$out/decoder_models" < /dev/null
        dial tune-decoders --manifest "$manifest" --checkpoint "$model" --decoders decoders \
          --decoder-models "$out/decoder_models" --budget 100 --in-process --device cuda --output "$out/tuning" < /dev/null
        pinned infer --manifest "$manifest" --checkpoint "$model" --role audit --budgets 100 --decoders all \
          --decoder-models "$out/decoder_models" --decoder-tuning "$out/tuning/DECODER_TUNING.json" \
          --precision fp16 --warmup "$WARMUP" --device cuda --output "$out/inference" < /dev/null
      done
      [ -f "$root/registered/RUN.json" ] || register "$root" "$export" inference < /dev/null
    done
  done
fi

echo "[STAGE 6/13] risk family on the calibration split"
if stage risk; then
  model="$(checkpoint full "$DEPLOYED_SEED")"
  require "$model" "deployed focal encoder (stage settings)"
  if [ ! -f "$RUNS/risk/collection/policy_records.json" ]; then
    retire "$RUNS/risk/collection"
    dial collect-risk --manifest "$FOCAL" --checkpoint "$model" --config "$DEPLOYED_CONFIG" --budget 100 --device cuda \
      --output "$RUNS/risk/collection" < /dev/null
  fi
  if [ ! -f "$RUNS/risk/development/development_scores.json" ]; then
    retire "$RUNS/risk/development"
    dial score-family --manifest "$FOCAL" --checkpoint "$model" --policy-records "$RUNS/risk/collection/policy_records.json" \
      --crowdhuman-annotations "$CROWDHUMAN_TRAIN_ODGT" --crowdhuman-evaluator "$CROWDHUMAN_EVALUATOR" --device cuda \
      --output "$RUNS/risk/development" < /dev/null
  fi
  if [ -n "$RISK_PROVENANCE" ]; then
    retire "$RUNS/risk/report"
    dial risk-report --policy-records "$RUNS/risk/collection/policy_records.json" \
      --development-scores "$RUNS/risk/development/development_scores.json" --provenance "$RISK_PROVENANCE" \
      --output "$RUNS/risk/report" < /dev/null
  else
    echo "[INFO] risk-report runs when RISK_PROVENANCE names the provenance file; Table F1 takes (rho, lambda) from the development scores"
  fi
fi

echo "[STAGE 7/13] latency of the focal audit split"
if stage timing; then
  out="$RUNS/timing/$FOCAL_EXPORT"
  if [ -f "$out/registered/RUN.json" ]; then
    echo "[KEEP] $out"
  else
    model="$(checkpoint full "$DEPLOYED_SEED")"
    require "$model" "deployed focal encoder (stage settings)"
    retire "$out"
    pinned infer --manifest "$FOCAL" --checkpoint "$model" --config "$DEPLOYED_CONFIG" --role audit --budgets 100 \
      --decoders dialdet --precision fp16 --warmup "$WARMUP" --device cuda --output "$out/inference" < /dev/null
    dial register-run --manifest "$FOCAL" --predictions "$out/inference" --output "$out/registered"
  fi
fi

echo "[STAGE 8/13] per-image diagnostics"
diagnose_once() {
  local run="$1" output="$2"
  shift 2
  if [ -f "$output/DIAGNOSTICS.json" ]; then
    echo "[KEEP] $output"
    return 0
  fi
  require "$run" "registered run"
  retire "$output"
  dial diagnose --run "$run" --output "$output" --budget 100 "$@" < /dev/null
}
if stage diagnostics; then
  # shellcheck disable=SC2086
  for seed in $SEEDS; do
    if [ "$seed" = "$DEPLOYED_SEED" ]; then
      diagnose_once "$RUNS/$FOCAL_EXPORT/seed$seed/registered/RUN.json" "$RUNS/$FOCAL_EXPORT/seed$seed/diagnostics" \
        --exact --oracles --corruption $CORRUPTION
    else
      diagnose_once "$RUNS/$FOCAL_EXPORT/seed$seed/registered/RUN.json" "$RUNS/$FOCAL_EXPORT/seed$seed/diagnostics"
    fi
  done
  diagnose_once "$RUNS/mechanisms/no_rescue/seed$DEPLOYED_SEED/registered/RUN.json" "$RUNS/mechanisms/no_rescue/seed$DEPLOYED_SEED/diagnostics"
  diagnose_once "$RUNS/mechanisms/no_mass_loss/seed$DEPLOYED_SEED/registered/RUN.json" "$RUNS/mechanisms/no_mass_loss/seed$DEPLOYED_SEED/diagnostics"
  # shellcheck disable=SC2086
  diagnose_once "$RUNS/mechanisms/no_transitivity/seed$DEPLOYED_SEED/registered/RUN.json" \
    "$RUNS/mechanisms/no_transitivity/seed$DEPLOYED_SEED/diagnostics" --corruption $CORRUPTION
  diagnose_once "$RUNS/mechanisms/no_price/seed$DEPLOYED_SEED/registered/RUN.json" "$RUNS/mechanisms/no_price/seed$DEPLOYED_SEED/diagnostics"
  diagnose_once "$RUNS/timing/$FOCAL_EXPORT/registered/RUN.json" "$RUNS/timing/$FOCAL_EXPORT/diagnostics"
fi

echo "[STAGE 9/13] clone test"
if stage clone; then
  for seed in $SEEDS; do
    for variant in unnormalized no_mass_loss dialdet; do
      out="$RUNS/clone/$variant/seed$seed"
      if [ -f "$out/CLONE.json" ]; then
        echo "[KEEP] $out"
        continue
      fi
      case "$variant" in
        unnormalized) model="$(checkpoint full "$seed")"; config="$RUNS/mechanisms/unit_mass/seed$seed/tuning/solver.json"; extra=(--unit-mass) ;;
        no_mass_loss) model="$(checkpoint no_mass_loss "$seed")"; config="$DEPLOYED_CONFIG"; extra=() ;;
        dialdet) model="$(checkpoint full "$seed")"; config="$DEPLOYED_CONFIG"; extra=() ;;
      esac
      require "$model" "encoder for the clone test ($variant, seed $seed)"
      require "$config" "solver for the clone test ($variant, seed $seed)"
      retire "$out"
      dial clone-test --manifest "$FOCAL" --checkpoint "$model" --config "$config" "${extra[@]}" --copies 1 2 4 8 \
        --budget 100 --device cuda --output "$out" < /dev/null
    done
  done
fi

echo "[STAGE 10/13] dense-group test"
if stage dense; then
  for seed in $SEEDS; do
    out="$RUNS/dense/seed$seed"
    if [ -f "$out/DENSE_GROUPS.json" ]; then
      echo "[KEEP] $out"
      continue
    fi
    require "$RUNS/comparison/$FOCAL_EXPORT/seed$seed/registered/RUN.json" "Table 2 run of seed $seed (stage comparison)"
    retire "$out"
    dial dense-groups --run "$RUNS/comparison/$FOCAL_EXPORT/seed$seed/registered/RUN.json" \
      --sizes 2 3 4 5 6 7 8 --decoder-models "$RUNS/comparison/$FOCAL_EXPORT/seed$seed/run/decoder_models" --output "$out" < /dev/null
  done
fi

echo "[STAGE 11/13] tables"
if stage tables; then
  retire "$RUN_DIR/tables"
  dial make-tables --runs "$RUNS" --specification "$TABLES_SPECIFICATION" --workers "$TABLE_WORKERS" \
    --output "$RUN_DIR/tables" < /dev/null
  cat "$RUN_DIR/tables/TABLES.md"
fi

echo "[STAGE 12/13] value ledger, data blocks and figures"
if stage ledger; then
  require "$RUN_DIR/tables/tables.json" "table values (stage tables)"
  retire "$RUN_DIR/ledger"
  "$PYTHON" -u "$CODE_DIR/tools/dial_values.py" --values "$RUN_DIR/tables/tables.json" \
    --specification "$TABLES_SPECIFICATION" --output "$RUN_DIR/ledger"
fi

echo "[STAGE 13/13] pack"
if stage pack; then
  TAG="${OUT_TAG}_${RUN_NAME}_${RUN_ID}"
  if [ -f "$RUN_DIR/tables/tables.json" ] && "$PYTHON" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("is_synthetic") is True else 1)' "$RUN_DIR/tables/tables.json" < /dev/null; then
    TAG="SYNTHETIC_$TAG"
  fi
  MINIMAL="$RUN_DIR/minimal"
  retire "$MINIMAL"
  mkdir -p "$MINIMAL"
  (
    cd "$RUN_DIR"
    mkdir -p tables ledger runs
    find tables ledger runs -type f \( -name 'TABLES.md' -o -name 'tables.json' -o -name 'TABLES.json' -o -name '*.csv' \
      -o -name '*.tex' -o -name '*.dat' -o -name 'LEDGER.*' -o -name 'values.json' -o -name '*.png' -o -name 'RUN.json' \
      -o -name 'DIAGNOSTICS.json' -o -name 'SOLVER_TUNING.json' -o -name 'solver.json' -o -name 'CLONE.json' \
      -o -name 'DENSE_GROUPS.json' -o -name 'NATIVE_REPORT.json' -o -name 'INFERENCE.json' -o -name 'MERGE.json' \
      -o -name 'LOCAL_TUNING.json' -o -name 'DECODER_TUNING.json' -o -name 'RISK_REPORT.json' \
      -o -name 'DEVELOPMENT_FAMILY.json' -o -name 'development_scores.json' \) > "$RUN_DIR/minimal.list"
    while read -r file; do
      case "$file" in
        *.previous_*) continue ;;
      esac
      cp --parents "$file" "$MINIMAL/"
    done < "$RUN_DIR/minimal.list"
    cp exports.list variants.list "$MINIMAL/"
  )
  for log in "$LOG_DIR/${SLURM_JOB_NAME:-dialdet_tables}_${RUN_ID}.out" "$LOG_DIR/${SLURM_JOB_NAME:-dialdet_tables}_${RUN_ID}.err"; do
    if [ -f "$log" ]; then
      cp "$log" "$MINIMAL/"
    fi
  done
  (cd "$RUN_DIR" && "$PYTHON" -m zipfile -c "$OUT_BASE/${TAG}_minimal.zip" minimal)
  (cd "$OUT_BASE/$OUT_TAG" && "$PYTHON" -m zipfile -c "$OUT_BASE/${TAG}_full.zip" "$RUN_NAME")
  echo "[DONE] zips: $OUT_BASE/${TAG}_minimal.zip  $OUT_BASE/${TAG}_full.zip"
fi
echo "[DONE] tables: $RUN_DIR/tables/TABLES.md  ledger: $RUN_DIR/ledger/LEDGER.md"
echo "[DONE] end=$(date -Is)"
