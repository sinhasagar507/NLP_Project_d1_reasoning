#!/usr/bin/env bash
set -euo pipefail

# ── Resolve paths ───────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
EVAL_SCRIPT="${REPO_ROOT}/eval/eval_sft_task2.py"
OUTROOT="${REPO_ROOT}/eval/results/eval_sweep_4datasets"

# ====== USER SETTINGS ======
BASE_MODEL="GSAI-ML/LLaDA-8B-Instruct"
SFT_CKPT="${REPO_ROOT}/eval/sft_checkpoints/llada_mix_temp07/checkpoint-942"  # PUT REAL STEP!

DATASETS=("gsm8k" "logiqa" "gpqa_diamond")
STEPS=(16 32 64 256)

GENLEN=256
BATCH=4
BLOCKLEN=32
TEMP=0.0
CFG=0.0
NPROC=1

# Behavior knobs
MAX_RETRIES="${MAX_RETRIES:-2}"  # retry failed jobs this many times
FORCE="${FORCE:-0}"              # set FORCE=1 to ignore DONE markers and re-run
# ====== END USER SETTINGS ======

if [[ ! -f "${EVAL_SCRIPT}" ]]; then
  echo "[error] eval script not found at ${EVAL_SCRIPT}"
  exit 1
fi

# ---- helpers ---------------------------------------------------------------
BAR_WIDTH=40
# only SFT variant runs now
TOTAL=$(( ${#DATASETS[@]} * ${#STEPS[@]} ))

draw_bar () {
  local done=$1 total=$2 width=$3
  local perc=0
  if (( total > 0 )); then
    perc=$(( 100 * done / total ))
  fi
  local filled=0
  if (( total > 0 )); then
    filled=$(( width * done / total ))
  fi
  local empty=$(( width - filled ))
  printf "\r["
  printf "%0.s#" $(seq 1 $filled)
  printf "%0.s-" $(seq 1 $empty)
  printf "] %3d%%  (%d/%d)" "$perc" "$done" "$total"
}

is_done () {
  local outdir="$1"
  if [[ -f "${outdir}/DONE" ]]; then
    return 0
  fi
  shopt -s nullglob
  local files=("${outdir}"/*_generations.json)
  if (( ${#files[@]} > 0 )) && [[ -s "${files[0]}" ]]; then
    return 0
  fi
  return 1
}

run_one () {
  local variant="$1" dataset="$2" steps="$3"
  local outdir="${OUTROOT}/${variant}/${dataset}/g${GENLEN}_s${steps}"
  mkdir -p "$outdir"

  if [[ "$FORCE" != "1" ]] && is_done "$outdir"; then
    echo "[skip] ${variant}/${dataset} steps=${steps} already DONE"
    return 0
  fi

  local ckpt_arg=()
  if [[ "$variant" == "sft" ]]; then
    ckpt_arg=(--checkpoint_path "${SFT_CKPT}")
  fi

  echo
  echo "[run] ${variant} | ${dataset} | steps=${steps} | gen_len=${GENLEN}"
  echo "      logs → ${outdir}/run.log"

  local attempt=0
  while (( attempt <= MAX_RETRIES )); do
    set +e
    # line-buffer so tqdm shows live; pass --resume_state for within-job resume
    stdbuf -oL -eL torchrun --nproc_per_node="${NPROC}" "${EVAL_SCRIPT}" \
      --model_path "${BASE_MODEL}" \
      "${ckpt_arg[@]}" \
      --dataset "${dataset}" \
      --batch_size "${BATCH}" \
      --gen_length "${GENLEN}" \
      --block_length "${BLOCKLEN}" \
      --diffusion_steps "${steps}" \
      --temperature "${TEMP}" \
      --cfg_scale "${CFG}" \
      --output_dir "${outdir}" \
      --resume_state "${outdir}/state.json" |& tee "${outdir}/run.log"
    code=$?
    set -e

    if [[ $code -eq 0 ]] && is_done "$outdir"; then
      date > "${outdir}/DONE"
      return 0
    fi

    echo "[warn] Job failed (exit=${code}) or output missing; attempt $((attempt+1))/${MAX_RETRIES}"
    attempt=$((attempt+1))
    sleep 5
  done

  echo "[fail] ${variant}/${dataset} steps=${steps} after ${MAX_RETRIES} retries"
  return 1
}

# Pre-count DONE to initialize progress bar on resume (only sft)
DONE_COUNT=0
for ds in "${DATASETS[@]}"; do
  for s in "${STEPS[@]}"; do
    outdir="${OUTROOT}/sft/${ds}/g${GENLEN}_s${s}"
    if is_done "$outdir"; then
      DONE_COUNT=$((DONE_COUNT+1))
    fi
  done
done
draw_bar "$DONE_COUNT" "$TOTAL" "$BAR_WIDTH"

echo
echo "[info] Eval script: ${EVAL_SCRIPT}"
echo "[info] Base (kept for reference): ${BASE_MODEL}"
echo "[info] SFT:         ${SFT_CKPT}"
echo "[info] Datasets:    ${DATASETS[*]}"
echo "[info] Steps:       ${STEPS[*]}"
echo "[info] GENLEN:      ${GENLEN}, BLOCKLEN: ${BLOCKLEN}, BATCH: ${BATCH}"
echo "[info] Resuming… already done: ${DONE_COUNT}/${TOTAL}"
echo

# Only run SFT variant
for ds in "${DATASETS[@]}"; do
  for s in "${STEPS[@]}"; do
    run_one "sft" "$ds" "$s" && DONE_COUNT=$((DONE_COUNT+1))
    draw_bar "$DONE_COUNT" "$TOTAL" "$BAR_WIDTH"
  done
done

echo
echo
echo "[done] Outputs under ${OUTROOT}. To force re-run, delete 'DONE' files or run: FORCE=1 bash $(basename "$0")"
