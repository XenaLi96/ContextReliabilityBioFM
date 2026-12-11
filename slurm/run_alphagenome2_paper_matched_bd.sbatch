#!/usr/bin/env bash
#SBATCH --job-name=ag2_paper_matched
#SBATCH --partition=zhanglab.p
#SBATCH --nodelist=galaxy
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --array=0-4%3
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:?Set research workspace}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set prepared output root}"
PYTHON_BIN="${PYTHON_BIN:?Set PyTorch environment}"
CONTEXT_AXIS="${CONTEXT_AXIS:-assay}"
CONTEXT_VALUE="${CONTEXT_VALUE:-BD Rhapsody Targeted mRNA}"
CONTROL_NAME="${CONTROL_NAME:-matched_init_bd}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
SEED=$((20260612 + SLURM_ARRAY_TASK_ID))
cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" ContextReliabilityBioFM/scripts/run_alphagenome2_paper_matched_bd.py \
  --output-dir "${OUTPUT_ROOT}" --seed "${SEED}" \
  --axis "${CONTEXT_AXIS}" --context "${CONTEXT_VALUE}" --control-name "${CONTROL_NAME}"
