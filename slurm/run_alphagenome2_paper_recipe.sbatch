#!/usr/bin/env bash
#SBATCH --job-name=ag2_paper_recipe
#SBATCH --partition=zhanglab.p
#SBATCH --nodelist=galaxy
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --array=0-9%3
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:?Set research workspace}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set prepared output root}"
PYTHON_BIN="${PYTHON_BIN:?Set PyTorch environment}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
SEED=$((20260612 + SLURM_ARRAY_TASK_ID % 5))
PROTOCOL=strict_paper
if (( SLURM_ARRAY_TASK_ID >= 5 )); then PROTOCOL=legacy_bd_sensitivity; fi
cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" ContextReliabilityBioFM/scripts/run_alphagenome2_paper_recipe.py train \
  --project-root "${PROJECT_ROOT}" --output-dir "${OUTPUT_ROOT}" \
  --protocol "${PROTOCOL}" --seed "${SEED}"
