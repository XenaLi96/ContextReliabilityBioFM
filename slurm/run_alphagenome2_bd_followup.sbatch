#!/usr/bin/env bash
#SBATCH --job-name=ag2_bd_followup
#SBATCH --partition=zhanglab.p
#SBATCH --nodelist=galaxy
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --array=0-4%4

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:?Set the research workspace path}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set the follow-up output path}"
PYTHON_BIN="${PYTHON_BIN:?Set the PyTorch environment Python}"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
SEED=$((20260612 + SLURM_ARRAY_TASK_ID))
cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" ContextReliabilityBioFM/scripts/run_alphagenome2_bd_followup.py \
  intervene --project-root "${PROJECT_ROOT}" --output-dir "${OUTPUT_ROOT}" \
  --seed "${SEED}" --resume --priority-bd
