#!/usr/bin/env bash
#SBATCH --job-name=ag2_project
#SBATCH --partition=zhanglab.p
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --array=0-44%3
set -euo pipefail
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
"${PYTHON_BIN:?}" scripts/run_ag2_support_projection.py \
    --paper-root "${PAPER_ROOT:?}" --output-dir "${OUTPUT_ROOT:?}" --index "${SLURM_ARRAY_TASK_ID}"
