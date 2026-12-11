#!/usr/bin/env bash
#SBATCH --job-name=ag2_paper_summary
#SBATCH --partition=zhanglab.p
#SBATCH --nodelist=galaxy
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:?Set research workspace}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set experiment output root}"
PYTHON_BIN="${PYTHON_BIN:?Set analysis Python}"
SOURCE_COUNTS="${SOURCE_COUNTS:?Set uncapped donor-label stratum counts CSV}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" ContextReliabilityBioFM/scripts/summarize_alphagenome2_paper_recipe.py \
  --output-dir "${OUTPUT_ROOT}" --source-counts "${SOURCE_COUNTS}"
