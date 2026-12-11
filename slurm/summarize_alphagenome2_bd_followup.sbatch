#!/usr/bin/env bash
#SBATCH --job-name=ag2_bd_summary
#SBATCH --partition=zhanglab.p
#SBATCH --nodelist=galaxy
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:?Set the research workspace path}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set the follow-up output path}"
ANALYSIS_PYTHON="${ANALYSIS_PYTHON:?Set the analysis environment Python}"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
cd "${PROJECT_ROOT}"
"${ANALYSIS_PYTHON}" ContextReliabilityBioFM/scripts/analyze_alphagenome2_bd_consequences.py \
  abundance --project-root "${PROJECT_ROOT}" --output-dir "${OUTPUT_ROOT}"
"${ANALYSIS_PYTHON}" ContextReliabilityBioFM/scripts/analyze_alphagenome2_bd_consequences.py \
  disease --project-root "${PROJECT_ROOT}" --output-dir "${OUTPUT_ROOT}"
"${ANALYSIS_PYTHON}" ContextReliabilityBioFM/scripts/summarize_alphagenome2_bd_followup.py \
  --output-dir "${OUTPUT_ROOT}"
