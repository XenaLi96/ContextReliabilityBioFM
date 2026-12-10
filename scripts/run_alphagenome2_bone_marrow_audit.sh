#!/usr/bin/env bash
# Run only after offline preparation; never pass the API key value on the command line.
set -euo pipefail

PREPARED_DIR="${1:?Usage: script PREPARED_DIR OUTPUT_ROOT [PRIVATE_KEY_FILE]}"
OUTPUT_ROOT="${2:?Usage: script PREPARED_DIR OUTPUT_ROOT [PRIVATE_KEY_FILE]}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
KEY_ARGS=()
if [[ -n "${3:-}" ]]; then
  KEY_ARGS=(--api-key-file "$3")
fi

"${PYTHON_BIN}" "${SCRIPT_DIR}/extract_alphagenome2_cell_embeddings.py" encode \
  --prepared-dir "${PREPARED_DIR}" --output-dir "${OUTPUT_ROOT}/pilot" \
  --pilot --dry-run
"${PYTHON_BIN}" "${SCRIPT_DIR}/extract_alphagenome2_cell_embeddings.py" encode \
  --prepared-dir "${PREPARED_DIR}" --output-dir "${OUTPUT_ROOT}/pilot" \
  --pilot --check-consistency "${KEY_ARGS[@]}"
"${PYTHON_BIN}" "${SCRIPT_DIR}/extract_alphagenome2_cell_embeddings.py" encode \
  --prepared-dir "${PREPARED_DIR}" --output-dir "${OUTPUT_ROOT}/embeddings" \
  "${KEY_ARGS[@]}"

# This exact original cohort includes non-UMI Smart-seq2 cells: descriptive
# mixed-assay sensitivity, not a claim of failure within the UMI input contract.
for CONTEXT in assay dataset_id; do
  "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_cellxgene_embedding_audit.py" \
    --metadata-csv "${OUTPUT_ROOT}/embeddings/metadata.csv" \
    --embedding-file "${OUTPUT_ROOT}/embeddings/alphagenome2_cell_embeddings.npz" \
    --output-dir "${OUTPUT_ROOT}/full_cohort_strict/${CONTEXT}_erm" \
    --model-name alphagenome2_cell_encoder \
    --context-fields assay dataset_id \
    --mitigation-context-field "${CONTEXT}" \
    --leave-one-context-fields "${CONTEXT}" \
    --methods erm --n-folds 2 --seed 20260612 \
    --min-holdout-cells 200 --min-holdout-labels 2 --exclude-heldout-donors
done

"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_alphagenome2_audit.py" umi-subset \
  --embedding-dir "${OUTPUT_ROOT}/embeddings" --output-dir "${OUTPUT_ROOT}/umi_embeddings"
for CONTEXT in assay dataset_id; do
  "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_cellxgene_embedding_audit.py" \
    --metadata-csv "${OUTPUT_ROOT}/umi_embeddings/metadata.csv" \
    --embedding-file "${OUTPUT_ROOT}/umi_embeddings/alphagenome2_cell_embeddings.npz" \
    --output-dir "${OUTPUT_ROOT}/umi_compatible_strict/${CONTEXT}_erm" \
    --model-name alphagenome2_cell_encoder --context-fields assay dataset_id \
    --mitigation-context-field "${CONTEXT}" --leave-one-context-fields "${CONTEXT}" \
    --methods erm --n-folds 2 --seed 20260612 \
    --min-holdout-cells 200 --min-holdout-labels 2 --exclude-heldout-donors
done
"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_alphagenome2_audit.py" report \
  --run-root "${OUTPUT_ROOT}" --output-dir "${OUTPUT_ROOT}/summary" --n-bootstrap 5000
