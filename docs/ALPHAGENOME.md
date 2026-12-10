# AlphaGenome 2 single-cell encoder extension

This extension audits only AlphaGenome 2's hosted single-cell autoencoder via
`encode_cells`. It does not benchmark DNA sequence predictions or variant
effects. No new experimental outcome is implied by providing this adapter.

## Access and installation

Use Python 3.11 or newer and install `requirements-alphagenome.txt` in an
isolated environment. The official API needs a dedicated AlphaGenome key.
Configure `ALPHA_GENOME_API_KEY` securely, or provide an owner-readable key
file outside the repository. Never put the key value in commands, logs,
source, results, or chat. No local GPU is required for hosted encoding.

Official access instructions:
https://www.alphagenomedocs.com/installation.html

## Prepare counts offline

The existing metadata schema is reused: `cell_index`, `donor_id`, `label`,
`assay`, and `dataset_id`. `cell_index` is a positional row in the source H5AD.
The extractor verifies metadata alignment, integer/nonnegative counts,
unique human Ensembl gene IDs, and output row order.

```bash
python scripts/extract_alphagenome2_cell_embeddings.py prepare \
  --h5ad path/to/bone_marrow.h5ad \
  --selected-cells-csv path/to/selected_cells.csv \
  --output-dir outputs/alphagenome2/prepared \
  --expected-cells 22047 --pilot-cells 128
```

Only counts and gene IDs are placed in the anonymous API input; donor,
target-label, disease, and context metadata remain in separate local files.
Original cells are not silently dropped. The documented model input is raw
UMI counts: non-UMI assays, such as Smart-seq2, require an explicitly named
out-of-contract sensitivity analysis and matched baseline restrictions.

## Validate and encode

```bash
python scripts/extract_alphagenome2_cell_embeddings.py encode \
  --prepared-dir outputs/alphagenome2/prepared \
  --output-dir outputs/alphagenome2/pilot --pilot --dry-run

python scripts/extract_alphagenome2_cell_embeddings.py encode \
  --prepared-dir outputs/alphagenome2/prepared \
  --output-dir outputs/alphagenome2/pilot --pilot --check-consistency
```

The first command validates the actual SDK serialization without network
requests. The second requires credentials and checks repeated/reordered
inputs. This engineering pilot is not a performance or support estimate.

After the pilot passes, use `encode` without `--pilot` to process the full
prepared cohort. Completed batches can be resumed only when input hashes,
SDK provenance, and batch layout agree. Outputs include the embedding NPZ,
aligned local metadata, request timings, and run status.

The current EncodeCells API does not expose a checkpoint selector. Record
this limitation, SDK version, and timing; a DNA model checkpoint name must
not be presented as a pinned cell-encoder version.

## Existing audit protocol

The helper below performs serialization, pilot consistency, full encoding,
then two-fold donor-grouped ERM CV with seed 20260612 on both assay and dataset
axes. Its leave-one runs additionally exclude all held-out-context donor IDs
from training (`--exclude-heldout-donors`). This opt-in guard is deliberately
not enabled by default in the generic legacy audit entry point.

```bash
bash scripts/run_alphagenome2_bone_marrow_audit.sh \
  outputs/alphagenome2/prepared outputs/alphagenome2/run
```

The helper retains full-cohort outputs as descriptive mixed-assay sensitivities,
then excludes Smart-seq2 before fitting new heads for the UMI-compatible
subset. Its report includes 5,000 joint donor-bootstrap intervals and support
counts at minimum donor thresholds 3, 5, and 8. These intervals condition on
fixed predictions and complete original labels; they are not adaptive-gap
significance tests or estimates of training-seed variability.

Review UMI provenance, label-context support, missing labels, and donor
overlap before making primary claims. Downstream grouped splits do not
exclude overlap with the encoder's CELLxGENE pretraining data.

Keep new-model tests in a separately declared statistical family, or rerun
the complete multiple-testing correction when merging with historical
results. Do not simply append new rows to the paper's 43/50 headline.

## Tests

`tests/test_alphagenome2_extraction.py` uses synthetic data and fake API
objects. Its values are not model results. SDK-specific tests are skipped
when the optional SDK is not installed; install the extra requirements to
run those tests too.
