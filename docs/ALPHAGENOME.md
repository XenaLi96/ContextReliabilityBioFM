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

## Cached-embedding BD follow-up (no API key required)

`run_alphagenome2_bd_followup.py` adds training-only HVG/PCA controls and
matched-head interventions. Set `--project-root` to the research workspace
containing `data/alphagenome2_bone_marrow/` from the preceding audit. Output
data remain outside this repository; the following commands never call the
hosted model.

```bash
python scripts/run_alphagenome2_bd_followup.py prepare \
  --project-root /path/to/research-workspace \
  --source-h5ad /path/to/bone_marrow.h5ad --output-dir /path/to/followup
python scripts/run_alphagenome2_bd_followup.py linear \
  --project-root /path/to/research-workspace --output-dir /path/to/followup
python scripts/analyze_alphagenome2_bd_consequences.py markers \
  --project-root /path/to/research-workspace --output-dir /path/to/followup
python scripts/run_alphagenome2_bd_followup.py intervene \
  --project-root /path/to/research-workspace --output-dir /path/to/followup \
  --seed 20260612 --epochs 20 --device cuda
python scripts/analyze_alphagenome2_bd_consequences.py abundance \
  --project-root /path/to/research-workspace --output-dir /path/to/followup
python scripts/summarize_alphagenome2_bd_followup.py \
  --output-dir /path/to/followup
```

Repeat `intervene` for seeds 20260612 through 20260616; different seeds can
use independent GPUs. This stage needs PyTorch but not the AlphaGenome SDK.
Use `--resume --priority-bd` after an interruption. Each completed method is
validated against frozen test cell IDs, labels and donors, then skipped;
atomic checkpoints and a per-seed file lock prevent partial overwrites and
duplicate workers. Legacy checkpoint files are backed up under `before_resume`.
For long jobs on the configured UCI cluster, use
`slurm/run_alphagenome2_bd_followup.sbatch`, with the research workspace,
output directory and Python interpreter supplied through the documented
environment variables in that script. A dependent
`slurm/summarize_alphagenome2_bd_followup.sbatch` can run after the array.
Scheduler submissions are independent of the interactive tool session.
The original downstream CV cell IDs are frozen, and every leave-one split
excludes held-out donor identifiers. Inner validation is donor-disjoint and
uses training data only; it does not simulate an unseen assay.

The three controls share the same class-balanced logistic head. The primary
PCA fits gene selection, scaling and principal components on training cells.
The separately named `BD_panel_PCA_diagnostic` uses the *unlabeled* target
gene union to match feature coverage, so it is a transductive diagnostic,
not a training-only deployment baseline. No official scVI result is implied.

The intervention study shares the established projector/head across ERM,
LC-Reweight, SCA-Align and GroupDRO, with three training-only validation
trials and one full-training refit per method/seed/split. LC and SCA use
identical unclipped supervised weights in this controlled follow-up, rather
than historical SCA-only clipping. All candidates and chosen configurations
are saved, not just winners on test performance.

The support gate now explicitly abstains when a minibatch contains zero or
one supported cell; it never falls back to unsupported cells. Regression
tests cover this boundary. The consistency loss's first-other-context pairing
is vectorized without changing its value or gradient. Existing historical
predictions are not rewritten by these source fixes.

Marker scores reuse encoder input measurements and are not independent
biological validation. Modules need two detected prespecified markers;
unmeasured panel genes are not biological zeroes. Abundance reconstruction
corrects the original donor/label sampling caps using source stratum counts,
qualifies donor units by dataset/assay, and requires 90% stratum coverage.
It describes the six selected lineages, not all bone-marrow cell populations.
The abundance analysis ignores unfinished seed checkpoints.
The final summary requires all five completed seeds and saves paired donor
effect intervals plus a review PDF/PNG. Neither script modifies the paper.

## Tests

`tests/test_alphagenome2_extraction.py` uses synthetic data and fake API
objects. Its values are not model results. SDK-specific tests are skipped
when the optional SDK is not installed; install the extra requirements to
run those tests too.
