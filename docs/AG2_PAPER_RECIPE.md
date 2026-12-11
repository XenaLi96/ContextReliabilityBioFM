# Fixed manuscript-recipe test of the AG2 cell encoder

This follow-up tests the existing intervention rather than inventing a loss or
selecting a model by target-context performance. It uses cached 256-dimensional
hosted **single-cell autoencoder** embeddings, not the AlphaGenome DNA model.
It makes no API calls. Cached data, predictions and donor metadata are not
distributed in this repository.

## Primary protocol

- Use the 21,531-cell UMI-compatible bone-marrow cohort.
- Exclude all held-out donor IDs from training, even across contexts.
- Declare **all** assays and datasets with at least two labels containing at
  least 20 cells and five donor IDs before running interventions. On the cached
  cohort this gives three assay and five dataset holdouts, plus two-fold donor
  CV for each axis. Eligibility uses support counts, never treatment gains.
- Retain the original formal fixed recipe: shared 256/128 MLP, dropout 0.15,
  AdamW 0.001, weight decay 0.0001, batch 1024, 20 epochs, seeds
  20260612--20260616, and the original loss strengths. There is no validation
  grid or test-side configuration selection in this experiment.
- Retain the implementation's weighting difference: LC-Reweight uses
  mean-normalized inverse label-context frequency; SCA-Align clips those weights
  at five and then renormalizes. Five is not a strict bound after renormalizing.
- Require 20 cells and five training donor IDs per label-context cell and at
  least two supported contexts for direct conditional alignment of a label.
- Use the corrected empty-support-minibatch abstention. This explicit boundary
  correction is the only objective-code difference from historical training;
  vectorized consistency is loss/gradient-equivalent to the historical pairing.
- Preserve historical per-method initialization seed arithmetic. The head
  capacity and budget are shared, but the methods do not start from identical
  parameter tensors. Five seeds therefore remain essential.

The source code and split arrays are frozen in the experiment directory before
training. Each method/task writes an atomic checkpoint; completed checkpoints
are validated against cell IDs, donor IDs, labels and training seeds on resume.

## Historical sensitivity, not deployment evidence

For the BD Targeted holdout only, also run the exact historical training source
on the full 22,047-cell cohort with context-only exclusion. Preserve the old
empty-support fallback, 516 non-UMI Smart-seq2 training cells, and any shared
donor IDs in other contexts. This reproduces a legacy implementation boundary;
its results must not support a donor-disjoint deployment or UMI-only claim.
It is a single-case sensitivity, not a reproduction of the entire old benchmark.

An additional **matched-initialization BD control** holds the strict cohort,
split, paper weights and fixed loss strengths unchanged but uses the original
Baseline initialization seed for all four methods. It reuses that exact fitted
Baseline and adds only three fits per seed. This separates the historical
method-specific initialization offsets from objective effects; all five seeds
are retained. Run `scripts/run_alphagenome2_paper_matched_bd.py --output-dir
"$OUTPUT_ROOT" --seed 20260612` after the corresponding primary BD Baseline
checkpoint exists. The immutable split/source manifest is shared; other
primary tasks may still be running.

Dataset `965386e9-1e4f-466d-bf59-ebdca4b66b9b` also receives this same
initialization control, using `--axis dataset_id --context` with that dataset ID
and `--control-name matched_init_dataset_965386e9`. This candidate was selected
after favorable preliminary three-seed results, so it is explicitly
**exploratory follow-up**, not independent validation or a preregistered
discovery. Positive and negative results from both controls are retained.

After the complete primary screen, healthy-donor dataset
`1b9d8702-5af8-4142-85ed-020eb06ec4f6` receives the same control because its
primary BA and donor-composition errors both improved. Use control name
`matched_init_dataset_1b9d8702`. This selection is also explicitly exploratory,
not an independent cohort replication. It is included alongside the
classification-only improvement and the unsuccessful BD case, never in place
of them.

## Outputs and interpretation

The summary retains every case, negative outcome, all-label BA,
support-eligible-label BA, per-label recall, per-seed worst BA and gap, weight
diagnostics, and source-sampling-corrected donor composition.

Paired intervals use 5,000 common donor resamples, after averaging correctness
across the five fixed fitted models within each cell. They describe donor
sampling conditional on those fits, **not** uncertainty over retraining seeds.
Per-seed gains and improvement counts are reported separately. There is no
FDR/significance claim. A descriptive exploratory candidate requires a mean BA
gain of at least one percentage point, a positive donor-CI lower bound, and
improvement in at least four of five seeds; it still requires independent
confirmation. Very-low-support failures are not promoted to strong examples.

Source annotations are a reference, not blinded biological validation.
Unresolved CELLxGENE pretraining overlap and the narrow selected-lineage cohort
remain limitations. Any BD NK/monocyte improvement cannot be attributed to
direct conditional alignment when only one training assay is support-adequate.

## Reproduction

The workspace must provide the cached full/UMI metadata and embeddings under
`data/alphagenome2_bone_marrow/run/`, the original training source at
`scripts/finetune_cellxgene_embedding_mitigation.py`, and the formal batch
configuration at `slurm/run_cellxgene_support_calibrated_formal.sbatch`.
`PROJECT_ROOT` below is that research workspace, not necessarily this code repo.

```bash
python scripts/run_alphagenome2_paper_recipe.py prepare \
  --project-root "$PROJECT_ROOT" --output-dir "$OUTPUT_ROOT"

python scripts/run_alphagenome2_paper_recipe.py train \
  --output-dir "$OUTPUT_ROOT" --protocol strict_paper --seed 20260612

python scripts/run_alphagenome2_paper_recipe.py train \
  --output-dir "$OUTPUT_ROOT" --protocol legacy_bd_sensitivity --seed 20260612

python scripts/summarize_alphagenome2_paper_recipe.py \
  --output-dir "$OUTPUT_ROOT" --source-counts "$SOURCE_COUNTS"
```

Repeat both training commands for all five seeds before summarizing. The
`slurm/` array and dependent CPU-summary templates require explicit local paths
and can be adapted to the local scheduler.
