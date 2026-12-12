# Exploratory source-only projection in the AG2 cell-encoder audit

This is a **new, optional preprocessing step**, not a result of the unchanged
manuscript methods. It operates on frozen cell embeddings, not DNA predictions.
It uses the outputs of [the strict paper recipe](AG2_PAPER_RECIPE.md), including
all three matched controls. No model downloads or remote calls are made.

## Question and scope

Inspect baseline recall by held-out dataset × assay × label, or by held-out
assay × dataset × label. Keep rows with 20 cells and five donor IDs; retain
smaller rows separately in the inventory. The exploratory focus is annotated
CD16-positive CD56-dim NK cells in the 10x 5-prime v1 slice of the held-out
healthy dataset starting with 1b9d8702. This is a study holdout, **not**
an unseen-assay test. The same assay is present for other labels in training.
The original baseline predictions informed the choice of case. Clinical and
demographic splits were inspected too. Do not interpret the selected effect
as a preregistered discovery, a biological abundance claim, or an unbiased
estimate of benefit over contexts.

## Modification

1. Fit the original standardizer on the training split only.
2. For each annotated lineage and assay with at least 20 cells from at least
   five training donor IDs, compute a mean embedding per donor, then equally
   average donor means. Require at least two eligible assays per lineage.
3. For each such lineage, difference the assay centroids against the first
   eligible assay. Let the rows of Q be an orthonormal basis of the span of
   these differences, obtained by SVD. Replace each standardized row x with
   x - (x Qᵀ) Q. If no directions are identified, preserve x. No target batch
   statistics or target labels enter this fit. There is no rank search.
4. Feed these features to the unchanged ERM, LC-Reweight or SCA-Align
   training code. Their supervised weights and SCA loss use the **original
   split axis**, e.g. dataset rather than assay for dataset holdouts. The
   added projection uses assay metadata regardless of split axis. The same
   cell, donor exclusion, initialization seed and training budget are used
   within a comparison.

The projection assumes the shifts estimated for supported lineages can carry
over to other lineages. It is not direct cross-assay NK alignment in the
selected case: NK does not have two supported training assays. The estimated
directions may encode cohort differences and biology. Removing them can do
harm, especially when the target assay itself is absent. Do not select this
step using held-out labels. A prospective deployment policy would require
separate validation on appropriate training studies.

## Reproduction

Use the frozen paper-recipe directory as PAPER_ROOT and a new directory as
OUTPUT_ROOT. PREPARED is the earlier BD follow-up's prepared directory
containing source_stratum_counts.csv. Run from the repository root in the
training environment, without Python optimization (assertions validate
provenance and split membership). For an array job, the included Slurm
template expects these roots and PYTHON_BIN to be exported.

```bash
for i in {0..44}; do
  python scripts/run_ag2_support_projection.py --paper-root "$PAPER_ROOT" \
    --output-dir "$OUTPUT_ROOT" --index "$i"
done
for seed in {20260612..20260616}; do
  python scripts/control_ag2_projection_rank.py --paper-root "$PAPER_ROOT" \
    --output-dir "$OUTPUT_ROOT" --seed "$seed"
done
python scripts/summarize_ag2_support_projection.py --paper-root "$PAPER_ROOT" \
  --output-dir "$OUTPUT_ROOT" --prepared "$PREPARED"
```

Indices 0–14 are the healthy, BD and lymphoma tasks (original seeds). Indices
15–19 refit **all** methods on the healthy task using five additional seeds,
with the same cohort. Indices 20–44 check the remaining five holdouts using
the baseline and projected ERM and LC. The standalone secondary rank control
repeats LC with no projection, a random subspace per seed, removal of the top
source PCs, and the conditional projection. Rank is shared, not variance removed.
This sensitivity was added after the first results and is summarized separately.

## Reading the output

- `discovery.csv` and `same_cells_baseline.csv`: search inventory and the
  original same-cell baseline comparison against donor-grouped CV. The latter
  uses different training sets and is descriptive.
- `per_seed.csv`, `contrasts.csv`: old, fresh, and pooled seeds. All deltas
  are **method minus reference**, so decreases are favorable for errors.
  BA uses supported test labels only. Focus BA averages NK and classical
  monocyte recall, not the full-dataset label set. Seed-averaged cell hits
  yield pooled recall; precision uses pooled predicted counts.
- `composition.csv`, `donor_parts.csv`, `confusion.csv`: predictions
  poststratified to uncapped counts within study/donor/assay/annotated label.
  Sum counts across assay units before computing donor fractions. MAE equally
  weights donors and six selected lineages, not the entire marrow. Reference
  labels are used only to score and correct the evaluation sampling design.
- `exploratory_nk_minus_monocyte.csv`: post hoc donor-mean NK minus monocyte
  contrast. Distortion is the mean of absolute per-seed errors. The sign
  refers to an observed reference, not an established population ordering.
- Intervals use 5,000 paired donor bootstrap draws, conditional on fitted
  models. BA draws missing a required label are discarded. Five new seeds test
  stochasticity, not independent donors. No multiplicity or selection correction.
- `rank_controls.csv` and `checks.csv`: rank ablation and primary job ledger.
  The latter excludes separately executed rank controls. No data are distributed.
