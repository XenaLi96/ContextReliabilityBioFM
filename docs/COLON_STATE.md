# Colon tissue state: analysis plan (2026-12-16)

Fixed locally before fitting. Exploratory, not registered. Test a new label on the
cached TruDrop epithelial cells of [HTAN VUMC](https://cellxgene.cziscience.com/collections/a48f5033-3438-4550-8574-cdff3263fdfd).
Use only normal and tubular adenoma, only absorptive and goblet cells.
The target is the **source tissue annotation**, not malignant status of
a cell, individual diagnosis or progression. Discovery (DIS) and validation
(VAL) are two cohorts in one study, not different technologies.

- Primary: train on DIS, test on VAL with cell type as training context.
  Compare LC-Reweight and SCA-Align separately to ERM; GroupDRO as in the
  paper is a reference. Average each paired statistic over five seeds then
  equally over Geneformer V1 and scGPT. Also report every encoder and VAL
  to DIS as a secondary stress test. Both cell types seen in the source.
- Controls: for both directions fit each type separately with ERM and
  inverse label weights. For pooled training also include class balancing
  without cell-type weighting (LC with constant context). Never force
  dataset alignment with a single source cohort.
- Observed cohorts: pooled 4-fold out-of-fold donor CV, context = cohort,
  stratified by cohort and donor's available tissue states using a fixed
  20261216 seed. Hold all tissue states of a donor together. Primary subgroup
  for CV = cohort. No score-dependent tuning or selection.
- Use identical training inputs, seed and training-only scaling within each
  comparison. Frozen representations, paper_args (20 epochs, AdamW 0.001,
  batch 1024, seeds 20260612 through 20260616). Require 20 cells and 5 donors
  per state/context in training and at least two eligible contexts per state
  to align; log counts and do not relax. No test labels in fitting.
- Use 0.5 as the fixed decision threshold. For each fit compute cell-level
  pooled and per-context balanced accuracy (BA), worst = minimum, gap =
  maximum minus minimum, and AUROC. Average adenoma probabilities per
  donor x tissue state before donor-state AUROC and ordering. Ordering =
  proportion with adenoma strictly above normal among paired donors;
  also report equal-type averaging on donors with both types in both states.
  No specimen ID: these are donor-state means, not a per-lesion analysis.
- Paired 95% percentile intervals: 5,000 donor bootstraps (seed 20261216),
  stratified by cohort and tissue-state availability. Keep all cells of
  a donor together. Recompute the worst group on each draw and seed.
  Conditional on fixed fits, no correction across exploratory comparisons.
- Operational screen per method: worst BA gain >=3 percentage points (pp),
  lower CI >0, pooled BA and donor-state AUROC changes each >= -1 pp.
  Report gap change separately: a robustness gain alone does not show
  narrower disparity. Report failures and the class-only comparison even
  if a target method passes. No post-hoc model or threshold search.
