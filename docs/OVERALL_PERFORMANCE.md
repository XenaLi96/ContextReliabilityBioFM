# Overall performance versus worst-context performance

These are paired comparisons of **heads on frozen features**, not of
end-to-end backbone fine-tuning or retention on unrelated tasks. Compare
each intervention to a supervised ERM MLP, not to an untrained classifier
or the separate logistic prevalence audit. Predictions and data are not
distributed.

## Inputs and execution

Use the [single-cell transfer caches](PAPER_PROJECTION_TRANSFER.md) for
PAPER including the archive, the [AG2 paper recipe](AG2_PAPER_RECIPE.md)
for AG, and the raw feature and metadata paths recorded in the twelve
TCGA image summaries under DATA/tcga_image_context_shift. Supply the
site_support and raw patient inventory CSVs in
DATA/pathology_prevalence_robustness. Run from the directory in which
relative paths in the TCGA summaries resolve. Use a new private output
directory (caches are resumable, not safe to reuse after input changes).

```bash
args=(--data "$DATA" --paper "$PAPER" --fm "$FM" --ag "$AG" --out "$OUT")
python scripts/refit_overall_performance.py "${args[@]}" --part cells --device cuda
python scripts/refit_overall_performance.py "${args[@]}" --part slides --device cpu
python scripts/evaluate_overall_performance.py "${args[@]}"
```

Repeat either refit command in workers on separate resources if needed:
one advisory lock per setting/seed, all three arms on the same device.
Use a single evaluator after both refits finish. For the original two
single-cell panels only, use --archive-only on the evaluator (no refits).
Optional --risk "$RISK" points to the [frozen risk decisions](ALIGNMENT_RISK.md)
for the 18 Geneformer/scGPT settings. This replays the unseen-encoder
gate and study-only rule, not a new selection based on test performance.
It checks the complete source matrix and metadata fingerprints.

## Comparison units

The formal paper archive has eight bone-marrow settings and fifteen
transfer settings, of which five are scVI-style controls. Verify all
184 reported gap and worst-BA estimates before using overall scores.
AG2 uses its own UMI data and two axes for donor CV and leave-one.
Score all annotated labels represented in the test fold, not the
restricted-label subsets from previous case studies.

The matched analysis uses original evaluation indices and strictly
removes overlapping donor IDs from training. It also uses common
initialization within each fold, training-only standardization and
the corrected empty-support behavior. Single-cell fits use the faster
CUDA trainer; the paper archive used different method-specific offsets
and optimizer numerics. These changes are joint sensitivity checks, not
an isolation of donor effects. No optional assay projection. The original
SCA recipe also clips weights, so its comparison with LC is not a pure
loss ablation.

The separate pathology experiment evaluates three molecular targets
across four encoders, holding out each site with at least 25 patients
and at least eight per class. One slide per patient, no patient in two
sites. Fit all remaining sites without calibration. Test sites are
fixed by the previous inventory, never by performance. The source
eligibility check uses at least 20 examples and five patients per
label/site in at least two sites. Partial support is common. Training
uses the same 20 epochs and batch limit of 1024, so each pathology epoch
is one full-batch update. The results are exploratory, not tuned
estimates of optimal pathology performance.

## Outputs

- seeds.csv contains fractions, paired percentage-point changes, split
  sizes and training-support checks. Each row of rows.csv averages five
  fixed seeds. summary.csv weights task settings equally; overlapping
  subsets must not be added. FM excludes the scVI-style control.
- avg is the test-size-weighted mean of within-fold BAs. macro_f1 uses
  true labels present in each fold and identical weights. accuracy is
  the fraction correctly classified. pooled is one BA on all evaluation
  predictions per seed. worst and gap use eligible contexts (at least
  20 samples and two labels) before averaging seeds. Positive changes
  are favorable except for gap. tradeoff counts higher worst BA but
  lower average BA; avg_drop_gt1 counts losses strictly over one point.
- lo_pp and hi_pp are the 2.5th and 97.5th percentiles for **average BA
  change only**, from 5,000 paired exponential multiplier draws at the
  donor/patient level. Reuse weights for repeated subject IDs in a
  modality across arms, folds, models and tasks. Keep fold sizes fixed
  and reweight class recalls within each fold. These describe uncertainty
  conditional on the fitted heads, cohorts and tasks. They do not measure
  retraining variability, adjust for multiplicity, demonstrate
  non-inferiority or guarantee retention on another task.
