# Transfer of the AG2 preprocessing step to the original cell benchmark

This is a follow-up experiment, not part of the published methods. It tests
the [fixed assay projection](AG2_SUPPORT_PROJECTION.md) without AG2 features,
API calls, new validation searches or target-driven rank selection. This
is a test of a change to the frozen-feature pipeline, not encoder retraining.

## Scope and inputs

Use a fresh output directory. DATA must contain the original local artifacts:

* `paper_tables/{support_calibrated_main_benchmark,cross_tissue_intervention_benchmark}.csv`
  in the original order (8 marrow rows, 15 replication rows). Keep the task,
  model, context_field, split_type, and historical method_worst / method_gap columns.
* `cellxgene_support_calibrated_formal/TASK/MODEL/AXIS/seed_SEED/MODEL_AXIS_support_calibrated/`
  with summary.json, predictions.csv and leave_one_context_predictions.csv.
  The archive step verifies every expected rate using the saved test cells.
* `donor_abundance_consequence/{donor_label_abundance,donor_context_label_abundance,per_seed_summary}.csv`
  and `figure_source/figure5_intervention_consequence.csv` for the annotation-side
  abundance weights and original-case verification.
* FM points to the encoder directories containing the original frozen arrays
  and metadata.csv. Without --fm the path in each summary must still work.

Use the original task inventory; the case analyses address fixed rows by index.
These files include cell-level identifiers and are **not shared** here.
Do not reuse checkpoints across changed inputs, code or device configurations.

## Run

Run from the repository root with the paper environment and a CUDA-enabled
PyTorch build supporting graphs and fused AdamW (tested with 2.8). Use the
same DATA, FM and OUT settings throughout. The first and third commands are
CPU analyses. The second can be launched concurrently on separate GPUs
sharing an output directory on a filesystem supporting advisory locks.

```bash
python scripts/analyze_paper_projection.py --data "$DATA" --fm "$FM" --output "$OUT" --archive
python scripts/run_paper_projection.py --data "$DATA" --fm "$FM" --output "$OUT"
python scripts/analyze_paper_projection.py --data "$DATA" --fm "$FM" --output "$OUT"
```

Each of 115 row/seed checkpoints stores integer predictions, class dictionary,
split indices, rank, overlap counts, source and input hashes. Analysis checks
the ordered test partitions, training membership, fit provenance and all
original rows. Partial analysis is for progress only, not a complete result.

## Comparison

For seeds 20260612 through 20260616 use the archived donor folds and the
formal sorted context splits (at least 200 held-out cells, two held-out and
two training labels). Standardize on the source and estimate the same assay
basis as the AG2 study, even when withholding a dataset. Both arms have the
same method-specific initialization, sample order, 20 epochs, batch 1024,
head and losses. GroupDRO is checked in the original tables but not modified.

* **paper** reuses original split membership. Some original study/assay
  holdouts share donor IDs with other training contexts. This mode also
  preserves the historical SCA fallback to ungated penalties when a batch
  contains fewer than two eligible examples.
* **strict** excludes all matching donor IDs from other training contexts
  before standardization and gate construction. It suppresses unsupported SCA
  penalties. Matching raw IDs across studies is conservative; IDs can be
  reused. This changes both sample count and, for SCA, the fallback policy.
* **archive** is for verification only. GPU fits use vectorized losses,
  fused AdamW and CUDA graphs. They are not bit-identical to the archive.
  The gain calculation always subtracts a matched refit, not a historical
  score. Unit tests check ordering, penalty values and gradients.
* Worst BA and best-minus-worst gap are computed per seed before averaging.
  CV bins use pooled out-of-fold predictions, at least 20 cells and two
  labels. The main BA includes all true labels present in each scored bin.
  The secondary supported-only BA uses at least 20 cells and five donor
  IDs per evaluated label, two eligible labels per bin and two bins per
  extreme. This is a separate scoring sensitivity, not a training change.
  Mean BA is weighted by the test sample count of each fold/holdout.
  Use the formal refits throughout, not the separate search-run trade-off table.

Rows in `row_summary.csv` summarize five seeds. Raw rates are fractions;
`*_gain_pp` is in percentage points with positive meaning improvement
(including *reductions* of gaps or errors). `group_summary.csv` uses
unweighted task means, not independent replications. `archive_check.csv`
verifies historical table entries; `refit_check.csv` measures numerical
differences. The six abundance comparisons use the original covered donor
and donor/context source proportions, not raw capped cell frequencies.
`neutrophil.csv` uses 5,000 paired donor draws stratified by the two
disease groups. Its point estimates and intervals are in percentage points.
`nk` is the AG2-motivating NK recall in the 1b9d study, not the worst bin.

## Post-hoc follow-ups

The first seed motivated a strict check on the 6a270451 colon holdout
(Geneformer and scGPT) and Smart-seq2 lymph node (Geneformer). Run the
original public trainer on CPU for four LC conditions and, for colon,
add two ERM arms sharing the LC seed and initial weights:

```bash
for i in {0..14}; do
  python scripts/control_paper_projection.py --index "$i" --data "$DATA" --fm "$FM" --output "$OUT"
done
for i in {0..9}; do
  python scripts/match_paper_projection_erm.py --index "$i" --data "$DATA" --fm "$FM" --output "$OUT"
done
python scripts/summarize_paper_controls.py --data "$DATA" --fm "$FM" --output "$OUT"
```

In `fixed_context_controls.csv` all changes are **signed**, not gains.
The reference is untreated LC, except the two explicit contrasts:
`projection_given_erm` compares projected to unprojected ERM;
`weight_given_projection` compares projected LC to projected ERM.
The random orthonormal basis and top PCs use the conditional basis rank.
BA_supported uses eligible labels within the named context. BA_merged also
accepts either plasma or IgA plasma as plasma in the two-label colon subset,
without fitting again. All labels are dataset annotations, not independent
lineage validation. Percentile intervals resample donor IDs with replacement
5,000 times within each fixed holdout, then pool sampled cells by label;
seeds are held fixed. Invalid draws missing a required label are excluded
and the valid count is given. No correction for post-hoc context selection,
multiple comparisons, training uncertainty or correlated study reuse is implied.
