# Choosing one downstream head before training

This experimental selector is for **labeled frozen single-cell embeddings**.
For a separate test with identical splits across encoders, see
[embedding-only scores and matched controls](EMBEDDING_ROUTER.md).
It neither fine-tunes a foundation model nor determines the best method
from the model's name. It needs paired training features and metadata
(label, donor_id, and the intended context axis); assay is also needed for
the optional projection on study transfer. Use one row per cell, person-level
donor IDs and unscaled features. Split donors before calling it. Specify
deployment in advance: observed, unseen_assay, or unseen_dataset.

## One decision, one head

```python
# Put scripts/ on PYTHONPATH.
from regime_sca import choose_by_regime
from train_auto_sca import train_auto_sca

# Optional inspection, before target data are available. Fits no heads.
plan = choose_by_regime(x_train, train_meta, "dataset_id", "unseen_dataset")
print(plan.method, plan.reason, plan.features)

# Standalone call; selection is repeated cheaply, but only one head is fit.
plan, predictions = train_auto_sca(
    x_train, train_meta, x_target, "dataset_id", "unseen_dataset",
    rule="regime", seed=41, device="cuda", projection=False)
```

The standalone call passes the chosen recipe to the original 20-epoch
trainer. No target features enter the decision, scaler or basis. Target
features are for inference only. Neither a target label nor a target
context vector is required. Training on a single label is rejected.
Pass `projection=True` only for the previously defined
[study-only preprocessing policy](PROJECTION_SWITCH.md), not unconditional
projection. Its support is on assay; head support is on the task axis.

## Research alternatives (choose before evaluation)

- `regime` is a **post hoc** simple rule: prefer LC-Reweight unless
  transfer is to a new study and a training label occurs in at least
  two studies with 20 cells and 5 distinct donors in each. Then use
  SCA-Align with its original per-label gate. Missing donor/context
  metadata, fewer than two donors or one context gives ERM; this is not
  evidence for robustness. This rule is insensitive to embedding values
  when metadata and deployment are identical.
- `direct` uses no catalog. On standardized training embeddings, form
  equal-donor group centroids. For supported same-label pairs, subtract
  the estimated donor mean variances from squared inter-context distances.
  Compare the average excess distance per group with squared distance
  to the nearest other supported label in that context. Two shared,
  comparable labels and at least 25% of comparable groups over a 0.25
  ratio trigger SCA. Otherwise LC if the normalized effective sample size
  of inverse joint group weighting is below 0.80; else ERM.
- `transfer` requires a fitted `auto_sca.HistoricalSelector` as
  `selector=`. It uses a separate historical catalog of training descriptors
  (see `auto_sca.FEATURES`), a `row` ID for weighting, and historical
  paired BA changes against ERM in columns `label_context_reweight` and
  `sca_lite`. It fits two shallow regressors offline and prefers the
  simpler eligible choice within 0.5 percentage points of the largest
  predicted gain. History must exclude the current evaluation, its model,
  tissue and collections sharing donors. Do not update it on target scores.
  See `freeze_sca_decisions.py` for catalog construction and fallback.

The two initial rules failed to beat fixed LC on the original table. The
post hoc rule helped there but did not consistently transfer. Keep fixed
LC as a reference. These functions do not change the original pipeline.

## Retrospective replay

Use the [projection-switch inputs](PROJECTION_SWITCH.md), with `GATE` its
completed output directory, `PAPER` the preceding strict replay and `OUT`
a new directory. The private data, outputs and fitted catalogs are not
included. Use the same pandas version throughout for source fingerprints.
The controls and stress test require CUDA. Their multiple fits are only
for evaluating what would have happened with the other choices.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
common=(--gate "$GATE" --fm "$FM" --ag "$AG" --out "$OUT")
inputs=(--data "$DATA" --paper "$PAPER")
python scripts/complete_router_controls.py "${common[@]}"
python scripts/freeze_sca_decisions.py "${common[@]}" "${inputs[@]}"
python scripts/evaluate_sca_router.py "${common[@]}" "${inputs[@]}"
python scripts/stress_sca_router.py --fm "$FM" --ag "$AG" --out "$OUT"
python scripts/summarize_router_stress.py --out "$OUT"
```

Primary outputs: `decisions.csv` for direct/transfer, `catalog.json` for
history exclusions, `holdouts.csv` for actual heads including the post hoc
rule, and `rows.csv` and `summary.csv` for outcomes. Recompute worst
context after routing and before averaging the five seeds. The AG2
holdout endpoint is supported-label BA, not this worst-context statistic.
The original paper replay preserves method-specific seed offsets; the new
controls match initialization across methods. The scVI-style control is
not a foundation model and was originally learned on the tissue as a whole.

The separate stress test uses simultaneous multi-study holdouts, removes
overlapping donor IDs, and compares common-seed heads without projection.
Score each study with at least two labels and 20 cells; retain rows
with at least two scored studies. See `stress_rows.csv` and
`stress_excluded.csv`. This uses new splits, not external cohorts.
