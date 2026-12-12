# Optional projection switch before fitting a head

This is an exploratory follow-up to the [paired projection study](PAPER_PROJECTION_TRANSFER.md).
It does **not** change any default in the original training scripts. Use raw,
frozen features, one metadata row per cell in feature order, and a
deployment regime specified before seeing deployment samples. No held-out
features, outcomes, class support or context names enter the switch.

```python
# Put scripts/ on PYTHONPATH. Choose the policy once for the evaluation.
from sca_entry import fit_sca_entry

gate = fit_sca_entry(x_train, train_meta, "dataset_id", "unseen_dataset",
                     policy="study_only")
print(gate.enabled, gate.diagnostics["reason"])
a = gate.transform(x_train)
b = gate.transform(x_test)
# Pass a and b to the usual downstream head in place of standardized
# features. The transform already includes the training StandardScaler.
```

Use `label`, `donor_id`, `assay` and (for study transfer or study CV)
`dataset_id`. The donor identifier must refer to a person, not a cell.
Split off the outer evaluation cohort and exclude its donors **before**
calling the function. Refit once per distinct training partition. Never
refit on test data or pick a rule by comparing test performance.

| Planned use | axis | deployment | study_only |
|---|---|---|---|
| New donors, known contexts | assay or dataset_id | observed | OFF |
| New assay | assay | unseen_assay | OFF |
| New study | dataset_id | unseen_dataset | ON only with a supported nonzero basis |

OFF means standardization alone. ON removes the span of within-label
assay centroid differences, weighting donors equally. At least one shared
label needs at least 20 cells **and** 5 donors per assay in at least two
training assays. Missing required metadata or a zero-dimensional basis
disables projection. Support permits fitting, not a guarantee of benefit.
If the deployment type is unknown, keep the original pipeline.

## Alternative policies

- `validation`: leave one training study out for study transfer, or use
  three donor folds for interpolation. Exclude validation donors from
  fitting and refit the scaler, basis and LC-balanced ridge probe per fold.
  Pool hits within supported label/context combinations. Require two
  labels and two contexts, at least +1 percentage point (pp) for the mean
  of the bottom quarter of recalls (rounded up), macro change at least
  -1 pp and no individual decline over 10 pp.
- `challenge` (CUDA, study transfer only): mask a training label/assay
  combination and exclude validation donors. If needed, hold out donors in
  two halves, still masking the entire combination. Require support for
  the label elsewhere and representation of the assay in the remaining
  data. Compare paired LC heads (fixed seed 20261212). Require two labels,
  two assays, at least +1 pp for the bottom quarter, positive macro gain
  and no per-assay mean decline over 10 pp.
- Both abstain on unseen assays and when evidence is insufficient. These
  are engineering tolerances, not significance thresholds. The benchmark
  also includes an independent geometric diagnostic (at most 10% loss of
  within-assay squared class separation, at least two eligible assays,
  study transfer only), always-on where feasible, and never-on.

## Reproduce the retrospective comparison

This requires the private local inputs to the paired study above and the
[AG2 study](AG2_SUPPORT_PROJECTION.md), including cached predictions,
strict fold manifests, donor abundance references and the ten-tissue
embedding tree. Use a new output directory, consistent package versions
for pandas hashes, CUDA for the paired LC fits and a single BLAS thread.
`AG` is the parent of `paper_recipe_20261210`, `bd_followup_20261210` and
`support_projection_20261212`; `PAPER` is the prior paired study output.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--data "$DATA" --fm "$FM" --ag "$AG" --paper "$PAPER" --output "$OUT")
python scripts/run_projection_gate_extra.py --fm "$FM" --output "$OUT"
python scripts/fit_projection_gate.py "${args[@]}"
python scripts/fit_projection_gate.py "${args[@]}" --challenge
python scripts/complete_gate_ag2_lc.py --ag "$AG" --output "$OUT"
python scripts/evaluate_projection_gate.py "${args[@]}"
```

Only the scorer joins source decisions to held-out predictions. It checks
training fingerprints, code hashes and strict paired references. One
decision applies to an entire outer split, not individual labels or test
examples. Recompute worst-context BA **after** routing per seed, then
average over seeds and rows. See `decisions.csv`, `by_holdout.csv`,
`per_seed.csv`, `rows.csv`, `summary.csv` and the separate `ag2.csv`
(supported-label BA by held-out context, a different endpoint).

Prior paper and AG2 results were known during rule development. In the
23-row retrospective check, the simple study-only policy improved mean
worst-context BA for LC by 1.28 pp, but by only 0.26 pp excluding colon.
The two validation policies did not improve this overall endpoint.
The additional five tissues gave little evidence of benefit. These results
do not establish a universal rule or externally validated gains.
