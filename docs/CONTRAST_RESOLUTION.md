# Contrast Resolution Learning (CRL, experimental)

This is an opt-in readout correction, not a manuscript baseline or a change to
backbone weights. It learns from source labels, context and donor metadata;
deployment does not need target labels, metadata or batch statistics.

## How it works

For each source context, average the joint true-label/prediction mass across
donors *before* conditioning on the true label. Within each donor and context
normalize the inverse sampling weights to sum to one. Support counts are
observed counts (20 cells and 5 donors), not expanded weights. For each
pair of contexts sharing labels i and j, standardize the true mix of i and j
at 50:50, then swap it to 55:45 versus 45:55 in both directions (delta=.10).
Read out i and j separately, without renormalizing the predicted probabilities
or suppressing mistakes into other labels. These are two-label mixtures, not
estimates of full tissue composition. Same-context controls are included for
the same label pairs.

For each readout let b be the between-context difference at 50:50 and g
the average of the two within-context slopes (mean readout on positives
minus mean readout on the other class). The two predicted contrasts are
b ± delta*g. The largest error relative to ±delta, divided by delta,
equals abs(b)/delta + abs(1-g). The objective is the **maximum** of that
quantity across supported queries. A constant predictor scores 1, not 0.

Reserve donors (~20% per predominant study) for source validation. Fit a
single deployable ERM head on development donors and three grouped
out-of-fold replicas to generate correction targets. Learn a zero-initialized
linear residual on standardized embeddings, with joint weight/bias norm
at most .5, on those out-of-fold logits. Adam, 60 full-batch steps, LR .002,
keep the smallest development risk including step 0. Only logits involved
in supported cross-context comparisons are updated; softmax can still
indirectly change other classes. If support, out-of-fold class coverage or
validation are inadequate, return ERM. Otherwise veto a candidate if overall
or worst source validation BA falls more than one percentage point below
the same baseline. The guard uses contexts with at least two labels for worst
BA and requires at least two such bins. This is not a target performance
guarantee. The correction is applied to the final development head, not an
ensemble of out-of-fold heads.

## API

With scripts on the Python path, aligned source arrays, and a PyTorch-enabled
paper environment:

```python
from contrast_resolution import Config, fit
from run_paper_projection import paper_args
import train_support_calibrated_interventions as tr

args = paper_args(tr, "dataset_id", "cpu")
model = fit(X_source, y_source, study_source, donor_source, args, seed=42,
            cfg=Config(delta=.10), mass=None)  # or inverse sampling fractions
prob = model.predict_proba(X_new)
label = model.classes[prob.argmax(axis=1)]
print(model.info)  # support, validation, decision and fallback reason
```

Use raw frozen features; scaling is internal. Remove overlapping donors before
calling fit. No target-based tuning. `arm="erm"` returns the paired baseline;
`arm="candidate"` is a diagnostic without the validation veto.

## Marrow experiment from repository root

Use the private [paper transfer inputs](PAPER_PROJECTION_TRANSFER.md), where
PAPER is the transfer output root, FM the frozen feature root, H5AD the
original marrow file with categorical donor_id, dataset_id and cell_type in
obs, and OUT a new private directory. These commands do not need API keys.

```bash
common=(--data "$DATA" --fm "$FM" --h5ad "$H5AD")
for row in 5 7; do
  for seed in {20260612..20260616}; do
    python scripts/run_contrast_resolution.py "${common[@]}" --paper "$PAPER" \
      --out "$OUT/fits" --row "$row" --seed "$seed" --device cpu
    python scripts/check_contrast_pairs.py "${common[@]}" --out "$OUT/pairs" \
      --row "$row" --seed "$seed" --device cuda
  done
done
python scripts/evaluate_contrast_resolution.py --data "$DATA" --fm "$FM" \
  --paper "$PAPER" --out "$OUT" --pairs
```

- Single holds: exact strict training membership, donor disjointness, cells
  weighted as in the paper for overall BA. Reconstruct composition on the
  covered donor strata using the archived annotation counts only. Soft =
  mean probabilities, hard = argmax. The cohort contrast is lymphoma minus
  normal; its error reduction is ERM absolute error minus CRL absolute error
  per seed, averaged over seeds. Reuse 5,000 paired stratified donor draws,
  conditional on fitted heads and selected tasks. Different sites may use
  different heads. No causal disease claims.
- Pair holds: hold out *both* studies and their donors; evaluate one shared
  head. Select evaluation pairs by observed monocyte and companion-label
  support; never use this roster to choose hyperparameters. Natural contrasts
  use all sampled label strata reweighted to source counts, not only the two
  classes used in artificial swaps. Average over pairs and seeds; repeated
  studies are not independent observations. This secondary check uses
  different hardware from the single-hold run; compare arms within protocols.
- Summary and endpoint tables use percentages or percentage points, except
  soft_swap_risk (dimensionless), active/accepted (fractions). Decision logs
  contain validation fractions. Private predictions and metadata stay local.
