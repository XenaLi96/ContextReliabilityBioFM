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

## Matched benchmark and stress tests

The follow-up uses the same 6 dual-study holdouts, five seeds, frozen
marrow features, development and validation splits and head initialization
for Geneformer, scGPT and the cached AG2 UMI cell encoder. Use the same
environment as above. Set AG to the AG2 strict paper recipe root, PREPARED
to the AG2 BD follow-up directory containing source_stratum_counts.csv, and
BENCH to a fresh private output directory. No API calls are needed.

```bash
for seed in {20260612..20260616}; do
  for key in paper05 paper07 ag_dataset_id_leave; do
    python scripts/benchmark_crl.py "${common[@]}" --ag "$AG" --out "$BENCH/matched" \
      --key "$key" --seed "$seed"
    python scripts/benchmark_crl.py "${common[@]}" --ag "$AG" --out "$BENCH/projected" \
      --key "$key" --seed "$seed" --projection-only
  done
  python scripts/check_crl_nk.py --ag "$AG" --prepared "$PREPARED" \
    --seed "$seed" --out "$BENCH/nk"
done
```

Optional pathology diagnostic: run the following from the working directory
where the TCGA summaries' relative paths resolve. REPO is the absolute
repository root. Supply the [pathology inventory](OVERALL_PERFORMANCE.md).

```bash
for model in conch hoptimus0 uni virchow2; do
  python "$REPO/scripts/check_crl_pathology.py" --data "$DATA" --model "$model" \
    --out "$BENCH/sites"
done
python "$REPO/scripts/summarize_crl_benchmark.py" --out "$BENCH" --pilot "$OUT"
```

`--pilot` checks paired outputs against the prior pilot; omit it if unavailable.
The summarizer expects complete files for each requested evaluation. It fails
closed if a pathology comparison becomes trainable: this particular summary
is a fallback-only analysis, not an estimate of intervention effectiveness.

- LC, SCA and GroupDRO use the paper's fixed objectives, same initialization,
  ordering, development set, and 20 epochs as the CRL baseline. GroupDRO here
  is CE plus maximum minibatch context CE (zero extra term with one group).
  CRL needs extra source cross-fitting, not the same total compute.
- Temperature scaling minimizes source OOF negative log likelihood with one
  positive scalar. Direct donor MAE uses the same OOF predictions, output
  mask, residual, norm constraint, steps and validation veto as CRL; only
  the objective changes. Raw controls bypass the veto (diagnostic only).
  The projection-only run is post-hoc sensitivity: it uses additional
  assay metadata on development donors only, not the held-out studies.
- Pair results: distortion is absolute monocyte contrast error, all_distortion
  averages over labels. MAE averages donor absolute errors across labels then
  studies. BA pools cells within the pair and worst takes the lower study BA.
  Report percentages and percentage points. In advantages.csv positive means
  CRL has smaller error. min_drop/max_drop remove each study's comparisons
  **from scoring**, with fits fixed; not an independent replication.
- NK is a selected historical failure, not the primary endpoint. Withhold
  study 1b9d and source-overlapping donors. Repeat paired comparisons using
  assay-stratified source mass and development-only projection controls;
  measure recall on 541 annotated NK cells, errors to B precursors and the
  NK minus monocyte abundance contrast across five donors.
- Pathology uses the original evaluation roster (25 patients and 8 per
  class), simultaneous two-site exclusion, 20/5 training support and a
  shared head per pair/seed. Count sign reversals after averaging estimates
  over seeds. Reference ties are reported, not reversals. Do not compare
  counts to leave-one-site logistic calibration as an intervention effect.

## Projection versus context metadata

Use the previous paths with a fresh private output directory AXES.
The main protocol reuses the same source split, validation and supervised
head, even when CRL's optional objective_context uses assay instead of study.
Projection arms use plain ERM after removing the span of within-label
donor-balanced offsets. Each label/context requires 20 cells and five donors.
No target metadata are used for fitting. Group-level sampling masses are
for abundance estimation and CRL only. The AG2 NK and BD cases are known
stress cases, not prospective data. BD holds out the entire targeted assay
and uses a study-stratified source validation split, not the historical
all-training-donor recipe.

```bash
for key in paper05 paper07 ag_dataset_id_leave nk bd; do
  for seed in {20260612..20260616}; do
    run=("${common[@]}" --ag "$AG" --prepared "$PREPARED" --key "$key" --seed "$seed")
    python scripts/check_projection_axes.py "${run[@]}" --out "$AXES/raw"
    python scripts/check_protected_projection.py "${run[@]}" --out "$AXES/protected"
  done
done
for extra in "" "--protected"; do
  python scripts/summarize_projection_axes.py --out "$AXES" $extra
  python scripts/check_projection_geometry.py --out "$AXES" --data "$DATA" \
    --fm "$FM" --ag "$AG" $extra
done
```

- Main arms: no projection, assay or study axis, random orthonormal directions
  matching assay rank, two centroid shuffles, and both CRL objectives. The
  shuffles permute donor/label/assay centroids among fixed slots within
  labels or within study and label, retaining original support. The study of
  each donor/label/assay block must be unique. One draw per seed and split;
  these are negative controls, not permutation tests. Moved = fraction that
  change assay, overlap = fraction of assay basis energy in each span.
- The separate exploratory protected arm removes only the part of the assay
  span orthogonalized against source lineage contrasts. Estimate one mean
  paired difference per label pair within study and assay, requiring five
  shared donors and 20 cells per label among them. Protecting these means
  need not protect held-out populations. Compare only to its own refits.
- In each summary, gains are positive for improvement. A pair is scored
  after averaging over seeds; pairs sharing studies are correlated. The
  lower of two study BAs is not the original leave-one worst BA. NK recall
  (recall) covers the selected subgroup; recall_NK covers the whole test.
  Distortion is absolute soft monocyte contrast error in pp. For NK/BD,
  MAE is the average absolute soft composition error over donors and classes.
- Lost = percent squared centroid distance removed within donor, study and
  assay, using labels with five or more cells. Geometry checks hold out a
  whole study and its donors, then compare complete two-assay by two-label
  grids (at least five cells per corner) within each held donor. Average
  fractional losses over edges, grids, then donors. This measures geometry
  of frozen features, not a validated biological or causal effect.

## Training-only replicated assay projection (exploratory)

A single preprocessing fit, no target assay or target labels required:

```python
from replicated_projection import fit_replicated  # scripts on PYTHONPATH

transform = fit_replicated(x_train, train_metadata)
z_train = transform.transform(x_train)
z_test = transform.transform(x_test)
```

Pass a cell-by-feature array and a row-aligned DataFrame with cell_index,
label, donor_id and assay. Separate train and test donors before fitting.
The caller trains one ordinary classifier on z_train. The transform uses
the training scaler even when no direction is eligible. Inspect
transform.diagnostics and transform.validation (pair audit records;
these are training checks, not held-out comparisons).

Start with the same 20 observed cells and 5 donors per label and assay.
Each assay pair needs two or more common eligible labels. For label y,
form the difference between assay-specific means of donor centroids.
For every pair of labels, measure agreement as the dot product of their
two shifts, expanding into four signed mean cross-products and excluding
same-donor terms separately in each. For each label require strictly
positive average agreement with the others, both overall and after
deleting any donor ID across all terms. Delete-one checks keep the
original eligible labels fixed. They do not establish independence or
give a p-value. A pair that passes contributes one vector: the mean of
the unit-length label shifts. Remove the span of the resulting vectors.
Shared shifts may encode study composition, not only acquisition effects.

### Reproduce with the private inputs described above

Use a new REP directory. Use CUDA for the cross-tissue transfer runner.
The comparison trains several matched heads for evaluation only. It reuses
identical subspaces; it does not choose between fits based on test scores.
The paper keys 08 through 22 use the 15 non-marrow strict archived rows.
Results on this previously examined data are retrospective.

```bash
cfg=("${common[@]}" --paper "$PAPER" --ag "$AG" --prepared "$PREPARED")
for key in paper05 paper07 ag_dataset_id_leave nk bd paper{08..22}; do
  python scripts/run_replicated_projection.py "${cfg[@]}" --out "$REP/raw" --key "$key"
done
for key in paper05 paper07 ag_dataset_id_leave nk bd; do
  python scripts/run_replicated_projection.py "${cfg[@]}" --out "$REP/span" --individual --key "$key"
done
for part in marrow transfer span; do
  python scripts/summarize_replicated_projection.py --out "$REP" --part "$part"
done
python scripts/check_projection_geometry.py --replicated --out "$REP" \
  --data "$DATA" --fm "$FM" --ag "$AG"
for task in assay__holdout{0..2} dataset_id__holdout{0..4}; do
  python scripts/check_replicated_ag2.py --ag "$AG" --task "$task" --out "$REP/ag2"
done
python scripts/check_replicated_ag2.py --out "$REP/ag2"
```

- ERM is the standardized baseline, assay the full source offset span,
  pooled the shared unit-mean directions before the stability check, and
  replicated after it. The additional span/stable_span analyses use all
  individual offsets for eligible multi-label pairs instead of their mean.
  Report them as post-hoc ablations. Ranks describe the removed space.
- Marrow pairs reuse the dual-study and stress protocols. Metrics are
  percentages or percentage points. In advantages tables positive is
  better. In transfer tables average row scores over seeds, keeping the
  scVI-style controls separate. Study-only policies predeclare the
  deployment axis; they do not infer it from embeddings.
- The post-hoc AG2 scope check includes all eight fixed contexts. It uses
  source study validation partitions and identical initialization across
  arms, including when holding out an assay. Average three matched-rank
  isotropic control draws per seed before aggregating. Report the six
  remaining contexts separately from the known NK and BD cases. No
  independent replication or lineage ground truth is implied.
