# Source-only three-epoch pilot (experimental, not the default)

This is an optional frozen-head selection experiment for labeled single-cell
embeddings, not end-to-end fine-tuning or a validated deployment rule.
Use CUDA and add scripts/ to PYTHONPATH. Split by donor upstream. Provide
finite unscaled features and row-aligned metadata with unique cell_index,
label, donor_id, assay and the chosen axis (assay or dataset_id).
Declare observed, unseen_assay or unseen_dataset before any target analysis.

```python
from train_shortlist import train_shortlist

plan, predictions = train_shortlist(
    x_train, train_meta, x_target, "dataset_id", "unseen_dataset", seed=41)
print(plan["choice"], plan["metrics"])
```

The pilot does not take x_target or its metadata. A single validation split
is chosen by source metadata only. For observed contexts, consider 12
25%-donor shuffle splits and retain validation contexts seen in training.
For unseen contexts hold out one or two whole source contexts and remove
all their donors. Retain at least half the source cells and two donors in
training. A scored context needs 20 cells, two donors, two labels and two
labels in common with training. Prefer two or more bins, more training
labels, two or more training contexts, validation fraction near .25,
then more training cells. These pilot screens do not authorize scientific
claims. No feasible validation: keep LC.

Fit each available arm with the same initialization (20261212), optimizer
and batches for three epochs. Always include LC and ERM. Align requires a
training label meeting 20 cells and five donors in two contexts. The two
projected arms apply the full training-only assay projection before LC
or Align, only at positive rank. Standardize and form the basis separately
inside the pilot and for the fresh 20-epoch winner. The utility is
0.5 × (worst-context BA + pooled BA) − donor MAE. MAE averages absolute
differences in predicted and annotated label fractions over the fixed
class list and donors on sampled cells, without sampling correction.
Switch only with a positive utility gain and ≥1 percentage point gain
in worst BA over LC, allowing at most 1 point loss in BA and 1 point
increase in MAE. None of these thresholds is optimized for a new task.

## Retrospective evaluation with private inputs

Use the same archives as AUTO_SCA.md and OVERALL_PERFORMANCE.md, under
DATA/{performance_tradeoff_20261212/refits,method_router_20261212/controls}.
AG here is the strict AG2 recipe directory containing manifest.json;
GATE contains extra/ archives and PAPER contains row_XX/seed_*.npz.
Use a new OUT. Do not mix files across runs or modify a frozen selector.
The GPU controls job fits missing **comparison** arms, not required by
the deployment call. Run the two workers in separate processes if desired.

```bash
inputs=(--data "$DATA" --paper "$PAPER" --ag "$AG" --fm "$FM" --gate "$GATE" --out "$OUT")
python scripts/run_shortlist.py "${inputs[@]}"
python scripts/shortlist_controls.py "${inputs[@]}"
python scripts/evaluate_shortlist.py "${inputs[@]}"
python scripts/summarize_shortlist.py --out "$OUT"
python scripts/check_shortlist_refit.py "${inputs[@]}"
python scripts/check_shortlist_duration.py "${inputs[@]}"
python scripts/summarize_shortlist_duration.py --out "$OUT"
```

- Evaluate one frozen choice per source. Strict folds use matched
  initializations across arms, five seeds and the original 20-epoch
  budget. For leave-one splits reuse one decision across final seeds;
  observed donor folds vary by seed. Non-projected and some projected
  20-epoch outcomes come from earlier matched caches. Check direct fresh
  fits with the refit script. Historical scores were known, not blinded.
- In summary.csv, 44 equally weighted Geneformer/scGPT rows use minimum
  bin BA per seed, then average over seeds and rows. The average BA is
  fold-size weighted. Contexts need ≥20 cells and ≥2 observed labels.
  Report AG2 separately as eight equal-weight holdouts, all test labels.
  Rows use percentages. In decisions.csv the per-fold scores are also
  percentages; overhead is a fraction in cell-epochs, not wall time.
  Inner metrics and raw seed-level records are fractions.
- short is the primary rule, unguarded and no_projection are diagnostics.
  lc_study uses LC, projecting only for unseen studies with positive
  source rank; regime additionally uses Align on supported study transfers.
  Fixed arms are reference fits; projection at rank zero is the identity.
  A fold-level top hit includes ties among admissible pilot candidates;
  that diagnostic is not a worst-context outcome or independent trial.
- The duration check is a post-hoc follow-up on colon and lymph node.
  It changes the length of the inner fit only, not the primary rule.
  Decisions and validation scores are not independent biological evidence.
