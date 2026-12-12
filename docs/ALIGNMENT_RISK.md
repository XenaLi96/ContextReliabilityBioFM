# Alignment Risk Gate (experimental)

Can a frozen training matrix alone warn that switching from LC-Reweight to
SCA-Align would lower balanced accuracy? In this audit it **did not reliably
do so**. This optional policy does not change the paper defaults. An
abstention, a support veto and a high-risk prediction are different events.

## Use one downstream fit

```python
# With scripts/ on PYTHONPATH. History is an independent DataFrame, not the
# incoming task. Keep whole tissues with overlapping donor IDs out of it.
from alignment_risk_gate import AlignmentRiskGate, sensitivity
from train_auto_sca import train_auto_sca

gate = AlignmentRiskGate(history)                  # offline, once
vote = gate.vote(x_train)                         # X only, no target data
turnover = sensitivity(x_train)                    # no history, diagnostic only
plan = gate.plan(x_train, train_meta, "assay")     # training support can veto
plan, pred = train_auto_sca(
    x_train, train_meta, x_target, "assay", "unseen_assay",
    rule="alignment_risk", selector=gate, seed=41,
)
```

Provide raw finite features, aligned rows and donor-disjoint partitions.
The last call fits only the selected head, with the training scaler and
projection off. The metadata fields are label, donor_id and the context
axis (assay or dataset_id). Conditional support requires at least one
label with at least 20 cells and five donors in each of at least two
training contexts. The support check is not an embedding feature.

History contains tissue, Boolean admissible, the ten X_KEYS from
embedding_router.geometry on source-standardized data, and paired
five-seed mean BA fractions base (LC) and align (SCA). The caller must
select unrelated historical data **before** constructing the gate. For
the new-encoder control also withhold all examples of the incoming
backbone. The model name is not a feature. Scores are heuristic, not
calibrated probabilities. An empty history with the schema fails closed.

- Standardize geometry with equal tissue mass; weight historical rows by
  exp(-mean squared standardized distance / 2). Add one tissue of global
  prior mass. Estimate frequency of losses of at least two percentage
  points (pp) and mean utility, clipping gains at ±10 pp and doubling
  the cost of losses of at least 2 pp.
- Require at least three tissues, effective tissue count at least two,
  risk at most 0.15, positive utility, and positive mean gain in at least
  two thirds of leave-one-tissue-out recalculations at fixed feature scale.
  Otherwise fall back to LC. Read vote.reason to distinguish these checks.
- The history-free control measures 10-neighbor turnover after deleting
  the top standardized principal direction. The diagnostic closes above
  10% turnover. This perturbation is not the SCA objective.

## Reproduce the audit

Use the previous [embedding audit](EMBEDDING_ROUTER.md) as ARCHIVE;
HISTORY is the prior method-selection directory. The same private
embedding, projection, split and control caches are required. OUT must be
a new directory. Use the same NumPy/pandas environment throughout, and
a CUDA GPU for the two paired training controls. No inputs are downloaded.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--gate "$GATE" --fm "$FM" --ag "$AG" --history "$HISTORY"
      --archive "$ARCHIVE" --out "$OUT" --paper "$PAPER" --data "$DATA")
python scripts/freeze_alignment_risk.py "${args[@]}"
python scripts/stress_alignment_risk.py "${args[@]}"
python scripts/evaluate_alignment_risk.py "${args[@]}" --with-fresh
python scripts/audit_identical_embeddings.py "${args[@]}"
python scripts/match_alignment_axes.py "${args[@]}"
python scripts/summarize_alignment_checks.py "${args[@]}"
```

The first script freezes source votes before new fits. Retrospective
outcomes were known from earlier studies. Archive-only scoring can skip
stress_alignment_risk and omit --with-fresh (archive_ prefix). Use the
full sequence for the swap and matched-seed checks. Do not reuse cached
controls after changing the training recipe or split selection.

## Reading the results

- detail.csv: leave = 96 matched Geneformer/scGPT holdouts, two decisions
  each, including the paper_leave_subset of 90 decisions. Each holdout
  uses five-seed mean BA over labels present. cv, block, matched and
  new_assay are separate checks, not independent replicates.
- fresh = 36 new two-context splits in the same collections, 79 decisions
  including seven AG2. Average the two context BAs within a seed; also
  report their minimum. Five matched seeds, 20 epochs, batch size 1024.
  Old controls retain their original seed offsets. Both arms are fit
  for evaluation only.
- discrimination.csv: risk AUROC and warning counts before any utility
  checks. metrics.csv: decisions with +/-1, 2 (primary), 5 pp margins,
  and exact expected counts and gains for uniform opening at the same
  budget among allowed rows. raw and gate share a historical catalog
  across encoders; unseen_raw and unseen_gate remove the incoming
  encoder. The _gate variants require support. The veto-only ablations
  omit utility and stability checks. worst.csv and paper_worst.csv
  average seed-specific context minima within each task.
- swap_summary.csv swaps the two FM inputs while keeping each catalog
  fixed. same_seed_summary.csv changes the context grouping while
  matching X, train/test indices, seed and auxiliary readout width.
  This changes both the balancing groups and the alignment objective.
  It does not isolate the effect of a single loss term.

The shared gate never enabled alignment after support checks. Removing
the incoming encoder gave risk AUROC 0.533 on leave and 0.509 on fresh.
Two of 18 matched-axis examples had opposite mean gains of at least 2 pp
on both axes. The scores do not establish a safe automatic switch.
