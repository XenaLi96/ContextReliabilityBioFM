# One incoming embedding, one downstream fit

This **experimental** extension asks whether representations of the same
training cells merit different interventions. It does not change the
paper defaults. The primary comparison isolates LC-Reweight vs SCA-Align
with projection off. A three-head check adds ERM. Each input is evaluated
alone; actual selection never requires a second embedding or test samples.

For the downside-focused follow-up, including equal-budget and identical-input
controls, see [Alignment Risk Gate](ALIGNMENT_RISK.md).

## Scoring vs fitting

```python
# With scripts/ on PYTHONPATH. Raw frozen features, one row per cell.
from embedding_router import embedding_vote
from calibrated_geometry import GeometryCalibration, ThreeWayGeometry
from train_auto_sca import train_auto_sca

vote, diagnostics = embedding_vote(x_train)  # no labels, no catalog

# Alternatively, fit ONCE offline on independent historical evaluations.
# "history" is a DataFrame as described below, not the incoming data.
router = GeometryCalibration(history[history.admissible])
suggestion, gain = router.vote(x_train)  # X only, no candidate head fits
plan = router.plan(x_train, train_meta, "dataset_id")  # support veto

# Optional standalone training. One head, original recipe, no projection.
plan, predictions = train_auto_sca(
    x_train, train_meta, x_target, "dataset_id", "unseen_dataset",
    seed=41, rule="calibrated_geometry", selector=router, device="cuda")
```

- Supply donor-disjoint partitions and consistent cell order. Metadata for
  actual training: `label`, `donor_id` and the task axis (`assay` or
  `dataset_id`). A raw suggestion does not authorize alignment: at least
  one label must be represented by 20 cells and five distinct donors
  in each of two or more training contexts. SCA retains its own finer
  label-level support mask. The X-only score cannot infer that support.
- Without any history, use `rule="embedding"` or `rule="retrieval"` without
  a selector. The former uses cosine similarity of the ten nearest neighbors
  on a deterministic subset of normalized source rows (threshold 0.5).
  It chose LC throughout the main matched check. The latter also needs
  training annotations. It measures within- vs cross-context retrieval
  on a shared label vocabulary, excluding all cells of the query donor
  from neighbors. Require within-context accuracy >=70% and a drop >=5 pp.
- Calibration features are the ten `X_KEYS` in `embedding_router.py`.
  Historical rows require these features, `tissue`, `admissible`, and
  paired mean BA fractions `base` (LC), `align` (SCA). For the post hoc
  ERM-inclusive check use `ThreeWayGeometry(history)` with an additional
  `erm` column. The catalog is not shipped. Construct it from unrelated
  training/evaluation archives; exclude new tissues, overlapping people
  and, for a transfer test, the new encoder. Use a single fixed catalog
  across compared models to isolate embedding effects. If each encoder
  gets a different catalog, success can come from the catalog itself.
  Gains are clipped at ±10 pp for historical targets, tissues have equal
  total weight, ridge penalty 1, LC fallback within 0.5 pp. Uncalibrated
  and fitted scores are heuristics, not probabilities of improvement.

## Matched evaluation

Use the [prior one-head replay](AUTO_SCA.md) files, including its stress
test (`HISTORY`), and a new output directory. CUDA is needed for **control
experiments only**, not decisions. The control fits estimate alternative
outcomes; they are not part of inference. Only cached features are used.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
inputs=(--gate "$GATE" --fm "$FM" --ag "$AG" --history "$HISTORY" --out "$OUT")
python scripts/matched_embedding_controls.py "${inputs[@]}"
python scripts/profile_embedding_router.py "${inputs[@]}" --paper "$PAPER" --data "$DATA"
python scripts/evaluate_embedding_router.py "${inputs[@]}"
python scripts/embedding_assay_stress.py "${inputs[@]}"
python scripts/compare_embedding_information.py "${inputs[@]}"
python scripts/check_embedding_menu.py --out "$OUT" --history "$HISTORY"
```

`profiles.csv` and its manifest are built before joining to scores.
`paired.csv` and `by_seed.csv` give matched outcomes; `summary.csv`
reports held-context BA. A scene holds tissue, task axis, deployment,
outer partition and training cells fixed. A clear reversal requires
opposite gains of at least 1 pp **each** in the five-seed mean; this
does not establish statistical significance. CV is a separate check:
one score per seed-specific fold, not five independent replicates of
the same split. `worst.csv` recomputes the worst held context before
averaging seeds on the ordinary leave-one rows.

In `ablation.csv`, compare `vs_swap` (swap actions) with `vs_swap_input`
(exchange inputs without changing a fitted calibration model). For
three models use the average of the two other inputs. `history_x` uses
the same cross-tissue calibration for each pair; `new_encoder_x`
excludes each respective encoder from history; suffix `label` also
uses the training retrieval features. `single` and `peer` are post hoc
within-scene regressions; only the latter requires peer embeddings.
`clear_pairs.csv` and `three_heads.csv` report the sensitivity analysis.
The fresh multi-assay stress folds reuse the original cohorts, not new
independent populations. The initial policies did not reliably beat fixed
LC. Do not select a policy on these test results for a confirmatory claim.
