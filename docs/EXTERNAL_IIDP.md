# Locked external study: IIDP human islets, 2026-12-12

Scope: prospective **downstream** transport test, not evidence of absence
from FM pretraining. Before locking, we checked public study descriptions,
metadata, donor IDs, context sizes, label compatibility and source support.
No IIDP expression-level analysis, predictions or evaluation preceded this
lock. Historical development outcomes are known. This is a time-stamped
analysis plan, not registration in a trial registry.

- Source: all 21,396 original pancreas cells (seven studies, 50 donor IDs),
  original six labels and cached Geneformer V1 and scGPT continual features.
  Do not merge "acinar cell" into "pancreatic acinar cell". Target:
  [GSE221156](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221156),
  [CELLxGENE](https://cellxgene.cziscience.com/collections/58e85c2f-d52e-4c19-8393-b854b84d516e)
  dataset e51bae9a-c747-4b64-904a-4da7cda218ab,
  asset 464a2c70-ebab-48c2-818d-be44c0a9c29e.h5ad. Require separate
  study and disjoint recorded donor IDs. Cross-database aliases cannot be
  excluded by ID checks. No training, normalization fitting, model selection
  or cut-off choice on IIDP. This is one unseen study, two known assays.
- Endpoint domain: four exactly shared types (pancreatic A cell, type B
  pancreatic cell, pancreatic acinar cell, pancreatic ductal cell). Predict
  over all six source labels; either extra output is an error. Require
  >=20 cells and >=5 distinct donors per label per assay (10x 3' v2 and v3)
  in each cohort; if any fail, report insufficient support, no threshold
  relaxation. Stratify by donor, assay, true label, sorted lexically,
  sample up to 100 cells without replacement in each oversized group
  (NumPy default_rng seed 20261212), use inverse inclusion weights N/n.
  Abundance refers only to this subpopulation, not whole islets.
- Reindex raw counts by Ensembl ID to source features, zero-fill absent
  genes. Reuse existing frozen extractors (Geneformer 2048, scGPT 1200,
  deterministic seed 20261212 for randomized truncation). Fit standardizer
  on source only. Use paper_args, dataset_id, 20 epochs, batch 1024,
  five matched seeds 20260612 through 20260616, unchanged heads and losses.
  Primary deployment rule (lc_study): for unseen studies use LC-Reweight
  plus the full source assay_basis projection (within-label donor means,
  20/5 gate); if rank zero use LC unchanged. Comparator: LC-Reweight alone.
  Baseline, SCA-Align and projected SCA-Align are descriptive controls;
  SCA uses the source label-by-study gate (20/5, >=2 studies). Also report
  the frozen three-epoch shortlist.pilot decision on source only. Never
  replace the primary rule by an arm winning on the new cohort.
- Primary: within each seed/model take minimum of two assay BAs (macro
  mean of four weighted recalls); average over seeds then equally across
  models. Test the paired change rule minus LC. Guardrails: pooled BA
  and donor composition MAE (mean absolute error over six outputs, equal
  donors, then seeds/models). Call a successful fix only if the primary
  95% interval lies above zero, both model point changes are positive,
  pooled BA drops <=1 percentage point and MAE rises <=1 point.
  Report individual assays, label recalls, and signed v3 minus v2 BA.
- Uncertainty: 5,000 paired donor bootstraps stratified by assay (12 and
  36 donors), same draws across seeds, models and arms, seed 20261212,
  percentile 95% intervals, recompute minima within replicate. Inference
  conditional on training runs and sampled cells, not across studies.
  Secondary, exploratory: donor-mean beta fraction contrast type 2 diabetes
  minus normal, signed reconstruction and absolute distortion averaged
  over seeds; resample donors within disease group with the same paired
  procedure. No claim of disease mechanism or independent assay causality.
