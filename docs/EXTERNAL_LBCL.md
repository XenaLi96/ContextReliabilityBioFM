# Locked second external test: LymphoMAPs (2026-12-13 UTC)

Prospective downstream protocol. Previous IIDP and development outcomes are
known. Prior to lock only study descriptions, identifiers, labels, donor
support, H5AD structure and assay metadata were checked, not target counts
per gene, features or predictions. No screening by measured accuracy.

- [Study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12417684/),
  [CELLxGENE](https://cellxgene.cziscience.com/collections/4429f25e-5c91-4981-9cf2-6a1044c36732),
  dataset 67b6b9ac-b841-42ce-b2d4-ed2ec12327bd. Selected for same tissue,
  large donor count, four shared labels and unseen nuclear 10x Multiome
  vs whole cells. Use RNA only. Study, diagnosis, sampling and annotation
  also change; no causal isolation of assay or claim about pretraining.
  Require disjoint study and recorded donor identifiers from the old
  development sets and IIDP. No target normalization fitting or tuning.
- Original lymph node source: 8 datasets, 61 donors, 27,682 cells; six
  outputs including two B labels. Evaluate only the exactly shared CD4
  and CD8 alpha-beta T, T follicular helper and regulatory T annotations;
  any other output is an error. Require >=20 cells and >=5 donor IDs
  per shared label in source and each external disease bin. If not met,
  stop the primary test. Source alignment and projection retain the old
  20/5 per-label, per-context gate with at least two supported contexts.
- Include all 224 donors with shared labels. Keep 25 nuclei or all if
  fewer per donor x label x disease, sample without replacement in sorted
  strata (NumPy default_rng 20261213), weight by original/retained size.
  Preserve donor linkage across biopsies. Reindex raw RNA to source gene
  order. Same frozen Geneformer V1 (2048) / scGPT continual (1200)
  extractors as IIDP, seed 20261212.
- Define substantial transfer loss **before** seeing scores: equal-model
  mean ERM BA on shared labels in source five-fold grouped CV minus
  pooled external ERM BA >=10 percentage points, positive drops in both
  models and paired-bootstrap interval lower limit >0 on the mean.
  Use StratifiedGroupKFold on all six source labels with donor groups,
  shuffle, random_state=20261213; only out-of-fold shared labels scored
  with unit weight. Full source fits predict the external cohort.
  This is an operational stress threshold, not a universal bias cutoff.
  Report the study drop even if small or reversed, no cohort replacement.
- Primary intervention unchanged from [IIDP](EXTERNAL_IIDP.md): unseen
  study -> LC-Reweight plus full source-supported assay projection if
  rank positive (otherwise LC). Primary comparator LC alone. Again report
  ERM, SCA-Align, projected Align and frozen 3-epoch source-only pilot
  (unseen_dataset). Use original paper_args, dataset_id heads, 20 epochs,
  batch 1024, matched seeds 20260612..16; no target-based arm choice.
- Single external assay: study transfer measured by pooled BA. For the
  worst-context test use the two supported external clinical bins
  (lymphoma vs reactive/control, not two assays). Take the minimum BA
  per seed then average seeds and models. Require substantial loss above,
  positive primary change in both models and lower 95% limit >0 on mean
  worst BA gain vs LC; also require positive external pooled and worst BA
  gains vs ERM with both mean lower limits >0. As before, mean pooled BA
  loss and donor composition MAE increase vs LC cannot exceed 1 pp each.
  Report partial gains separately; no relabeling secondary wins as success.
- MAE averages absolute errors across six fractions per donor, then donors.
  Exploratory: donor-mean CD8 fraction difference (lymphoma minus controls)
  within shared types and absolute distortion vs annotation. Not a claim
  of disease mechanism. Report per-label recalls, both clinical BAs and
  source OOF vs target BA.
- 5,000 donor bootstrap replicates (default_rng 20261213): independently
  draw source donors and target donors; stratify target by disease
  membership profile, keeping dual-status donors together. Same draws
  across arms, seeds and models; recompute minima per replicate before
  averaging. Percentile 95% intervals conditional on fixed predictions,
  cell subsample and studies; no over-study inference or multiplicity
  claims on exploratory comparisons.
