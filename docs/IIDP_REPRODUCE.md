# External IIDP check: execution notes

Read [the locked plan](EXTERNAL_IIDP.md) first (commit 33f8c44). This is
a new target study acquired after protocol development. Only metadata
and source support were checked for eligibility before the lock.
The [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13226668/) reports
that the donors are independent of HPAP. Disjoint public identifiers
cannot rule out aliases in other studies or pretraining overlap.

Keep all inputs and outputs outside the repository. Obtain the original
[H5AD](https://datasets.cellxgene.cziscience.com/464a2c70-ebab-48c2-818d-be44c0a9c29e.h5ad)
and [model files](DATA.md) under their terms of use. The commands require
the original Census pancreas H5AD (60,530 features), the two cached
pancreas source extractions under FM, and donor metadata for the other
nine Geneformer source tissues. Each source directory contains metadata.csv
and the corresponding embedding NPZ. Do not use a new Census snapshot
without repeating study and donor exclusion checks. This is a protocol
for the existing source caches, not a self-contained data distribution.

```bash
python scripts/prepare_iidp.py --target "$IIDP" --reference "$PANCREAS" --fm "$FM" --out "$OUT"

python scripts/extract_geneformer_v1_embeddings.py --h5ad "$OUT/target.h5ad" \
  --selected-cells-csv "$OUT/selected.csv" --output-dir "$OUT/geneformer" \
  --model-root "$GENEFORMER" --seed 20261212 --device cuda \
  --batch-size 16 --read-chunk-size 256 --model-input-size 2048
python scripts/extract_scgpt_embeddings.py --h5ad "$OUT/target.h5ad" \
  --selected-cells-csv "$OUT/selected.csv" --output-dir "$OUT/scgpt" \
  --model-dir "$SCGPT" --scgpt-source-dir "$SCGPT_SOURCE_DIR" \
  --vendor-dir "$SCGPT_VENDOR_DIR" --seed 20261212 --device cuda \
  --batch-size 32 --read-chunk-size 256 --max-length 1200

python scripts/fit_iidp.py --fm "$FM" --out "$OUT" --model geneformer
python scripts/fit_iidp.py --fm "$FM" --out "$OUT" --model scgpt
python scripts/score_iidp.py --out "$OUT"
```

Use the original extraction environments (scGPT 0.2.5, Geneformer V1
checkpoint revision 04c2b2e84da7c0f385c3f9ad8f3ec24bab6650e5). Fit
requires recent CUDA PyTorch supporting fused AdamW and CUDA graphs.
Do not disable Python assertions. Source-only pilot choices and basis
ranks are saved to each model's selection.json. The fit only takes
source metadata and embeddings, and the unlabeled target feature matrix.
The scorer checks target row alignment, combines predictions across
fixed seeds and computes uncertainty over paired donors (not cells).

- scores.csv: estimates in percent; worst = minimum across assay BAs per
  seed. pooled = mean of four recalls after pooling both assays. MAE =
  equal-donor mean over six categories including the two extra outputs.
- paired.csv: within-replicate differences in percentage points, named
  arm minus reference. Negative MAE and distortion changes favor the arm.
  The primary contrast is equal_mean / rule / worst / lc.
- decision.json: predeclared criteria. No multiplicity-adjusted conclusions
  for secondary outcomes. This design tests transport over donors within
  one study, not the whole distribution of unseen studies.

SHA-256 of local inputs and capped selection (not redistributed):

```text
0e3c545b068a03ec5a04e09a968a8a56dde90079ea56449a3bf2aeafc59a0bc7  IIDP.h5ad
0afbdc15a829c39060aff54c2e842de55ef1b8b31eafdfba8b45595fd147c99a  geneformer_v1_pancreas/metadata.csv
0e7c35a54099c3195ddf4ef4c2732504f557a6071e9c6d1ea44a8f470d6ec52d  geneformer_v1_pancreas/geneformer_v1_embeddings.npz
1523497b64d4715d738102dedb7a4c092aa02dce9f0614e229dd754d827b4bb3  scgpt_continual_pancreas/scgpt_embeddings.npz
2d2c2377bb91b2d6591c82763388e7ca1540b100214482e93e96bd441f32d092  selected.csv
```
