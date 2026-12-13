# LymphoMAPs downstream transfer: execution

Read [the plan frozen at 340f4fe](EXTERNAL_LBCL.md) first. This run targets
new **downstream** patients and technology, not novelty vs pretraining.
The [original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12417684/)
used single-nucleus multiomics. Use the RNA matrix of the public LME subset,
not the full study or ATAC. The control annotation "normal" denotes reactive
lymph node biopsies here and must not be interpreted as healthy volunteers.

Obtain the [LME H5AD](https://datasets.cellxgene.cziscience.com/777cf301-2f1a-4429-9bb9-19173ba586d2.h5ad)
(SHA-256 9b887ce77ea80bdb6f32af20728c18e635fc2aafb5cf0f595e637f5da7a97809)
and original model files under [their terms](DATA.md). The run requires the
existing local source cache: Census lymph_node.h5ad (60,530 features),
geneformer_v1_lymph_node and scgpt_continual_lymph_node under FM, original
Geneformer metadata for the ten tissue inventories and the capped
[IIDP selection manifest](IIDP_REPRODUCE.md) to check disjoint identifiers.
These are not distributed. Keep OUT and all inputs outside the repository.

```bash
python scripts/prepare_lbcl.py --fm "$FM" --reference "$LYMPH_NODE" \
  --target "$LBCL" --iidp "$IIDP_OUT/selected.csv" --out "$OUT"
python scripts/extract_geneformer_v1_embeddings.py --h5ad "$OUT/target.h5ad" \
  --selected-cells-csv "$OUT/selected.csv" --output-dir "$OUT/geneformer" \
  --model-root "$GENEFORMER" --seed 20261212 --device cuda \
  --batch-size 16 --read-chunk-size 256 --model-input-size 2048
python scripts/extract_scgpt_embeddings.py --h5ad "$OUT/target.h5ad" \
  --selected-cells-csv "$OUT/selected.csv" --output-dir "$OUT/scgpt" \
  --model-dir "$SCGPT" --scgpt-source-dir "$SCGPT_SOURCE_DIR" \
  --vendor-dir "$SCGPT_VENDOR_DIR" --seed 20261212 --device cuda \
  --batch-size 32 --read-chunk-size 256 --max-length 1200

for model in geneformer scgpt
do
  python scripts/fit_lbcl.py --stage source --fm "$FM" --out "$OUT" --model "$model"
  python scripts/fit_lbcl.py --stage transfer --fm "$FM" --out "$OUT" --model "$model"
done
python scripts/score_lbcl.py --out "$OUT"
```

Use the same environments and weights as IIDP. Keep Python assertions on.
Source stage does not load external data. Transfer stage loads the external
feature matrix but no target annotations. The scoring stage checks the row
order, uses the same donor draws across all arms, and links each repeat
biopsy through the donor ID, even if it occurs under both clinical labels.

Read scores.csv and paired.csv as percent and percentage points. The drop
is source out-of-fold ERM BA minus the external BA for the listed arm;
only the ERM row defines the transfer-loss test. Clinical minimum BA and
study transfer loss are distinct. The source reference reflects the original
sampled cells; the external estimates correct for nuclear subsampling.
An apparent drop could reflect disease, tissue handling, label conventions,
source sample selection and technical factors jointly. The decision is in
decision.json. The contrast between lymphoma and controls concerns CD8
fractions within the four selected T cell types, not whole-biopsy abundance.
