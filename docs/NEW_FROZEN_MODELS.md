# Frozen RNA model extensions

This is a **follow-up** on the same test sets, not a new prospective lock.
The older models' outcomes were already known. Do not assume the evaluation
cohorts were excluded from pretraining. No fine-tuning of the backbones;
the supervised 20-epoch heads and the short source-only selector are the
same as the earlier comparisons.

## Inputs

Rebuild the original ordered metadata and raw CSR counts, including the two
selected external samples described in [IIDP](IIDP_REPRODUCE.md) and
[LymphoMAPs](LBCL_REPRODUCE.md). For the three source tissues use the
original Geneformer V1 row-order manifest, **not** its embedding matrix.
Store the five caches under the keys `lymph_node`, `lbcl`, `pancreas`,
`iidp`, `bone_marrow`. Do not publish these caches or per-cell files.

```bash
python scripts/stage_counts.py --h5ad "$RAW" --meta "$META" --out "$CACHE/$KEY.npz"
```

The extractor takes the same count rows for each model. It does not input
the donor, disease, study, cell type or assay. Obtain the separate weight
files from their providers subject to their terms. Only load trusted files.

- `gfv2`: [Geneformer V2-316M](https://huggingface.co/ctheodoris/Geneformer/tree/1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5).
  Use `config.json` and `model.safetensors` from Geneformer-V2-316M
  and the three gc104M dictionaries (token, gene median, Ensembl mapping)
  in the same folder. Transformers 4.48.3. Sum collapsed IDs, rank by
  depth- and gene-median-normalized expression, up to 4094 genes plus
  CLS/EOS; penultimate CLS (1152). Weight SHA256:
  `965ceccea81953d362081ef3843560a0e4fef88d396c28017881f1e94b1246f3`.
- `sp2`: [scPRINT-2 small-v2.ckpt](https://huggingface.co/jkobject/scPRINT/tree/8e1ad1a1bc40c1fc2f4f1700fe27923eea9a2bed).
  Pass the file path, not a directory. Encoder-only implementation for
  this checkpoint using simpler-flash 1.3.5 (PyTorch attention; no optional
  flash-attn required), following scprint2 1.0.3. No neighbor aggregation.
  Sample 2000 expressed genes without replacement, filling from zeros
  when necessary, using NumPy seed 20261212 per dataset. Concatenate
  generic and compressed class-token states (424); not predicted labels.
  The checkpoint uses annotation supervision, unlike a pure self-supervised
  comparator. The five head seeds do not include retokenization variability.
  SHA256: `2b586c144cf9a1f638b4b3e803554ebf6ce389f81c5f34179288a970addfd822`.
- `tf`: [TranscriptFormer](https://github.com/czi-ai/transcriptformer)
  [TF-Sapiens archive](https://czi-transcriptformer.s3.amazonaws.com/weights/tf_sapiens.tar.gz).
  Pass the extracted folder containing config, weights and vocabs. Uses
  the encoder layers from transcriptformer 0.6.1, not its full training CLI.
  Input-order nonzero genes, clipped counts (30), masked unknown assay,
  causal count bias, softcap 10 and masked mean with fixed denominator
  2047 (2048 dimensions). Archive SHA256:
  `d108a7a9ee7fdf38e0dcd4e58593e94304cba927df6ec63e82ea74e2b177e529`.

## Run

Use a clean output directory, PyTorch 2.8 CUDA with bfloat16, h5py, NumPy,
pandas, SciPy, scikit-learn and the relevant model dependencies above.
Adapted frozen inference paths are not guaranteed bitwise identical to the
full vendor pipelines. The first check uses `--limit 48` and writes only
`smoke.npz`; downstream code reads only `features.npz`.

```bash
python scripts/extract_newfm.py --model "$MODEL" --weights "$WEIGHTS" \
  --cache "$CACHE" --out "$OUT" --batch 32 \
  --datasets lymph_node lbcl pancreas iidp bone_marrow
python scripts/newfm_transfer.py --model "$MODEL" --target lbcl \
  --external "$LBCL" --out "$OUT" --fm "$FM"
python scripts/newfm_transfer.py --model "$MODEL" --target iidp \
  --external "$IIDP" --out "$OUT" --fm "$FM"
python scripts/newfm_internal.py --model "$MODEL" --case marrow_dataset \
  --out "$OUT" --fm "$FM"
```

Use `marrow_assay` and `pancreas_assay` for the other internal tests.
`--check_splits` may point to the archived projection run to assert
identity of the strict donor-disjoint indices. External evaluation uses
the same selection manifests (`selected.csv`) and paired donor draws as
the original two-model studies. Model-specific intervals condition on the
five fitted seeds; they do not adjust for method or model selection.
`pilot` chooses by a short source-only tournament. `rule` uses LC plus
technical projection for study transfer when supported and plain LC for
assay transfer. These are distinct from picking the highest test score.
The original prospective two-model success criteria are not re-applied as
confirmatory tests to this extension.

## Audit the estimates

```bash
python scripts/newfm_report.py --fm "$FM" --out "$OUT" --lbcl "$LBCL" --iidp "$IIDP" --internal
python scripts/newfm_bd_check.py --fm "$FM" --out "$OUT"
```

External tables use percentage points. Use `*_paired.csv` for differences;
the same donor draw is used across seeds, arms **and** backbones. `equal_mean`
means the three added checkpoints. If earlier score and prediction files
are present in the external folders, they are checked too and the program
also reports `original_two` and `all_five`. These estimates describe a
fixed panel of models on one cohort at a time, not independent studies.
`internal_scores.csv` uses the earlier mean of seed-specific worst-bin BAs.
`bd_check.csv` instead uses the same single BD bin for every seed. This
last analysis is a post-hoc diagnostic; its donor percentile intervals are
not corrected for selection of that context or multiplicity.
