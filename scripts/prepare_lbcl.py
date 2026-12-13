"""Select the locked LymphoMAPs subset, retaining donor linkage across biopsies."""
import argparse
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from prepare_iidp import counts, strings

ID = "67b6b9ac-b841-42ce-b2d4-ed2ec12327bd"
TYPES = {"CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell",
         "T follicular helper cell", "regulatory T cell"}


def select(m):
    rng = np.random.default_rng(20261213)
    keys = ["donor_id", "label", "disease"]
    chunks = []
    for _, g in m.groupby(keys, sort=True):
        ix = g.index.to_numpy()
        take = ix if len(ix) <= 25 else rng.choice(ix, 25, replace=False)
        chunks.append(g.loc[take].assign(mass=len(ix) / len(take)))
    sel = pd.concat(chunks).sort_index().rename_axis("raw_row").reset_index()
    sel["cell_index"] = np.arange(len(sel))
    assert np.allclose(sel.groupby(keys).mass.sum(), m.groupby(keys).size())
    return sel


def main():
    p = argparse.ArgumentParser()
    for key in ["fm", "reference", "iidp", "target", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    src = pd.read_csv(args.fm / "geneformer_v1_lymph_node/metadata.csv")
    pd.testing.assert_frame_equal(src, pd.read_csv(args.fm / "scgpt_continual_lymph_node/metadata.csv"))
    assert (len(src), src.donor_id.nunique(), src.dataset_id.nunique()) == (27682, 61, 8)
    with h5py.File(args.reference) as f:
        assert ID not in strings(f["obs/dataset_id"], "categories")
        var = pd.DataFrame({k: strings(f["var"], k) for k in ("feature_name", "feature_id")})
        var.index = var.index.astype(str)
    with h5py.File(args.target) as f:
        m = pd.DataFrame({k: strings(f["obs"], k) for k in
                          ("donor_id", "sample_id", "cell_type", "assay", "disease")})
        m = m.rename(columns={"cell_type": "label"})
        assert (len(m), m.donor_id.nunique(), m.sample_id.nunique()) == (598289, 227, 232)
        assert f["obs/is_primary_data"][:].all() and set(m.assay) == {"10x multiome"}
        assert set(m.label) & set(src.label) == TYPES
        old = sorted(args.fm.glob("geneformer_v1_*/metadata.csv"))
        assert len(old) >= 10
        for path in old + [args.iidp]:
            past = pd.read_csv(path, dtype=str, usecols=["dataset_id", "donor_id"])
            assert ID not in set(past.dataset_id) and set(m.donor_id).isdisjoint(past.donor_id)
        target = m[m.label.isin(TYPES)]
        a = src[src.label.isin(TYPES)].assign(disease="source")
        tab = pd.concat([a, target]).groupby(["label", "disease"]).donor_id.agg(["size", "nunique"])
        tab.to_csv(out / "support.csv")
        if len(tab) != 12 or tab["size"].min() < 20 or tab["nunique"].min() < 5:
            raise ValueError("No supported test")
        sel = select(target).assign(dataset_id=ID)
        assert len(sel) == 16769 and sel.donor_id.nunique() == 224
        x, info = counts(f, sel.raw_row.to_numpy(), pd.Index(var.feature_id))
    ad.AnnData(x, var=var).write_h5ad(out / "target.h5ad")
    sel.to_csv(out / "selected.csv", index=False)
    info.update(selected=len(sel), population=len(target), total=len(m), inventories=len(old))
    print(info)
    (out / "prep.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
