"""Build the locked IIDP evaluation subset, using counts, never integrated values."""
import argparse
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

STUDY = "e51bae9a-c747-4b64-904a-4da7cda218ab"
LABELS = ["pancreatic A cell", "type B pancreatic cell",
          "pancreatic acinar cell", "pancreatic ductal cell"]
ASSAYS = ["10x 3' v2", "10x 3' v3"]


def strings(group, name):
    a = group[name]
    if isinstance(a, h5py.Group):
        codes = a["codes"][:]
        assert codes.min() >= 0
        return a["categories"].asstr()[:][codes]
    return a.asstr()[:]


def support(m):
    table = m.groupby(["label", "assay"]).donor_id.agg(["size", "nunique"])
    req = table.loc[pd.MultiIndex.from_product([LABELS, ASSAYS])]
    if not (req["size"].ge(20) & req["nunique"].ge(5)).all():
        raise ValueError("Unsupported external transfer")
    return req


def select(m):
    rng = np.random.default_rng(20261212)
    groups = ["donor_id", "assay", "label"]
    chunks = []
    for _, rows in m.groupby(groups, sort=True):
        ix = rows.index.to_numpy()
        take = ix if len(ix) <= 100 else rng.choice(ix, 100, replace=False)
        chunks.append(rows.loc[take].assign(mass=len(ix) / len(take)))
    res = pd.concat(chunks).sort_index().rename_axis("raw_row").reset_index()
    res["cell_index"] = np.arange(len(res))
    assert np.allclose(res.groupby(groups).mass.sum(), m.groupby(groups).size())
    return res


def counts(f, rows, features):
    x = f["raw/X"]
    assert x.attrs["encoding-type"] == "csr_matrix"
    n, p = x.attrs["shape"]
    genes = pd.Index(strings(f["raw/var"], "_index"))
    assert genes.is_unique and features.is_unique and len(genes) == p
    ix = features.get_indexer(genes)
    keep = np.flatnonzero(ix >= 0)
    mapping = sparse.csr_matrix((np.ones(len(keep), dtype="f"),
                                 (keep, ix[keep])), shape=(p, len(features)))
    ptr = x["indptr"][:]
    blocks = []
    assert np.all(np.diff(rows) > 0)
    for start in range(0, n, 4096):
        end = min(start + 4096, n)
        loc = rows[(rows >= start) & (rows < end)] - start
        if not len(loc):
            continue
        span = slice(ptr[start], ptr[end])
        b = sparse.csr_matrix((x["data"][span], x["indices"][span],
                               ptr[start:end + 1] - ptr[start]), shape=(end - start, p))[loc]
        assert np.all((b.data >= 0) & (b.data == np.floor(b.data)))
        blocks.append(b)
    raw = sparse.vstack(blocks, format="csr")
    aligned = (raw @ mapping).tocsr()
    aligned.eliminate_zeros()
    aligned.sort_indices()
    assert aligned.shape[0] == len(rows) and np.diff(aligned.indptr).min() > 0
    return aligned, dict(mapped_features=len(keep), total_features=p.item(),
                         retained_mass=float(aligned.sum(dtype=float) / raw.sum(dtype=float)))


def main():
    p = argparse.ArgumentParser()
    for name in ("target", "reference", "fm", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    src = pd.read_csv(args.fm / "geneformer_v1_pancreas/metadata.csv")
    pd.testing.assert_frame_equal(src, pd.read_csv(args.fm / "scgpt_continual_pancreas/metadata.csv"))
    assert (len(src), src.donor_id.nunique(), src.dataset_id.nunique()) == (21396, 50, 7)
    with h5py.File(args.reference) as ref:
        assert STUDY not in strings(ref["obs/dataset_id"], "categories")
        var = pd.DataFrame({k: strings(ref["var"], k) for k in ("feature_name", "feature_id")},
                           index=strings(ref["var"], "_index") if ref["var/_index"].dtype.kind == "O"
                           else ref["var/_index"][:].astype(str))
    with h5py.File(args.target) as f:
        m = pd.DataFrame({k: strings(f["obs"], k) for k in
                          ("donor_id", "assay", "cell_type", "disease")}).rename(columns={"cell_type": "label"})
        assert len(m) == 245878 and m.donor_id.nunique() == 48 and f["obs/is_primary_data"][:].all()
        assert set(m.label) & set(src.label) == set(LABELS) and set(m.assay) == set(ASSAYS)
        assert (m.groupby("donor_id")[["assay", "disease"]].nunique() == 1).all().all()
        inventories = sorted(args.fm.glob("geneformer_v1_*/metadata.csv"))
        for path in inventories:
            old = pd.read_csv(path, dtype=str, usecols=["dataset_id", "donor_id"])
            assert STUDY not in set(old.dataset_id) and not set(m.donor_id).intersection(old.donor_id)
        sub = m[m.label.isin(LABELS)]
        pd.concat([support(src), support(sub)], keys=["source", "target"]).to_csv(out / "support.csv")
        res = select(sub).assign(dataset_id=STUDY)
        x, info = counts(f, res.raw_row.to_numpy(), pd.Index(var.feature_id))
    ad.AnnData(x, var=var).write_h5ad(out / "target.h5ad")
    res.to_csv(out / "selected.csv", index=False)
    info.update(selected=len(res), population=len(sub), total=len(m), old_inventories=len(inventories))
    print(info)
    (out / "prep.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
