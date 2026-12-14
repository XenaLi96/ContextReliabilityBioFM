"""Cache raw CSR rows in the fixed paper order for multiple frozen extractors."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy import sparse


def strings(group, key):
    v = group[key]
    if isinstance(v, h5py.Group):
        codes = v["codes"][:]
        assert codes.min() >= 0
        return v["categories"].asstr()[:][codes]
    return v.asstr()[:]


def main():
    p = argparse.ArgumentParser()
    for name in ("h5ad", "meta", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    m = pd.read_csv(a.meta, dtype={"donor_id": str})
    idx = m.cell_index.to_numpy(dtype=int)
    assert m.cell_index.is_unique
    with h5py.File(a.h5ad) as f:
        x = f["X"]
        n, k = x.attrs["shape"]
        assert x.attrs["encoding-type"] == "csr_matrix" and idx.min() >= 0 and idx.max() < n
        genes = strings(f["var"], "feature_id").astype(str)
        names = strings(f["var"], "feature_name").astype(str)
        assert len(np.unique(genes)) == k == 60530
        for col, key in [("donor_id", "donor_id"), ("label", "cell_type"), ("dataset_id", "dataset_id")]:
            if key in f["obs"]:
                assert np.array_equal(strings(f["obs"], key)[idx], m[col].to_numpy())
        print("Reading", len(m), n)
        full = sparse.csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]), shape=(n, k))
        sub = full[idx].copy()
    sub.sum_duplicates()
    sub.eliminate_zeros()
    sub.sort_indices()
    assert np.all(sub.data >= 0) and np.all(sub.data == np.floor(sub.data))
    print(sub.shape, sub.nnz, sub.sum(dtype=float))
    np.savez(a.out, data=sub.data, indices=sub.indices, indptr=sub.indptr,
             genes=genes, names=names, cell_index=idx)


if __name__ == "__main__":
    main()
