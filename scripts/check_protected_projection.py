"""Exploratory source assay projection orthogonal to paired cell-type contrasts."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import benchmark_crl as bm
import check_projection_axes as axes


def span(x, dim):
    if not len(x):
        return np.empty((0, dim))
    _, s, vt = np.linalg.svd(np.asarray(x, float), full_matrices=False)
    return vt[s > max(s.max(), 1.) * max(vt.shape) * np.finfo(float).eps]


def paired_lineages(train, meta):
    """Protect donor-paired cell-type differences, not pooled class means."""
    frame = meta.reset_index(drop=True)
    if len(frame) != len(train) or frame[["label", "dataset_id", "donor_id", "assay"]].isna().any().any():
        raise ValueError("Invalid training metadata")
    offsets = []
    for _, block in frame.groupby(["dataset_id", "assay"]):
        groups = {k: g.index.to_numpy() for k, g in block.groupby(["donor_id", "label"])}
        for a, b in combinations(sorted(block.label.unique()), 2):
            shared = [(ids, groups[d, b]) for (d, y), ids in groups.items()
                      if y == a and (d, b) in groups]
            if len(shared) < 5 or min(sum(len(pair[k]) for pair in shared) for k in [0, 1]) < 20:
                continue
            offsets.append(np.mean([train[i].mean(0, dtype=float)-train[j].mean(0, dtype=float)
                                    for i, j in shared], axis=0))
    return span(offsets, train.shape[1])


def protected(actual, keep):
    cleaned = actual - (actual @ keep.T) @ keep
    result = span(cleaned, actual.shape[1])
    np.testing.assert_allclose(result @ keep.T, 0., atol=1e-7)
    return result


def bases(train, meta):
    actual, _ = bm.assay_basis(train, meta)
    keep = paired_lineages(train, meta)
    return {"erm": actual[:0], "assay": actual, "protected": protected(actual, keep)}, len(keep)


def run(args):
    torch.set_num_threads(2)
    setup = bm.paper_args(bm.tr, "dataset_id", args.device)
    m, x, mass, parts = axes.paired(args) if args.key in bm.BACKBONES else axes.stress(args, args.key)
    names, y = np.unique(m.label, return_inverse=True)
    rows = []
    for j, (src, te, sides) in enumerate(parts):
        seed = args.seed + 1000 + j
        meta, test = m.iloc[src], m.iloc[te]
        if not set(meta.donor_id).isdisjoint(test.donor_id):
            raise ValueError("Donor overlap")
        dev, _ = bm.crl.split_validation(meta.dataset_id.to_numpy(), meta.donor_id.to_numpy(), seed)
        idx = src[dev]
        cols, label = np.unique(y[idx], return_inverse=True)
        np.testing.assert_array_equal(cols, np.unique(y[src]))
        scaler = bm.StandardScaler()
        z = scaler.fit_transform(x[idx])
        opts, n_keep = bases(z, m.iloc[idx])
        t = scaler.transform(x[te])
        unit, w, n = axes.separation(t, test)
        for arm, basis in opts.items():
            _, p = next(bm.fit_projection(z, label, m.iloc[idx], t, basis, setup, seed, with_lc=False))
            prob = np.zeros((len(te), len(names)))
            prob[:, cols] = p
            np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
            rows.append(dict(key=args.key, seed=args.seed, pair=j, arm=arm, n_dev=len(dev),
                             n_sep=n, rank=len(basis), n_keep=n_keep,
                             lost=100*w @ ((unit @ basis.T)**2).sum(axis=1),
                             **axes.evaluate(args.key, prob, names, y[te], test, mass[te], sides)))
        print(args.key, args.seed, j, n_keep, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out/f"{args.key}_{args.seed}.csv", index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["data", "h5ad", "out", "ag", "prepared", "fm"]:
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--key", choices=[*bm.BACKBONES, "nk", "bd"], required=True)
    p.add_argument("--seed", type=int, choices=bm.SEEDS, required=True)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
