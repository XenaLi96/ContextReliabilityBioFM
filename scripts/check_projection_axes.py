"""Source-axis falsification checks on the matched marrow benchmark."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import benchmark_crl as bm
import contrast_resolution as crl
from analyze_paper_projection import NK, ba
from run_ag2_support_projection import HEALTHY, inputs as ag_inputs
from run_alphagenome2_bd_followup import BD


def shuffled_basis(x, frame, rng, within=False):
    """Shuffle donor centroid values among fixed assay slots, not cells.

    For these cohorts a donor-label-assay block is in exactly one study.
    The slot weights and support stay fixed. This is not a permutation test.
    """
    meta = frame.reset_index(drop=True)
    keys = ["label", "donor_id", "assay"]
    g = meta.groupby(keys)
    if g.dataset_id.nunique().max() != 1 or g.size().sum() != len(x):
        raise ValueError("Need complete, single-study donor-label-assay blocks")
    slots = g.dataset_id.first().reset_index()
    groups = g.ngroup().to_numpy()
    centers = np.array([x[ids].mean(0, dtype=float) for ids in g.indices.values()])
    order = np.arange(len(slots))
    for ids in slots.groupby(["label", "dataset_id"] if within else ["label"]).indices.values():
        order[ids] = rng.permutation(ids)
    basis, _ = bm.assay_basis(centers[order[groups]], meta)
    tags = slots.assay.to_numpy()
    return basis, np.mean(tags[order] != tags)


def directions(train, meta, seed):
    actual, _ = bm.assay_basis(train, meta)
    study, _ = bm.assay_basis(train, meta.assign(assay=meta.dataset_id))
    rng = np.random.default_rng([seed, 901])
    random = np.linalg.qr(rng.normal(size=(train.shape[1], len(actual))))[0].T
    yield "assay", actual, 0.
    yield "study", study, 0.
    yield "random", random, 0.
    yield "shuffle", *shuffled_basis(train, meta, rng)
    yield "within", *shuffled_basis(train, meta, rng, True)


def separation(x, frame):
    """Normalize every within-donor, same-study/assay class contrast separately."""
    donors, directions, weights = [], [], []
    keys = ["donor_id", "dataset_id", "assay"]
    for (donor, _, _), block in frame.reset_index(drop=True).groupby(keys):
        means = [x[g.index].mean(0, dtype=float) for _, g in block.groupby("label") if len(g) >= 5]
        diffs = [a-b for a, b in combinations(means, 2) if not np.array_equal(a, b)]
        if diffs:
            donors.append(donor)
            directions.extend(v / np.linalg.norm(v) for v in diffs)
            weights.extend([(donor, 1/len(diffs))]*len(diffs))
    if not donors:
        raise ValueError("No eligible same-donor cell-type contrast")
    counts = pd.Series(donors).value_counts().to_dict()
    w = [v/counts[d]/len(counts) for d, v in weights]
    return np.array(directions), np.array(w), len(counts)


def stress(args, mode):
    task = HEALTHY if mode == "nk" else "assay__holdout2"
    m, x, src, te, spec, _, _ = ag_inputs(args.ag, task, args.seed)
    if mode == "bd" and spec["context"] != BD:
        raise ValueError("Expected BD Targeted holdout")
    source = pd.read_csv(args.prepared/"source_stratum_counts.csv",
                         dtype={"donor_id": str}).rename(columns={"true_label": "label"})
    keys = ["dataset_id", "donor_id", "assay", "label"]
    total = source.set_index(keys).source_cells.reindex(pd.MultiIndex.from_frame(m[keys])).to_numpy()
    mass = total / m.groupby(keys).cell_index.transform("size").to_numpy()
    if not np.isfinite(mass).all() or (mass < 1).any():
        raise ValueError("Invalid sampling mass")
    return m, x, mass, [(src, te, None)]


def paired(args):
    tasks = bm.inventory(args)
    r = tasks.loc[tasks.key == args.key].iloc[0]
    m, x = bm.inputs(args, r)
    mass = bm.source_mass(args.h5ad, m, r.axis)
    names, y = np.unique(m.label, return_inverse=True)
    c, d = m.dataset_id.to_numpy(), m.donor_id.to_numpy()
    support = crl.response_weights(y, c, d, mass, len(names), crl.Config())[0]
    sites = sorted({s for s, i in support if names[i] == bm.ANCHOR
                    and sum(t == s for t, _ in support) >= 2})
    if len(sites) != 4:
        raise ValueError("Expected original four studies")
    parts = []
    for a, b in combinations(sites, 2):
        te = np.flatnonzero(np.isin(c, [a, b]))
        src = np.flatnonzero(~np.isin(c, [a, b]) & ~np.isin(d, d[te]))
        parts.append((src, te, [np.flatnonzero(c[te] == s) for s in (a, b)]))
    return m, x, mass, parts


def evaluate(key, prob, names, y, test, mass, sides):
    hard = prob.argmax(1)
    out = dict(ba=100*ba(y, hard))
    for i, name in enumerate(names):
        if (y == i).any():
            out["recall_" + ("NK" if name == NK else name)] = 100*(hard[y == i] == i).mean()
    mono = list(names).index(bm.ANCHOR)
    if sides is not None:
        both = list(bm.score(prob, y, test, mass, sides, mono))
        out.update(both[0], hard_error=both[1]["distortion"])
        return out
    truth = np.eye(len(names))[y]
    ids = pd.factorize(test.donor_id)[0]
    w = mass / np.bincount(ids, weights=mass)[ids]
    err = np.zeros((ids.max()+1, len(names)))
    np.add.at(err, ids, (prob-truth)*w[:, None])
    out["mae"] = 100*np.abs(err).mean()
    if key == "nk":
        nk, b = [list(names).index(s) for s in [NK, "precursor B cell"]]
        focus = np.flatnonzero(test.assay.eq("10x 5' v1"))
        pos = focus[y[focus] == nk]
        if len(pos) != 541 or test.iloc[pos].donor_id.nunique() != 5:
            raise ValueError("Wrong NK population")
        out.update(recall=100*(hard[pos] == nk).mean(), to_b=100*(hard[pos] == b).mean())
        for method, p in [("truth", truth), ("soft", prob), ("hard", np.eye(len(names))[hard])]:
            val = bm.donor_mean(p[focus], test.iloc[focus], mass[focus])
            out[method] = 100*(val[nk]-val[mono])
        for method in ["soft", "hard"]:
            out[method+"_error"] = abs(out[method]-out["truth"])
    return out


def models(x, meta, mass, xt, setup, seed):
    c, d = meta.dataset_id.to_numpy(), meta.donor_id.to_numpy()
    names, y = np.unique(meta.label, return_inverse=True)
    dev, _ = crl.split_validation(c, d, seed)
    if len(np.unique(y[dev])) != len(names):
        raise ValueError("Class lost in development split")
    base = crl.fit(x, meta.label, c, d, setup, seed, mass=mass)
    if len(dev) != base.info["n_dev"]:
        raise ValueError("Inconsistent development donors")
    erm = base.predict_proba(xt, "erm")
    yield "erm", erm, None, None, ""
    yield "crl_study", base.predict_proba(xt), None, None, base.info["reason"]
    alt = crl.fit(x, meta.label, c, d, setup, seed, mass=mass,
                  objective_context=meta.assay.to_numpy())
    np.testing.assert_allclose(alt.predict_proba(xt, "erm"), erm, atol=1e-6)
    yield "crl_assay", alt.predict_proba(xt), None, None, alt.info["reason"]
    train = base.scaler.transform(x[dev])
    target = base.scaler.transform(xt)
    frame = meta.iloc[dev]
    for arm, basis, moved in directions(train, frame, seed):
        if len(basis):
            _, prob = next(bm.fit_projection(train, y[dev], frame, target, basis,
                                             setup, seed, with_lc=False))
        else:
            prob = erm
        yield arm, prob, basis, moved, ""


def run(args):
    torch.set_num_threads(2)
    setup = bm.paper_args(bm.tr, "dataset_id", args.device)
    m, x, mass, parts = paired(args) if args.key in bm.BACKBONES else stress(args, args.key)
    names, y = np.unique(m.label, return_inverse=True)
    rows = []
    for j, (src, te, sides) in enumerate(parts):
        meta, test = m.iloc[src], m.iloc[te]
        if not set(meta.donor_id).isdisjoint(test.donor_id):
            raise ValueError("Donor overlap")
        seed = args.seed + 1000 + j
        dev, _ = crl.split_validation(meta.dataset_id.to_numpy(), meta.donor_id.to_numpy(), seed)
        scaler = bm.StandardScaler().fit(x[src[dev]])
        unit, w, n = separation(scaler.transform(x[te]), test)
        cols = np.unique(y[src])
        for arm, p, basis, moved, reason in models(x[src], meta, mass[src], x[te], setup, seed):
            prob = np.zeros((len(te), len(names)))
            prob[:, cols] = p
            np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
            if arm == "assay":
                actual = basis
            row = dict(key=args.key, seed=args.seed, pair=j, arm=arm, n_dev=len(dev),
                       reason=reason, n_sep=n, rank=0, lost=0., moved=moved)
            if basis is not None:
                row.update(rank=len(basis), lost=100*w @ ((unit @ basis.T)**2).sum(axis=1),
                           overlap=np.square(actual @ basis.T).sum()/len(actual) if len(actual) else np.nan)
            rows.append(dict(row, **evaluate(args.key, prob, names, y[te], test, mass[te], sides)))
        print(args.key, args.seed, j, "complete", flush=True)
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
