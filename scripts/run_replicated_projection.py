"""Paired held-study and assay checks for replicated projection on frozen cells."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import benchmark_crl as bm
import check_projection_axes as axes
from analyze_paper_projection import scores, context_groups
from refit_overall_performance import folds
from replicated_projection import bases
from run_paper_projection import BASE, LO, method_seed, splits
from paper_projection_fit import train


def options(x, m, src, te, individual=False):
    if (not len(src) or not len(te)
            or not set(m.donor_id.iloc[src]).isdisjoint(m.donor_id.iloc[te])):
        raise ValueError("Empty split or donor overlap")
    scaler = bm.StandardScaler()
    z = scaler.fit_transform(x[src])
    arms, audit = bases(z, m.iloc[src], individual=individual)
    return z, scaler.transform(x[te]), arms, audit


def unique_arms(arms):
    """Reuse identical subspaces instead of refitting duplicate heads."""
    seen = {}
    for arm, basis in arms.items():
        for previous, other in seen.items():
            if len(basis) == len(other) and (
                    not len(basis) or np.linalg.norm(basis - (basis @ other.T) @ other) < 1e-10):
                yield arm, basis, previous
                break
        else:
            seen[arm] = basis
            yield arm, basis, None


def marrow(args):
    setup = bm.paper_args(bm.tr, "dataset_id", args.device)
    m, x, mass, parts = axes.paired(args) if args.key in bm.BACKBONES else axes.stress(args, args.key)
    names, y = np.unique(m.label, return_inverse=True)
    rows, decisions = [], []
    for j, (src, te, sides) in enumerate(parts):
        seed = args.seed + 1000 + j
        meta, test = m.iloc[src], m.iloc[te]
        dev, _ = bm.crl.split_validation(meta.dataset_id.to_numpy(), meta.donor_id.to_numpy(), seed)
        idx = src[dev]
        cols, label = np.unique(y[idx], return_inverse=True)
        np.testing.assert_array_equal(cols, np.unique(y[src]))
        z, t, opts, audit = options(x, m, idx, te, args.individual)
        decisions.append(dict(pair=j, audit=audit))
        unit, w, n = axes.separation(t, test)
        preds = {}
        for arm, basis, reuse in unique_arms(opts):
            if reuse is None:
                _, p = next(bm.fit_projection(z, label, m.iloc[idx], t, basis, setup, seed,
                                              with_lc=False))
                prob = np.zeros((len(te), len(names)))
                prob[:, cols] = p
                np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
                preds[arm] = prob
            else:
                prob = preds[reuse]
            rows.append(dict(key=args.key, seed=args.seed, pair=j, arm=arm, n_dev=len(dev),
                             n_sep=n, rank=len(basis), reuse=reuse,
                             lost=100*w @ ((unit @ basis.T)**2).sum(axis=1),
                             **axes.evaluate(args.key, prob, names, y[te], test, mass[te], sides)))
        print(args.key, args.seed, j, [len(v) for v in opts.values()], flush=True)
    return rows, decisions


def transfer(args):
    """All non-marrow paper leave-one rows. Strict donor exclusion, shared ERM."""
    r = bm.inventory(args).loc[lambda t: t.key == args.key].iloc[0]
    m, x = bm.inputs(args, r)
    names, y = np.unique(m.label, return_inverse=True)
    setup = bm.paper_args(bm.tr, r.axis, args.device)
    parts = list(folds(args, r, m, args.seed))
    checks = list(splits(m, r.axis, LO, args.seed))
    if len(parts) != len(checks):
        raise ValueError("Fold count mismatch")
    estimates, ranks, decisions = {}, {}, []
    for j, ((src, te), (task, candidates, held)) in enumerate(zip(parts, checks)):
        np.testing.assert_array_equal(te, held)
        ok = ~m.donor_id.iloc[candidates].isin(m.donor_id.iloc[te]).to_numpy()
        np.testing.assert_array_equal(src, candidates[ok])
        z, t, opts, audit = options(x, m, src, te)
        decisions.append(dict(pair=j, audit=audit))
        seed = method_seed(bm.tr, args.seed, task, BASE)
        for arm, basis, reuse in unique_arms(opts):
            if reuse is None:
                pred = train(bm.project(z, basis), bm.project(t, basis), m.iloc[src],
                             r.axis, BASE, seed, setup, False)
                p = pd.Index(names).get_indexer(pred)
                if p.min() < 0:
                    raise ValueError("Unknown predicted label")
            else:
                p = estimates[reuse][-1]
            estimates.setdefault(arm, []).append(p)
            ranks.setdefault(arm, []).append(len(basis))
    idx = np.concatenate([te for _, te in parts])
    if len(idx) != len(set(idx)):
        raise ValueError("Test cells repeated across folds")
    frame = m.iloc[idx].reset_index(drop=True)
    groups = context_groups(frame, r.axis)
    boundaries = np.cumsum([len(te) for _, te in parts])[:-1]
    fold = np.split(np.arange(len(idx)), boundaries)
    rows = []
    for arm, values in estimates.items():
        metrics, _ = scores(y[idx], np.concatenate(values), groups, fold)
        rows.append(dict(key=args.key, model=r.model, task=r.task, axis=r.axis,
                         seed=args.seed, arm=arm, n_folds=len(parts), active=np.count_nonzero(ranks[arm]),
                         rank=np.mean(ranks[arm]), worst=100*metrics["worst"], ba=100*metrics["avg"],
                         gap=100*metrics["gap"]))
    return rows, decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["data", "h5ad", "out", "ag", "prepared", "fm", "paper"]:
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--key", choices=[*bm.BACKBONES, "nk", "bd"]+[
        f"paper{i:02d}" for i in range(8, 23)], required=True)
    p.add_argument("--seed", type=int, choices=bm.SEEDS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--individual", action="store_true")
    args = p.parse_args()
    if args.individual and args.key not in [*bm.BACKBONES, "nk", "bd"]:
        p.error("Individual directions are a marrow-only follow-up")
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in ([args.seed] if args.seed else bm.SEEDS):
        args.seed = seed
        stem = args.out/f"{args.key}_{seed}"
        if stem.with_suffix(".csv").exists() or stem.with_suffix(".json").exists():
            raise FileExistsError(stem)
        rows, records = (marrow(args) if args.key in [*bm.BACKBONES, "nk", "bd"] else transfer(args))
        with stem.with_suffix(".json").open("x") as f:
            json.dump(records, f, allow_nan=False)
        pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False, mode="x")
        print(args.key, seed, "finished", flush=True)
