"""Retrospective AG2 assay/dataset coverage and equal-rank negative controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import benchmark_crl as bm
from analyze_paper_projection import NK, ba
from run_ag2_support_projection import HEALTHY, inputs
from run_replicated_projection import options, unique_arms

TASKS = [f"{k}__holdout{j}" for k, n in [("assay", 3), ("dataset_id", 5)] for j in range(n)]
STRESS = [HEALTHY, "assay__holdout2"]


def run(args):
    torch.set_num_threads(2)
    setup = bm.paper_args(bm.tr, "dataset_id", args.device)
    m, x, src, te, spec, _, _ = inputs(args.ag, args.task, bm.SEEDS[0])
    names, y = np.unique(m.label, return_inverse=True)
    meta, test = m.iloc[src], m.iloc[te]
    rows = []
    # Strict leave-one membership is fixed across seeds. Check the archives.
    for run_seed in bm.SEEDS:
        root = args.ag/"strict_paper"/f"seed_{run_seed}"
        with np.load(root/"splits.npz", allow_pickle=False) as split:
            np.testing.assert_array_equal(src, split[args.task+"_train"])
            np.testing.assert_array_equal(te, split[args.task+"_test"])
        seed = run_seed+1000
        dev, _ = bm.crl.split_validation(meta.dataset_id.to_numpy(), meta.donor_id.to_numpy(), seed)
        idx = src[dev]
        cols, label = np.unique(y[idx], return_inverse=True)
        np.testing.assert_array_equal(cols, np.unique(y[src]))
        z, t, opts, audit = options(x, m, idx, te)
        rank = len(opts["replicated"])
        rng = np.random.default_rng([seed, TASKS.index(args.task), 27])
        for j in range(3):
            opts[f"random{j}"] = np.linalg.qr(rng.normal(size=(z.shape[1], rank)))[0].T
        preds = {}
        for arm, basis, reuse in unique_arms(opts):
            if reuse is None:
                _, p = next(bm.fit_projection(z, label, m.iloc[idx], t, basis, setup, seed,
                                              with_lc=False))
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                preds[arm] = cols[p.argmax(1)]
            pred = preds[reuse or arm]
            recall = np.nan
            if args.task == HEALTHY:
                pos = test.assay.eq("10x 5' v1").to_numpy() & (names[y[te]] == NK)
                if pos.sum() != 541 or test.loc[pos].donor_id.nunique() != 5:
                    raise ValueError("NK group changed")
                recall = 100*(pred[pos] == y[te][pos]).mean()
            rows.append(dict(task=args.task, axis=spec["axis"], seed=run_seed, arm=arm,
                             rank=len(basis), accepted=sum(p["accepted"] for p in audit),
                             ba=100*ba(y[te], pred), recall=recall, n_dev=len(dev)))
        print(args.task, run_seed, rank, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.out/f"{args.task}.csv", mode="x", index=False)


def summarize(out):
    frame = pd.concat([pd.read_csv(out/f"{key}.csv") for key in TASKS])
    keys = ["task", "seed", "arm"]
    arms = ["erm", "assay", "pooled", "replicated", "random0", "random1", "random2"]
    index = pd.MultiIndex.from_frame(frame[keys])
    expected = pd.MultiIndex.from_product([TASKS, bm.SEEDS, arms])
    if (not index.is_unique or set(index) != set(expected) or not np.isfinite(frame.ba).all()
            or not np.isfinite(frame[frame.task == HEALTHY].recall).all()):
        raise ValueError("Missing AG2 comparison")
    ranks = frame.pivot(index=keys[:2], columns="arm", values="rank")
    for arm in arms[-3:]:
        np.testing.assert_array_equal(ranks[arm], ranks.replicated)
    frame.loc[frame.arm.str.startswith("random"), "arm"] = "random"
    data = frame.groupby(keys+["axis"])[["ba", "recall", "rank"]].mean().reset_index()
    by_task = data.groupby(["task", "arm"])[["ba", "recall", "rank"]].mean()
    by_task.to_csv(out/"by_task.csv", mode="x")
    results = []
    for scope, subset in [("other_six", data[~data.task.isin(STRESS)]), *list(data.groupby("axis"))]:
        wide = subset.pivot(index=["task", "seed"], columns="arm", values="ba")
        for arm in wide.columns:
            gain = (wide[arm] - wide.erm).groupby(level=0).mean()
            results.append(dict(scope=scope, arm=arm, n=len(gain), mean=wide[arm].mean(),
                                worst=wide[arm].groupby(level=1).min().mean(),
                                wins=(gain>1e-8).sum(), losses=(gain < -1e-8).sum()))
    pd.DataFrame(results).to_csv(out/"summary.csv", mode="x", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ag", type=Path)
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.task:
        if args.ag is None:
            p.error("--ag is required for fitting")
        run(args)
    else:
        summarize(args.out)
