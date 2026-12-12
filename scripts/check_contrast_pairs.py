"""Independent-of-head-change check: withhold each eligible pair jointly."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contrast_resolution as crl
from refit_overall_performance import inputs, inventory
from run_contrast_resolution import source_mass
from run_paper_projection import SEEDS, paper_args
import train_support_calibrated_interventions as tr
from analyze_paper_projection import ba


def donor_mean(matrix, frame, mass):
    unit = pd.factorize(frame.donor_id)[0]
    w = mass / np.bincount(unit, weights=mass)[unit]
    return w @ matrix / len(np.unique(unit))


def run(args):
    torch.set_num_threads(2)
    cfg = crl.Config()
    r = inventory(args).iloc[args.row]
    m, x = inputs(args, r)
    mass = source_mass(args.h5ad, m, r.axis)
    setup = paper_args(tr, r.axis, args.device)
    names, y = np.unique(m.label, return_inverse=True)
    c, donors = m[r.axis].to_numpy(), m.donor_id.to_numpy()
    anchor = "classical monocyte"
    k = len(names)
    readout = list(names).index(anchor)
    support = crl.response_weights(y, c, donors, mass, k, cfg)[0]
    sites = sorted({s for s, label in support if label == readout
                    and sum(t == s for t, _ in support) >= 2})
    rows = []
    for j, (left, right) in enumerate(combinations(sites, 2)):
        test = np.isin(c, [left, right])
        src = np.flatnonzero(~test & ~np.isin(donors, donors[test]))
        te = np.flatnonzero(test)
        split_seed = args.seed + 1000 + j
        model = crl.fit(x[src], m.label.iloc[src], c[src], donors[src], setup,
                        split_seed, cfg, mass[src])
        cols = pd.Index(names).get_indexer(model.classes)
        frame = m.iloc[te]
        sides = [np.flatnonzero(c[te] == s) for s in (left, right)]

        def contrast(probs):
            a, b = [donor_mean(probs[ids], frame.iloc[ids], mass[te][ids]) for ids in sides]
            return (a - b) * 100

        ref = contrast(np.eye(k)[y[te]])
        qry = crl.Design(y[te], c[te], donors[te], mass[te], k, cfg, "cpu")
        mask = [a != b and names[i] == anchor for a, b, i, _ in qry.keys]
        for arm in ("erm", "candidate", "crl"):
            prob = np.zeros((len(te), k))
            prob[:, cols] = model.predict_proba(x[te], arm)
            hard = prob.argmax(1)
            b, g = crl.parts(qry.response(torch.as_tensor(prob)), qry.query)
            for estimator, p in (("soft", prob), ("hard", np.eye(k)[hard])):
                pred = contrast(p)
                rows.append(dict(row=args.row, seed=args.seed, pair=j, arm=arm,
                                 accepted=model.info["accepted"], reason=model.info["reason"],
                                 active=anchor in model.info["active"], estimator=estimator,
                                 truth=ref[readout], pred=pred[readout],
                                 distortion=abs(pred[readout]-ref[readout]),
                                 all_distortion=np.abs(pred-ref).mean(),
                                 ba=100*ba(y[te], hard),
                                 soft_swap_risk=crl.risk(b, g, cfg.delta)[mask].mean().item()))
        print(args.row, args.seed, j, model.info["reason"], flush=True)
    if not rows:
        raise ValueError("No eligible pair")
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.out / f"pairs_{args.row}_{args.seed}.csv", index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "h5ad", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--fm", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--row", type=int, choices=[5, 7], default=5)
    run(p.parse_args())
