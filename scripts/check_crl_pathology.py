"""Check whether strict CRL is trainable for a jointly unseen site pair."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contrast_resolution as crl
from refit_overall_performance import inputs, inventory, IMAGE, GENES
from run_paper_projection import SEEDS, paper_args
import train_support_calibrated_interventions as tr


def run(args):
    torch.set_num_threads(1)
    tasks = inventory(args)
    cfg = crl.Config()
    rows = []
    for gene in GENES:
        r = tasks.loc[tasks.key == gene + "_" + args.model].iloc[0]
        m, x = inputs(args, r)
        sites = sorted(m.site[m.eligible].unique())
        y = m.label.str.endswith("_mut").to_numpy(int)
        c, d = m.site.to_numpy(), m.donor_id.to_numpy()
        for j, (a, b) in enumerate(combinations(sites, 2)):
            te = (c == a) | (c == b)
            src = ~te & ~np.isin(d, d[te])
            full = crl.Design(y[src], c[src], d[src], np.ones(src.sum()), 2, cfg, "cpu")
            for seed in SEEDS:
                setup = paper_args(tr, "site", "cpu")
                fit = crl.fit(x[src], y[src], c[src], d[src], setup, seed+1000+j, cfg)
                positive = list(fit.classes).index("1")
                prob = fit.predict_proba(x[te])[:, positive]
                if not fit.info["n_cross"]:
                    np.testing.assert_array_equal(prob, fit.predict_proba(x[te], "erm")[:, positive])
                left = c[te] == a
                actual = 100*(y[c == a].mean() - y[c == b].mean())
                estimate = 100*float(prob[left].mean() - prob[~left].mean())
                rows.append(dict(model=args.model, gene=gene, pair=j, seed=seed,
                                 full_cross=full.cross, dev_cross=fit.info["n_cross"],
                                 reason=fit.info["reason"], actual=actual, estimate=estimate,
                                 distortion=abs(actual-estimate), reversal=actual*estimate < 0))
        print(args.model, gene, len(sites), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / f"site_{args.model}.csv", index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=IMAGE, required=True)
    run(p.parse_args())
