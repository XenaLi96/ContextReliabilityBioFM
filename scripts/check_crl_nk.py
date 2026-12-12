"""Retrospective AG2 NK stress test on the frozen original study holdout."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import contrast_resolution as crl
import train_support_calibrated_interventions as tr
from benchmark_crl import matched, projected
from run_paper_projection import SEEDS, paper_args
from run_ag2_support_projection import inputs, HEALTHY
from analyze_paper_projection import ba, NK
from check_contrast_pairs import donor_mean


def run(args):
    torch.set_num_threads(2)
    m, x, src, te, _, _, _ = inputs(args.ag, HEALTHY, args.seed)
    source = pd.read_csv(args.prepared/"source_stratum_counts.csv",
                         dtype={"donor_id": str}).rename(columns={"true_label": "label"})
    keys = ["dataset_id", "donor_id", "assay", "label"]
    total = source.set_index(keys).source_cells.reindex(pd.MultiIndex.from_frame(m[keys])).to_numpy()
    mass = total / m.groupby(keys).cell_index.transform("size").to_numpy()
    if not np.isfinite(mass).all() or (mass < 1).any():
        raise ValueError("Invalid sampling mass")
    test = m.iloc[te]
    focus = np.flatnonzero(test.assay.eq("10x 5' v1"))
    names, y = np.unique(m.label, return_inverse=True)
    nk, mono, b = [list(names).index(s) for s in [NK, "classical monocyte", "precursor B cell"]]
    pos = focus[y[te][focus] == nk]
    if len(pos) != 541 or test.iloc[pos].donor_id.nunique() != 5 or test.iloc[focus].donor_id.nunique() != 5:
        raise ValueError("Expected original five-donor stress case")
    seed = args.seed+1000
    setup = paper_args(tr, "dataset_id", args.device)
    cfg = crl.Config()
    c, d = m.dataset_id.to_numpy()[src], m.donor_id.to_numpy()[src]
    predict, info = matched(x[src], m.label.to_numpy()[src], c, d, mass[src], setup, seed, cfg)

    dev, _ = crl.split_validation(c, d, seed)
    if len(dev) != info["n_dev"] or len(np.unique(y[src][dev])) != len(names):
        raise ValueError("Cannot match projected arms")
    probs = predict(x[te])
    probs.update(projected(x[src][dev], y[src][dev], m.iloc[src[dev]], x[te], setup, seed))
    design = crl.Design(y[src][dev], c[dev], d[dev], mass[src][dev], len(names), cfg, "cpu")
    partners = sorted({names[j] for a, b0, i, j in design.keys if a != b0 and i == nk})
    print("NK development contrast partners:", partners, flush=True)

    def contrast(p):
        means = donor_mean(p[focus], test.iloc[focus], mass[te][focus])
        return (means[nk]-means[mono])*100

    ref = contrast(np.eye(len(names))[y[te]])
    rows = []
    for arm, p in probs.items():
        hard = p.argmax(1)
        h = contrast(np.eye(len(names))[hard])
        s = contrast(p)
        rows.append(dict(seed=args.seed, arm=arm, reason=info["reason"],
                         nk_supported=nk in design.active, study_ba=100*ba(y[te], hard),
                         recall=100*(hard[pos] == nk).mean(), to_b=100*(hard[pos] == b).mean(),
                         ref=ref, hard=h, soft=s, hard_error=abs(h-ref), soft_error=abs(s-ref)))
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.out/f"nk_{args.seed}.csv", mode="x", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["ag", "prepared", "out"]:
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
