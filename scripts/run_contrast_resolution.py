"""Matched CRL pilot on the existing strict marrow dataset holdouts."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

import contrast_resolution as crl
from refit_overall_performance import inputs, inventory, folds, fingerprint
from run_paper_projection import SEEDS, paper_args, sha
import train_support_calibrated_interventions as tr


def source_mass(path, frame, axis):
    """Recover capped-stratum counts, not predictions, from categorical .obs."""
    keys = ["donor_id", axis, "label"]
    counts = {}
    with h5py.File(path, "r") as f:
        for key in keys:
            node = f["obs/cell_type" if key == "label" else "obs/" + key]
            counts[key] = pd.Categorical.from_codes(
                node["codes"][:], np.char.strip(node["categories"].asstr()[:].astype(str)))
    obs = pd.DataFrame(counts)
    n = obs.groupby(keys, observed=True).size()
    sampled = frame.groupby(keys).cell_index.transform("size").to_numpy()
    total = n.reindex(pd.MultiIndex.from_frame(frame[keys])).to_numpy()
    if not np.isfinite(total).all() or (total < sampled).any():
        raise ValueError("Missing or inconsistent source strata")
    return total / sampled


def run(args):
    torch.set_num_threads(2)
    cfg = crl.Config(delta=args.delta)
    r = inventory(args).iloc[args.row]
    m, x = inputs(args, r)
    mass = source_mass(args.h5ad, m, r.axis)
    setup = paper_args(tr, r.axis, args.device)
    classes = pd.Index(sorted(m.label.unique()))
    seed = args.seed
    arms = ["erm", "candidate", "crl"]
    parts = list(folds(args, r, m, seed))
    record = dict(row=args.row, seed=seed, model=r.model, config=asdict(cfg),
                  fingerprint=fingerprint(m, r), source=sha(crl.__file__), folds=[])
    idx = np.concatenate([te for _, te in parts])
    if len(np.unique(idx)) != len(idx):
        raise ValueError("Test rows repeated across folds")
    output = np.zeros((len(arms), len(m), len(classes)), dtype=np.float32)
    for j, (src, te) in enumerate(parts):
        a, b = m.iloc[src], m.iloc[te]
        if (not set(a.donor_id).isdisjoint(b.donor_id) or b[r.axis].nunique() != 1
                or not set(a[r.axis]).isdisjoint(b[r.axis])):
            raise ValueError("Invalid outer split")
        model = crl.fit(x[src], a.label, a[r.axis], a.donor_id, setup,
                        seed+100*(j+1), cfg, mass[src])
        for u, arm in enumerate(arms):
            output[u][np.ix_(te, classes.get_indexer(model.classes))] = model.predict_proba(x[te], arm)
        record["folds"].append(dict(model.info, fold=j, size=len(te)))
        print(r.key, seed, j, model.info["reason"], model.info["n_cross"], flush=True)

    np.testing.assert_allclose(output[:, idx].sum(2), 1, atol=1e-6)
    args.out.mkdir(parents=True, exist_ok=True)
    dst = args.out / f"{r.key}_{seed}.npz"
    with dst.open("xb") as f:
        np.savez_compressed(f, info=json.dumps(record), idx=idx, mass=mass[idx],
                            classes=classes.to_numpy(str),
                            **dict(zip(arms, output[:, idx])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "paper", "h5ad", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--fm", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--row", type=int, choices=[5, 7], default=5)
    p.add_argument("--delta", type=float, default=.10)
    run(p.parse_args())
