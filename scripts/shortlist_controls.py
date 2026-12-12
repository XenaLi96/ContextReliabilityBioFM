"""Matched 20-epoch potential outcomes for the two projection arms.

Only for retrospective evaluation. This module is never used by the selector.
"""
import fcntl
import json
import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from paper_projection_fit import train, tr
from run_paper_projection import LC, SCA, assay_basis, paper_args, project, sha
from shortlist_data import cli, inventory, inputs, folds, fingerprint, SEEDS


def fit(args, r, m, x, seed, dest):
    cfg = paper_args(tr, r.axis, "cuda")
    classes = np.unique(m.label)
    arrays, records = {}, []
    for j, src, test, init in folds(args, r, m, seed):
        sub = m.iloc[src]
        scaler = StandardScaler()
        a = scaler.fit_transform(x[src])
        basis, _ = assay_basis(a, sub)
        rec = dict(j=j, rank=len(basis), source=fingerprint(x[src], sub, r.axis), init=int(init))
        records.append(rec)
        arrays[f"idx_{j}"] = test
        if not len(basis):
            continue
        a, b = project(a, basis), project(scaler.transform(x[test]), basis)
        for method in (LC, SCA):
            start = time.monotonic()
            pred = train(a, b, sub, r.axis, method, init, cfg, False)
            torch.cuda.synchronize()
            rec[method] = time.monotonic()-start
            ids = np.searchsorted(classes, pred)
            np.testing.assert_array_equal(classes[ids], pred)
            arrays[f"{method}_{j}"] = ids.astype(np.int16)
    info = dict(seed=seed, key=r.key, records=records, runner=sha(__file__),
                gpu=torch.cuda.get_device_name())
    temp = dest.with_suffix(".pending.npz")
    np.savez_compressed(temp, info=json.dumps(info), **arrays)
    temp.replace(dest)
    print(r.key, seed, [a["rank"] for a in records], flush=True)


def main(args):
    torch.set_num_threads(2)
    out = args.out/"projected"
    out.mkdir(parents=True, exist_ok=True)
    for r in inventory(args).values():
        # Extra study projections exist with matching initializations.
        if r.key.startswith("extra") and r.axis == "dataset_id":
            continue
        m = None
        for seed in SEEDS:
            dst = out/f"{r.key}_{seed}.npz"
            if dst.exists():
                continue
            with dst.with_suffix(".lock").open("a") as fd:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not dst.exists():
                    if m is None:
                        m, x = inputs(args, r)
                    fit(args, r, m, x, seed, dst)


if __name__ == "__main__":
    main(cli().parse_args())
