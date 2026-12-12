"""Exercise the actual one-full-fit path against cached potential outcomes."""
import json
import time

import numpy as np
import torch

from evaluate_shortlist import controls
from shortlist_data import cli, inventory, inputs, folds, fingerprint, deployment, SEEDS, stem
from train_shortlist import fit_one
from shortlist import pilot


def check(args):
    torch.set_num_threads(2)
    results = []
    for key in ("paper00", "paper04", "paper05", "ag_assay_leave", "ag_dataset_id_leave"):
        r = inventory(args)[key]
        m, x = inputs(args, r)
        classes = np.unique(m.label)
        seed = SEEDS[0]
        parts = list(folds(args, r, m, seed))
        digests = {j: fingerprint(x[src], m.iloc[src], r.axis) for j, src, _, _ in parts}
        cache = controls(args, r, m, parts, seed, digests)
        for (j, src, te, init), (_, full) in zip(parts, cache, strict=True):
            if j > 1:
                continue
            sub = m.iloc[src]
            name = stem(r, j, seed)
            start = time.monotonic()
            plan = pilot(x[src], sub, r.axis, deployment(r.axis, r.split == "cv"))
            torch.cuda.synchronize()
            split_time = time.monotonic()
            pred = fit_one(x[src], sub, x[te], r.axis, plan["choice"], init)
            torch.cuda.synchronize()
            elapsed = time.monotonic()-split_time
            reference = json.loads((args.out/"pilots"/(name+".json")).read_text())
            results.append(dict(name=name, frozen=reference["choice"], new=plan["choice"],
                                refit_seconds=elapsed, pilot_seconds=split_time-start,
                                mismatch=int((pred != classes[full[plan["choice"]]]).sum()),
                                cells=len(te), gpu=torch.cuda.get_device_name()))
            print(results[-1], flush=True)
    with (args.out/"refit_check.json").open("x") as f:
        json.dump(results, f)


if __name__ == "__main__":
    check(cli().parse_args())
