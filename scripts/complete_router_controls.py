"""Fit benchmark controls only, never used by the new-model selector."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fit_projection_gate import ag_data, fingerprint
from run_paper_projection import BASE, LC, SCA, SEEDS, assay_basis, project, paper_args, method_seed, sha
from run_projection_gate_extra import EXTRA, extra_data


def splits(args, group, i, m):
    if group == "ag":
        folder = args.ag / "paper_recipe_20261210/strict_paper" / f"seed_{SEEDS[0]}"
        tasks = json.loads((folder / "tasks.json").read_text())
        with np.load(folder / "splits.npz") as f:
            tasks = sorted((t for t in tasks if t["regime"] == "leave_one"), key=lambda t: t["task"])
            t = tasks[i]
            yield i, t, f[t["task"]+"_train"], f[t["task"]+"_test"]
    else:
        with np.load(args.gate / "extra" / f"extra_{i:02d}.npz") as f:
            info = json.loads(f["info"].item())
            for r in info["records"]:
                if r["skipped"]:
                    continue
                j = r["j"]
                t = dict(regime="leave_one", axis=info["axis"], context=r["value"],
                         original_ordinal=j)
                yield j, t, f[f"train_{j}"], f[f"test_{j}"]


def data(args, group, i):
    m, path = ag_data(args.ag) if group == "ag" else extra_data(args.fm, i)
    with np.load(path) as f:
        x = f["embeddings"].astype(np.float32)
        if "cell_index" in f:
            np.testing.assert_array_equal(f["cell_index"], m.cell_index)
    assert len(m) == len(x)
    return m, x


def fit(args, group, i, dst):
    from paper_projection_fit import tr, train
    m, x = data(args, group, i)
    classes = pd.Index(sorted(m.label.unique()))
    arrays = {"classes": classes.to_numpy(dtype=str)}
    records = []
    for j, task, src, test in splits(args, group, i, m):
        axis = task["axis"]
        np.testing.assert_array_equal(test, np.flatnonzero(m[axis].eq(task["context"])))
        np.testing.assert_array_equal(src, np.flatnonzero(~m.donor_id.isin(m.donor_id.iloc[test])))
        sub = m.iloc[src]
        scaler = StandardScaler()
        a, b = scaler.fit_transform(x[src]), scaler.transform(x[test])
        basis, _ = assay_basis(a, sub)
        cfg = paper_args(tr, axis, "cuda")
        init = {seed: method_seed(tr, seed, task, BASE if group == "ag" else LC) for seed in SEEDS}
        records.append(dict(j=j, axis=axis, train=fingerprint(x[src], sub, axis),
                            rank=len(basis), seeds=init))
        arrays[f"test_{j}"] = test
        for proj in (0, 1):
            if proj and (axis != "dataset_id" or not len(basis)):
                continue
            aa, bb = (project(a, basis), project(b, basis)) if proj else (a, b)
            for method in (BASE, LC, SCA):
                for seed in SEEDS:
                    pred = train(aa, bb, sub, axis, method, init[seed], cfg, False)
                    ids = classes.get_indexer(pred)
                    assert (ids >= 0).all()
                    arrays[f"{j}_{proj}_{method}_{seed}"] = ids.astype(np.int16)
        print(group, i, j, "complete", flush=True)
    arrays["info"] = np.asarray(json.dumps(dict(records=records, runner=sha(__file__))))
    temp = dst.with_suffix(".pending.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(dst)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("gate", "fm", "ag", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    return p


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    args = arguments().parse_args()
    folder = args.out / "controls"
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [("extra", i) for i in reversed(range(len(EXTRA)))] + [("ag", i) for i in range(8)]
    for group, i in jobs:
        dst = folder / f"{group}_{i:02d}.npz"
        with dst.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not dst.exists():
                fit(args, group, i, dst)
