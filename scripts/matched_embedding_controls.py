"""Matched training/evaluation partitions for scoring a single-embedding choice."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from analyze_paper_projection import ba, NAMES
from complete_router_controls import splits, data
from fit_projection_gate import ag_data, fingerprint
from run_paper_projection import LC, SCA, SEEDS, paper_args, sha
from run_projection_gate_extra import MODELS


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ["fm", "ag", "gate", "history", "out"]:
        p.add_argument("--" + opt, type=Path, required=True)
    return p


def aligned(args, tissue, model, reference=None):
    if model == "ag2":
        assert tissue == "bone_marrow"
        m, x = data(args, "ag", 0)
    else:
        root = args.fm / (model + "_" + tissue)
        m = pd.read_csv(root/"metadata.csv", dtype={"donor_id": str})
        with np.load(root/MODELS[model]) as f:
            if "cell_index" in f:
                np.testing.assert_array_equal(f["cell_index"], m.cell_index)
            x = f["embeddings"].astype(np.float32)
    assert len(x) == len(m) and m.cell_index.is_unique
    if reference is not None:
        ix = pd.Index(m.cell_index).get_indexer(reference.cell_index)
        assert ix.min() >= 0
        m, x = m.iloc[ix].reset_index(drop=True), x[ix]
        for k in ("cell_index", "donor_id", "dataset_id", "assay", "label"):
            np.testing.assert_array_equal(m[k], reference[k])
    return m, x


def matched(args, m, i):
    j, task, src, test = next(splits(args, "ag", i, m))
    assert j == i and not set(m.donor_id.iloc[src]) & set(m.donor_id.iloc[test])
    np.testing.assert_array_equal(test, np.flatnonzero(m[task["axis"]].eq(task["context"])))
    return task["axis"], src, test


def run(args):
    from paper_projection_fit import tr, train
    root = args.out / "matched"
    root.mkdir(parents=True, exist_ok=True)
    m, _ = ag_data(args.ag)
    classes = pd.Index(sorted(m.label.unique()))
    for model in MODELS:
        _, x = aligned(args, "bone_marrow", model, m)
        for i in range(8):
            path = root / f"{model}_{i}.npz"
            with path.with_suffix(".lock").open("a") as fd:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    continue
                axis, src, test = matched(args, m, i)
                sub = m.iloc[src]
                scaler = StandardScaler()
                z, v = scaler.fit_transform(x[src]), scaler.transform(x[test])
                cfg = paper_args(tr, axis, "cuda")
                with np.load(args.history/"controls"/f"ag_{i:02d}.npz") as ref:
                    meta = json.loads(ref["info"].item())["records"][0]
                    np.testing.assert_array_equal(test, ref[f"test_{i}"])
                    np.testing.assert_array_equal(classes, ref["classes"])
                result = dict(train=src, test=test, source=fingerprint(x[src], sub, axis),
                              runner=sha(__file__), classes=classes.to_numpy(str))
                for seed in SEEDS:
                    for method in (LC, SCA):
                        init = meta["seeds"][str(seed)]
                        pred = train(z, v, sub, axis, method, init, cfg, False)
                        ids = classes.get_indexer(pred)
                        assert ids.min() >= 0
                        result[f"{method}_{seed}"] = ids.astype(np.int16)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **result)
                tmp.replace(path)
                print(model, i, "done", flush=True)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    run(args_parser().parse_args())
