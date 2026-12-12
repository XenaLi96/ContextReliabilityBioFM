"""Isolate projection vs weighting, matching the original LC initialization."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_paper_projection import (
    BASE, SEEDS, assay_basis, get_meta, paper_args, project, tasks, sha
)
from control_paper_projection import CASES


def run(data, fm, output, index):
    import torch
    import train_support_calibrated_interventions as tr
    torch.set_num_threads(2)
    i, seed = [(i, seed) for i in (8, 9) for seed in SEEDS][index]
    r = tasks(data).iloc[i]
    m, path = get_meta(data, r, fm)
    axis = r.context_field
    with np.load(output / "controls" / f"row_{i:02d}_{seed}.npz") as match:
        source, target = match["train"], match["test"]
        sd, rank = int(match["sd"]), int(match["rank"])
        assert match["trainer"].item() == sha(tr.__file__) and match["device"].item() == "cpu"
    train, test = m.iloc[source], m.iloc[target]
    assert test[axis].eq(CASES[i]).all()
    assert not set(train.donor_id) & set(test.donor_id)
    x = tr.read_embedding(path, "embeddings")
    scaler = StandardScaler()
    a = scaler.fit_transform(x[source]).astype(np.float32)
    b = scaler.transform(x[target]).astype(np.float32)
    basis, _ = assay_basis(a, train)
    assert len(basis) == rank
    cfg = paper_args(tr, axis, "cpu")
    labels = pd.Index(sorted(m.label.unique()))
    results = dict(row=i, seed=seed, sd=sd, test=target, script=sha(__file__),
                   classes=labels.to_numpy(dtype=str))
    for tag, directions in [("erm_raw", basis[:0]), ("erm_proj", basis)]:
        pred = tr.train_predict(project(a, directions), train.label.to_numpy(), train[axis].to_numpy(),
                                project(b, directions), test[axis].to_numpy(), BASE, cfg, sd,
                                donor_train=train.donor_id.to_numpy())
        results[tag] = labels.get_indexer(pred)
        assert results[tag].min() >= 0
    np.savez_compressed(output / "controls" / f"erm_{i:02d}_{seed}.npz", **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fm", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--index", type=int, required=True, choices=range(10))
    args = p.parse_args()
    run(args.data, args.fm, args.output, args.index)
