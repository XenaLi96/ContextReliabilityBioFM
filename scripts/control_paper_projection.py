"""Post-hoc same-rank controls via the unmodified public trainer (CPU or GPU)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_paper_projection import (
    LC, SEEDS, assay_basis, get_meta, method_seed, paper_args, project, sha, splits, tasks,
)
from control_ag2_projection_rank import bases

CASES = {8: "6a270451-b4d9-43e0-aa89-e33aac1ac74b",
         9: "6a270451-b4d9-43e0-aa89-e33aac1ac74b", 11: "Smart-seq2"}


def fit(data, fm, output, index, device):
    import torch
    import train_support_calibrated_interventions as tr
    torch.set_num_threads(2)
    i, seed = [(r, s) for r in CASES for s in SEEDS][index]
    r = tasks(data).iloc[i]
    m, path = get_meta(data, r, fm)
    axis = r.context_field
    task, source, target = next(t for t in splits(m, axis, r.split_type, seed)
                                if t[0]["value"] == CASES[i])
    source = source[~m.donor_id.iloc[source].isin(m.donor_id.iloc[target]).to_numpy()]
    train, test = m.iloc[source], m.iloc[target]
    assert not set(train.donor_id) & set(test.donor_id)
    x = tr.read_embedding(path, "embeddings")
    scaler = StandardScaler()
    a = scaler.fit_transform(x[source]).astype(np.float32)
    b = scaler.transform(x[target]).astype(np.float32)
    basis, _ = assay_basis(a, train)
    cfg = paper_args(tr, axis, device)
    sd = method_seed(tr, seed, task, LC)
    labels = pd.Index(sorted(m.label.unique()))
    results = dict(row=i, seed=seed, rank=len(basis), train=source, test=target,
                   sd=sd, trainer=sha(tr.__file__), script=sha(__file__),
                   classes=labels.to_numpy(dtype=str), device=device)
    for transform, directions in bases(a, basis, seed).items():
        pred = tr.train_predict(project(a, directions), train.label.to_numpy(), train[axis].to_numpy(),
                                project(b, directions), test[axis].to_numpy(), LC, cfg, sd,
                                donor_train=train.donor_id.to_numpy())
        results[transform] = labels.get_indexer(pred)
        assert results[transform].min() >= 0
        print(i, seed, transform, len(pred), flush=True)
    dest = output / "controls"
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / f"row_{i:02d}_{seed}.npz", **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fm", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--index", type=int, required=True, choices=range(len(CASES)*len(SEEDS)))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    a = p.parse_args()
    fit(a.data, a.fm, a.output, a.index, a.device)
