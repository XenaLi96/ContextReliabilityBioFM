#!/usr/bin/env python3
"""Exploratory LC controls: no projection, random rank, leading PCs, conditional."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from run_ag2_support_projection import (
    HEALTHY, SEEDS, assay_basis, atomic_csv, import_training, inputs, json_save,
    method_seed, paper_args, project, sha,
)


def bases(x, basis, seed):
    rank = len(basis)
    if not rank:
        raise ValueError("This control requires a nonempty projection")
    random = np.random.default_rng(seed).normal(size=(x.shape[1], rank))
    _, eig = np.linalg.eigh(x.astype(float).T @ x.astype(float))
    return {"unprojected": basis[:0], "random": np.linalg.qr(random)[0].T,
            "leading_pcs": eig[:, -rank:].T, "conditional": basis}


def run(root, output, seed):
    import torch
    torch.set_num_threads(2)
    meta, x, tr, te, task, source, _ = inputs(root, HEALTHY, seed)
    axis = task["axis"]
    training = import_training(source)
    cfg = paper_args(training, axis, "cuda")
    common = method_seed(training, seed, task, "erm_mlp")
    train, test = meta.iloc[tr], meta.iloc[te]
    scale = StandardScaler()
    a = scale.fit_transform(x[tr]).astype(np.float32)
    b = scale.transform(x[te]).astype(np.float32)
    basis, _ = assay_basis(a, train)
    dest = output / "rank_control" / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, rows in bases(a, basis, seed).items():
        pred = training.train_predict(
            project(a, rows), train.label.to_numpy(), train[axis].to_numpy(),
            project(b, rows), test[axis].to_numpy(), "label_context_reweight", cfg,
            common, donor_train=train.donor_id.to_numpy())
        result = test.rename(columns={"label": "true_label"}).assign(
            pred_label=pred, method=name, seed=seed, training_seed=common)
        path = dest / (name + ".csv.gz")
        atomic_csv(result, path)
        records[name] = dict(sha256=sha(path), rank=len(rows),
            removed_energy_fraction=float(np.sum((a @ rows.T) ** 2) / np.sum(a ** 2)))
        print(seed, name, flush=True)
    json_save(dest / "completed.json", dict(methods=records, seed=seed, training_seed=common,
        gpu=torch.cuda.get_device_name(0), runner=sha(__file__), source=sha(source)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paper-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = p.parse_args()
    run(args.paper_root, args.output_dir, args.seed)
