#!/usr/bin/env python3
"""Source-only, support-gated assay projection on cached AG2 cell embeddings."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_alphagenome2_bd_followup import METHODS, atomic_csv
from run_alphagenome2_paper_recipe import (
    SEEDS, holdout, import_training, json_save, method_seed, paper_args, sha, support_table,
)

HEALTHY = "dataset_id__holdout1"
CONTROLS = {HEALTHY: "matched_init_dataset_1b9d8702",
            "assay__holdout2": "matched_init_bd",
            "dataset_id__holdout2": "matched_init_dataset_965386e9"}
NEW_SEEDS = tuple(range(20261221, 20261226))
OTHER = ("assay__holdout0", "assay__holdout1", "dataset_id__holdout0",
         "dataset_id__holdout3", "dataset_id__holdout4")
JOBS = [(task, seed) for task in CONTROLS for seed in SEEDS] + [
    (HEALTHY, seed) for seed in NEW_SEEDS] + [(task, seed) for task in OTHER for seed in SEEDS]


def assay_basis(x, meta):
    """Rank-revealing orthonormal basis of supported within-label offsets."""
    if len(meta) != len(x) or meta[["label", "assay", "donor_id"]].isna().any().any():
        raise ValueError("Missing training metadata or inconsistent order")
    frame = meta.reset_index(drop=True)
    support = support_table(frame, "assay")
    offsets = []
    for label, groups in support.loc[support.alignment_admissible].groupby("label"):
        centers = []
        for assay in groups.context:
            subset = frame.loc[frame.label.eq(label) & frame.assay.eq(assay)]
            means = [x[g.index].mean(axis=0, dtype=np.float64)
                     for _, g in subset.groupby("donor_id")]
            centers.append(np.mean(means, axis=0))
        offsets.extend(np.asarray(centers[1:]) - centers[0])
    if not offsets:
        return np.empty((0, x.shape[1]), dtype=float), support
    _, s, vt = np.linalg.svd(np.asarray(offsets), full_matrices=False)
    return vt[s > s.max() * max(vt.shape) * np.finfo(float).eps], support


def project(x, basis):
    return (x - (x @ basis.T) @ basis).astype(np.float32)


def inputs(root, name, seed):
    manifest = json.loads((root / "manifest.json").read_text())
    paths = manifest["paths"]["strict_paper"]
    source = root / "provenance/strict_training.py"
    assert sha(source) == manifest["sources"][source.name]
    for key in ["metadata", "embedding"]:
        assert sha(paths[key]) == paths["hashes"][key]
    frame = pd.read_csv(paths["metadata"], dtype={"donor_id": str})
    with np.load(paths["embedding"], allow_pickle=False) as cache:
        assert np.array_equal(cache["cell_index"], frame.cell_index)
        x = cache["embeddings"]
    original = root / "strict_paper" / f"seed_{seed if seed in SEEDS else SEEDS[0]}"
    task = next(t for t in json.loads((original / "tasks.json").read_text()) if t["task"] == name)
    with np.load(original / "splits.npz", allow_pickle=False) as arrays:
        tr, te = arrays[name + "_train"], arrays[name + "_test"]
    expected = holdout(frame, task["axis"], task["context"], strict=True)
    assert np.array_equal(tr, expected[0]) and np.array_equal(te, expected[1])
    assert set(frame.iloc[tr].donor_id).isdisjoint(frame.iloc[te].donor_id)
    return frame, x, tr, te, task, source, original


def methods(name):
    return list(METHODS) + ["project_" + m for m in METHODS[:3]] if name in CONTROLS else [
        METHODS[0], "project_erm_mlp", "project_label_context_reweight"]


def run(root, output, index, device):
    import torch
    torch.set_num_threads(2)
    name, seed = JOBS[index]
    dest = output / name / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    meta, x, tr, te, task, source, original = inputs(root, name, seed)
    axis = task["axis"]
    training = import_training(source)
    common = method_seed(training, seed, task, "erm_mlp")
    config = paper_args(training, axis, device)
    train, test = meta.iloc[tr], meta.iloc[te]
    scaler = StandardScaler()
    a = scaler.fit_transform(x[tr]).astype(np.float32)
    b = scaler.transform(x[te]).astype(np.float32)
    basis, support = assay_basis(a, train)
    pa, pb = project(a, basis), project(b, basis)
    info = dict(task=task, seed=seed, training_seed=common, runner=sha(__file__),
                training=sha(source), input_manifest=sha(root / "manifest.json"),
                rank=len(basis), methods=methods(name), train_cells=len(tr), test_cells=len(te),
                split_sha=sha(original / "splits.npz"), device=device, torch=str(torch.__version__))
    meta_path = dest / "config.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != info:
        raise ValueError("Refusing to mix experiment versions")
    json_save(meta_path, info)
    atomic_csv(support, dest / "assay_support.csv")
    np.save(dest / "basis.npy", basis)
    records = {}
    for method in methods(name):
        path = dest / (method + ".csv.gz")
        reuse = seed in SEEDS and method in METHODS
        if reuse:
            old = (root / CONTROLS[name] / f"seed_{seed}" / (method + ".csv.gz")
                   if name in CONTROLS else original / f"{name}__{method}.csv.gz")
            row = pd.read_csv(old, dtype={"donor_id": str})
        elif path.exists():
            row = pd.read_csv(path, dtype={"donor_id": str})
        else:
            tx, vx = (pa, pb) if method.startswith("project_") else (a, b)
            pred = training.train_predict(
                tx, train.label.to_numpy(), train[axis].to_numpy(), vx, test[axis].to_numpy(),
                method.removeprefix("project_"), config, common, donor_train=train.donor_id.to_numpy())
            row = test.rename(columns={"label": "true_label"}).assign(
                pred_label=pred, method=method, seed=seed, training_seed=common,
                task=name, axis=axis, context=task["context"], regime="leave_one")
        for key, field in [("cell_index", "cell_index"), ("true_label", "label"), ("donor_id", "donor_id")]:
            assert np.array_equal(row[key], test[field])
        assert row.training_seed.eq(common).all() and row.seed.eq(seed).all() and row.method.eq(method).all()
        assert row.pred_label.isin(train.label).all()
        row["protocol"] = "support_projection"
        atomic_csv(row, path)
        records[method] = dict(reused=reuse, sha256=sha(path))
        print(name, seed, method, "reused" if reuse else "fit", flush=True)
    json_save(dest / "completed.json", records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paper-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--index", type=int, required=True, choices=range(len(JOBS)))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    run(args.paper_root, args.output_dir, args.index, args.device)


if __name__ == "__main__":
    main()
