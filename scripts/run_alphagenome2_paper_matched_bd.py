#!/usr/bin/env python3
"""BD-only initialization control: same paper recipe and same model seed.

The historical benchmark changes initialization offsets between methods.
This control retains the strict primary cohort/split, fixed losses and clipping,
but uses the historical Baseline seed for every method. No target selection.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from run_alphagenome2_bd_followup import BD, METHODS, atomic_csv, score
from run_alphagenome2_paper_recipe import import_training, method_seed, paper_args, sha, json_save, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--axis", choices=["assay", "dataset_id"], default="assay")
    parser.add_argument("--context", default=BD)
    parser.add_argument("--control-name", default="matched_init_bd")
    args = parser.parse_args()
    root = args.output_dir
    manifest = json.loads((root / "manifest.json").read_text())
    if not args.control_name.replace("_", "").isalnum() or "/" in args.control_name:
        raise ValueError("Use an alphanumeric control directory name.")
    if (args.axis != "assay" or args.context != BD) and args.control_name == "matched_init_bd":
        raise ValueError("A non-BD context requires a distinct --control-name.")
    out = root / args.control_name / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inputs = manifest["paths"]["strict_paper"]
    for key in ["metadata", "embedding"]:
        assert sha(inputs[key]) == inputs["hashes"][key]
    source = root / "provenance/strict_training.py"
    assert sha(source) == manifest["sources"]["strict_training.py"]
    training = import_training(source)
    torch.set_num_threads(2)
    metadata = pd.read_csv(inputs["metadata"], dtype={"donor_id": str})
    with np.load(inputs["embedding"], allow_pickle=False) as cache:
        assert np.array_equal(cache["cell_index"], metadata.cell_index)
        embedding = cache["embeddings"].copy()
    original = root / "strict_paper" / f"seed_{args.seed}"
    task = next(task for task in json.loads((original / "tasks.json").read_text())
                if task["context"] == args.context and task["axis"] == args.axis)
    with np.load(original / "splits.npz", allow_pickle=False) as arrays:
        train, test = arrays[task["task"] + "_train"], arrays[task["task"] + "_test"]
    assert not set(metadata.iloc[train].donor_id) & set(metadata.iloc[test].donor_id)
    scaler = StandardScaler()
    train_x = scaler.fit_transform(embedding[train]).astype(np.float32)
    test_x = scaler.transform(embedding[test]).astype(np.float32)
    config = paper_args(training, args.axis, args.device)
    common_seed = method_seed(training, args.seed, task, "erm_mlp")
    predictions, metrics = [], []
    for method in METHODS:
        checkpoint = out / f"{method}.csv.gz"
        if method == "erm_mlp":
            # Exact same fitted Baseline already exists in the primary test.
            row = pd.read_csv(original / f"{task['task']}__{method}.csv.gz", dtype={"donor_id": str})
        elif checkpoint.exists():
            row = pd.read_csv(checkpoint, dtype={"donor_id": str})
        else:
            start = time.monotonic()
            pred = training.train_predict(train_x, metadata.iloc[train].label.to_numpy(), metadata.iloc[train][args.axis].to_numpy(),
                test_x, metadata.iloc[test][args.axis].to_numpy(), method, config, common_seed,
                donor_train=metadata.iloc[train].donor_id.to_numpy())
            row = metadata.iloc[test].copy().rename(columns={"label": "true_label"})
            row["pred_label"] = pred
            row["method"] = method
            row["seed"] = args.seed
            row["training_seed"] = common_seed
            print(f"matched seed={args.seed} {method}: BA={score(row.true_label,row.pred_label):.5f} {time.monotonic()-start:.1f}s", flush=True)
        assert np.array_equal(row.cell_index, metadata.iloc[test].cell_index)
        assert np.array_equal(row.true_label, metadata.iloc[test].label)
        assert np.array_equal(row.donor_id, metadata.iloc[test].donor_id)
        assert row.training_seed.eq(common_seed).all() and row.method.eq(method).all()
        row["protocol"] = args.control_name
        row["task"] = task["task"]
        row["axis"] = args.axis
        row["regime"] = "leave_one"
        row["context"] = args.context
        atomic_csv(row, checkpoint)
        predictions.append(row)
        metrics.append(dict(method=method, seed=args.seed, ba=score(row.true_label.to_numpy(), row.pred_label.to_numpy())))
    atomic_csv(pd.concat(predictions, ignore_index=True), out / "predictions.csv.gz")
    atomic_csv(pd.DataFrame(metrics), out / "metrics.csv")
    json_save(out / "completed.json", dict(seed=args.seed, axis=args.axis, context=args.context,
        protocol=args.control_name, same_initialization_seed=common_seed,
        fixed_paper_recipe=True, baseline_reused=True, new_fits=3,
        source_sha256=sha(source), runner_sha256=sha(Path(__file__))))


if __name__ == "__main__":
    main()
