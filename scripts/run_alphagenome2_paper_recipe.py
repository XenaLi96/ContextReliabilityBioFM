#!/usr/bin/env python3
"""Fixed manuscript-recipe AG2 test; no API, target tuning, or new objectives.

Primary: UMI cells, donor-disjoint splits, original fixed loss/weight recipe.
Sensitivity: exact historical training code and full cohort for BD holdout only.
Every support-eligible assay/dataset holdout is declared before intervention.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from run_alphagenome2_bd_followup import BD, METHODS, atomic_csv, score

AXES = ("assay", "dataset_id")
SEEDS = tuple(range(20260612, 20260617))
PROTOCOLS = ("strict_paper", "legacy_bd_sensitivity")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def support_table(metadata, axis):
    tab = metadata.groupby(["label", axis]).agg(
        cells=("cell_index", "size"), donors=("donor_id", "nunique")).reset_index()
    tab["supported_cell"] = tab.cells.ge(20) & tab.donors.ge(5)
    counts = tab.loc[tab.supported_cell].groupby("label").size()
    tab["supported_contexts_for_label"] = tab.label.map(counts).fillna(0).astype(int)
    tab["alignment_admissible"] = tab.supported_cell & tab.supported_contexts_for_label.ge(2)
    return tab.rename(columns={axis: "context"}).assign(axis=axis)


def eligible_contexts(metadata, axis):
    tab = support_table(metadata, axis)
    count = tab.loc[tab.supported_cell].groupby("context").size()
    return sorted(count[count.ge(2)].index.astype(str))


def holdout(metadata, axis, context, strict):
    test_mask = metadata[axis].eq(context)
    train_mask = ~test_mask
    if strict:
        train_mask &= ~metadata.donor_id.isin(metadata.loc[test_mask, "donor_id"])
    return np.flatnonzero(train_mask.to_numpy()), np.flatnonzero(test_mask.to_numpy())


def original_holdout_ordinal(metadata, axis, context):
    accepted = []
    for value, group in metadata.groupby(axis, sort=True):
        if len(group) >= 200 and group.label.nunique() >= 2 and metadata.loc[~metadata[axis].eq(value), "label"].nunique() >= 2:
            accepted.append(str(value))
    return accepted.index(context)


def method_seed(training, seed, task, method):
    offset = training.METHODS.index(method)
    if task["regime"] == "patient_cv":
        return seed + task["fold"] * 100 + offset
    # Exact seed arithmetic in historical run_leave_one_context: len(metric_rows)
    # advances once per method, including methods on preceding accepted contexts.
    return seed + (task["original_ordinal"] * len(METHODS) + METHODS.index(method)) * 17 + offset


def make_tasks(metadata, selected, seed, protocol):
    tasks = []
    if protocol == "legacy_bd_sensitivity":
        train, test = holdout(metadata, "assay", BD, False)
        return [{"task": "assay__BD", "axis": "assay", "context": BD,
                 "regime": "leave_one", "original_ordinal": original_holdout_ordinal(metadata, "assay", BD),
                 "train": train, "test": test}]
    for axis in AXES:
        splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(splitter.split(np.zeros((len(metadata), 1)), metadata.label, metadata.donor_id), 1):
            tasks.append({"task": f"{axis}__cv{fold}", "axis": axis, "context": "ALL",
                          "regime": "patient_cv", "fold": fold, "train": train, "test": test})
        for ordinal, context in enumerate(selected[axis]):
            train, test = holdout(metadata, axis, context, True)
            tasks.append({"task": f"{axis}__holdout{ordinal}", "axis": axis, "context": context,
                          "regime": "leave_one", "original_ordinal": original_holdout_ordinal(metadata, axis, context),
                          "train": train, "test": test})
    return sorted(tasks, key=lambda task: (task["context"] != BD, task["task"]))


def import_training(path):
    spec = importlib.util.spec_from_file_location("ag2_frozen_training", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paper_args(module, axis, device):
    previous = sys.argv
    try:
        sys.argv = [previous[0], "--metadata-csv", "unused", "--embedding-file", "unused",
                    "--output-dir", "unused", "--context-field", axis]
        config = module.parse_args()
    finally:
        sys.argv = previous
    # Values from run_cellxgene_support_calibrated_formal.sbatch, not new tuning.
    values = dict(epochs=20, batch_size=1024, hidden_dim=256, proj_dim=128,
                  dropout=.15, lr=.001, weight_decay=.0001, lambda_fair_var=.5,
                  lambda_adv=.25, lambda_supcon=.15, lambda_consistency=.15,
                  lambda_group_dro=1., lambda_max_gap=.5, lambda_cond_mmd=.2,
                  lambda_cond_coral=.05, sabca_min_group_size=20,
                  support_min_donors=5, sabca_max_sample_weight=5., device=device,
                  write_training_diagnostics=False)
    for key, value in values.items():
        setattr(config, key, value)
    return config


def prepare(args):
    out = args.output_dir
    if (out / "manifest.json").exists():
        raise FileExistsError("Prepared experiment exists; do not silently redefine it.")
    provenance = out / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    public = Path(__file__).with_name("train_support_calibrated_interventions.py")
    sources = {"strict_training.py": public,
               "legacy_training.py": args.project_root / "scripts/finetune_cellxgene_embedding_mitigation.py",
               "original_formal.sbatch": args.project_root / "slurm/run_cellxgene_support_calibrated_formal.sbatch"}
    for target, source in sources.items():
        shutil.copy2(source, provenance / target)
    paths = {}
    for protocol, subdir in [("strict_paper", "umi_embeddings"), ("legacy_bd_sensitivity", "embeddings")]:
        folder = args.project_root / "data/alphagenome2_bone_marrow/run" / subdir
        paths[protocol] = {"metadata": str(folder / "metadata.csv"),
                           "embedding": str(folder / "alphagenome2_cell_embeddings.npz")}
    primary = pd.read_csv(paths["strict_paper"]["metadata"], dtype={"donor_id": str})
    selected = {axis: eligible_contexts(primary, axis) for axis in AXES}
    inventories, supports = [], []
    for protocol in PROTOCOLS:
        paths[protocol]["hashes"] = {key: sha(paths[protocol][key]) for key in ["metadata", "embedding"]}
        metadata = pd.read_csv(paths[protocol]["metadata"], dtype={"donor_id": str})
        with np.load(paths[protocol]["embedding"], allow_pickle=False) as saved:
            assert np.array_equal(saved["cell_index"], metadata.cell_index)
            assert saved["embeddings"].shape == (len(metadata), 256)
            assert np.isfinite(saved["embeddings"]).all()
        for axis in AXES:
            supports.append(support_table(metadata, axis).assign(protocol=protocol))
        for seed in SEEDS:
            folder = out / protocol / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            tasks = make_tasks(metadata, selected, seed, protocol)
            arrays = {}
            serial = []
            for task in tasks:
                train, test = task["train"], task["test"]
                overlap = set(metadata.iloc[train].donor_id) & set(metadata.iloc[test].donor_id)
                if protocol == "strict_paper":
                    assert not overlap
                    assert not metadata.iloc[train].assay.eq("Smart-seq2").any()
                assert set(train).isdisjoint(test) and len(train) and len(test)
                arrays[task["task"] + "_train"] = train
                arrays[task["task"] + "_test"] = test
                record = {key: value for key, value in task.items() if key not in ["train", "test"]}
                serial.append(record)
                inventories.append(dict(protocol=protocol, seed=seed, **record,
                    train_cells=len(train), test_cells=len(test), train_donors=metadata.iloc[train].donor_id.nunique(),
                    test_donors=metadata.iloc[test].donor_id.nunique(), overlapping_donor_ids=len(overlap),
                    overlap_training_cells=int(metadata.iloc[train].donor_id.isin(overlap).sum())))
            np.savez_compressed(folder / "splits.npz", **arrays)
            json_save(folder / "tasks.json", serial)
    pd.DataFrame(inventories).to_csv(out / "split_inventory.csv", index=False)
    pd.concat(supports).to_csv(out / "all_label_context_support.csv", index=False)
    manifest = dict(paths=paths, selected_contexts=selected, seeds=SEEDS, methods=METHODS,
        selection="All UMI assay/dataset contexts with >=2 labels each having >=20 cells and >=5 donor IDs; before intervention, independent of gain.",
        primary="UMI, strict donor-disjoint evaluation; paper fixed objective, original SCA clipping=5; no tuning.",
        sensitivity="Full 22047-cell cohort, context-only BD split, exact historical code including ungated fallback; NOT an admissible deployment claim.",
        gate_difference="Strict primary abstains for empty eligible minibatches; historical sensitivity preserves fallback bug.",
        seed_rule="Exact original formal per-method seed arithmetic, CV split regenerated per original seed.",
        scope="AG2 hosted single-cell autoencoder cache only, not DNA/variant model; possible pretraining overlap unresolved.",
        sources={key: sha(provenance / key) for key in sources}, runner_sha256=sha(Path(__file__)), api_calls=0)
    json_save(out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def train(args):
    import torch
    torch.set_num_threads(2)
    root = args.output_dir
    manifest = json.loads((root / "manifest.json").read_text())
    out = root / args.protocol / f"seed_{args.seed}"
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inputs = manifest["paths"][args.protocol]
    for key in ["metadata", "embedding"]:
        assert sha(inputs[key]) == inputs["hashes"][key]
    source = "strict_training.py" if args.protocol == "strict_paper" else "legacy_training.py"
    assert sha(root / "provenance" / source) == manifest["sources"][source]
    module = import_training(root / "provenance" / source)
    metadata = pd.read_csv(inputs["metadata"], dtype={"donor_id": str})
    with np.load(inputs["embedding"], allow_pickle=False) as saved:
        assert np.array_equal(saved["cell_index"], metadata.cell_index)
        x = saved["embeddings"].copy()
    tasks = json.loads((out / "tasks.json").read_text())
    predictions, metrics, supports, diagnostics = [], [], [], []
    for task in tasks:
        with np.load(out / "splits.npz", allow_pickle=False) as arrays:
            train_idx, test_idx = arrays[task["task"] + "_train"], arrays[task["task"] + "_test"]
        train_meta, test_meta = metadata.iloc[train_idx], metadata.iloc[test_idx]
        config = paper_args(module, task["axis"], args.device)
        scaler = StandardScaler()
        train_x = scaler.fit_transform(x[train_idx]).astype(np.float32)
        test_x = scaler.transform(x[test_idx]).astype(np.float32)
        support = support_table(train_meta, task["axis"]).assign(task=task["task"])
        supports.append(support)
        for method in METHODS:
            checkpoint = out / f"{task['task']}__{method}.csv.gz"
            training_seed = method_seed(module, args.seed, task, method)
            if checkpoint.exists():
                row = pd.read_csv(checkpoint, dtype={"donor_id": str})
                assert not row.cell_index.duplicated().any()
                assert np.array_equal(row.cell_index, test_meta.cell_index)
                assert np.array_equal(row.true_label, test_meta.label)
                assert np.array_equal(row.donor_id, test_meta.donor_id)
                assert row.method.eq(method).all() and row.training_seed.eq(training_seed).all()
            else:
                start = time.monotonic()
                pred = module.train_predict(train_x, train_meta.label.to_numpy(), train_meta[task["axis"]].to_numpy(),
                    test_x, test_meta[task["axis"]].to_numpy(), method, config, training_seed,
                    donor_train=train_meta.donor_id.to_numpy())
                row = test_meta.copy().rename(columns={"label": "true_label"})
                row["pred_label"] = pred
                for key, value in dict(protocol=args.protocol, seed=args.seed, task=task["task"],
                    axis=task["axis"], context=task["context"], regime=task["regime"], method=method,
                    training_seed=training_seed).items():
                    row[key] = value
                atomic_csv(row, checkpoint)
                print(f"{args.protocol} seed={args.seed} {task['task']} {method}: BA={score(row.true_label,row.pred_label):.5f} {time.monotonic()-start:.1f}s", flush=True)
            predictions.append(row)
            metrics.append(dict(protocol=args.protocol, seed=args.seed, task=task["task"], axis=task["axis"],
                context=task["context"], regime=task["regime"], method=method,
                ba=score(row.true_label.to_numpy(), row.pred_label.to_numpy()), cells=len(row)))
            yi = LabelEncoder().fit_transform(train_meta.label.astype(str))
            ci = LabelEncoder().fit_transform(train_meta[task["axis"]].astype(str))
            weights = module.supervised_sample_weights(method, yi, ci, config, donor_train=train_meta.donor_id.to_numpy())
            diagnostics.append(dict(task=task["task"], method=method, training_seed=training_seed,
                weight_min=float(weights.min()), weight_max=float(weights.max()), weight_mean=float(weights.mean()),
                effective_sample_size=float(weights.sum() ** 2 / np.square(weights).sum()),
                architecture="MLP256/128_dropout.15", lr=.001, epochs=20, batch_size=1024, sca_pre_normalization_clip=5))
    atomic_csv(pd.concat(predictions, ignore_index=True), out / "predictions.csv.gz")
    atomic_csv(pd.DataFrame(metrics), out / "metrics.csv")
    atomic_csv(pd.concat(supports, ignore_index=True), out / "training_support.csv")
    atomic_csv(pd.DataFrame(diagnostics), out / "weight_config_diagnostics.csv")
    json_save(out / "completed.json", dict(seed=args.seed, protocol=args.protocol, tasks=len(tasks),
        models=len(tasks) * len(METHODS), source_sha256=sha(root / "provenance" / source),
        runner_sha256=sha(Path(__file__)), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train"])
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="strict_paper")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"prepare": prepare, "train": train}[args.action](args)


if __name__ == "__main__":
    main()
