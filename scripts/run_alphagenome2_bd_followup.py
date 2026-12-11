#!/usr/bin/env python3
"""Matched controls and bounded interventions for the cached AG2 cell encoder.

No API access. All label-dependent fitting, scaling, HVG/PCA, validation and
support masks use the corresponding training partition only. A separately
labeled panel-overlap diagnostic uses unlabeled target feature availability.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import fcntl
import json
from pathlib import Path
import sys
import shutil
import time

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

BD = "BD Rhapsody Targeted mRNA"
CONTEXTS = ["10x 3' v2", "10x 5' v1", BD]
SPLIT_SEED = 20260612
METHODS = ["erm_mlp", "label_context_reweight", "sca_lite", "group_dro"]
MARKERS = {
    "NK": ["NKG7", "GNLY", "PRF1", "KLRD1", "KLRF1"],
    "plasma": ["MZB1", "JCHAIN", "SDC1", "XBP1", "DERL3"],
    "monocyte": ["FCN1", "CTSS", "LST1", "LILRB1", "CD14"],
    "neutrophil": ["FCGR3B", "CSF3R", "CXCR2", "CEACAM8", "S100A12"],
}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def atomic_csv(frame, path):
    temporary = path.with_name("." + path.name + ".pending")
    frame.to_csv(temporary, index=False, compression="gzip" if path.name.endswith(".gz") else None)
    temporary.replace(path)


def validate_prediction_checkpoint(prediction, metadata, splits):
    complete = set()
    for (name, method), group in prediction.groupby(["split", "method"]):
        if name not in splits or method not in METHODS:
            raise ValueError("Unknown split/method in checkpoint.")
        expected = metadata.iloc[splits[name][1]].set_index("cell_index")
        if group.cell_index.duplicated().any() or set(group.cell_index) != set(expected.index):
            raise ValueError(f"Incomplete prediction checkpoint: {name}/{method}")
        actual = group.set_index("cell_index").loc[expected.index]
        if not np.array_equal(actual.true_label.astype(str), expected.label.astype(str)):
            raise ValueError("Checkpoint true labels do not match frozen metadata.")
        if not np.array_equal(actual.donor_id.astype(str), expected.donor_id.astype(str)):
            raise ValueError("Checkpoint donor IDs do not match frozen metadata.")
        complete.add((name, method))
    return complete


def h5_column(group, name):
    node = group[name]
    if isinstance(node, h5py.Group):
        categories = node["categories"].asstr()[:] if node["categories"].dtype.kind in "OSU" else node["categories"][:]
        codes = node["codes"][:]
        out = np.full(len(codes), "unknown", dtype=object)
        valid = codes >= 0
        out[valid] = categories[codes[valid]]
        return out.astype(str)
    return node.asstr()[:] if node.dtype.kind in "OSU" else node[:]


def read_counts(path):
    with h5py.File(path, "r") as handle:
        group = handle["X"]
        matrix = sparse.csr_matrix((group["data"][:], group["indices"][:], group["indptr"][:]), shape=tuple(group.attrs["shape"]))
        genes = h5_column(handle["var"], handle["var"].attrs.get("_index", "_index"))
    matrix.eliminate_zeros()
    return matrix, np.asarray(genes, dtype=str)


def strict_holdout(metadata, context):
    test = np.flatnonzero(metadata.assay.eq(context).to_numpy())
    held_donors = metadata.iloc[test].donor_id.astype(str).unique()
    train = np.flatnonzero((~metadata.assay.eq(context) & ~metadata.donor_id.astype(str).isin(held_donors)).to_numpy())
    assert not set(metadata.iloc[train].donor_id) & set(metadata.iloc[test].donor_id)
    assert not metadata.iloc[train].assay.eq(context).any()
    return train, test


def fixed_splits(metadata, fold_assignment=None):
    splits = {}
    if fold_assignment is None:
        splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SPLIT_SEED)
        for fold, (train, test) in enumerate(splitter.split(np.zeros((len(metadata), 1)), metadata.label, metadata.donor_id), 1):
            splits[f"cv_{fold}"] = (train, test)
    else:
        for fold in sorted(np.unique(fold_assignment)):
            test = np.flatnonzero(fold_assignment == fold)
            train = np.flatnonzero(fold_assignment != fold)
            assert not set(metadata.iloc[train].donor_id) & set(metadata.iloc[test].donor_id)
            splits[f"cv_{fold}"] = (train, test)
    for index, context in enumerate(CONTEXTS):
        splits[f"holdout_{index}"] = strict_holdout(metadata, context)
    return splits


def inner_donor_split(metadata, seed):
    """One fixed grouped training-only validation fold, shared by all methods."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    required = set(metadata.label.astype(str))
    for train, valid in splitter.split(np.zeros((len(metadata), 1)), metadata.label, metadata.donor_id):
        if set(metadata.iloc[train].label.astype(str)) == required and set(metadata.iloc[valid].label.astype(str)) == required:
            assert not set(metadata.iloc[train].donor_id) & set(metadata.iloc[valid].donor_id)
            return train, valid
    raise ValueError("No donor-disjoint inner split retains all training labels.")


def log_normalize(counts):
    total = np.asarray(counts.sum(axis=1)).ravel()
    normalized = sparse.diags(1e4 / np.maximum(total, 1)) @ counts
    normalized = normalized.tocsr().astype(np.float32)
    normalized.data = np.log1p(normalized.data)
    return normalized


def pca_features(counts, train, test, panel=None, n_top=2000, n_components=128):
    gene_pool = np.arange(counts.shape[1]) if panel is None else np.asarray(panel)
    x = log_normalize(counts[:, gene_pool])
    x_train = x[train]
    means = np.asarray(x_train.mean(axis=0)).ravel()
    variance = np.asarray(x_train.multiply(x_train).mean(axis=0)).ravel() - means * means
    valid = np.asarray((x_train > 0).sum(axis=0)).ravel() >= 5
    candidates = np.flatnonzero(valid)
    if len(candidates) < 2:
        raise ValueError("Fewer than two expressed training genes.")
    top = candidates[np.argsort(variance[candidates], kind="stable")[-min(n_top, len(candidates)):]]
    scaler = StandardScaler()
    train_x = scaler.fit_transform(x[train][:, top].toarray())
    test_x = scaler.transform(x[test][:, top].toarray())
    dimension = min(n_components, len(top), len(train) - 1)
    pca = PCA(n_components=dimension, svd_solver="randomized", random_state=SPLIT_SEED)
    return pca.fit_transform(train_x).astype(np.float32), pca.transform(test_x).astype(np.float32), gene_pool[top]


def prediction_frame(metadata, test, pred, **prefix):
    out = metadata.iloc[test].copy()
    out["true_label"] = out.pop("label")
    out["pred_label"] = pred
    for key, value in prefix.items():
        out[key] = value
    return out


def score(y, pred):
    return float(np.mean([np.mean(np.asarray(pred)[np.asarray(y) == label] == label) for label in sorted(set(y))]))


def prepare(args):
    root = args.project_root
    original = pd.read_csv(root / "data/alphagenome2_bone_marrow/prepared/metadata.csv")
    metadata = pd.read_csv(root / "data/alphagenome2_bone_marrow/run/umi_embeddings/metadata.csv")
    for frame in [original, metadata]:
        frame["donor_id"] = frame.donor_id.astype(str)
    positions = pd.Index(original.cell_index).get_indexer(metadata.cell_index)
    assert (positions >= 0).all() and not metadata.cell_index.duplicated().any()
    counts, genes = read_counts(root / "data/alphagenome2_bone_marrow/prepared/counts.h5ad")
    counts = counts[positions].tocsr()
    out = args.output_dir / "prepared"
    out.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out / "counts_umi.npz", counts)
    metadata.to_csv(out / "metadata.csv", index=False)
    with h5py.File(args.source_h5ad, "r") as source:
        var = source["var"]
        source_genes = h5_column(var, "feature_id" if "feature_id" in var else var.attrs.get("_index", "_index"))
        names = h5_column(var, "feature_name")
        mapping = dict(zip(source_genes.astype(str), names.astype(str)))
        obs = pd.DataFrame({name: h5_column(source["obs"], name) for name in ["donor_id", "cell_type", "assay", "dataset_id"]})
    features = pd.DataFrame({"feature_id": genes, "feature_name": [mapping.get(gene, "") for gene in genes]})
    features.to_csv(out / "genes.csv", index=False)
    obs = obs.loc[obs.donor_id.astype(str).isin(metadata.donor_id) & obs.assay.isin(metadata.assay.unique()) & obs.cell_type.isin(metadata.label.unique())]
    source_counts = obs.groupby(["dataset_id", "donor_id", "assay", "cell_type"]).size().rename("source_cells").reset_index().rename(columns={"cell_type": "true_label"})
    source_counts.to_csv(out / "source_stratum_counts.csv", index=False)
    bd = metadata.assay.eq(BD).to_numpy()
    panel = np.flatnonzero(np.asarray((counts[bd] > 0).sum(axis=0)).ravel() > 0)
    np.save(out / "bd_detected_gene_union.npy", panel)
    coverage = []
    for context, group in metadata.groupby("assay"):
        idx = group.index.to_numpy()
        coverage.append({"assay": context, "cells": len(group), "donors": group.donor_id.nunique(),
                         "detected_genes_union": int((np.asarray((counts[idx] > 0).sum(axis=0)).ravel() > 0).sum()),
                         "median_detected_genes_per_cell": float(np.median(np.diff(counts[idx].indptr))),
                         "median_library_count": float(np.median(np.asarray(counts[idx].sum(axis=1)).ravel()))})
    pd.DataFrame(coverage).to_csv(out / "assay_feature_coverage.csv", index=False)
    split_rows = []
    split_arrays = {}
    original_predictions = pd.read_csv(root / "data/alphagenome2_bone_marrow/run/umi_compatible_strict/assay_erm/predictions.csv")
    assert not original_predictions.cell_index.duplicated().any()
    folds = original_predictions.set_index("cell_index").loc[metadata.cell_index, "fold"].to_numpy()
    for name, (train, test) in fixed_splits(metadata, folds).items():
        split_arrays[name + "_train"] = train
        split_arrays[name + "_test"] = test
        split_rows.append({"split": name, "train_cells": len(train), "test_cells": len(test),
                           "train_donors": metadata.iloc[train].donor_id.nunique(), "test_donors": metadata.iloc[test].donor_id.nunique(),
                           "overlap_donors": len(set(metadata.iloc[train].donor_id) & set(metadata.iloc[test].donor_id))})
    np.savez_compressed(out / "splits.npz", **split_arrays)
    pd.DataFrame(split_rows).to_csv(out / "split_inventory.csv", index=False)
    save_json(out / "provenance.json", {"source_h5ad": str(args.source_h5ad), "cohort_cells": len(metadata),
        "split_seed": SPLIT_SEED, "source_metadata_sha256": sha(root / "data/alphagenome2_bone_marrow/run/umi_embeddings/metadata.csv"),
        "panel_control": "label-free transductive sensitivity; BD nonzero gene union, NOT training-only feature availability",
        "source_population": "selected six annotated cell types in UMI assays and sampled donor IDs; not all bone marrow lineages"})
    print(pd.DataFrame(coverage).to_string(index=False), flush=True)


def load_inputs(args):
    prepared = args.output_dir / "prepared"
    metadata = pd.read_csv(prepared / "metadata.csv")
    metadata["donor_id"] = metadata.donor_id.astype(str)
    with np.load(args.project_root / "data/alphagenome2_bone_marrow/run/umi_embeddings/alphagenome2_cell_embeddings.npz", allow_pickle=False) as saved:
        assert np.array_equal(saved["cell_index"], metadata.cell_index)
        embedding = saved["embeddings"].copy()
    with np.load(prepared / "splits.npz", allow_pickle=False) as saved:
        splits = {name: (saved[name + "_train"].copy(), saved[name + "_test"].copy())
                  for name in ["cv_1", "cv_2", "holdout_0", "holdout_1", "holdout_2"]}
    return metadata, embedding, splits


def linear_controls(args):
    from eval_cellxgene_embedding_audit import fit_predict_method
    metadata, embedding, splits = load_inputs(args)
    counts = sparse.load_npz(args.output_dir / "prepared/counts_umi.npz")
    panel = np.load(args.output_dir / "prepared/bd_detected_gene_union.npy")
    out = args.output_dir / "linear_controls"
    out.mkdir(exist_ok=True)
    rows, metrics = [], []
    for name, (train, test) in splits.items():
        for representation in ["AG2", "training_HVG_PCA", "BD_panel_PCA_diagnostic"]:
            started = time.monotonic()
            if representation == "AG2":
                train_x, test_x = embedding[train], embedding[test]
                genes = np.array([], dtype=int)
            else:
                train_x, test_x, genes = pca_features(counts, train, test, panel if representation.startswith("BD_panel") else None)
                np.save(out / f"{name}_{representation}_training_feature_indices.npy", genes)
            # Reuse the exact sparse scaling/solver path of the original audit.
            # Dense float32 scaling can move a few near-boundary predictions.
            pred = fit_predict_method("erm", sparse.csr_matrix(train_x), metadata.iloc[train].label.to_numpy(),
                metadata.iloc[train].assay.to_numpy(), sparse.csr_matrix(test_x), seed=SPLIT_SEED,
                n_classes=metadata.label.nunique(), group_dro_epochs=1, group_dro_lr=.02, group_dro_weight_decay=.001)
            row = prediction_frame(metadata, test, pred, split=name, method="linear_ERM", representation=representation, seed=SPLIT_SEED)
            rows.append(row)
            for context, group in row.groupby("assay"):
                metrics.append({"split": name, "representation": representation, "assay": context, "cells": len(group),
                                "balanced_accuracy": score(group.true_label.to_numpy(), group.pred_label.to_numpy()),
                                "accuracy": float(group.true_label.eq(group.pred_label).mean()), "seconds": time.monotonic() - started})
            print(f"linear {name} {representation}: BA={score(row.true_label, row.pred_label):.4f}; {time.monotonic()-started:.1f}s", flush=True)
    pd.concat(rows).to_csv(out / "predictions.csv.gz", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)


def training_args(args):
    import train_support_calibrated_interventions as legacy
    previous = sys.argv
    try:
        sys.argv = [previous[0], "--metadata-csv", "unused", "--embedding-file", "unused", "--output-dir", "unused", "--context-field", "assay"]
        config = legacy.parse_args()
    finally:
        sys.argv = previous
    config.epochs = args.epochs
    config.batch_size = 1024
    config.device = args.device
    config.support_min_donors = 5
    config.sabca_min_group_size = 20
    # Match the two intervention endpoints exactly on supervised weights.
    # This controlled follow-up does not reuse historical SCA-only clipping=5.
    config.sabca_max_sample_weight = 1e6
    config.write_training_diagnostics = False
    return config


def support_counts(frame):
    rows = frame.groupby(["label", "assay"]).agg(cells=("cell_index", "size"), donors=("donor_id", "nunique")).reset_index()
    rows["supported_cell"] = rows.cells.ge(20) & rows.donors.ge(5)
    n_contexts = rows.loc[rows.supported_cell].groupby("label").size()
    rows["alignment_admissible"] = rows.supported_cell & rows.label.map(n_contexts).fillna(0).ge(2)
    return rows


def intervene(args):
    import torch
    import train_support_calibrated_interventions as legacy
    torch.set_num_threads(2)
    metadata, embedding, splits = load_inputs(args)
    config = training_args(args)
    out = args.output_dir / "interventions" / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    lock_handle = (out / ".training.lock").open("a")
    fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    selected, scores, metrics, rows, support = [], [], [], [], []
    finished = set()
    checkpoint = out / "predictions.csv.gz"
    if checkpoint.exists():
        if not args.resume:
            raise FileExistsError("Predictions already exist; use --resume rather than overwriting.")
        history = out / "before_resume"
        if not history.exists():
            history.mkdir()
            for filename in ["predictions.csv.gz", "selected_configs.csv", "validation_grid.csv", "metrics.csv"]:
                shutil.copy2(out / filename, history / filename)
        old = pd.read_csv(checkpoint)
        old["donor_id"] = old.donor_id.astype(str)
        finished = validate_prediction_checkpoint(old, metadata, splits)
        rows.append(old)
        for filename, target in [("selected_configs.csv", selected), ("validation_grid.csv", scores), ("metrics.csv", metrics)]:
            frame = pd.read_csv(out / filename)
            frame = frame.loc[[(name, method) in finished for name, method in zip(frame.split, frame.method)]]
            target.extend(frame.to_dict("records"))
        for name, method in finished:
            assert sum(row["split"] == name and row["method"] == method for row in selected) == 1
            assert sum(row["split"] == name and row["method"] == method for row in scores) == 3
        print(f"Resuming {len(finished)} validated method/split checkpoints; no completed model is retrained.", flush=True)
    order = list(splits)
    if args.priority_bd:
        order = ["holdout_2"] + [name for name in order if name != "holdout_2"]
    for name in order:
        split_index = list(splits).index(name)  # preserve original initialization seeds
        train, test = splits[name]
        outer_meta = metadata.iloc[train].reset_index(drop=True)
        inner_train, valid = inner_donor_split(outer_meta, SPLIT_SEED + split_index)
        assert not set(metadata.iloc[test].donor_id) & set(outer_meta.donor_id)
        for scope, frame in [("outer_train", outer_meta), ("inner_train", outer_meta.iloc[inner_train])]:
            support.append(support_counts(frame).assign(split=name, scope=scope))
        outer_scaler = StandardScaler()
        outer_x = outer_scaler.fit_transform(embedding[train]).astype(np.float32)
        test_x = outer_scaler.transform(embedding[test]).astype(np.float32)
        inner_scaler = StandardScaler()
        inner_x = inner_scaler.fit_transform(embedding[train[inner_train]]).astype(np.float32)
        valid_x = inner_scaler.transform(embedding[train[valid]]).astype(np.float32)
        for method in METHODS:
            if (name, method) in finished:
                continue
            started = time.monotonic()
            candidates = [1.0, 0.5, 2.0]
            candidate_scores = []
            for strength in candidates:
                candidate = copy.copy(config)
                if method in ["erm_mlp", "label_context_reweight"]:
                    candidate.lr = .001 * strength
                elif method == "sca_lite":
                    for field in ["lambda_fair_var", "lambda_supcon", "lambda_consistency", "lambda_cond_mmd", "lambda_cond_coral"]:
                        setattr(candidate, field, getattr(config, field) * strength)
                else:
                    candidate.lambda_group_dro = config.lambda_group_dro * strength
                pred = legacy.train_predict(inner_x, outer_meta.iloc[inner_train].label.to_numpy(),
                    outer_meta.iloc[inner_train].assay.to_numpy(), valid_x, outer_meta.iloc[valid].assay.to_numpy(),
                    method, candidate, seed=args.seed + split_index * 100,
                    donor_train=outer_meta.iloc[inner_train].donor_id.to_numpy())
                value = legacy.validation_context_score(outer_meta.iloc[valid].label.to_numpy(), pred, outer_meta.iloc[valid].assay.to_numpy())
                candidate_scores.append((strength, candidate, value))
                scores.append({"seed": args.seed, "split": name, "method": method, "strength": strength,
                               "validation_score": value[0], "validation_worst_ba": value[1], "validation_gap": value[2]})
            strength, chosen, value = max(candidate_scores, key=lambda item: item[2][0])
            pred = legacy.train_predict(outer_x, outer_meta.label.to_numpy(), outer_meta.assay.to_numpy(), test_x,
                metadata.iloc[test].assay.to_numpy(), method, chosen, seed=args.seed + split_index * 100,
                donor_train=outer_meta.donor_id.to_numpy())
            row = prediction_frame(metadata, test, pred, split=name, method=method, representation="AG2", seed=args.seed)
            rows.append(row)
            selected.append({"seed": args.seed, "split": name, "method": method, "strength": strength,
                             "validation_score": value[0], "lr": chosen.lr, "seconds": time.monotonic() - started})
            for context, group in row.groupby("assay"):
                metrics.append({"seed": args.seed, "split": name, "method": method, "assay": context,
                                "balanced_accuracy": score(group.true_label.to_numpy(), group.pred_label.to_numpy()),
                                "accuracy": float(group.true_label.eq(group.pred_label).mean()), "cells": len(group)})
            atomic_csv(pd.DataFrame(selected), out / "selected_configs.csv")
            atomic_csv(pd.DataFrame(scores), out / "validation_grid.csv")
            atomic_csv(pd.DataFrame(metrics), out / "metrics.csv")
            # Atomic method-level checkpoint survives a service restart even
            # when the rest of this split has not finished yet.
            atomic_csv(pd.concat(rows), checkpoint)
            print(f"seed {args.seed} {name} {method}: strength={strength} BA={score(row.true_label,row.pred_label):.4f} {time.monotonic()-started:.1f}s", flush=True)
        # Checkpoint whole completed splits only; no reuse of partial predictions.
        atomic_csv(pd.concat(rows), checkpoint)
    pd.concat(support).to_csv(out / "training_support.csv", index=False)
    save_json(out / "completed.json", {"seed": args.seed, "epochs": args.epochs, "splits": list(splits), "methods": METHODS,
        "architecture": "shared ProjectorHead 256/128, dropout .15, AdamW; same initialization per split/seed/method",
        "validation": "shared training-only donor-disjoint fifth; 3 candidates, fixed epochs, refit on full outer training",
        "validation_limitation": "inner validation donors from observed contexts, not independent held-out-assay validation",
        "weighting": "identical unclipped inverse label-context weights in LC and SCA; ERM unweighted CE",
        "support_gate": "n>=20/d>=5, strict abstention for empty/one-cell supported minibatches",
        "resumed_method_split_checkpoints": len(finished),
        "source_training_code_sha256": sha(Path(legacy.__file__)), "source_runner_sha256": sha(Path(__file__))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "linear", "intervene"])
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-h5ad", type=Path, help="Raw bone-marrow AnnData path; required for prepare only.")
    parser.add_argument("--seed", type=int, default=20260612)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--priority-bd", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare" and args.source_h5ad is None:
        parser.error("prepare requires --source-h5ad; no machine-specific data path is assumed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "linear": linear_controls, "intervene": intervene}[args.action](args)


if __name__ == "__main__":
    main()
