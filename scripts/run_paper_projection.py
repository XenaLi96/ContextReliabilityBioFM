"""Run the frozen AG2 assay projection on the original CELLxGENE tasks."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_ag2_support_projection import assay_basis, project
from run_alphagenome2_paper_recipe import SEEDS, METHODS, method_seed, paper_args, sha

LO, CV = "leave_one_context", "patient_level_cv"
BASE, LC, SCA, DRO = METHODS
FILES = {LO: "leave_one_context_predictions.csv", CV: "predictions.csv"}


def tasks(data):
    tabs = [pd.read_csv(data / "paper_tables" / f"{name}.csv") for name in
            ("support_calibrated_main_benchmark", "cross_tissue_intervention_benchmark")]
    rows = pd.concat(tabs, ignore_index=True)
    assert len(rows) == 23 and len(rows.drop_duplicates(["task", "model", "split_type"])) == 23
    return rows


def run_folder(data, r, seed):
    root = data / "cellxgene_support_calibrated_formal" / r.task / r.model / r.context_field
    return root / f"seed_{seed}" / f"{r.model}_{r.context_field}_support_calibrated"


def get_meta(data, r, fm):
    config = json.loads((run_folder(data, r, SEEDS[0]) / "summary.json").read_text())
    src = Path(config["embedding_file"])
    if fm:
        src = fm / src.parent.name / src.name
    assert config["model_name"] == r.model and config["context_field"] == r.context_field
    assert config["methods"] == METHODS and config["epochs"] == 20
    meta = pd.read_csv(src.parent / "metadata.csv")
    for key in ("donor_id", "assay", "dataset_id", "label"):
        meta[key] = meta[key].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    assert meta.cell_index.is_unique and len(meta) == config["embedding_shape"][0]
    return meta, src


def splits(m, axis, split, seed, folds=None):
    if split == CV:
        for k in (1, 2):
            tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            assert not set(m.donor_id.iloc[tr]) & set(m.donor_id.iloc[te])
            yield dict(regime="patient_cv", fold=k, value=f"fold{k}"), tr, te
        return
    ordinal = 0
    for value in sorted(m[axis].unique()):
        mask = m[axis].eq(value).to_numpy()
        tr, te = np.flatnonzero(~mask), np.flatnonzero(mask)
        if len(te) < 200 or m.label.iloc[te].nunique() < 2 or m.label.iloc[tr].nunique() < 2:
            continue
        yield dict(regime="leave_one", original_ordinal=ordinal, value=value), tr, te
        ordinal += 1


def cv_folds(data, r, seed, m):
    f = run_folder(data, r, seed) / FILES[CV]
    saved = pd.read_csv(f, usecols=["cell_index", "fold", "method"])
    folds = saved.pivot(index="cell_index", columns="method", values="fold").loc[m.cell_index]
    assert (folds.nunique(axis=1) == 1).all() and set(folds[BASE]) == {1, 2}
    return folds[BASE].to_numpy()


def schedule(rows):
    # Each job keeps all paired fits on the same accelerator.
    return [(i, seed) for seed in SEEDS for i in rows.index]


def run_one(data, fm, output, i, r, seed, cache):
    import torch
    from paper_projection_fit import train, tr
    dest = output / f"row_{i:02d}"
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"seed_{seed}.npz"
    start = time.monotonic()
    axis, split = r.context_field, r.split_type
    key = (r.task, r.model)
    if key not in cache:
        m, src = get_meta(data, r, fm)
        x = tr.read_embedding(src, "embeddings")
        assert len(m) == len(x)
        cache[key] = (m, x, sha(src), sha(src.parent / "metadata.csv"))
    m, x, embed_sha, meta_sha = cache[key]
    labels = pd.Index(sorted(m.label.unique()))
    folds = cv_folds(data, r, seed, m) if split == CV else None
    config = paper_args(tr, axis, "cuda")
    records, arrays = [], {"classes": labels.to_numpy(dtype=str)}
    for j, (task, train_idx, test) in enumerate(splits(m, axis, split, seed, folds)):
        overlap = m.donor_id.iloc[train_idx].isin(m.donor_id.iloc[test]).to_numpy()
        strict = train_idx[~overlap]
        assert len(strict) and set(m.donor_id.iloc[strict]).isdisjoint(m.donor_id.iloc[test])
        arrays[f"test_{j}"] = test
        for mode, idx in (("paper", train_idx), ("strict", strict)):
            source = m.iloc[idx]
            if mode == "paper" or overlap.any():
                scaler = StandardScaler()
                a = scaler.fit_transform(x[idx]).astype(np.float32)
                b = scaler.transform(x[test]).astype(np.float32)
                basis, support = assay_basis(a, source)
                pa, pb = project(a, basis), project(b, basis)
            arrays[f"{mode}_train_{j}"] = idx
            rec = dict(j=j, value=task["value"], mode=mode, n_train=len(idx), n_test=len(test),
                       donor_ids=source.donor_id.nunique(), overlap_removed=int(overlap.sum()),
                       rank=len(basis), supported=int(support.alignment_admissible.sum()))
            for method in (LC, BASE, SCA):
                # With no overlap, LC and ERM are unchanged. For SCA the
                # corrected empty-gate behavior still requires a separate fit.
                sd = method_seed(tr, seed, task, method)
                rec[method + "_seed"] = sd
                for treatment in ("raw", "proj"):
                    suffix = f"{treatment}_{method}_{j}"
                    if mode == "strict" and not overlap.any() and method != SCA:
                        continue
                    if not len(basis) and treatment == "proj":
                        continue
                    tx, vx = (pa, pb) if treatment == "proj" else (a, b)
                    pred = train(tx, vx, source, axis, method, sd, config, mode == "paper")
                    ids = labels.get_indexer(pred)
                    assert (ids >= 0).all()
                    arrays[f"{mode}_{suffix}"] = ids.astype(np.int16)
            records.append(rec)
        print(f"row={i} seed={seed} split={j} elapsed={time.monotonic()-start:.1f}s", flush=True)

    info = dict(row=int(i), seed=seed, task=r.task, model=r.model, split=r.split_type,
                axis=axis, records=records, embedding=embed_sha, metadata=meta_sha,
                gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                source={name: sha(Path(__file__).with_name(name)) for name in
                        ("run_paper_projection.py", "paper_projection_fit.py",
                         "run_ag2_support_projection.py", "train_support_calibrated_interventions.py",
                         "run_alphagenome2_paper_recipe.py")})
    arrays["info"] = np.array(json.dumps(info, default=int))
    temp = path.with_suffix(".pending.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fm", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    cache = {}
    rows = tasks(args.data)
    args.output.mkdir(exist_ok=True, parents=True)
    for i, seed in schedule(rows):
        dest = args.output / f"row_{i:02d}"
        dest.mkdir(exist_ok=True)
        path = dest / f"seed_{seed}.npz"
        if path.exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not path.exists():
                run_one(args.data, args.fm, args.output, i, rows.iloc[i], seed, cache)


if __name__ == "__main__":
    main()
