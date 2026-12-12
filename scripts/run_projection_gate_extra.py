"""Materialize both LC potential outcomes for supplementary projection-switch tests."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_paper_projection import LO, LC, SEEDS, assay_basis, project, splits, method_seed, paper_args, sha

FRESH = ("adipose_tissue", "bladder_organ", "esophagus", "ovary", "stomach")
EXT = [(t, c) for t in FRESH for c in ["assay", "dataset_id"]] + [
    ("colon", "assay"), ("lymph_node", "dataset_id"), ("pancreas", "dataset_id")]
MODELS = {"geneformer_v1": "geneformer_v1_embeddings.npz",
          "scgpt_continual": "scgpt_embeddings.npz"}
EXTRA = [(t, c, model) for t, c in EXT for model in MODELS]


def extra_data(fm, i):
    t, axis, model = EXTRA[i]
    directory = fm / (model + "_" + t)
    m = pd.read_csv(directory / "metadata.csv")
    for key in ("donor_id", "assay", "dataset_id", "label"):
        m[key] = m[key].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    assert m.cell_index.is_unique
    return m, directory / MODELS[model]


def run(fm, output, i):
    from paper_projection_fit import tr, train
    t, axis, model = EXTRA[i]
    m, path = extra_data(fm, i)
    x = tr.read_embedding(path, "embeddings")
    assert len(x) == len(m)
    classes = pd.Index(sorted(m.label.unique()))
    cfg = paper_args(tr, axis, "cuda")
    arrays = {"classes": classes.to_numpy(dtype=str)}
    info = dict(tissue=t, axis=axis, model=model, records=[], metadata=sha(path.parent / "metadata.csv"),
                embedding=sha(path), runner=sha(__file__), seeds=SEEDS)
    for j, (task, idx, te) in enumerate(splits(m, axis, LO, SEEDS[0])):
        idx = idx[~m.donor_id.iloc[idx].isin(m.donor_id.iloc[te]).to_numpy()]
        arrays[f"train_{j}"], arrays[f"test_{j}"] = idx, te
        source = m.iloc[idx]
        if source.label.nunique() < 2:
            info["records"].append(dict(j=j, value=task["value"], skipped=True))
            continue
        scaler = StandardScaler()
        a = scaler.fit_transform(x[idx]).astype(np.float32)
        b = scaler.transform(x[te]).astype(np.float32)
        basis, _ = assay_basis(a, source)
        info["records"].append(dict(j=j, value=task["value"], skipped=False, rank=len(basis)))
        for kind in (["raw", "proj"] if len(basis) else ["raw"]):
            tx, vx = (project(a, basis), project(b, basis)) if kind == "proj" else (a, b)
            for seed in SEEDS:
                sd = method_seed(tr, seed, task, LC)
                pred = train(tx, vx, source, axis, LC, sd, cfg, False)
                ids = classes.get_indexer(pred)
                assert (ids >= 0).all()
                arrays[f"{kind}_{j}_{seed}"] = ids.astype(np.int16)
        print(i, t, axis, model, j, len(basis), flush=True)
    arrays["info"] = np.asarray(json.dumps(info))
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(output)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.output / "extra"
    root.mkdir(exist_ok=True, parents=True)
    for i in reversed(range(len(EXTRA))):
        out = root / f"extra_{i:02d}.npz"
        with out.with_suffix(".lock").open("a") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not out.exists():
                run(args.fm, out, i)
