"""Post hoc stress test: hold out several studies simultaneously; no projection."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from fit_projection_gate import ag_data
from run_projection_gate_extra import MODELS, FRESH
from run_paper_projection import BASE, LC, SCA, SEEDS, paper_args
from regime_sca import choose_by_regime
from analyze_paper_projection import ba, context_groups, NAMES

TISSUES = ["bone_marrow", "pancreas", "colon", "lymph_node", "placenta", *FRESH]
JOBS = [(t, model) for t in TISSUES for model in MODELS] + [("bone_marrow", "ag2")]


def blocks(m):
    count = m.dataset_id.nunique()
    if count < 4:
        return
    cv = GroupKFold(min(3, count//2))
    for j, (train, test) in enumerate(cv.split(m, groups=m.dataset_id)):
        other = m.iloc[test]
        src = train[~m.donor_id.iloc[train].isin(other.donor_id).to_numpy()]
        source = m.iloc[src]
        if min(source.dataset_id.nunique(), other.dataset_id.nunique(),
               source.label.nunique(), other.label.nunique()) < 2:
            continue
        assert not set(source.donor_id) & set(other.donor_id)
        assert not set(source.dataset_id) & set(other.dataset_id)
        yield j, src, test


def fit(args, t, model, dest):
    from paper_projection_fit import tr, train
    if model == "ag2":
        m, path = ag_data(args.ag)
    else:
        root = args.fm/(model+"_"+t)
        m, path = pd.read_csv(root/"metadata.csv", dtype={"donor_id": str}), root/MODELS[model]
    for name in ("label", "assay", "dataset_id", "donor_id"):
        m[name] = m[name].fillna("unknown").astype(str).str.strip()
    with np.load(path) as f:
        if "cell_index" in f:
            np.testing.assert_array_equal(m.cell_index, f["cell_index"])
        x = f["embeddings"].astype(np.float32)
    assert len(m) == len(x)
    cfg = paper_args(tr, "dataset_id", "cuda")
    classes = pd.Index(sorted(m.label.unique()))
    rows = []
    for j, src, te in blocks(m):
        source = m.iloc[src]
        plan = choose_by_regime(x[src], source, "dataset_id", "unseen_dataset")
        a, b = plan.transform(x[src]), plan.transform(x[te])
        target = m.iloc[te]
        groups = context_groups(target, "dataset_id")
        y = classes.get_indexer(target.label)
        for seed in SEEDS:
            for method in [BASE, LC, SCA]:
                pred = train(a, b, source, "dataset_id", method, seed+100*j, cfg, False)
                ids = classes.get_indexer(pred)
                assert ids.min() >= 0
                for k, ix in groups:
                    rows.append(dict(tissue=t, model=model, fold=j, seed=seed, study=k,
                                     train_studies=source.dataset_id.nunique(),
                                     test_studies=target.dataset_id.nunique(), cells=len(ix),
                                     chosen=NAMES[plan.method], method=NAMES[method],
                                     ba=ba(y[ix], ids[ix])))
        print(t, model, j, plan.method, len(groups), flush=True)
    tmp = dest.with_suffix(".pending")
    if rows:
        pd.DataFrame(rows).to_csv(tmp, index=False)
    else:
        pd.DataFrame(columns=["tissue","model","seed","study","chosen","method","ba"]).to_csv(tmp,index=False)
    tmp.replace(dest)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("ag", "fm", "out"):
        p.add_argument("--"+a, type=Path, required=True)
    args = p.parse_args()
    root = args.out / "blocks"
    root.mkdir(exist_ok=True, parents=True)
    for t, model in JOBS:
        dest = root/f"{model}_{t}.csv"
        with dest.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not dest.exists():
                fit(args, t, model, dest)
