"""Matched extension to additional frozen cell representations (one model and cohort per job)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit_lbcl import reference
from paper_projection_fit import train, tr
from run_paper_projection import SEEDS, paper_args, project
from shortlist import ARMS, eligible, pilot, prepare
import score_iidp
import score_lbcl


def features(folder, name):
    with np.load(folder / name / "features.npz", allow_pickle=False) as f:
        idx = f["cell_index"]
        x = f["embeddings"]
    assert len(idx) == len(x) and np.isfinite(x).all()
    return idx, x


def fit(x, m, axis, dep, dst, labels, get_target, seeds=SEEDS):
    plan = pilot(x, m, axis, dep)
    scaler, a, basis, align = prepare(x, m, axis)
    plan.update(source_rank=len(basis), source_align=align, classes=labels.tolist(),
                deployment_rule="lc_p" if len(basis) else "lc")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "selection.json").write_text(json.dumps(plan, indent=2, default=float))
    print("source selection", plan["choice"], len(basis), align)
    idx, target = get_target()
    b = scaler.transform(target)
    pa, pb = project(a, basis), project(b, basis)
    cfg = paper_args(tr, axis, "cuda")
    pred = {}
    for arm, (method, projected) in ARMS.items():
        if not eligible(arm, len(basis), align):
            continue
        z, v = (pa, pb) if projected else (a, b)
        ids = [labels.get_indexer(train(z, v, m, axis, method, seed, cfg, False)) for seed in seeds]
        pred[arm] = np.stack(ids).astype("i2")
        assert pred[arm].min() >= 0 and pred[arm].shape == (5, len(b))
        print(arm, pred[arm].shape)
    np.savez_compressed(dst / "predictions.npz", seeds=seeds, cell_index=idx, **pred)
    return plan, idx, pred


def lbcl_scores(m, ext, labels, pred, oof):
    sw, tw, sid, tid, d = score_lbcl.design(m, ext)
    sy, ty = [labels.get_indexer(f.label) for f in [m, ext]]
    assert ty.min() >= 0
    common = np.unique(ty)
    truth, hit, _ = score_lbcl.by_donor(sid, sw.shape[1], sy, np.ones(len(m)), oof, len(labels))
    sr = score_lbcl.recalls(sw, truth, hit, common) * 100
    a = {}
    for arm, p in pred.items():
        stats = score_lbcl.external(p, ty, ext.mass.to_numpy(), labels.tolist(), tid, d, tw, common)
        stats["source_erm"] = sr.mean(-1)
        stats["drop"] = stats["source_erm"] - stats["pooled"]
        for j, c in enumerate(common):
            stats["source_erm_recall_" + labels[c]] = sr[:, :, j]
        a[arm] = stats
    return a


def main():
    parser = argparse.ArgumentParser()
    for arg in ("fm", "out", "external"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--target", choices=["lbcl", "iidp"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    src = "lymph_node" if args.target == "lbcl" else "pancreas"
    root = args.out / args.model
    dst = root / ("transfer_"+args.target)
    m = pd.read_csv(args.fm / ("geneformer_v1_"+src) / "metadata.csv", dtype={"donor_id": str})
    source_ids, x = features(root, src)
    assert np.array_equal(source_ids, m.cell_index)
    labels = pd.Index(sorted(m.label.unique()))
    plan, idx, pred = fit(x, m, "dataset_id", "unseen_dataset", dst, labels,
                          lambda: features(root, args.target))
    if args.target == "lbcl":
        cfg = paper_args(tr, "dataset_id", "cuda")
        oof, fold = reference(x, m, cfg, labels)
        np.savez_compressed(dst / "reference.npz", seeds=SEEDS, oof=oof, fold=fold)
    ext = pd.read_csv(args.external / "selected.csv", dtype={"donor_id": str})
    assert np.array_equal(idx, ext.cell_index) and set(m.donor_id).isdisjoint(ext.donor_id)
    if args.target == "lbcl":
        assert len(ext) == 16769 and ext.donor_id.nunique() == 224
        a = lbcl_scores(m, ext, labels, pred, oof)
    else:
        assert len(ext) == 18725 and ext.donor_id.nunique() == 48
        data = score_iidp.design(ext, labels.tolist())
        a = {arm: score_iidp.compute(p, **data) for arm, p in pred.items()}
    a["rule"], a["pilot"] = a[plan["deployment_rule"]], a[plan["choice"]]
    rows, paired = score_iidp.summaries({args.model: a})
    rows.to_csv(dst / "scores.csv", index=False)
    paired.to_csv(dst / "paired.csv", index=False)
    print(rows.pivot(index="arm", columns="metric", values="mean")[["pooled", "worst", "mae"]])


if __name__ == "__main__":
    main()
