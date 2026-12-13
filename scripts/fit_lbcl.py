"""LymphoMAPs: source-only OOF reference and fixed frozen-head transfers."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from fit_iidp import AXIS, load
from paper_projection_fit import train, tr
from run_alphagenome2_paper_recipe import support_table
from run_paper_projection import SEEDS, BASE, paper_args, project
from shortlist import ARMS, eligible, pilot, prepare

SOURCE = {"geneformer": ("geneformer_v1_lymph_node", "geneformer_v1_embeddings.npz"),
          "scgpt": ("scgpt_continual_lymph_node", "scgpt_embeddings.npz")}


def reference(x, m, cfg, classes):
    pred = np.full((len(SEEDS), len(x)), -1, dtype="i1")
    fold = np.full(len(x), -1, dtype="i1")
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=20261213)
    for i, (fit, val) in enumerate(cv.split(x, m.label, m.donor_id)):
        a = m.iloc[fit].reset_index(drop=True)
        assert set(a.donor_id).isdisjoint(m.iloc[val].donor_id)
        assert set(a.label) == set(classes) and np.all(fold[val] == -1)
        fold[val] = i
        scaler = StandardScaler()
        z, b = scaler.fit_transform(x[fit]), scaler.transform(x[val])
        for j, seed in enumerate(SEEDS):
            pred[j, val] = classes.get_indexer(train(z, b, a, AXIS, BASE, seed, cfg, False))
        print("completed source fold", i, len(val))
    assert min(fold) == 0 and pred.min() >= 0
    return pred, fold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fm", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True, choices=SOURCE)
    p.add_argument("--stage", choices=["source", "transfer"], required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    source, filename = SOURCE[args.model]
    src, dst = args.fm / source, args.out / args.model
    dst.mkdir(exist_ok=True)
    m = pd.read_csv(src / "metadata.csv", dtype={"donor_id": str})
    x = load(src, filename)
    assert len(m) == len(x) == 27682 and m.donor_id.nunique() == 61
    classes = pd.Index(sorted(m.label.unique()))
    cfg = paper_args(tr, AXIS, "cuda")
    if args.stage == "source":
        plan = pilot(x, m, AXIS, "unseen_dataset")
        _, _, basis, align = prepare(x, m, AXIS)
        plan.update(source_rank=len(basis), source_align=align, classes=classes.tolist(),
                    deployment_rule="lc_p" if len(basis) else "lc")
        print(plan)
        (dst / "selection.json").write_text(json.dumps(plan, indent=2, default=float))
        for axis in ("assay", AXIS):
            support_table(m, axis).to_csv(dst / f"source_{axis}_support.csv", index=False)
        oof, fold = reference(x, m, cfg, classes)
        np.savez_compressed(dst / "reference.npz", seeds=SEEDS, oof=oof, fold=fold)
        m.to_csv(dst / "source.csv", index=False)
        return

    plan = json.loads((dst / "selection.json").read_text())
    scaler, a, basis, align = prepare(x, m, AXIS)
    assert classes.tolist() == plan["classes"] and len(basis) == plan["source_rank"]
    b = scaler.transform(load(dst, filename))
    pa, pb = project(a, basis), project(b, basis)
    preds = {}
    for arm, (method, projected) in ARMS.items():
        if not eligible(arm, len(basis), align):
            continue
        z, v = (pa, pb) if projected else (a, b)
        ids = [classes.get_indexer(train(z, v, m, AXIS, method, seed, cfg, False))
               for seed in SEEDS]
        preds[arm] = np.stack(ids).astype("i1")
        assert preds[arm].min() >= 0 and preds[arm].shape == (5, len(b))
        print(arm, preds[arm].shape)
    np.savez_compressed(dst / "predictions.npz", seeds=SEEDS, **preds)


if __name__ == "__main__":
    main()
