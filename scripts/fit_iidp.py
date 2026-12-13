"""Source-only choices followed by matched full fits; no target labels read."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from paper_projection_fit import train, tr
from run_alphagenome2_paper_recipe import support_table
from run_paper_projection import SEEDS, paper_args, project
from shortlist import ARMS, eligible, pilot, prepare

CACHE = {"geneformer": ("geneformer_v1_pancreas", "geneformer_v1_embeddings.npz"),
         "scgpt": ("scgpt_continual_pancreas", "scgpt_embeddings.npz")}
AXIS = "dataset_id"


def load(folder, filename):
    with np.load(folder / filename, allow_pickle=False) as f:
        x = f["embeddings"].astype("f")
    assert x.ndim == 2 and np.isfinite(x).all()
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fm", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True, choices=CACHE)
    args = p.parse_args()
    torch.set_num_threads(2)
    source, filename = CACHE[args.model]
    src, dst = args.fm / source, args.out / args.model
    m = pd.read_csv(src / "metadata.csv")
    x = load(src, filename)
    assert len(m) == len(x) == 21396
    plan = pilot(x, m, AXIS, "unseen_dataset")
    scaler, a, basis, align = prepare(x, m, AXIS)
    plan.update(source_rank=len(basis), source_align=align, classes=sorted(m.label.unique()),
                deployment_rule="lc_p" if len(basis) else "lc")
    print(plan)
    (dst / "selection.json").write_text(json.dumps(plan, indent=2, default=float))
    support_table(m, AXIS).to_csv(dst / "source_study_support.csv", index=False)
    b = scaler.transform(load(dst, filename))
    pa, pb = project(a, basis), project(b, basis)
    cfg = paper_args(tr, AXIS, "cuda")
    pred = {}
    classes = pd.Index(plan["classes"])
    for arm, (method, projected) in ARMS.items():
        if not eligible(arm, len(basis), align):
            continue
        z, v = (pa, pb) if projected else (a, b)
        ids = [classes.get_indexer(train(z, v, m, AXIS, method, seed, cfg, False))
               for seed in SEEDS]
        pred[arm] = np.stack(ids).astype("i1")
        assert pred[arm].min() >= 0 and pred[arm].shape == (5, len(b))
        print(arm, pred[arm].shape)
    np.savez_compressed(dst / "predictions.npz", seeds=SEEDS, **pred)


if __name__ == "__main__":
    main()
