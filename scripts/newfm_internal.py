"""Leave-one-context checks on fixed original cell order and donor-disjoint folds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_paper_projection import context_groups, scores
from newfm_transfer import features, fit
from run_paper_projection import SEEDS, LO, splits
from shortlist import ARMS, errors


CASES = {"marrow_assay": ("bone_marrow", "assay", 4),
         "marrow_dataset": ("bone_marrow", "dataset_id", 5),
         "pancreas_assay": ("pancreas", "assay", 14)}


def main():
    p = argparse.ArgumentParser()
    for k in ("fm", "out", "check_splits"):
        p.add_argument("--"+k, type=Path, required=k != "check_splits")
    p.add_argument("--model", required=True)
    p.add_argument("--case", required=True, choices=CASES)
    p.add_argument("--part", type=int, nargs="*")
    args = p.parse_args()
    torch.set_num_threads(2)
    tissue, axis, row = CASES[args.case]
    m = pd.read_csv(args.fm / ("geneformer_v1_"+tissue) / "metadata.csv", dtype={"donor_id": str})
    ids, x = features(args.out / args.model, tissue)
    assert np.array_equal(ids, m.cell_index)
    labels = pd.Index(sorted(m.label.unique()))
    root = args.out / args.model / args.case
    dep = "unseen_assay" if axis == "assay" else "unseen_dataset"
    tests, frames = [], []
    for j, (_, src, te) in enumerate(splits(m, axis, LO, SEEDS[0])):
        train = src[~m.donor_id.iloc[src].isin(m.donor_id.iloc[te]).to_numpy()]
        assert set(m.donor_id.iloc[train]).isdisjoint(m.donor_id.iloc[te])
        if args.check_splits:
            with np.load(args.check_splits / f"row_{row:02d}" / f"seed_{SEEDS[0]}.npz") as saved:
                np.testing.assert_array_equal(train, saved[f"strict_train_{j}"])
                np.testing.assert_array_equal(te, saved[f"test_{j}"])
        dst = root / f"fold_{j:02d}"
        tests.append(te)
        if args.part is not None and j not in args.part:
            continue
        init = [s + 100*(j+1) for s in SEEDS]
        if not (dst / "predictions.npz").is_file():
            print(args.case, j, len(train), len(te))
            fit(x[train], m.iloc[train].reset_index(drop=True), axis, dep, dst, labels,
                lambda: (ids[te], x[te]), seeds=init)
        plan = json.loads((dst / "selection.json").read_text())
        assert plan["classes"] == labels.tolist()
        with np.load(dst / "predictions.npz") as f:
            np.testing.assert_array_equal(f["seeds"], init)
            np.testing.assert_array_equal(f["cell_index"], ids[te])
            arms = {k: f[k] for k in ARMS if k in f}
        arms["pilot"] = arms[plan["choice"]]
        arms["rule"] = arms[plan["deployment_rule"]] if axis == "dataset_id" else arms["lc"]
        frames.append(arms)

    if args.part is not None:
        return
    idx = np.concatenate(tests)
    assert len(np.unique(idx)) == len(idx)
    frame = m.iloc[idx].reset_index(drop=True)
    y = labels.get_indexer(frame.label)
    bins = context_groups(frame, axis)
    seg = np.split(np.arange(len(y)), np.cumsum(list(map(len, tests)))[:-1])
    rows = []
    # Only report a fixed arm if it was admissible in ALL source folds.
    for arm in sorted(set.intersection(*(set(s) for s in frames))):
        for seed, pred in zip(SEEDS, np.concatenate([s[arm] for s in frames], axis=1)):
            result, _ = scores(y, pred, bins, seg)
            rows.append(dict(model=args.model, case=args.case, seed=seed, arm=arm, **result,
                             mae=errors(y, pred, frame.donor_id, len(labels))))
    results = pd.DataFrame(rows)
    results.to_csv(root / "seeds.csv", index=False)
    summary = results.groupby("arm")[["worst", "gap", "avg", "pooled", "mae"]].mean()*100
    summary.to_csv(root / "summary.csv")
    print(summary.round(3))


if __name__ == "__main__":
    main()
