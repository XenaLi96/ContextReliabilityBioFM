"""Pool only after pairing the same donor resamples; keep per-model estimates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from newfm_transfer import lbcl_scores
from run_paper_projection import SEEDS
from score_iidp import design, compute, summaries
from analyze_paper_projection import scores, context_groups
from shortlist import errors, ARMS
from newfm_internal import CASES


MODELS = ("gfv2", "sp2", "tf")


def external(out, fm, study, target):
    ext = pd.read_csv(study / "selected.csv", dtype={"donor_id": str})
    tissue = "lymph_node" if target == "lbcl" else "pancreas"
    m = pd.read_csv(fm / ("geneformer_v1_"+tissue) / "metadata.csv", dtype={"donor_id": str})
    results = {}
    selections = []
    earlier = ("geneformer", "scgpt") if (study / "scores.csv").exists() else ()
    for model in (*MODELS, *earlier):
        previous = model in earlier
        folder = study / model if previous else out / model / ("transfer_"+target)
        plan = json.loads((folder / "selection.json").read_text())
        choices = dict(rule=plan["deployment_rule"], pilot=plan["choice"])
        selections.append(dict(model=model, **choices))
        with np.load(folder / "predictions.npz") as f:
            np.testing.assert_array_equal(f["seeds"], SEEDS)
            old_idx = pd.read_csv(folder / "metadata.csv").cell_index if previous else f["cell_index"]
            np.testing.assert_array_equal(old_idx, ext.cell_index)
            preds = {arm: f[arm] for arm in ARMS}
        labels = pd.Index(plan["classes"])
        if target == "lbcl":
            with np.load(folder / "reference.npz") as f:
                np.testing.assert_array_equal(f["seeds"], SEEDS)
                assert m.assign(fold=f["fold"]).groupby("donor_id").fold.nunique().max() == 1
                a = lbcl_scores(m, ext, labels, preds, f["oof"])
        else:
            data = design(ext, labels.tolist())
            a = {arm: compute(p, **data) for arm, p in preds.items()}
        a.update({arm: a[k] for arm, k in choices.items()})
        results[model] = a
        # Cross-check stored estimates by keys, independent of row order.
        scores_df, pairs_df = summaries({model: a})
        for key, frame in (("scores", scores_df), ("paired", pairs_df)):
            before = pd.read_csv((study if previous else folder) / (key+".csv"))
            before = before[before.model == model].reset_index(drop=True)
            pd.testing.assert_frame_equal(before, frame, atol=1e-8)
    pools = {"equal_mean": MODELS}
    if earlier:
        pools.update(original_two=earlier, all_five=(*MODELS, *earlier))
    for pool, group in pools.items():
        results[pool] = {
            arm: {metric: np.mean([results[k][arm][metric] for k in group], axis=0)
                  for metric in values} for arm, values in results[MODELS[0]].items()}
    rows, pairs = summaries(results)
    for name, frame in [("scores", rows), ("paired", pairs), ("selection", pd.DataFrame(selections))]:
        frame.to_csv(out / f"{target}_{name}.csv", index=False)
    print(target, rows[rows.metric == "worst"].pivot(index="model", columns="arm", values="mean").round(2))


def internal(out, fm):
    records = []
    for model in MODELS:
        for case, (tissue, axis, _) in CASES.items():
            folder = out / model / case
            m = pd.read_csv(fm / ("geneformer_v1_"+tissue) / "metadata.csv", dtype={"donor_id": str})
            labels = pd.Index(sorted(m.label.unique()))
            folds = []
            for path in sorted(folder.glob("fold_*/predictions.npz")):
                plan = json.loads((path.parent / "selection.json").read_text())
                with np.load(path) as f:
                    ix = pd.Index(m.cell_index).get_indexer(f["cell_index"])
                    assert ix.min() >= 0 and m.iloc[ix][axis].nunique() == 1
                    np.testing.assert_array_equal(ix, np.flatnonzero(m[axis] == m.iloc[ix[0]][axis]))
                    p = {arm: f[arm] for arm in ARMS if arm in f}
                    p["pilot"] = p[plan["choice"]]
                    p["rule"] = p[plan["deployment_rule"]] if axis == "dataset_id" else p["lc"]
                    folds.append((ix, p))
            idx = np.concatenate([ix for ix, _ in folds])
            assert len(set(idx)) == len(idx)
            frame = m.iloc[idx].reset_index(drop=True)
            y = labels.get_indexer(frame.label)
            bins = context_groups(frame, axis)
            seg = [ix for _, ix in bins]
            summary = pd.read_csv(folder / "summary.csv").set_index("arm")
            for arm, row in summary.iterrows():
                pred = np.concatenate([p[arm] for _, p in folds], axis=1)
                vals = []
                for z in pred:
                    r, _ = scores(y, z, bins, seg)
                    r.update(mae=errors(y, z, frame.donor_id, len(labels)))
                    vals.append([r[k] for k in row.index])
                np.testing.assert_allclose(np.mean(vals, axis=0)*100, row)
                records.append(dict(model=model, case=case, arm=arm, **row))
    frame = pd.DataFrame(records)
    frame.to_csv(out / "internal_scores.csv", index=False)
    print(frame.pivot(index=["model", "case"], columns="arm", values="worst").round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("fm", "out", "lbcl", "iidp"):
        parser.add_argument("--"+arg, type=Path, required=arg in ("fm", "out"))
    parser.add_argument("--internal", action="store_true")
    args = parser.parse_args()
    for name in ("lbcl", "iidp"):
        if getattr(args, name):
            external(args.out, args.fm, getattr(args, name), name)
    if args.internal:
        internal(args.out, args.fm)
