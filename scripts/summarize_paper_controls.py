"""Donor-paired descriptive intervals for the post-hoc same-rank checks."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from control_paper_projection import CASES
from run_paper_projection import get_meta, tasks, SEEDS, sha

TRANSFORMS = ["unprojected", "random", "leading_pcs", "conditional"]


def rates(outcome, weights, donor, keep):
    # outcome: transform x seed x cell. Pool cells, but bootstrap whole donors.
    totals = np.bincount(donor[keep], minlength=weights.shape[1])
    num = np.array([np.bincount(donor[keep], weights=x[keep], minlength=len(totals))
                    for x in outcome.mean(axis=1)])
    denom = weights @ totals
    return weights @ num.T / np.where(denom > 0, denom, np.nan)[:, None] * 100


def endpoints(frame, p, weights):
    donor = pd.factorize(frame.donor_id, sort=True)[0]
    y = frame.label.to_numpy()
    # No resampling seeds. Use the same donor weights for all predictions.
    scores = {}
    supported = []
    for label, sub in frame.groupby("label"):
        keep = y == label
        if sub.donor_id.nunique() < 5 or len(sub) < 20:
            continue
        rec = rates(p == label, weights, donor, keep)
        scores[label] = rec
        supported.append(rec)
    scores["BA_supported"] = np.mean(supported, axis=0)
    cd8 = y == "CD8-positive, alpha-beta T cell"
    if cd8.any():
        scores["CD8_to_Treg"] = rates(p == "regulatory T cell", weights, donor, cd8)
    if set(frame.label) == {"fibroblast", "plasma cell"}:
        pmask = y == "plasma cell"
        plasma = (p == "IgA plasma cell") | (p == "plasma cell")
        scores["plasma_incl_IgA"] = rates(plasma, weights, donor, pmask)
        scores["plasma_to_goblet"] = rates(p == "goblet cell", weights, donor, pmask)
        scores["plasma_to_IgA"] = rates(p == "IgA plasma cell", weights, donor, pmask)
        scores["BA_merged"] = (scores["plasma_incl_IgA"] + scores["fibroblast"]) / 2
    return scores


def summarize_cases(data, fm, output, selected=CASES):
    rows, per_seed = [], []
    for i in selected:
        transforms = TRANSFORMS + (["erm_raw", "erm_proj"] if i in (8, 9) else [])
        r = tasks(data).iloc[i]
        m, _ = get_meta(data, r, fm)
        preds = []
        for seed in SEEDS:
            with np.load(output / "controls" / f"row_{i:02d}_{seed}.npz") as fit:
                assert fit["script"].item() == sha(Path(__file__).with_name("control_paper_projection.py"))
                assert fit["trainer"].item() == sha(Path(__file__).with_name("train_support_calibrated_interventions.py"))
                frame = m.loc[m[r.context_field] == CASES[i]].copy()
                np.testing.assert_array_equal(fit["test"], frame.index)
                expected = m.index[~m.donor_id.isin(frame.donor_id)]
                np.testing.assert_array_equal(fit["train"], expected)
                pred = [fit["classes"][fit[key]] for key in TRANSFORMS]
                if i in (8, 9):
                    with np.load(output / "controls" / f"erm_{i:02d}_{seed}.npz") as base:
                        assert base["script"].item() == sha(Path(__file__).with_name("match_paper_projection_erm.py"))
                        assert fit["sd"] == base["sd"]
                        np.testing.assert_array_equal(fit["test"], base["test"])
                        pred.extend([base["classes"][base[k]] for k in ["erm_raw", "erm_proj"]])
                p = np.asarray(pred)
                preds.append(p)
                rank = int(fit["rank"])
        n = frame.donor_id.nunique()
        rng = np.random.default_rng(20261212)
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), 5000)])
        predictions = np.stack(preds, axis=1)
        summary = endpoints(frame, predictions, weights)
        seed_values = [endpoints(frame, predictions[:, j:j+1], weights[:1]) for j in range(5)]
        for metric, values in summary.items():
            key = dict(row=i, model=r.model, context=CASES[i], rank=rank, metric=metric,
                       bin_cells=len(frame), bin_donors=n)
            for j, method in enumerate(transforms):
                change = values[:, j] - values[:, 0]
                lo, hi = np.nanquantile(change[1:], [.025, .975])
                seed_change = np.array([z[metric][0, j]-z[metric][0, 0] for z in seed_values])
                rows.append(dict(**key, transform=method, mean_pct=values[0, j],
                                 delta_pp=change[0], lower=lo, upper=hi, valid=np.isfinite(change[1:]).sum(),
                                 higher_seeds=(seed_change > 0).sum()))
                for z, seed in zip(seed_values, SEEDS):
                    per_seed.append(dict(**key, transform=method, seed=seed, value=z[metric][0, j]))
            if i in (8, 9):
                for label, a, b in [("projection_given_erm", 5, 4), ("weight_given_projection", 3, 5)]:
                    diff = values[:, a] - values[:, b]
                    low, high = np.nanquantile(diff[1:], [.025, .975])
                    rows.append(dict(**key, transform=label, mean_pct=np.nan, delta_pp=diff[0],
                                     lower=low, upper=high, valid=np.isfinite(diff[1:]).sum(),
                                     higher_seeds=sum(z[metric][0, a] > z[metric][0, b] for z in seed_values)))
    return pd.DataFrame(rows), pd.DataFrame(per_seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fm", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    summary, raw = summarize_cases(args.data, args.fm, args.output)
    summary.to_csv(args.output / "fixed_context_controls.csv", index=False)
    raw.to_csv(args.output / "fixed_context_seeds.csv", index=False)
