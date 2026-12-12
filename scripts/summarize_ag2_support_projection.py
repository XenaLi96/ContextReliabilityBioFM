#!/usr/bin/env python3
"""Audit all supported held-out slices; report gains conditional on fixed fits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import run_ag2_support_projection as fit
from analyze_alphagenome2_bd_consequences import sampling_corrected_units
from run_alphagenome2_paper_recipe import SEEDS, sha, json_save, support_table

FOCUS = "10x 5' v1"
NK = "CD16-positive, CD56-dim natural killer cell, human"
B = "precursor B cell"
MONO = "classical monocyte"
BASE = "erm_mlp"
LC = "label_context_reweight"
PRIMARY = "project_" + LC
GROUP = ["task", "block", "scope"]
DRAWS = 5000


def discovery(root):
    """Inventory for technical intersections and descriptive demographic screens."""
    paths = sorted((root / "strict_paper").glob("seed_*/*holdout*__erm_mlp.csv.gz"))
    frames = [pd.read_csv(p, dtype={"donor_id": str}) for p in paths]
    pred = pd.concat(frames, ignore_index=True)
    assert not pred.duplicated(["task", "seed", "cell_index"]).any()
    assert pred.groupby(["task", "cell_index"]).size().eq(len(SEEDS)).all()
    pred["correct"] = pred.pred_label.eq(pred.true_label)
    tables = []
    for axis, g in pred.groupby("axis"):
        second = "assay" if axis == "dataset_id" else "dataset_id"
        for col in [second, "disease", "sex", "age_group"]:
            tab = g.groupby(["task", "context", col, "true_label"], dropna=False).agg(
                cells=("cell_index", "nunique"), donors=("donor_id", "nunique"),
                recall=("correct", "mean")).reset_index().rename(columns={col: "stratum"})
            tables.append(tab.assign(stratifier=col, technical=(col == second)))
    audit = pd.concat(tables, ignore_index=True)
    audit["eligible"] = audit.cells.ge(20) & audit.donors.ge(5)
    return audit.sort_values("recall")


def seen_study_baseline(root):
    """Same NK cells under donor-disjoint CV versus dataset holdout (old seeds)."""
    records = []
    for seed in SEEDS:
        folder = root / "strict_paper" / f"seed_{seed}"
        held = pd.read_csv(folder / f"{fit.HEALTHY}__erm_mlp.csv.gz", dtype={"donor_id": str})
        sub = held.loc[held.assay.eq(FOCUS) & held.true_label.eq(NK)]
        cv = pd.concat([pd.read_csv(folder / f"dataset_id__cv{k}__erm_mlp.csv.gz",
                                    dtype={"donor_id": str}) for k in (1, 2)])
        assert not cv.cell_index.duplicated().any() and cv.groupby("donor_id").task.nunique().eq(1).all()
        same = cv.set_index("cell_index").loc[sub.cell_index]
        assert np.array_equal(same.donor_id, sub.donor_id) and same.true_label.eq(NK).all()
        for fold in same.task.unique():
            train = cv.loc[~cv.task.eq(fold)]
            assert train.dataset_id.eq(sub.dataset_id.iloc[0]).any()
        records.append(dict(seed=seed, cells=len(sub), donors=sub.donor_id.nunique(),
                            observed_recall=same.pred_label.eq(NK).mean(),
                            heldout_recall=sub.pred_label.eq(NK).mean()))
    return pd.DataFrame(records)


def checked_prediction(dest, info, method, record, expected):
    path = dest / (method + ".csv.gz")
    assert sha(path) == record["sha256"]
    pred = pd.read_csv(path, dtype={"donor_id": str})
    for col in expected.columns:
        target = "true_label" if col == "label" else col
        pd.testing.assert_series_equal(pred[target], expected[col].reset_index(drop=True),
                                       check_names=False, check_dtype=False)
    assert pred.method.eq(method).all() and pred.seed.eq(info["seed"]).all()
    assert pred.training_seed.eq(info["training_seed"]).all()
    assert pred.task.eq(info["task"]["task"]).all()
    assert not pred.cell_index.duplicated().any()
    return pred


def donor_grid(g, source, labels):
    """Collapse multiple assay units within donor by covered source cell count."""
    grid, _ = sampling_corrected_units(g, source, labels)
    assert set(map(tuple, grid[["dataset_id", "donor_id", "assay"]].to_numpy())) == set(
        map(tuple, g[["dataset_id", "donor_id", "assay"]].to_numpy()))
    assert grid.coverage.eq(1).all()
    by = grid.groupby(["donor_id", "label"])[["true_cells", "predicted_cells"]].sum()
    shares = by.div(by.groupby(level=0).true_cells.transform("sum"), axis=0)
    shares.columns = ["reference", "predicted"]
    shares["absolute_error"] = (shares.predicted - shares.reference).abs()
    np.testing.assert_allclose(shares.groupby(level=0)[["reference", "predicted"]].sum(), 1)
    return shares.reset_index()


def donor_parts(g, grid, labels):
    """Return sufficient statistics per donor for pooled recall and macro BA."""
    out = grid.groupby("donor_id").absolute_error.mean().to_frame("mae")
    for label in labels:
        sub = g.loc[g.true_label.eq(label)]
        out["n:" + label] = sub.groupby("donor_id").size()
        out["ok:" + label] = sub.pred_label.eq(label).groupby(sub.donor_id).sum()
    nk = g.true_label.eq(NK)
    out["nk_to_b"] = (nk & g.pred_label.eq(B)).groupby(g.donor_id).sum()
    out["pred_nk"] = g.pred_label.eq(NK).groupby(g.donor_id).sum()
    for label, short in [(NK, "nk"), (B, "b"), (MONO, "mono")]:
        part = grid.loc[grid.label.eq(label)].set_index("donor_id")
        for col in ["reference", "predicted", "absolute_error"]:
            out[short + "_" + col] = part[col]
    return out.fillna(0)


def paired_stats(frame, eligible, focus=False):
    """Resample the same donors for both methods and all metrics, not donor-seeds."""
    means = frame.groupby(["method", "donor_id"]).mean(numeric_only=True)
    donors = sorted(frame.donor_id.unique())
    rng = np.random.default_rng(20261212)
    weights = rng.multinomial(len(donors), np.full(len(donors), 1 / len(donors)), size=DRAWS)
    weights = np.vstack([np.ones(len(donors)), weights])

    def metrics(values, w):
        agg = pd.DataFrame(w @ values.to_numpy(), columns=values.columns)
        den = agg[["n:" + k for k in eligible]].to_numpy()
        num = agg[["ok:" + k for k in eligible]].to_numpy()
        recalls = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
        scores = {"ba": recalls.mean(axis=1), "mae": agg.mae.to_numpy() / w.sum(axis=1)}
        for j, label in enumerate(eligible):
            scores["recall:" + label] = recalls[:, j]
        if focus:
            scores["nk_to_b"] = (agg.nk_to_b / agg["n:" + NK]).to_numpy()
            scores["nk_precision"] = (agg["ok:" + NK] / agg.pred_nk).to_numpy()
            for col in values.columns:
                if col.endswith(("_predicted", "_reference", "_absolute_error")):
                    scores[col] = agg[col].to_numpy() / w.sum(axis=1)
        return scores

    estimates, seed_rows, contrast = {}, [], []
    for method in sorted(frame.method.unique()):
        values = means.loc[method].reindex(donors)
        assert values.notna().all().all()
        estimates[method] = metrics(values, weights)
        for seed, f in frame.loc[frame.method.eq(method)].groupby("seed"):
            part = f.set_index("donor_id").loc[donors, values.columns]
            scores = metrics(part, weights[:1])
            seed_rows.append(dict(method=method, seed=seed, **{k: v[0] for k, v in scores.items()}))
    seeds = pd.DataFrame(seed_rows)
    for method, vals in estimates.items():
        for key, v in vals.items():
            mu = seeds.loc[seeds.method.eq(method), key].mean()
            if key != "nk_precision":
                np.testing.assert_allclose(mu, v[0], atol=1e-9)
            for ref in [BASE, LC, "project_erm_mlp", "sca_lite", "group_dro"]:
                if ref not in estimates or (ref != BASE and method not in (PRIMARY, "project_sca_lite")):
                    continue
                diff = v - estimates[ref][key]
                valid = np.isfinite(diff[1:])
                lo, hi = np.quantile(diff[1:][valid], [.025, .975]) if valid.any() else (np.nan, np.nan)
                pair = seeds.pivot(index="seed", columns="method", values=key)
                delta = pair[method] - pair[ref]
                contrast.append(dict(method=method, reference=ref, metric=key, value=v[0],
                    delta=diff[0], lo=lo, hi=hi, valid_draws=valid.sum(), donors=len(donors),
                    seeds=len(pair), higher=int(delta.gt(1e-12).sum()), lower=int(delta.lt(-1e-12).sum())))
    return seeds, pd.DataFrame(contrast)


def scientific_contrasts(frame):
    """Exploratory focus comparison. Errors are absolute per seed before averaging."""
    rng = np.random.default_rng(20261212)
    donors = sorted(frame.donor_id.unique())
    draws = rng.multinomial(len(donors), np.full(len(donors), 1 / len(donors)), size=DRAWS)
    weights = np.vstack([np.ones(len(donors)), draws]) / len(donors)
    ref = frame.pivot(index=["method", "seed"], columns="donor_id", values="nk_reference")
    mono = frame.pivot(index=["method", "seed"], columns="donor_id", values="mono_reference")
    per_donor = (ref - mono)[donors].to_numpy()
    np.testing.assert_allclose(per_donor, np.broadcast_to(per_donor[0], per_donor.shape))
    truth = per_donor[0] @ weights.T
    pred = frame.assign(diff=frame.nk_predicted - frame.mono_predicted)
    predictions = {name: f.pivot(index="seed", columns="donor_id", values="diff")[donors].to_numpy() @ weights.T
                   for name, f in pred.groupby("method")}
    errors = {name: np.abs(v - truth).mean(axis=0) for name, v in predictions.items()}
    rows = []
    for name, v in predictions.items():
        cols = dict(reference=truth, predicted=v.mean(axis=0), mean_absolute_distortion=errors[name],
                    reduction_vs_erm=errors[BASE] - errors[name])
        row = dict(method=name, same_sign=int((truth[0] * v[:, 0] > 0).sum()),
                   seeds=len(v), donors=len(donors))
        for key, values in cols.items():
            row[key] = values[0]
            row[key + "_lo"], row[key + "_hi"] = np.quantile(values[1:], [.025, .975])
        rows.append(row)
    return pd.DataFrame(rows)


def rank_controls(root, output, source, labels):
    """Keep independently trained, hardware-matched controls separate."""
    from control_ag2_projection_rank import __file__ as rank_source
    meta, _, _, te, task, src, _ = fit.inputs(root, fit.HEALTHY, SEEDS[0])
    rows = []
    for seed in SEEDS:
        dest = output / "rank_control" / f"seed_{seed}"
        info = json.loads((dest / "completed.json").read_text())
        assert info["runner"] == sha(rank_source) and info["source"] == sha(src)
        assert info["training_seed"] == seed + 17 * len(fit.METHODS) * task["original_ordinal"]
        assert set(info["methods"]) == {"random", "leading_pcs", "unprojected", "conditional"}
        for name, record in info["methods"].items():
            path = dest / (name + ".csv.gz")
            assert sha(path) == record["sha256"]
            df = pd.read_csv(path, dtype={"donor_id": str})
            for target, original in [("true_label", "label"), ("donor_id", "donor_id"),
                                     ("cell_index", "cell_index"), ("assay", "assay")]:
                assert np.array_equal(df[target], meta.iloc[te][original])
            assert df.seed.eq(seed).all() and df.training_seed.eq(info["training_seed"]).all()
            assert df.method.eq(name).all() and df.pred_label.isin(labels).all()
            grid = donor_grid(df, source, labels)
            hit = df.pred_label.eq(df.true_label)
            mask = df.true_label.eq(NK) & df.assay.eq(FOCUS)
            rows.append(dict(method=name, seed=seed, rank=record["rank"], gpu=info["gpu"],
                energy_removed=record["removed_energy_fraction"], focus_recall=hit[mask].mean(),
                ba=hit.groupby(df.true_label).mean().mean(), mae=grid.absolute_error.mean()))
    return pd.DataFrame(rows)


def evaluate(root, output, prepared, jobs):
    source = pd.read_csv(prepared / "source_stratum_counts.csv", dtype={"donor_id": str})
    labels = sorted(source.true_label.unique())
    summaries, per_seed, donors, all_grid, audit, flow, contrasts_nm = [], [], [], [], [], [], []
    supports, data_cache = {}, {}
    for name, seed in jobs:
        dest = output / name / f"seed_{seed}"
        records = json.loads((dest / "completed.json").read_text())
        info = json.loads((dest / "config.json").read_text())
        assert info["runner"] == sha(fit.__file__) and sorted(records) == sorted(fit.methods(name))
        assert info["seed"] == seed and info["task"]["task"] == name
        assert info["input_manifest"] == sha(root / "manifest.json")
        orig_seed = seed if seed in SEEDS else SEEDS[0]
        orig = root / "strict_paper" / f"seed_{orig_seed}"
        assert info["split_sha"] == sha(orig / "splits.npz")
        if name not in data_cache:
            meta, x, tr, te, task, src, _ = fit.inputs(root, name, seed)
            train, test = meta.iloc[tr], meta.iloc[te]
            a = StandardScaler().fit_transform(x[tr]).astype(np.float32)
            basis, _ = fit.assay_basis(a, train)
            data_cache[name] = (test, basis.T @ basis, task, sha(src), tr, te)
        test, projector, task, training_sha, tr, te = data_cache[name]
        with np.load(orig / "splits.npz", allow_pickle=False) as splits:
            assert np.array_equal(splits[name + "_train"], tr)
            assert np.array_equal(splits[name + "_test"], te)
        assert info["task"] == task and info["training"] == training_sha
        assert info["training_seed"] == seed + 17 * len(fit.METHODS) * task["original_ordinal"]
        basis = np.load(dest / "basis.npy", allow_pickle=False)
        np.testing.assert_allclose(basis.T @ basis, projector, atol=2e-6)
        block = "old" if seed in SEEDS else "fresh"
        for method, record in records.items():
            pred = checked_prediction(dest, info, method, record, test)
            audit.append(dict(task=name, seed=seed, method=method, reused=record["reused"],
                              cells=len(pred), rank=len(basis), training_seed=info["training_seed"]))
            grid = donor_grid(pred, source, labels)
            all_grid.append(grid.assign(task=name, seed=seed, method=method))
            groups = {"whole": pred}
            if name == fit.HEALTHY:
                groups["focus"] = pred.loc[pred.assay.eq(FOCUS)]
            for scope, sub in groups.items():
                ids = sub.donor_id.unique()
                if scope == "focus":
                    assert pred.loc[pred.donor_id.isin(ids)].assay.eq(FOCUS).all()
                subset = grid.loc[grid.donor_id.isin(ids)]
                tab = support_table(sub.rename(columns={"true_label": "label"}), "context")
                eligible = sorted(tab.loc[tab.supported_cell, "label"])
                assert len(eligible) >= 2
                supports[(name, scope)] = eligible
                prefix = dict(task=name, block=block, scope=scope, method=method, seed=seed)
                donors.append(donor_parts(sub, subset, eligible).reset_index().assign(**prefix))
                flows = sub.groupby(["true_label", "pred_label"]).size().rename("cells").reset_index()
                flow.append(flows.assign(**prefix))

    frame = pd.concat(donors, ignore_index=True)
    groups = list(frame.groupby(GROUP))
    if set(frame.block) == {"old", "fresh"}:
        for scope, sub in frame.loc[frame.task.eq(fit.HEALTHY)].groupby("scope"):
            groups.append(((fit.HEALTHY, "pooled", scope), sub))
    for key, sub in groups:
        name, block, scope = key
        eligible = supports[name, scope]
        local = sub.drop(columns=GROUP).dropna(axis=1, how="all")
        seeds, contrasts = paired_stats(local, eligible, scope == "focus")
        prefix = dict(zip(GROUP, key))
        if scope == "focus":
            contrasts_nm.append(scientific_contrasts(local).assign(**prefix))
        per_seed.append(seeds.assign(**prefix))
        summaries.append(contrasts.assign(**prefix))
    dest = output / ("summary" if jobs == fit.JOBS else "interim")
    dest.mkdir(exist_ok=True)
    fit.atomic_csv(pd.concat(contrasts_nm), dest / "exploratory_nk_minus_monocyte.csv")
    if jobs == fit.JOBS:
        fit.atomic_csv(rank_controls(root, output, source, labels), dest / "rank_controls.csv")
    for fname, values in [("contrasts", summaries), ("per_seed", per_seed), ("confusion", flow),
                          ("composition", all_grid), ("donor_parts", donors)]:
        fit.atomic_csv(pd.concat(values, ignore_index=True), dest / (fname + ".csv"))
    tab = pd.DataFrame(audit)
    fit.atomic_csv(tab, dest / "checks.csv")
    fit.atomic_csv(discovery(root), dest / "discovery.csv")
    fit.atomic_csv(seen_study_baseline(root), dest / "same_cells_baseline.csv")
    json_save(dest / "qc.json", dict(jobs=len(jobs), rows=int(tab.cells.sum()),
        reused=int(tab.reused.sum()), new_fits=int((~tab.reused).sum()), bootstrap=DRAWS,
        source_counts_hash=sha(prepared / "source_stratum_counts.csv"), runner=sha(fit.__file__),
        summary=sha(__file__), coverage="100% of retained units", complete=jobs == fit.JOBS))
    table = pd.concat(per_seed, ignore_index=True)
    print(table.groupby(GROUP + ["method"])[["ba", "mae", "nk_to_b", "nk_absolute_error"]].mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--core-only", action="store_true", help="Separate interim directory, original 15 cases.")
    args = parser.parse_args()
    evaluate(args.paper_root, args.output_dir, args.prepared, fit.JOBS[:15] if args.core_only else fit.JOBS)
