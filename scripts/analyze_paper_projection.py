"""Paired evaluation and archive checks for run_paper_projection.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_projection import (
    BASE, LC, SCA, CV, LO, FILES, METHODS, SEEDS, get_meta, run_folder, splits, tasks, sha
)

MODES = ["paper", "strict"]
NAMES = {BASE: "ERM", LC: "LC-Reweight", SCA: "SCA-Align", METHODS[-1]: "GroupDRO"}
NK = "CD16-positive, CD56-dim natural killer cell, human"
ANNOTATION = "neutrophil"
DISEASE = "B-cell non-Hodgkin lymphoma"


def ba(y, p):
    n = np.bincount(y)
    return (np.bincount(y[y == p], minlength=len(n))[n > 0] / n[n > 0]).mean()


def scores(y, p, groups, fold):
    """Only true labels represented in each context enter its BA."""
    bins = {key: ba(y[idx], p[idx]) for key, idx in groups}
    assert len(bins) >= 2
    avg = sum(len(k) * ba(y[k], p[k]) for k in fold) / len(p)
    worst, best = min(bins, key=bins.get), max(bins, key=bins.get)
    return dict(worst=bins[worst], gap=bins[best] - bins[worst], best=bins[best],
                worst_bin=worst, avg=avg, pooled=ba(y, p)), bins


def supported_groups(frame, axis):
    """Scoring-only sensitivity, independent of the training-time projection gate."""
    g = frame.groupby([axis, "label"]).donor_id
    keep = (g.transform("size") >= 20) & (g.transform("nunique") >= 5)
    groups = []
    for context, idx in frame.groupby(axis).indices.items():
        good = idx[keep.to_numpy()[idx]]
        if frame.label.iloc[good].nunique() >= 2:
            groups.append((context, good))
    return groups


def old_predictions(data, r, seed, m, classes):
    keys = ["cell_index", "method", "true_label", "pred_label", "donor_id"]
    keys.append("fold" if r.split_type == CV else "context_value")
    cached = pd.read_csv(run_folder(data, r, seed) / FILES[r.split_type],
                         usecols=keys, dtype={"donor_id": str})
    ids = pd.Index(m.cell_index).get_indexer(cached.cell_index)
    assert min(ids) >= 0
    np.testing.assert_array_equal(cached.true_label, m.label.to_numpy()[ids])
    np.testing.assert_array_equal(cached.donor_id, m.donor_id.to_numpy()[ids])
    if r.split_type == LO:
        np.testing.assert_array_equal(cached.context_value, m[r.context_field].to_numpy()[ids])
    preds = cached.pivot(index="cell_index", columns="method", values="pred_label")
    assert set(preds.columns) == set(METHODS) and not preds.isna().any().any()
    folds = None
    if r.split_type == CV:
        f = cached.pivot(index="cell_index", columns="method", values="fold").loc[m.cell_index]
        assert (f.nunique(axis=1) == 1).all() and set(f[BASE]) == {1, 2}
        folds = f[BASE].to_numpy()
    parts = list(splits(m, r.context_field, r.split_type, seed, folds))
    test = np.concatenate([te for _, _, te in parts])
    assert len(preds) == len(test)
    preds = preds.loc[m.cell_index.iloc[test]]
    encoded = {k: classes.get_indexer(preds[k]).astype(np.int16) for k in METHODS}
    assert min(map(np.min, encoded.values())) >= 0
    return parts, encoded


def context_groups(frame, axis):
    return [(k, np.asarray(idx)) for k, idx in frame.groupby(axis).indices.items()
            if len(idx) >= 20 and frame.label.iloc[idx].nunique() >= 2]


def archive(data, fm, output):
    """Reconstruct all benchmark estimates from per-cell historical predictions."""
    checks = []
    for i, r in tasks(data).iterrows():
        m, src = get_meta(data, r, fm)
        classes = pd.Index(sorted(m.label.unique()))
        stats = []
        dest = output / "archive" / f"row_{i:02d}"
        dest.mkdir(exist_ok=True, parents=True)
        for seed in SEEDS:
            parts, preds = old_predictions(data, r, seed, m, classes)
            idx = np.concatenate([te for _, _, te in parts])
            frame = m.iloc[idx].reset_index(drop=True)
            groups = context_groups(frame, r.context_field)
            y = classes.get_indexer(frame.label)
            fold = np.split(np.arange(len(idx)), np.cumsum([len(te) for _, _, te in parts])[:-1])
            for k, p in preds.items():
                val, _ = scores(y, p, groups, fold)
                stats.append(dict(method=k, **val))
            np.savez_compressed(dest / f"seed_{seed}.npz", idx=idx, ends=[z[-1]+1 for z in fold],
                                classes=classes.to_numpy(dtype=str), **preds)
        table = pd.DataFrame(stats).groupby("method")[["worst", "gap"]].mean()
        for k in METHODS:
            for metric in ("worst", "gap"):
                observed = table.loc[k, metric]
                expected = r[f"{k}_{metric}"]
                checks.append(dict(row=i, task=r.task, model=r.model, split=r.split_type,
                                   method=NAMES[k], metric=metric, historical=expected,
                                   recomputed=observed, error=observed-expected))
                np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-10,
                                           err_msg=f"row={i}, {k}, {metric}")
        print(f"row {i}: {r.task}, {r.model} matches", flush=True)
    pd.DataFrame(checks).to_csv(output / "archive_check.csv", index=False)


def load_abundance(data):
    root = data / "donor_abundance_consequence"
    refs = []
    for name in ("donor_label_abundance", "donor_context_label_abundance"):
        d = pd.read_csv(root / (name + ".csv"), dtype={"donor_id": str})
        refs.append(d[(d.split_type == LO) & (d.seed == SEEDS[0]) & (d.method == BASE)])
    return refs


class Composition:
    """Reuse only annotation-side source weights and the paper's eligible units."""
    def __init__(self, ref, frame, classes, axis, y, per_context):
        keys = ["donor_id"] + (["context_value"] if per_context else [])
        truth = ref.pivot(index=keys, columns="label", values="true_abundance").reindex(columns=classes)
        assert not truth.isna().any().any() and ref.reconstruction_coverage.min() >= .9
        self.truth = truth.to_numpy()
        self.units = truth.index
        ids = pd.MultiIndex.from_frame(frame[["donor_id", axis]]) if per_context else frame.donor_id
        matched = self.units.get_indexer(ids)
        self.admit = matched >= 0
        self.u = matched[self.admit]
        label = y[self.admit]
        n = np.zeros_like(self.truth)
        np.add.at(n, (self.u, label), 1)
        assert np.all(n[self.truth > 0] > 0)
        self.weight = self.truth[self.u, label] / n[self.u, label]
        if per_context:
            self.context = pd.factorize(self.units.get_level_values(1))[0]

    def predict(self, p):
        n, k = self.truth.shape
        output = np.bincount(self.u * k + p[self.admit], weights=self.weight,
                             minlength=n*k).reshape(n, k)
        np.testing.assert_allclose(output.sum(1), 1, atol=1e-10)
        return output

    def worst(self, p):
        error = np.abs(self.predict(p) - self.truth).mean(1)
        return (np.bincount(self.context, weights=error) / np.bincount(self.context)).max()


def disease_weights(m, donor_ids):
    def mode(s):
        v = s.fillna("unknown").str.strip().replace("", "unknown").mode()
        return v[0] if len(v) == 1 else "mixed"

    disease = m.groupby("donor_id").disease.agg(mode).reindex(donor_ids)
    rng = np.random.default_rng(20261005)
    weights = np.zeros((5001, len(disease)))
    for sign, status, n in [(-1, "normal", 32), (1, DISEASE, 17)]:
        idx = np.flatnonzero(disease.eq(status))
        assert len(idx) == n
        weights[0, idx] = sign / n
        weights[1:, idx] = sign * rng.multinomial(n, np.full(n, 1/n), 5000) / n
    return weights * 100


def bootstrap(contrasts):
    """Paired, stratified donor uncertainty at five fixed fitted seeds."""
    truth = contrasts["truth"]
    result = []
    for mode in ["archive", *MODES]:
        for name in NAMES.values():
            key = (mode, "raw", name)
            if key not in contrasts:
                continue
            ref = np.abs(np.stack(contrasts[key]) - truth).mean(axis=0)
            base = np.abs(np.stack(contrasts[mode, "raw", NAMES[BASE]]) - truth).mean(axis=0)
            for kind in (["raw"] if mode == "archive" else ["raw", "proj"]):
                samples = np.stack(contrasts[mode, kind, name])
                errors = np.abs(samples - truth)
                result_row = dict(mode=mode, treatment=kind, method=name, seeds=len(samples),
                                  direction_seeds=(samples[:, 0] < 0).sum(),
                                  improved_seeds=(errors[:, 0] < np.abs(
                                      np.stack(contrasts[key])[:, 0] - truth[0])).sum())
                for col, x in [("truth", truth), ("predicted", samples.mean(0)),
                               ("distortion", errors.mean(0)), ("gain_over_raw", ref-errors.mean(0)),
                               ("gain_over_erm", base-errors.mean(0))]:
                    low, high = np.quantile(x[1:], [.025, .975])
                    result_row.update({col: x[0], col+"_lo": low, col+"_hi": high})
                result.append(result_row)
    return pd.DataFrame(result)


def paired(summary):
    keys = ["row", "task", "model", "regime", "mode", "method", "seed"]
    df = summary[summary["mode"] != "archive"]
    pairs = df[df.treatment == "raw"].merge(df[df.treatment == "proj"], on=keys,
                                             suffixes=("_raw", "_proj"), validate="1:1")
    assert len(pairs) * 2 == len(df)
    for k in ["worst", "avg", "gap", "best", "pooled", "mae", "worst_mae", "nk", "nk_to_b",
              "supported_worst", "supported_gap"]:
        if k in df:
            sign = -1 if k in ("gap", "mae", "worst_mae", "nk_to_b", "supported_gap") else 1
            pairs[k+"_gain_pp"] = sign * 100 * (pairs[k+"_proj"] - pairs[k+"_raw"])
    pairs["wins"] = (pairs.worst_gain_pp > 1e-9).astype(int)
    pairs["losses"] = (pairs.worst_gain_pp < -1e-9).astype(int)
    grouped = pairs.groupby(keys[:-1])
    rows = grouped.mean(numeric_only=True).drop(columns=["seed", "wins", "losses"])
    rows["seeds"] = grouped.size()
    rows["wins"] = grouped.wins.sum()
    rows["losses"] = grouped.losses.sum()
    rows["worst_gain_sd_pp"] = grouped.worst_gain_pp.std()
    return pairs, rows.reset_index()


def group_summary(frame):
    """Rows are equally weighted; the groupings overlap and are descriptive."""
    sets = dict(all_rows=frame.row.ge(0), bone_marrow=frame.row.lt(8),
                cross_tissue=frame.row.ge(8), patient_cv=frame.regime.eq("patient_cv"),
                unseen_assay=frame.regime.eq("unseen_assay"),
                unseen_dataset=frame.regime.eq("unseen_dataset_id"),
                without_colon=frame.task.ne("colon_dataset"),
                colon=frame.task.eq("colon_dataset"), foundation_models=frame.model.ne("scvi_style_vae"),
                geneformer=frame.model.eq("geneformer_v1"), scgpt=frame.model.eq("scgpt_continual"),
                scvi_style=frame.model.eq("scvi_style_vae"))
    out = []
    for subset, mask in sets.items():
        for (mode, method), g in frame[mask].groupby(["mode", "method"]):
            value = g.worst_gain_pp
            rec = dict(subset=subset, mode=mode, method=method, rows=len(g),
                       positive=int((value > 1e-9).sum()), negative=int((value < -1e-9).sum()),
                       up_1pp=int((value >= 1).sum()), down_1pp=int((value <= -1).sum()),
                       all_seeds_up=int((g.wins == g.seeds).sum()),
                       all_seeds_down=int((g.losses == g.seeds).sum()),
                       median_gain_pp=value.median(), supported_rows=g.supported_worst_raw.count(),
                       abundance_rows=g.mae_raw.count())
            for field in ["worst", "gap", "avg", "best", "mae", "worst_mae", "supported_worst"]:
                rec[field+"_raw_pct"] = 100 * g[field+"_raw"].mean()
                rec[field+"_proj_pct"] = 100 * g[field+"_proj"].mean()
                rec[field+"_gain_pp"] = g[field+"_gain_pp"].mean()
            out.append(rec)
    return pd.DataFrame(out)


def compare_archive(summary):
    cols = ["row", "task", "model", "regime", "method"]
    val = summary[summary.treatment.eq("raw") & ~summary["mode"].eq("strict")]
    result = val.groupby(cols + ["mode"])[["worst", "gap", "avg"]].mean().unstack("mode")
    result.columns = [f"{key}_{mode}" for key, mode in result.columns]
    for key in ["worst", "gap", "avg"]:
        result[key+"_refit_minus_archive_pp"] = (result[key+"_paper"] - result[key+"_archive"])*100
    return result.reset_index()


def verify_fits(path, r, i, seed, m, old, classes, signature):
    with np.load(path, allow_pickle=False) as run:
        info = json.loads(run["info"].item())
        assert (info["row"], info["seed"], info["task"], info["model"], info["split"]) == (
            i, seed, r.task, r.model, r.split_type)
        assert info["metadata"] == signature[0] and info["embedding"] == signature[1]
        for name, digest in info["source"].items():
            assert sha(Path(__file__).with_name(name)) == digest
        np.testing.assert_array_equal(run["classes"], classes)
        idx = old["idx"]
        fold = np.split(idx, old["ends"][:-1])
        assert len(info["records"]) == 2 * len(fold)
        parts = {}
        for rec in info["records"]:
            mode, j = rec["mode"], rec["j"]
            te, tr = run[f"test_{j}"], run[f"{mode}_train_{j}"]
            np.testing.assert_array_equal(te, fold[j])
            if r.split_type == LO:
                assert m[r.context_field].iloc[te].eq(rec["value"]).all()
            mask = np.ones(len(m), dtype=bool)
            mask[te] = False
            if mode == "strict":
                mask &= ~m.donor_id.isin(m.donor_id.iloc[te]).to_numpy()
            np.testing.assert_array_equal(tr, np.flatnonzero(mask))
            for method in METHODS[:3]:
                tag = ("paper" if mode == "strict" and method != SCA and
                       not rec["overlap_removed"] else mode)
                for kind in ("raw", "proj"):
                    stored = kind if rec["rank"] else "raw"
                    pred = run[f"{tag}_{stored}_{method}_{j}"]
                    assert len(pred) == len(te) and pred.min() >= 0 and pred.max() < len(classes)
                    parts.setdefault((mode, kind, method), []).append(pred)
        return {k: np.concatenate(v) for k, v in parts.items()}, info


def summarize(data, fm, output, partial=False):
    refs = load_abundance(data)
    case = pd.read_csv(data / "figure_source/figure5_intervention_consequence.csv")
    abundance = pd.read_csv(data / "donor_abundance_consequence/per_seed_summary.csv")
    abundance = abundance[abundance.split_type.eq(LO)].set_index(["task", "model", "seed", "method"])
    rows, contexts, records, contrasts = [], [], [], {}
    for i, r in tasks(data).iterrows():
        m, src = get_meta(data, r, fm)
        classes = pd.Index(sorted(m.label.unique()))
        regime = "patient_cv" if r.split_type == CV else "unseen_"+r.context_field
        ref = [d[(d.task == r.task) & (d.model == r.model)] for d in refs]
        signature = sha(src.parent / "metadata.csv"), sha(src)
        for seed in SEEDS:
            rel = Path(f"row_{i:02d}") / f"seed_{seed}.npz"
            if partial and (not (output / rel).exists() or not (output / "archive" / rel).exists()):
                continue
            with np.load(output / "archive" / rel) as old:
                np.testing.assert_array_equal(old["classes"], classes)
                idx = old["idx"]
                fold = np.split(np.arange(len(idx)), old["ends"][:-1])
                preds, info = verify_fits(output / rel, r, i, seed, m, old, classes, signature)
                preds.update({("archive", "raw", k): old[k] for k in METHODS})
            frame = m.iloc[idx].reset_index(drop=True)
            groups = context_groups(frame, r.context_field)
            y = classes.get_indexer(frame.label)
            common = dict(row=i, task=r.task, model=r.model, regime=regime, seed=seed)
            records.extend(dict(**common, gpu=info["gpu"], **z) for z in info["records"])
            supported = supported_groups(frame, r.context_field)
            has_ref = r.split_type == LO and not ref[0].empty
            if has_ref:
                donor, context = [Composition(table, frame, classes, r.context_field, y, j)
                                  for j, table in enumerate(ref)]
            if i == 5:
                weight = disease_weights(m, donor.units)
                neut = classes.get_loc(ANNOTATION)
                contrasts["truth"] = weight @ donor.truth[:, neut]
            if i in (5, 7):
                nk = (frame.dataset_id.str.startswith("1b9d8702") &
                      frame.assay.eq("10x 5' v1") & frame.label.eq(NK)).to_numpy()
                assert nk.sum() == 541 and frame.donor_id[nk].nunique() == 5

            for (mode, kind, method), p in preds.items():
                key = dict(**common, mode=mode, treatment=kind, method=NAMES[method])
                val, bins = scores(y, p, groups, fold)
                sub = {k: ba(y[z], p[z]) for k, z in supported}
                val["supported_bins"] = len(sub)
                if len(sub) >= 2:
                    val["supported_worst"] = min(sub.values())
                    val["supported_gap"] = max(sub.values()) - min(sub.values())
                contexts.extend(dict(**key, context=k, ba=v, supported_ba=sub.get(k, np.nan))
                                for k, v in bins.items())
                if has_ref:
                    prop = donor.predict(p)
                    val["mae"] = np.abs(prop - donor.truth).mean()
                    val["worst_mae"] = context.worst(p)
                    if mode == "archive":
                        check = abundance.loc[r.task, r.model, seed, method]
                        np.testing.assert_allclose([val["mae"], val["worst_mae"]],
                                                   [check.donor_abundance_mae,
                                                    check.worst_context_abundance_mae], atol=1e-10)
                if i == 5:
                    d = weight @ prop[:, neut]
                    contrasts.setdefault((mode, kind, NAMES[method]), []).append(d)
                    val["neutrophil_contrast_pp"] = d[0]
                    if mode == "archive" and method in METHODS[:3]:
                        ref_case = case[(case.method == method) & (case.seed == seed) &
                                        (case.label == ANNOTATION)].iloc[0]
                        np.testing.assert_allclose([d[0], contrasts["truth"][0]],
                                                   [100*ref_case.predicted_delta,
                                                    100*ref_case.true_delta], atol=1e-9)
                if i in (5, 7):
                    val["nk"] = (p[nk] == y[nk]).mean()
                    val["nk_to_b"] = (p[nk] == classes.get_loc("precursor B cell")).mean()
                rows.append(dict(**key, **val))
    summary = pd.DataFrame(rows)
    pairs, means = paired(summary)
    if not partial:
        assert len(means) == 23 * 6 and means.seeds.eq(5).all()
        assert means.mae_raw.notna().sum() == 6 * 6
        assert len(summary) == 23 * 5 * 16
        assert len(pd.read_csv(output / "archive_check.csv")) == 23 * 8
        group_summary(means).to_csv(output / "group_summary.csv", index=False)
        compare_archive(summary).to_csv(output / "refit_check.csv", index=False)
    if partial:
        output = output / "partial"
        output.mkdir(exist_ok=True)
    for name, frame in [("per_seed", summary), ("per_context", pd.DataFrame(contexts)),
                        ("partitions", pd.DataFrame(records)), ("paired", pairs),
                        ("row_summary", means), ("neutrophil", bootstrap(contrasts))]:
        frame.to_csv(output / f"{name}.csv", index=False)
    print("Rows by protocol and method (paired change in percentage points, positive = improvement)")
    print(means.groupby(["mode", "method"])[["worst_gain_pp", "gap_gain_pp", "avg_gain_pp",
                                           "mae_gain_pp", "worst_mae_gain_pp"]].mean().round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fm", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    if args.archive:
        archive(args.data, args.fm, args.output)
    else:
        summarize(args.data, args.fm, args.output, args.partial)


if __name__ == "__main__":
    main()
