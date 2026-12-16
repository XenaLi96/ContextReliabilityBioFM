"""Score matched colon-state heads with donor-clustered uncertainty."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fit_colon_state import ARMS, MODELS, PLAN, SEEDS, STATES, TYPES, cohort, sha, splits
from score_lbcl import draw


def design(m, n=5000):
    donors, idx = np.unique(m.donor_id, return_inverse=True)
    states = (m.label == STATES[1]).to_numpy(dtype=int)
    available = np.zeros((len(donors), 2), int)
    available[idx, states] = 1
    source = m.drop_duplicates("donor_id").set_index("donor_id").loc[donors, "cohort"]
    strata = available @ [1, 2] + 4 * (source == "DIS").to_numpy()
    weights = draw(np.random.default_rng(20261216), strata, n)
    return idx, states, weights


def ratio(num, den):
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def auc(p, y, idx, w):
    # U statistic including half credit for ties. A donor pair can contribute
    # many cell pairs; collect their total before applying bootstrap weights.
    n = w.shape[1]
    a, b = y == 1, y == 0
    agree = np.zeros((n, n))
    for j in np.unique(idx[b]):
        neg = np.sort(p[b & (idx == j)])
        below = np.searchsorted(neg, p[a], side="left")
        through = np.searchsorted(neg, p[a], side="right")
        agree[:, j] = np.bincount(idx[a], weights=(below + through) / 2, minlength=n)
    total = (w @ np.bincount(idx[a], minlength=n)) * (w @ np.bincount(idx[b], minlength=n))
    return ratio(((w @ agree) * w).sum(1), total)


def ba(p, y, idx, w):
    vals = []
    for k in (0, 1):
        keep = y == k
        hit = ((p >= .5) == k) & keep
        count = lambda mask: w @ np.bincount(idx[mask], minlength=w.shape[1])
        vals.append(ratio(count(hit), count(keep)))
    return (vals[0] + vals[1]) / 2


def donor_scores(p, y, idx, n):
    key = 2 * idx + y
    return ratio(np.bincount(key, weights=p, minlength=2*n),
                 np.bincount(key, minlength=2*n)).reshape(n, 2)


def ordering(d, w):
    pair = np.isfinite(d).all(axis=1)
    return ratio(w @ (pair & (d[:, 1] > d[:, 0])), w @ pair)


def score(p, m, axis, design_data):
    idx, y, w = design_data
    n = w.shape[1]
    d = donor_scores(p, y, idx, n)
    ix, s = np.where(np.isfinite(d))
    out = {"pooled": ba(p, y, idx, w), "auc": auc(p, y, idx, w),
           "donor_auc": auc(d[ix, s], s, ix, w), "donor_ba": ba(d[ix, s], s, ix, w),
           "paired": ordering(d, w)}
    if m.kind.nunique() == 2:
        matrices = []
        for kind in TYPES.values():
            a = m.kind.eq(kind).to_numpy()
            matrices.append(donor_scores(p[a], y[a], idx[a], n))
        out["paired_equal"] = ordering(np.mean(matrices, axis=0), w)
    groups = sorted(m[axis].unique())
    if len(groups) == 2:
        for group in groups:
            a = m[axis].eq(group).to_numpy()
            out[group] = ba(p[a], y[a], idx[a], w)
        first, second = [out[key] for key in groups]
        out.update(worst=np.minimum(first, second), gap=np.abs(first-second),
                   signed=first-second)
    return {key: 100 * val for key, val in out.items()}


def load_predictions(root, m, model, seed, meta):
    cv = {k: np.full(len(m), np.nan) for k in ARMS}
    for key, axis, src, te in splits(m):
        with np.load(root / f"{model}_{seed}_{key}.npz", allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
            assert info["seed"] == seed and info["model"] == model
            assert info["protocol"] == sha(PLAN) and info["metadata"] == sha(meta)
            assert info["code"] == sha(Path(__file__).with_name("fit_colon_state.py"))
            assert info["backend"] == sha(Path(__file__).with_name("train_support_calibrated_interventions.py"))
            assert np.array_equal(z[key + "_test"], te)
            assert set(m.iloc[src].donor_id).isdisjoint(m.iloc[te].donor_id)
            pred = {k: z[key + "_" + k] for k in ARMS}
            if axis == "cohort":
                for k, v in pred.items():
                    assert np.isnan(cv[k][te]).all()
                    cv[k][te] = v
                continue
            target = m.iloc[te]
            yield key, target, axis, pred
            for kind in TYPES.values():
                part = target[target.kind == kind]
                yield key+"_"+kind, part, axis, {
                    k: z[key+"_"+kind+"_"+k] for k in ("erm", "class")}
    yield "CV", m, "cohort", cv


def collect(args):
    m = cohort(pd.read_csv(args.metadata, dtype={"donor_id": str})).reset_index(drop=True)
    samples, counts = {}, {}
    for model in MODELS:
        for seed in SEEDS:
            for key, target, axis, predictions in load_predictions(
                    args.out / "checkpoints", m, model, seed, args.metadata):
                info = design(target)
                idx, y, w = info
                slots = samples.setdefault(key, {}).setdefault(model, {})
                paired = target.groupby("donor_id").label.nunique().eq(2).sum()
                full = target.groupby(["donor_id", "label"]).kind.nunique().eq(2)
                counts[key] = [len(target), w.shape[1], paired, int(full.groupby(level=0).sum().eq(2).sum())]
                for arm, p in predictions.items():
                    assert p.shape == (len(target),) and np.all((p >= 0) & (p <= 1))
                    metrics = score(p, target, axis, info)
                    for metric, vals in metrics.items():
                        slots.setdefault((arm, metric), []).append(vals)
        print("Scored", model, flush=True)
    pd.DataFrame.from_dict(counts, orient="index", columns=[
        "cells", "donors", "paired", "paired_both_types"]).rename_axis("test").to_csv(
            args.out / "counts.csv")
    return samples


def summarize(samples):
    records = []
    for test, by_model in samples.items():
        first, second = [by_model[k] for k in MODELS]
        assert first.keys() == second.keys()
        mean = {k: (np.stack(first[k]) + np.stack(second[k])) / 2 for k in first}
        for model, stats in {**by_model, "mean": mean}.items():
            for (arm, metric), series in stats.items():
                for ref in ("raw", "erm", "class", "lc"):
                    if ref == arm or (ref != "raw" and (ref, metric) not in stats):
                        continue
                    values = np.stack(series)
                    assert values.shape == (len(SEEDS), 5001)
                    if ref != "raw":
                        values = values - np.stack(stats[ref, metric])
                    dist = values.mean(axis=0)
                    assert np.isfinite(dist[0])
                    low, high = np.nanquantile(dist[1:], [.025, .975])
                    records.append(dict(test=test, model=model, arm=arm, ref=ref, metric=metric,
                                        point=dist[0], low=low, high=high,
                                        valid=int(np.isfinite(dist[1:]).sum()),
                                        **{f"s{s}": v for s, v in zip(SEEDS, values[:, 0])}))
    return pd.DataFrame.from_records(records)


def screen(frame):
    rows = []
    for name in ("lc", "align"):
        df = frame[(frame.test == "VAL") & (frame.model == "mean")
                   & (frame.arm == name) & (frame.ref == "erm")].set_index("metric")
        p = df.point
        rows.append(dict(arm=name, worst=p.worst, lower=df.low.worst, upper=df.high.worst,
                         pooled=p.pooled, donor_auc=p.donor_auc, gap=p.gap,
                         passed=bool(p.worst >= 3 and df.low.worst > 0 and p.pooled >= -1
                                     and p.donor_auc >= -1)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    args = parser.parse_args()
    results = summarize(collect(args))
    results.to_csv(args.out / "scores.csv", index=False)
    decision = screen(results)
    decision.to_csv(args.out / "screen.csv", index=False)
    print(decision.to_string(index=False))
