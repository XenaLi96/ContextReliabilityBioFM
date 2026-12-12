"""Check every predeclared measurement, then aggregate paired projection runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_projection import SEEDS
from summarize_projection_axes import PAIRS

MARROW = [*PAIRS, "nk", "bd"]
TRANSFER = [f"paper{i:02d}" for i in range(8, 23)]
MAIN = ["erm", "assay", "pooled", "replicated"]
SPAN = ["erm", "assay", "span", "stable_span"]


def read(out, tasks, individual=False):
    arms = SPAN if individual else MAIN
    folder = out / ("span" if individual else "raw")
    dfs, decisions = [], []
    for key in tasks:
        for seed in SEEDS:
            f = pd.read_csv(folder/f"{key}_{seed}.csv")
            audit = json.loads((folder/f"{key}_{seed}.json").read_text())
            f = f.assign(pair=0) if key in TRANSFER else f
            n_pairs = 6 if key in PAIRS else 1
            expected = pd.MultiIndex.from_product([range(n_pairs), arms])
            ix = pd.MultiIndex.from_frame(f[["pair", "arm"]])
            fields = ["ba", "rank"]
            if key in TRANSFER:
                fields += ["n_folds", "active", "gap", "worst"]
            else:
                fields += ["mae", "lost", "n_dev"]
            if key in PAIRS:
                fields += ["distortion", "all_distortion", "hard_error", "worst", "truth"]
                np.testing.assert_allclose(f.distortion, abs(f.truth-f.pred), atol=1e-9)
            if key == "nk":
                fields += ["to_b", "recall", "hard_error", "soft_error", "truth"]
                for name in ("soft", "hard"):
                    np.testing.assert_allclose(f[name+"_error"], abs(f[name]-f.truth), atol=1e-9)
            if (not ix.is_unique or set(ix) != set(expected) or not f.key.eq(key).all()
                    or not f.seed.eq(seed).all() or not np.isfinite(f[fields]).all().all()):
                raise ValueError(f"Incomplete {key} {seed}")
            n_folds = int(f.n_folds.iloc[0]) if key in TRANSFER else n_pairs
            if [entry["pair"] for entry in audit] != list(range(n_folds)):
                raise ValueError("Missing projection checks")
            for entry in audit:
                reasons = pd.Series([a["reason"] for a in entry["audit"]], dtype=str)
                decisions.append(dict(key=key, seed=seed, fold=entry["pair"], pairs=len(reasons),
                                      **{s: int(reasons.eq(s).sum()) for s in
                                         ["accepted", "single_label", "unstable", "discordant",
                                          "cancelled", "zero_shift"]}))
            rank = f.pivot(index="pair", columns="arm", values="rank")
            if ((rank[arms[3]] > rank[arms[2]]) | (rank[arms[2]] > rank.assay)
                    | (rank.erm != 0)).any():
                raise ValueError("Subspace ranks are not nested")
            for field in set(fields) - {"active", "rank"}:
                wide = f.pivot(index="pair", columns="arm", values=field)
                for name in arms[1:]:
                    off = rank[name] == 0
                    np.testing.assert_allclose(wide[name][off], wide.erm[off])
                same = rank[arms[2]] == rank[arms[3]]
                np.testing.assert_allclose(wide[arms[2]][same], wide[arms[3]][same])
            dfs.append(f)
    data = pd.concat(dfs, ignore_index=True)
    paired = data[data.key.isin(PAIRS+["nk"])]
    if len(paired) and not paired.groupby(["key", "pair"]).truth.nunique().eq(1).all():
        raise ValueError("Reference changed")
    return data, pd.DataFrame(decisions)


def improvement(df, arms):
    result = []
    for key, block in df.groupby("key"):
        metrics = ["ba", "mae"]
        if key in PAIRS:
            metrics += ["worst", "distortion", "all_distortion"]
        if key == "nk":
            metrics += ["recall", "soft_error", "hard_error"]
        for metric in metrics:
            wide = block.pivot(index=["pair", "seed"], columns="arm", values=metric)
            for arm in arms[1:]:
                for baseline in arms:
                    if arm == baseline:
                        continue
                    delta = wide[arm]-wide[baseline]
                    if metric not in {"ba", "worst", "recall"}:
                        delta = -delta
                    by_pair = delta.groupby(level="pair").mean()
                    by_seed = delta.groupby(level="seed").mean()
                    result.append(dict(key=key, metric=metric, arm=arm, baseline=baseline,
                                       gain=delta.mean(), wins_seeds=(by_seed>1e-8).sum(),
                                       wins_pairs=(by_pair>1e-8).sum() if key in PAIRS else None,
                                       low=by_pair.min(), high=by_pair.max()))
    return pd.DataFrame(result)


def paper_summary(frame):
    """Never open the deployment rule on an unseen assay; no test-dependent choice."""
    blocks = []
    for name in ["replicated", "assay"]:
        use = np.where(frame["axis"] == "dataset_id", name, "erm")
        blocks.append(frame[frame.arm.eq(use)].assign(arm=name+"_study_only"))
    rows = pd.concat([frame, *blocks]).groupby(["key", "model", "task", "axis", "arm"])[
        ["worst", "ba", "gap", "rank", "active", "n_folds"]].mean().reset_index()
    rows["group"] = np.where(rows.model.str.startswith("scvi"), "control", "FM")
    overall = []
    for name, f in rows.groupby("group"):
        for regime, subset in [("all", f), *list(f.groupby("axis"))]:
            w = subset.pivot(index="key", columns="arm", values="worst")
            for arm, block in subset.groupby("arm"):
                gain = w[arm]-w.erm
                overall.append(dict(group=name, regime=regime, arm=arm, n=len(block),
                                    worst=block.worst.mean(), ba=block.ba.mean(), gap=block.gap.mean(),
                                    delta=gain.mean(), wins=(gain>1e-8).sum(), losses=(gain<-1e-8).sum(),
                                    active=block.active.sum(), folds=block.n_folds.sum()))
    return rows, pd.DataFrame(overall)


def summarize(out, part):
    extra = part == "span"
    transfer = part == "transfer"
    frame, checks = read(out, TRANSFER if transfer else MARROW, extra)
    tables = {"checks": checks}
    if transfer:
        tables["rows"], tables["summary"] = paper_summary(frame)
    else:
        cols = ["ba", "worst", "distortion", "all_distortion", "mae", "rank", "lost",
                "recall", "to_b", "soft", "hard", "hard_error", "soft_error"]
        tables["summary"] = frame.groupby(["key", "arm"])[cols].mean().reset_index()
        paired = frame[frame.key.isin(PAIRS)]
        tables["pairs"] = paired.groupby(["key", "arm", "pair"])[cols[:7]].mean().reset_index()
        tables["advantages"] = improvement(frame, SPAN if extra else MAIN)
    for name, table in tables.items():
        table.to_csv(out/f"{part}_{name}.csv", mode="x", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=["marrow", "span", "transfer"], required=True)
    args = p.parse_args()
    summarize(args.out, args.part)
