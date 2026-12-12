"""Verify and summarize paired projection controls; never rank-select an arm."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_projection import SEEDS

PAIRS = ["paper05", "paper07", "ag_dataset_id_leave"]
RAW = ["erm", "crl_study", "crl_assay", "assay", "study", "random", "shuffle", "within"]
EXTRA = ["erm", "assay", "protected"]
METRICS = ["ba", "mae", "worst", "distortion", "all_distortion", "hard_error",
           "recall", "to_b", "hard", "soft", "soft_error", "rank", "lost",
           "moved", "overlap", "n_keep"]


def checked(out, extra=False):
    arms = EXTRA if extra else RAW
    folder = out / ("protected" if extra else "raw")
    parts = []
    for key in PAIRS+["nk", "bd"]:
        expected = pd.MultiIndex.from_product([range(6 if key in PAIRS else 1), arms])
        fields = ["ba", "mae", "lost", "rank", "n_dev", "n_sep"]
        if key in PAIRS:
            fields.extend(["truth", "pred", "worst", "all_distortion", "distortion", "hard_error"])
        if key == "nk":
            fields.extend(["truth", "recall", "to_b", "hard", "soft", "hard_error", "soft_error"])
        for seed in SEEDS:
            f = pd.read_csv(folder / f"{key}_{seed}.csv")
            index = pd.MultiIndex.from_frame(f[["pair", "arm"]])
            if (not f.key.eq(key).all() or not f.seed.eq(seed).all()
                    or not index.is_unique or set(index) != set(expected)
                    or not np.isfinite(f[fields]).all().all()):
                raise ValueError(f"Incomplete run {key} {seed}")
            if not f.groupby("pair").n_dev.nunique().eq(1).all():
                raise ValueError("Development count differs")
            if key in PAIRS:
                np.testing.assert_allclose(abs(f.truth-f.pred), f.distortion, atol=1e-9)
            if key == "nk":
                for field in ["soft", "hard"]:
                    np.testing.assert_allclose(abs(f.truth-f[field]), f[field+"_error"], atol=1e-9)
            if not extra:
                ranks = f.pivot(index="pair", columns="arm", values="rank")
                np.testing.assert_array_equal(ranks["random"], ranks.assay)
                for arm in ["crl_assay", "crl_study"]:
                    gated = f[f.arm.eq(arm)].set_index("pair")
                    if gated.reason.isna().any():
                        raise ValueError("Missing CRL decision")
                    veto = gated.index[gated.reason != "accepted"]
                    baseline = f[f.arm.eq("erm")].set_index("pair")
                    np.testing.assert_allclose(baseline.loc[veto, fields], gated.loc[veto, fields])
            parts.append(f)
    df = pd.concat(parts, ignore_index=True)
    if not df[df.key != "bd"].groupby(["key", "pair"]).truth.nunique().eq(1).all():
        raise ValueError("Changing annotation")
    return df


def compare(df):
    rows = []
    for key, group in df.groupby("key"):
        targets = ["ba", "mae"]
        if key in PAIRS:
            targets.extend(["worst", "distortion", "all_distortion"])
        if key == "nk":
            targets.extend(["recall", "hard_error", "soft_error"])
        for field in targets:
            wide = group.pivot(index=["pair", "seed"], columns="arm", values=field)
            for arm in ["assay", "protected"]:
                if arm not in wide:
                    continue
                diff = wide.rsub(wide[arm], axis=0)
                if field not in ["ba", "worst", "recall"]:
                    diff = -diff
                for other in wide:
                    if other == arm:
                        continue
                    v = diff[other]
                    by_pair = v.groupby(level="pair").mean()
                    by_seed = v.groupby(level="seed").mean()
                    rows.append(dict(key=key, metric=field, arm=arm, baseline=other,
                                     gain=v.mean(), improved_seeds=(by_seed>1e-8).sum(),
                                     improved_pairs=(by_pair>1e-8).sum() if key in PAIRS else None,
                                     min_gain=by_pair.min(), max_gain=by_pair.max()))
    return pd.DataFrame(rows)


def summarize(out, extra=False):
    df = checked(out, extra)
    metrics = [s for s in METRICS if s in df] + [s for s in df if s.startswith("recall_")]
    tag = "protected_" if extra else ""
    if not extra:
        df[df.arm.str.startswith("crl")].groupby(["key", "arm", "reason"]).size().to_csv(
            out/"decisions.csv", header=["n"], mode="x")
    frame = df[df.key.isin(PAIRS)]
    frame.groupby(["key", "arm", "pair"])[metrics].mean().dropna(axis=1, how="all").to_csv(
        out/f"{tag}by_pair.csv", mode="x")
    df.groupby(["key", "arm"])[metrics].mean().to_csv(out/f"{tag}summary.csv", mode="x")
    compare(df).to_csv(out/f"{tag}advantages.csv", index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--protected", action="store_true")
    args = p.parse_args()
    summarize(args.out, args.protected)
