"""Aggregate the matched CRL comparison without selecting methods on test data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_projection import SEEDS, LC, SCA, DRO

MODELS = ("paper05", "paper07", "ag_dataset_id_leave")
ARMS = ("erm", LC, SCA, DRO, "temperature", "direct", "direct_raw", "candidate", "crl")
METRICS = ["distortion", "all_distortion", "mae", "ba", "worst"]


def checked_matched(out):
    rows = []
    idx = ["pair", "arm", "estimator"]
    expected = pd.MultiIndex.from_product([range(6), ARMS, ["soft", "hard"]], names=idx)
    for key in MODELS:
        for seed in SEEDS:
            frame = pd.read_csv(out/"matched"/f"{key}_{seed}.csv")
            keys = pd.MultiIndex.from_frame(frame[idx])
            if (not keys.is_unique or set(keys) != set(expected)
                    or not frame.key.eq(key).all() or not frame.seed.eq(seed).all()):
                raise ValueError(f"Incomplete or mismatched run: {key}, {seed}")
            if not np.isfinite(frame[METRICS]).all().all():
                raise ValueError("Nonfinite metric")
            np.testing.assert_allclose(frame.distortion, abs(frame.truth-frame.pred), atol=1e-10)
            rows.append(frame)
    df = pd.concat(rows, ignore_index=True)
    if not df.groupby(["key", "pair"]).truth.nunique().eq(1).all():
        raise ValueError("Reference changed between arms")
    for arm, raw, field in [("crl", "candidate", "reason"), ("direct", "direct_raw", "direct_reason")]:
        wide = df.pivot(index=["key", "seed", "pair", "estimator", field],
                        columns="arm", values="pred")
        passed = wide.index.get_level_values(field) == "accepted"
        np.testing.assert_allclose(wide[arm], np.where(passed, wide[raw], wide.erm), atol=1e-6)
    if (out/"projected").exists():
        extra = pd.concat([pd.read_csv(out/"projected"/f"{key}_{seed}.csv")
                           for key in MODELS for seed in SEEDS], ignore_index=True)
        keys = ["key", "seed", "pair", "estimator"]
        ref = df[df.arm == "erm"].set_index(keys)
        if set(extra.arm) != {"projection", "projection_lc"}:
            raise ValueError("Unexpected projection arms")
        for _, sub in extra.groupby("arm"):
            aligned = sub.set_index(keys)
            if (not aligned.index.is_unique or set(aligned.index) != set(ref.index)
                    or not np.isfinite(sub[METRICS]).all().all()):
                raise ValueError("Incomplete projected runs")
            np.testing.assert_allclose(aligned.loc[ref.index, ["truth", "n_dev"]],
                                       ref[["truth", "n_dev"]], atol=1e-9)
        df = pd.concat([df, extra], ignore_index=True)
    return df


def paired(df):
    """Difference after averaging seeds, then dropping each of the four studies."""
    from itertools import combinations
    roster = list(combinations(range(4), 2))
    result = []
    for (key, estimator), frame in df.groupby(["key", "estimator"]):
        wide = frame.pivot(index=["seed", "pair"], columns="arm", values="distortion")
        for baseline in wide.columns:
            gain = wide[baseline]-wide.crl
            scores = gain.groupby(level="pair").mean()
            drops = [scores[[i for i, p in enumerate(roster) if site not in p]].mean()
                     for site in range(4)]
            result.append(dict(key=key, estimator=estimator, baseline=baseline,
                               advantage=scores.mean(), better_pairs=(scores > 0).sum(),
                               better_seeds=(gain.groupby(level="seed").mean() > 0).sum(),
                               min_drop=min(drops), max_drop=max(drops)))
    return pd.DataFrame(result)


def pathology(out):
    files = [out/"sites"/f"site_{m}.csv" for m in ["conch", "hoptimus0", "uni", "virchow2"]]
    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = ["gene", "model", "pair"]
    if (frame.duplicated(keys + ["seed"]).any() or set(frame.seed) != set(SEEDS)
            or not frame.groupby(keys).size().eq(len(SEEDS)).all()):
        raise ValueError("Repeated or incomplete pairs")
    if frame.full_cross.any() or frame.dev_cross.any() or not frame.reason.eq("no_supported_pair").all():
        raise ValueError("This fallback analysis assumes no source pair")
    means = frame.groupby(keys)[["actual", "estimate"]].mean()
    means["reversal"] = means.actual*means.estimate < 0
    means["tie"] = means.actual == 0
    means["absolute_error"] = abs(means.actual-means.estimate)
    means["min5"] = means.actual.abs() >= 5
    means["min10"] = means.actual.abs() >= 10
    means.to_csv(out/"pathology_pairs.csv")
    result = []
    for name in ["idh", "kras", "tp53"]:
        f = means.loc[name]
        for minimum in [0, 5, 10]:
            part = f[f.actual.abs() >= minimum]
            result.append(dict(gene=name, min_pp=minimum, n=len(part), ties=part.tie.sum(),
                               reversals=part.reversal.sum(), median_error=part.absolute_error.median()))
    pd.DataFrame(result).to_csv(out/"pathology_summary.csv", index=False)


def nk_stress(out):
    df = pd.concat([pd.read_csv(out/"nk"/f"nk_{seed}.csv") for seed in SEEDS])
    methods = set(ARMS) | {"projection", "projection_lc"}
    if (df.duplicated(["seed", "arm"]).any() or set(df.arm) != methods
            or set(df.seed) != set(SEEDS) or len(df) != len(methods)*len(SEEDS)):
        raise ValueError("Missing or repeated stress arms")
    np.testing.assert_allclose(df.hard_error, abs(df.hard-df.ref), atol=1e-10)
    np.testing.assert_allclose(df.soft_error, abs(df.soft-df.ref), atol=1e-10)
    df["direction_match"] = (df.hard*df.ref > 0).astype(int)
    table = df.groupby("arm")[["recall", "to_b", "study_ba", "ref", "hard", "hard_error",
                               "soft", "soft_error"]].mean()
    table["hard_matches"] = df.groupby("arm").direction_match.sum()
    table.to_csv(out/"nk_summary.csv")


def summarize(out, pilot=None):
    df = checked_matched(out)
    if pilot:
        for key, i in zip(MODELS[:2], [5, 7]):
            old = pd.concat([pd.read_csv(pilot/"pairs"/f"pairs_{i}_{seed}.csv") for seed in SEEDS])
            keys = ["pair", "arm", "seed", "estimator"]
            both = old.merge(df[df.key == key], on=keys, validate="one_to_one")
            if len(both) != len(old):
                raise ValueError("Missing pilot rows")
            for field in ["truth", "pred", "distortion", "ba"]:
                diff = abs(both[field+"_x"]-both[field+"_y"])
                print(key, field, "maximum pilot deviation (pp)", diff.max())
    df.groupby(["key", "estimator", "arm"])[METRICS].mean().to_csv(out/"summary.csv")
    df.groupby(["key", "estimator", "arm", "pair"])[
        METRICS + ["truth", "pred"]].mean().to_csv(out/"by_pair.csv")
    paired(df).to_csv(out/"advantages.csv", index=False)
    df.query("arm=='crl' and estimator=='soft'").groupby(
        ["key", "reason", "direct_reason"]).size().rename("count").to_csv(out/"decisions.csv")
    if (out/"sites").exists():
        pathology(out)
    if (out/"nk").exists():
        nk_stress(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    summarize(args.out, args.pilot)
