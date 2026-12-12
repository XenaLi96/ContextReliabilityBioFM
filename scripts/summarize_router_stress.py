"""Summarize multi-study holdouts and retain explicit exclusions."""
import argparse
from pathlib import Path

import pandas as pd

from stress_sca_router import JOBS, SEEDS


def summarize(root):
    tables, excluded = [], []
    for t, m in JOBS:
        x = pd.read_csv(root / "blocks" / f"{m}_{t}.csv")
        if x.study.nunique() < 2:
            excluded.append(dict(tissue=t, model=m, scored_studies=x.study.nunique()))
            continue
        assert x.model.eq(m).all() and x.tissue.eq(t).all()
        assert not x.duplicated(["seed", "method", "study"]).any()
        assert x.groupby("study").fold.nunique().eq(1).all()
        assert x.groupby("fold").chosen.nunique().eq(1).all()
        assert x.groupby(["study", "seed"]).method.nunique().eq(3).all()
        assert x.groupby("study").seed.nunique().eq(len(SEEDS)).all()
        assert x.test_studies.ge(2).all() and x.train_studies.ge(2).all()
        use = x[x.method.eq(x.chosen)].assign(method="regime")
        assert len(use)*3 == len(x)
        tables.append(pd.concat([x, use], ignore_index=True))
    data = pd.concat(tables, ignore_index=True)
    keys = ["tissue", "model", "method"]
    by_seed = data.groupby(keys+["seed"]).ba.agg(worst="min", avg="mean", studies="size").reset_index()
    rows = by_seed.groupby(keys)[["worst", "avg", "studies"]].mean().reset_index()
    lc = rows[rows.method == "LC-Reweight"]
    rows = rows.merge(lc.drop(columns=["method", "studies"]), on=["tissue", "model"],
                      validate="m:1", suffixes=("", "_lc"))
    rows["delta_pp"] = (rows.worst-rows.worst_lc)*100
    rows["avg_delta_pp"] = (rows.avg-rows.avg_lc)*100
    pd.DataFrame(excluded).to_csv(root/"stress_excluded.csv", index=False)
    by_seed.to_csv(root/"stress_seeds.csv", index=False)
    rows.to_csv(root/"stress_rows.csv", index=False)
    counts = data.drop_duplicates(["tissue","model","fold"]).chosen.value_counts()
    print(counts)
    print("Rows:", len(rows)//4, "excluded:", excluded)
    print(rows.groupby("method")[["worst","avg","delta_pp","avg_delta_pp"]].mean().round(5))
    print(rows[rows.method == "regime"].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    summarize(parser.parse_args().out)
