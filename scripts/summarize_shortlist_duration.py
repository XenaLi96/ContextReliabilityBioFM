"""Exploratory duration diagnostic only. Do not change the primary policy."""
import argparse
import json
from pathlib import Path

import pandas as pd


def compare(out):
    files = sorted((out/"duration").glob("*.json"))
    if len(files) != 22:
        raise ValueError("Missing pilot-length comparisons")
    rows = []
    d = pd.read_csv(out/"detail.csv")
    for f in files:
        sub = d[d.name == f.stem]
        early = json.loads((out/"pilots"/f.name).read_text())
        late = json.loads(f.read_text())
        assert early["pilot_epochs"] == 3 and late["pilot_epochs"] == 20
        assert len(sub) == 25 and sub.choice.eq(early["choice"]).all()
        for seed, block in sub.groupby("seed"):
            acc = block.set_index("arm").ba.mul(100)
            rows.append(dict(key=sub.key.iloc[0], name=f.stem, seed=seed,
                             first=early["choice"], second=late["choice"], lc=acc.lc,
                             short=acc[early["choice"]], long=acc[late["choice"]]))
    tab = pd.DataFrame(rows)
    tab.to_csv(out/"duration_comparison.csv", mode="x", index=False)
    print(tab.groupby(["key", "seed"])[["lc", "short", "long"]].min().groupby("key").mean())
    print(tab.groupby(["name", "first", "second"])[["lc", "short", "long"]].mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    compare(p.parse_args().out)
