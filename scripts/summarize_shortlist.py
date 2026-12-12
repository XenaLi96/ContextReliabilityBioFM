"""Paired five-seed summaries. Fixed rules are never tuned from these tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_projection import sha
from shortlist import ARMS
import shortlist
import evaluate_shortlist

NAMES = ["key", "task", "model", "axis", "deployment"]
METRICS = ["worst", "avg", "mae", "gap"]


def rows_and_summary(seeds):
    g = seeds.groupby(NAMES + ["rule"])
    assert g.size().eq(5).all() and g.seed.nunique().eq(5).all()
    rows = g[METRICS].mean().mul(100).reset_index()
    main = rows.loc[rows.model != "ag2"]
    summaries = []
    subsets = [("all", main), ("paper", main[main.key.str.startswith("paper")]),
               ("extension", main[main.key.str.startswith("extra")]),
               *list(main.groupby("deployment")), *list(main.groupby("model"))]
    for scope, block in subsets:
        if block.empty:
            continue
        w = block.pivot(index="key", columns="rule", values="worst")
        for rule, frame in block.groupby("rule"):
            diff = w[rule]-w.lc
            summaries.append(dict(scope=scope, rule=rule, n=len(diff),
                                  **frame[METRICS].mean().to_dict(),
                                  delta=diff.mean(), vs_lc_study=(w[rule]-w.lc_study).mean(),
                                  wins=(diff>1e-9).sum(), losses=(diff < -1e-9).sum(),
                                  tied=(diff.abs()<=1e-9).sum(), low=diff.min(), high=diff.max()))
    return rows, pd.DataFrame(summaries)


def folds_report(detail, plans):
    records = []
    for name, block in detail.groupby("name"):
        plan = plans[name]
        first = block.iloc[0]
        n = 1 if first.deployment == "observed" else 5
        assert len(block) == n*len(ARMS)
        cols = NAMES + ["choice", "part", "n", "bins", "n_fit", "n_val", "candidates"]
        entry = first[cols].to_dict()
        actual = block.groupby("arm")[["ba", "mae"]].mean()*100
        for rule in ARMS:
            entry[rule] = actual.at[rule, "ba"]
            entry[rule+"_mae"] = actual.at[rule, "mae"]
        menu = plan["metrics"]
        frac = 3*first.n_fit*len(menu)/(20*first.n)
        entry.update(name=name, seconds=plan["seconds"], overhead=frac,
                     ba=entry[first.choice], mae=entry[first.choice+"_mae"],
                     delta=entry[first.choice]-entry["lc"], reason=plan["reason"])
        if menu:
            best = max(entry[k] for k in menu)
            pick = max(menu, key=lambda a: menu[a]["score"])
            entry.update(top=best, gap_to_top=best-entry["ba"],
                         top_hit=entry["ba"] >= best-1e-9,
                         lc_hit=entry["lc"] >= best-1e-9,
                         unguarded_hit=entry[pick] >= best-1e-9)
        records.append(entry)
    return pd.DataFrame(records)


def main(out):
    seeds, details, plans = [], [], {}
    for path in sorted((out/"checked").glob("*.json")):
        content = json.loads(path.read_text())
        assert content["evaluator"] == sha(evaluate_shortlist.__file__)
        assert content["selector"] == sha(shortlist.__file__)
        assert not plans.keys() & content["decisions"].keys()
        plans.update(content["decisions"])
        seeds.extend(content["seeds"])
        details.extend(content["details"])
    df, detail = pd.DataFrame(seeds), pd.DataFrame(details)
    assert df.key.nunique() == 46 and len(plans) == 240
    rows, summary = rows_and_summary(df)
    decisions = folds_report(detail, plans)
    assert len(decisions) == 240 and len(decisions[decisions.model == "ag2"]) == 8
    for key, table in [("seeds", df), ("detail", detail), ("rows", rows), ("summary", summary),
                       ("decisions", decisions)]:
        table.to_csv(out/f"{key}.csv", index=False, mode="x")
    print(summary[summary.scope == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
