"""Post hoc three-head sensitivity and seed checks on cached paired predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from auto_sca import LC, SCA, ERM
from calibrated_geometry import ThreeWayGeometry
from evaluate_embedding_router import SCENE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ["out", "history"]:
        p.add_argument("--"+flag, type=Path, required=True)
    args = p.parse_args()
    allowed = json.loads((args.out/"manifest.json").read_text())["allowed"]
    f = pd.read_csv(args.out/"paired.csv")
    old = pd.read_csv(args.history/"holdouts.csv")
    erm = old[(old.strategy == "ERM") & (old.policy == "off")].groupby("key").ba.mean()
    d = f[f.experiment.eq("leave")].copy()
    d["erm"] = d.key.map(erm)
    assert d.erm.notna().all() and not d.duplicated(SCENE+["model"]).any()
    order = [LC, SCA, ERM]
    d = d.sort_values(SCENE+["model"]).reset_index(drop=True)
    values = d[["base","align","erm"]].values
    assert all(d.groupby(SCENE).size() == 2)
    for strict in (True, False):
        name = "held_model" if strict else "common"
        for (t, model), test in d.groupby(["tissue","model"]):
            hist = d[d.tissue.isin(allowed[t])]
            if strict:
                hist = hist[hist.model != model]
            fit = ThreeWayGeometry(hist)
            for i in test.index:
                eligible = bool(d.loc[i, "admissible"])
                for tag, j, permit in [("own",i,eligible), ("swap",i^1,eligible), ("raw",i,True)]:
                    result, gains = fit.action(d.loc[j], permit)
                    d.loc[i,name+"_"+tag] = result
                    d.loc[i,name+"_"+tag+"_ba"] = values[i, order.index(result)]
        for tag in ("own","swap","raw"):
            print(name, tag, d[name+"_"+tag].value_counts().to_dict(),
                  round(d[name+"_"+tag+"_ba"].mean()*100,4))
    print("fixed",values.mean(0)*100, "single hindsight",values.reshape(-1,2,3).mean(1).max(1).mean()*100,
          "separate hindsight",values.max(1).mean()*100)
    b = pd.read_csv(args.out/"by_seed.csv")
    b = b[b.experiment.eq("leave")].copy()
    b["positive"] = b["align"].gt(b.base)
    d["positive_seeds"] = d.key.map(b.groupby("key").positive.sum())
    gains = (d["align"] - d.base)*100
    d["delta_pp"] = gains
    z = d.groupby(SCENE).delta_pp
    clear = (z.transform("min") <= -1.) & (z.transform("max") >= 1.)
    d[clear].to_csv(args.out/"clear_pairs.csv", index=False)
    d.to_csv(args.out/"three_heads.csv", index=False)
    print("Worst three-way:")
    b = b.merge(d[["key","common_own","held_model_own"]], on="key",validate="m:1")
    raw = old[old.strategy.eq("ERM") & old.policy.eq("off")][["key","seed","ba"]]
    b = b.merge(raw,on=["key","seed"],validate="1:1")
    for tag in ["common","held_model"]:
        b[tag] = np.select([b[tag+"_own"].eq(ERM), b[tag+"_own"].eq(SCA)], [b.ba,b["align"]], b.base)
    print(b.groupby(["model","tissue","axis","seed"])[["base","align","ba","common","held_model"]].min().mean()*100)


if __name__ == "__main__":
    main()
