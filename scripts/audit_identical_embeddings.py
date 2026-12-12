"""Check whether two deployment tasks actually receive the same training matrix."""
import hashlib
import numpy as np
import pandas as pd

from freeze_alignment_risk import arguments
from matched_embedding_controls import aligned
from profile_embedding_router import archive_splits
from run_projection_gate_extra import MODELS
from stress_sca_router import TISSUES


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def main():
    args = arguments()
    splits = archive_splits(args)
    rows = []
    for t in TISSUES:
        for model in MODELS:
            m, x = aligned(args, t, model)
            for (tissue, axis, regime, j, seed), (idx, pair) in splits.items():
                if t != tissue or regime == "observed":
                    continue
                k, _ = pair[model]
                g, i, _, _ = k.split("_")
                path = (args.paper/f"row_{i}/seed_{seed}.npz" if g=="paper" else
                        args.history/"controls"/f"extra_{i}.npz")
                with np.load(path) as f:
                    test = f[f"test_{j}"]
                rows.append(dict(key=k, train_hash=digest(x[idx]), train_ids=digest(idx),
                                 test_ids=digest(test), n_src=len(idx), n_eval=len(test)))
    d = pd.DataFrame(rows)
    scores = pd.read_csv(args.archive/"paired.csv")
    table = d.merge(scores[scores.experiment.eq("leave")], on="key", validate="1:1")
    assert len(table)==len(d)==192
    table["effect_pp"] = (table["align"]-table.base)*100
    dup = table[table.duplicated(["train_hash"], keep=False)].copy()
    assert dup.groupby("train_hash").train_ids.nunique().eq(1).all()
    agg = dup.groupby("train_hash").effect_pp.agg(["min","max"])
    print("Identical X pairs",len(agg),"opposite signs",sum((agg["min"]<0)&(agg["max"]>0)))
    print("Same evaluation indices",dup.groupby("train_hash").test_ids.nunique().eq(1).sum())
    print(dup[dup.train_hash.isin(agg[(agg["min"]<=-2)&(agg["max"]>=2)].index)]
          [["tissue","model","key","axis","n_src","n_eval","admissible","effect_pp"]].to_string(index=False))
    dup.sort_values("train_hash").to_csv(args.out/"identical_inputs.csv",index=False)


if __name__ == "__main__":
    main()
