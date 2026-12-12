"""Separate feature information from the identity of a calibration catalog."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from embedding_assay_stress import JOBS
from embedding_router import X_KEYS, ANNOTATED_KEYS
from evaluate_embedding_router import calibration, SCENE, decide, RULES
from matched_embedding_controls import args_parser
from run_paper_projection import sha


def centered_fit(history, test):
    """One historical fit across representations, with training scene means removed."""
    if history.tissue.nunique() < 2:
        return np.zeros(len(test)), np.zeros(len(test))
    h = history.copy()
    h["gain"] = (h["align"]-h.base).clip(-.10,.10)
    cols = list(X_KEYS) + ["gain"]
    residual = h[cols] - h.groupby(SCENE)[cols].transform("mean")
    w = 1. / h.groupby("tissue").tissue.transform("size").to_numpy()
    w /= w.sum()
    sd = np.maximum(np.sqrt(w @ np.square(residual[list(X_KEYS)].values)), 1e-6)
    features = residual[list(X_KEYS)].values/sd
    model = Ridge(alpha=1., fit_intercept=False, solver="cholesky")
    model.fit(features, residual.gain, sample_weight=w)
    raw = test[list(X_KEYS)].values
    origin = w@h[list(X_KEYS)].values
    centers = test.groupby(SCENE)[list(X_KEYS)].transform("mean").values
    return model.predict((raw-origin)/sd), model.predict((raw-centers)/sd)


def fixed_history_ablation(f, allowed):
    """The same calibration function receives either own X or a peer's X."""
    outputs = []
    for (exp, t), test in f.groupby(["experiment","tissue"]):
        hist = f[(f.experiment=="leave") & f.tissue.isin(allowed[t]) & f.admissible]
        test = test.copy()
        test["single_gain"], test["peer_gain"] = centered_fit(hist, test)
        for name in ["single", "peer"]:
            test[name] = (test[name+"_gain"] > .005) & test.admissible
        for model, target in test.groupby("model"):
            other = hist[hist.model.ne(model)]
            for kind, features in [("x",X_KEYS),("label",X_KEYS+ANNOTATED_KEYS)]:
                predictions = calibration(other, test, features)
                alt = test[SCENE].copy()
                alt["prob"] = ((predictions > .005) & test.admissible).astype(float)
                for ix in target.index:
                    k = "new_encoder_"+kind
                    assert alt.loc[ix, "prob"] == int(f.at[ix, k])
                swap = (alt.drop(index=target.index).groupby(SCENE).prob.mean())
                fallback = calibration(other, test.assign(**{c:other[c].mean() for c in features}),
                                       features) if len(other) else np.zeros(len(test))
                test.loc[target.index,"blank_"+kind] = (
                    (pd.Series(fallback, index=test.index).loc[target.index] > .005) & target.admissible)
                test.loc[target.index,"swap_"+kind] = swap.reindex(
                    pd.MultiIndex.from_frame(target[SCENE])).to_numpy()
        outputs.append(test)
    return pd.concat(outputs).sort_index()


def report(f):
    out = []
    for exp, data in f.groupby("experiment"):
        delta = data["align"]-data.base
        for name in [*RULES, "single", "peer", "blank_x", "blank_label"]:
            on = data[name].astype(float)
            picked = data.base + delta*on
            keys = [data[k] for k in SCENE]
            counts = on.groupby(keys).transform("size")
            swapped = (on.groupby(keys).transform("sum") - on)/(counts-1)
            varied = on.groupby(keys).nunique() > 1
            changes = (delta*(on-swapped)).groupby(keys).mean()*100
            g = delta.groupby(keys)
            clear = (g.min() <= -.01) & (g.max() >= .01)
            same = (picked >= data.base + delta.clip(lower=0)-1e-10).groupby(keys).all()
            real = on
            if name.startswith("new_encoder_"):
                real = data[name.replace("new_encoder_", "swap_")]
            out.append(dict(experiment=exp, rule=name, n=len(varied), models=len(on),
                            opens=int(on.sum()), splits=int(varied.sum()), clear=clear.sum(),
                            both=(same & clear).sum(), wins=(changes>1e-9).sum(),
                            losses=(changes < -1e-9).sum(), ba=100*picked.mean(),
                            vs_lc=100*(picked-data.base).mean(), vs_swap=changes.mean(),
                            vs_swap_input=100*((on-real)*delta).mean()
                            if name.startswith("new_encoder_") else changes.mean()))
    return pd.DataFrame(out)

def additional(args):
    folder = args.out/"new"
    rows = []
    for tissue, model in JOBS:
        frame = pd.read_csv(folder/f"score_{tissue}_{model}.csv")
        if not frame.empty:
            assert frame.runner.eq(sha(Path(__file__).with_name("embedding_assay_stress.py"))).all()
            rows.append(frame)
    scores = pd.concat(rows, ignore_index=True)
    assert scores.groupby("key").seed.nunique().eq(5).all() and not scores.duplicated(["key","seed"]).any()
    mean = scores.groupby("key")[["base", "align"]].mean().reset_index()
    checks = scores.groupby("key").split_hash.first().reset_index()
    decisions = pd.concat([pd.read_csv(folder/f"train_{k}.csv") for k in mean.key], ignore_index=True)
    p = decisions.merge(mean, on="key", validate="1:1").merge(checks, on="key", validate="1:1")
    assert p.groupby(SCENE).split_hash.nunique().eq(1).all()
    assert p.groupby(SCENE).admissible.nunique().eq(1).all()
    for k, t in p.groupby(SCENE):
        assert len(t) == (3 if k[1] == "bone_marrow" else 2)
    return p


def main():
    p = args_parser()
    p.add_argument("--legacy-only", action="store_true")
    args = p.parse_args()
    info = json.loads((args.out/"manifest.json").read_text())
    legacy = pd.read_csv(args.out/"paired.csv")
    fields = pd.read_csv(args.out/"profiles.csv")
    rows = fields.merge(legacy[["key","model","base","align"]], on=["key","model"],validate="1:1")
    if not args.legacy_only:
        rows = pd.concat([rows,additional(args)],ignore_index=True)
    f = decide(rows, info["allowed"])
    result = fixed_history_ablation(f, info["allowed"])
    table = report(result)
    print(table[table.experiment.isin(["leave", "new_assay"])].round(4).to_string(index=False))
    if not args.legacy_only:
        table.to_csv(args.out/"ablation.csv", index=False)
        result.to_csv(args.out/"ablation_detail.csv", index=False)


if __name__ == "__main__":
    main()
