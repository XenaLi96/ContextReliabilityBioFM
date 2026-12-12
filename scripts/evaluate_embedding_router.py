"""Pair explicitly matched encoders and score fixed rules and swapped decisions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from analyze_paper_projection import NAMES, ba
from embedding_router import X_KEYS, ANNOTATED_KEYS
from fit_projection_gate import ag_data
from matched_embedding_controls import args_parser, matched
from run_paper_projection import SEEDS, sha, LC, SCA

SCENE = ["experiment", "tissue", "axis", "deployment", "split", "seed0"]
PAIR = SCENE + ["model"]
RULES = ["lc", "sca", "regime", "x_only", "embedding", "retrieval",
         "history_x", "history_label", "new_encoder_x", "new_encoder_label"]


def outcomes(args, p):
    # Controls are retrospective potential outcomes, NOT features.
    old = pd.read_csv(args.history/"holdouts.csv")
    past = old[(old.policy=="off") & old.strategy.isin([NAMES[LC], NAMES[SCA]])]
    tmp = past.pivot(index=["model","key","seed"], columns="strategy", values="ba").reset_index()
    legacy = p[p.experiment.isin(["leave","cv"])].merge(tmp, on=["key","model"], validate="1:m")
    parts = [legacy]
    for (model, tissue), g in p[p.experiment == "block"].groupby(["model","tissue"]):
        raw = pd.read_csv(args.history/"blocks"/f"{model}_{tissue}.csv")
        raw = raw[raw.method.isin([NAMES[LC], NAMES[SCA]])]
        s = raw.groupby(["fold","method","seed"]).ba.mean().unstack("method").reset_index()
        parts.append(g.merge(s.rename(columns={"fold":"split"}), on="split", validate="1:m"))
    m, _ = ag_data(args.ag)
    classes = pd.Index(sorted(m.label.unique()))
    extra = []
    for f in p[p.experiment=="matched"].to_dict("records"):
        i, model = f["split"], f["model"]
        axis, tr, te = matched(args, m, i)
        y = classes.get_indexer(m.label.iloc[te])
        ag = model == "ag2"
        path = (args.history/"controls"/f"ag_{i:02d}.npz" if ag else
                args.out/"matched"/f"{model}_{i}.npz")
        with np.load(path) as a:
            np.testing.assert_array_equal(a["classes"], classes)
            np.testing.assert_array_equal(a[f"test_{i}" if ag else "test"], te)
            if ag:
                assert json.loads(a["info"].item())["records"][0]["train"] == f["source"]
            else:
                assert a["runner"].item() == sha(Path(__file__).with_name("matched_embedding_controls.py"))
                np.testing.assert_array_equal(a["train"], tr)
                assert a["source"].item() == f["source"]
            for seed in SEEDS:
                scores = {NAMES[h]: ba(y, a[(f"{i}_0_" if ag else "")+f"{h}_{seed}"]) for h in (LC,SCA)}
                extra.append(dict(**f, seed=seed, **scores))
    parts.append(pd.DataFrame(extra))
    out = pd.concat(parts, ignore_index=True).rename(columns={NAMES[LC]:"base", NAMES[SCA]:"align"})
    assert not out.duplicated(PAIR+["seed"]).any()
    assert out[["base","align"]].notna().all().all()
    assert set(out.key) == set(p.key)
    counts = out.groupby(PAIR).size()
    assert (counts == np.where(counts.index.get_level_values(0)=="cv", 1, 5)).all()
    return out

def calibration(hist, test, keys):
    if len(hist) < 2 or hist.tissue.nunique() < 2:
        return np.zeros(len(test))
    w = 1/hist.groupby("tissue").tissue.transform("size").to_numpy(dtype=float)
    w /= w.sum()
    x = hist[list(keys)].to_numpy(dtype=float)
    mu = w@x
    sd = np.maximum(np.sqrt(w @ np.square(x - mu)), 1e-6)
    train = (x - mu)/sd
    query = (test[list(keys)].to_numpy(dtype=float)-mu)/sd
    y = (hist["align"]-hist.base).clip(-.1,.1)
    model = Ridge(alpha=1., solver="cholesky").fit(train, y, sample_weight=w)
    return model.predict(query)


def decide(f, allowed):
    f = f.copy()
    f["lc"], f["sca"] = False, True
    f["regime"] = f.deployment.eq("unseen_dataset") & f.admissible
    for k in ("x_only", "embedding", "retrieval"):
        assert f[k].isin([LC, SCA]).all()
        f[k] = f[k].eq(SCA)
    for (t, model), test in f.groupby(["tissue","model"]):
        pool = f[(f.experiment=="leave") & f.tissue.isin(allowed[t]) & f.admissible]
        assert t not in set(pool.tissue)
        for tag in ("history","new_encoder"):
            train = pool if tag == "history" else pool[pool.model != model]
            for name, keys in [("x", X_KEYS), ("label", X_KEYS+ANNOTATED_KEYS)]:
                pred = calibration(train, test, keys)
                k = tag+"_"+name
                f.loc[test.index,k+"_gain"] = pred
                f.loc[test.index,k] = (pred > .005) & test.admissible.to_numpy()
            f.loc[test.index,tag+"_n"] = len(train)
    assert not f[RULES].isna().any().any()
    return f


def evaluate(f):
    reports = []
    for exp, data in f.groupby("experiment"):
        n = 3 if exp=="matched" else 2
        assert data.groupby(SCENE).size().eq(n).all()
        assert data.groupby(SCENE).admissible.nunique().eq(1).all()
        delta = data["align"] - data.base
        grp = data.groupby(SCENE)
        common = np.maximum(grp["align"].mean(), grp.base.mean()).mean()
        best = (data.base + delta.clip(lower=0)).mean()
        g = delta.groupby([data[k] for k in SCENE])
        different = (g.min() < 0) & (g.max() > 0)
        clear = (g.min() <= -.01) & (g.max() >= .01)
        for name in RULES:
            on = data[name].astype(int)
            picked = data.base + delta*on
            k = grp[name].transform("sum").astype(int)
            swap = data.base + delta*(k-on)/(n-1)
            split = grp[name].nunique().gt(1)
            diff = (picked-swap).groupby([data[k] for k in SCENE]).mean()*100
            ok = (picked >= (data.base + delta.clip(lower=0))-1e-10)
            all_correct = ok.groupby([data[k] for k in SCENE]).all()
            reports.append(dict(experiment=exp, rule=name, n=len(clear), disagree=different.sum(),
                                clear=clear.sum(), clear_correct=(clear & all_correct).sum(),
                                shared_ceiling=100*common, oracle=100*best,
                                opens=int(on.sum()), splits=split.sum(), wins=(diff>1e-9).sum(),
                                losses=(diff < -1e-9).sum(), ba=100*picked.mean(),
                                vs_lc=100*(picked-data.base).mean(),
                                vs_swap=diff.mean(), vs_swap_when_split=diff[split].mean(),
                                regret=100*(best-picked.mean())))
    return pd.DataFrame(reports)

def main():
    args = args_parser().parse_args()
    info = json.loads((args.out/"manifest.json").read_text())
    for k, v in info["files"].items():
        path = args.out/k if k.endswith(".csv") else Path(__file__).with_name(k)
        assert sha(path) == v
    p = pd.read_csv(args.out/"profiles.csv")
    assert not p.duplicated(["model", "key"]).any()
    detail = outcomes(args, p)
    scores = detail.groupby(["model","key"])[["base","align"]].mean().reset_index()
    f = decide(p.merge(scores, on=["model", "key"], validate="1:1"), info["allowed"])
    report = evaluate(f)
    by_seed = detail[["model", "key", "seed", "base", "align"]].merge(
        f.drop(columns=["base","align"]), on=["model","key"], validate="m:1")
    for k in RULES:
        by_seed[k] = np.where(by_seed[k].astype(bool), by_seed["align"], by_seed.base)
    leave = by_seed[by_seed.experiment.eq("leave")]
    keys = ["tissue","axis","model"]
    worst = leave.groupby(keys+["seed"])[RULES].min().groupby(level=keys).mean()
    outputs = {"summary":report, "paired":f, "by_seed":by_seed, "worst":worst.reset_index()}
    for name, table in outputs.items():
        table.to_csv(args.out/(name+".csv"), index=False)
    print(report[["experiment","rule","n","clear","splits","vs_lc","vs_swap"]].round(3).to_string(index=False))
    print("Worst", (worst.mean()*100).round(3))


if __name__ == "__main__":
    main()
