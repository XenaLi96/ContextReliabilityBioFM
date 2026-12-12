"""Predeclared risk, opportunity, and matched-budget controls."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from freeze_alignment_risk import arguments
from run_paper_projection import sha
from stress_alignment_risk import verify

POLICIES = ("lc", "align_all", "support", "regime", "history_x", "new_encoder_x",
            "risk_veto", "unseen_veto",
            "turnover_raw", "turnover_gate", "raw", "gate", "unseen_raw", "unseen_gate")


def outcomes(args, f, fresh):
    old = pd.read_csv(args.archive/"ablation_detail.csv")
    checks = f.join(old.set_index("key")[["source","experiment","admissible","base","align",
                                        "regime","history_x","new_encoder_x"]], rsuffix="_old")
    legacy = checks.experiment.ne("fresh")
    for name in ("source", "experiment", "admissible"):
        assert checks.loc[legacy,name].eq(checks.loc[legacy,name+"_old"]).all()
    assert len(old) == legacy.sum() and checks.index.is_unique
    if not fresh:
        return checks[legacy].copy()
    records = []
    for k in f.index[~legacy]:
        s = pd.read_csv(args.out/"pairs"/(k+".csv"))
        assert sorted(s.seed) == list(range(203100,203105)) and s.key.eq(k).all()
        assert s.source.eq(f.at[k,"source"]).all()
        assert s.code.eq(sha(Path(__file__).with_name("stress_alignment_risk.py"))).all()
        records.append(s)
    raw = pd.concat(records, ignore_index=True)
    scores = raw.groupby("key")[["base","align","base_min","align_min"]].mean()
    checks = checks.reindex(columns=list(checks.columns) + ["base_min","align_min"])
    checks.loc[scores.index, scores.columns] = scores
    tests = raw.join(f[["tissue","axis","split"]], on="key")
    g = tests.groupby(["tissue","axis","split"])
    assert g.test_hash.nunique().eq(1).all()
    assert checks[["base","align"]].notna().all().all()
    return checks

def summary(g, policy, threshold):
    # Rates count model x holdout decisions, not all cells or repeated seeds.
    on = g[policy].to_numpy(dtype=bool)
    d = (g["align"] - g.base).to_numpy()*100
    bad = d <= -threshold + 1e-9
    good = d >= threshold - 1e-9
    outside = np.where(on, d, 0)
    baseline = g.base.mean()*100
    unrestricted = ("lc", "align_all", "raw", "turnover_raw", "unseen_raw")
    eligible = (np.ones(len(g), dtype=bool) if policy in unrestricted
                else g.admissible.to_numpy(dtype=bool))
    assert not (on & ~eligible).any()
    # Exact expected counts/utility of a random sample of the same number
    # of permitted actions; never fitted to observed test scores.
    random = eligible * on.sum()/max(1,eligible.sum())
    harmed = np.maximum(-outside,0.)
    return dict(policy=policy, threshold=threshold, n=len(g), opens=int(on.sum()),
                harm=int(bad.sum()), blocked=int(sum(bad & ~on)), remaining=int(sum(bad & on)),
                useful=int(good.sum()), kept=int(sum(good & on)), missed=int(sum(good & ~on)),
                ba=baseline+outside.mean(), delta=outside.mean(),
                expected_delta=(random*d).mean(), expected_remaining=(random*bad).sum(),
                expected_kept=(random*good).sum(), downside=harmed.mean(), worst_loss=float(np.max(harmed)),
                left_tail=np.sort(outside)[:int(np.ceil(.1*len(g)))].mean(),
                forgone=np.maximum(np.where(on, 0., d),0.).mean(),
                pair_worst=(100*np.where(on, g.align_min, g.base_min).mean()
                            if "align_min" in g and g.align_min.notna().all() else np.nan))


def strata(frame):
    yield from frame.groupby("experiment")
    paper = frame[frame.experiment.eq("leave") & frame.index.str.startswith("paper_")]
    if len(paper):
        yield "paper_leave_subset", paper


def discrimination(frame):
    rows = []
    for exp, table in strata(frame):
        for scope, data in (("all", table), ("eligible",table[table.admissible])):
            if not len(data):
                continue
            y = (data["align"]-data.base).le(-.02+1e-12)
            for metric in ["shared_risk", "unseen_risk", "turnover"]:
                valid = data[metric].notna()
                yy, score = y[valid], data.loc[valid,metric]
                auc = roc_auc_score(yy,score) if yy.nunique() == 2 else np.nan
                flags = score > (.10 if metric=="turnover" else .15)
                rows.append(dict(experiment=exp,scope=scope,score=metric, n=len(yy),
                                 harm=yy.sum(),auc=auc, flags=flags.sum(), tp=(yy&flags).sum(),
                                 fp=(~yy&flags).sum(), false_negative=(yy & ~flags).sum()))
    return pd.DataFrame(rows)

def score(args, fresh=False):
    f = verify(args.out)
    frame = outcomes(args, f, fresh)
    frame["lc"] = False
    frame["align_all"] = True
    frame["support"] = frame.admissible
    # Diagnostic ablation: withhold only on a risk warning or missing score,
    # without the other safeguards. Distinguish prediction from abstention.
    frame["risk_veto"] = frame.admissible & frame.shared_risk.le(.15)
    frame["unseen_veto"] = frame.admissible & frame.unseen_risk.le(.15)
    new = frame.experiment.eq("fresh")
    frame.loc[new,"regime"] = frame.loc[new,"axis"].eq("dataset_id") & frame.loc[new, "admissible"]
    frame["turnover_raw"] = frame.turnover.le(.10)
    frame["raw"] = frame.shared_enabled
    frame["unseen_raw"] = frame.unseen_enabled
    for k in ("turnover_", "", "unseen_"):
        frame[k+"gate"] = frame[k+"raw"] & frame.admissible
    result = []
    for exp, g in strata(frame):
        for threshold in (1, 2, 5):
            for policy in POLICIES:
                if g[policy].notna().all():
                    result.append(dict(experiment=exp, **summary(g,policy,threshold)))
    table = pd.DataFrame(result)
    col = ["experiment","policy","n","opens","blocked","harm","kept","useful","ba","delta"]
    print(table.loc[(table.threshold==2) & table.experiment.isin(["leave","fresh"]),col]
          .round(3).to_string(index=False))
    prefix = "" if fresh else "archive_"
    frame["effect_pp"] = 100*(frame["align"]-frame.base)
    for name, value in [("metrics",table), ("discrimination",discrimination(frame)),
                        ("detail",frame.reset_index())]:
        value.to_csv(args.out/(prefix+name+".csv"), index=False)
    b = pd.read_csv(args.archive/"by_seed.csv")
    b = b.loc[b.experiment=="leave",["key","seed","base","align"]].merge(
        frame[["model","tissue","axis",*POLICIES]].reset_index(), on="key", validate="m:1")
    assert b.groupby("key").size().eq(5).all() and len(b) == 192*5
    for k in POLICIES:
        b[k] = np.where(b[k],b["align"],b.base)
    row = ["tissue","axis","model"]
    scores = b.groupby(row+["seed"])[list(POLICIES)].min()
    scores.groupby(level=row).mean().to_csv(args.out/(prefix+"worst.csv"))
    original = b[b.key.str.startswith("paper_")]
    original.groupby(row+["seed"])[list(POLICIES)].min().groupby(level=row).mean().to_csv(
        args.out/(prefix+"paper_worst.csv"))
    b.groupby("seed")[list(POLICIES)].mean().to_csv(args.out/(prefix+"seeds.csv"))


if __name__ == "__main__":
    import sys
    include = "--with-fresh" in sys.argv
    if include:
        sys.argv.remove("--with-fresh")
    score(arguments(),include)
