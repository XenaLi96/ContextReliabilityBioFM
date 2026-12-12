"""Score fixed choices. This file is not part of routing."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from auto_sca import METHODS, LC
from analyze_paper_projection import ba, context_groups, scores, NAMES
from complete_router_controls import arguments, data, splits
from evaluate_projection_gate import outcomes
from fit_projection_gate import fingerprint
from freeze_sca_decisions import POLICIES
from regime_sca import by_regime
from run_alphagenome2_paper_recipe import support_table
from run_paper_projection import SEEDS, get_meta, tasks, sha

STRATEGIES = (*METHODS, "direct", "transfer", "regime")


def controls(args, group, i, m, x, classes, seed, choices):
    with np.load(args.out/"controls"/f"{group}_{i:02d}.npz") as f:
        info = json.loads(f["info"].item())
        assert info["runner"] == sha(Path(__file__).with_name("complete_router_controls.py"))
        np.testing.assert_array_equal(f["classes"], classes)
        checks = {r["j"]: r for r in info["records"]}
        for j, task, train, test in splits(args, group, i, m):
            meta = checks[j]
            item = choices[group, i if group == "extra" else 0, j, SEEDS[0]]
            assert item["source_hash"] == meta["train"] == fingerprint(x[train], m.iloc[train], task["axis"])
            assert not set(m.donor_id.iloc[train]) & set(m.donor_id.iloc[test])
            np.testing.assert_array_equal(f[f"test_{j}"], test)
            assert item["rank"] == meta["rank"]
            pair = {}
            for method in METHODS:
                raw = f[f"{j}_0_{method}_{seed}"]
                proj = f[f"{j}_1_{method}_{seed}"] if item["study_only"] else raw
                pair[method] = (raw, proj)
            yield test, item, pair


def load(args):
    manifest = json.loads((args.out/"routing_hashes.json").read_text())
    for k, digest in manifest.items():
        path = Path(__file__).with_name(k) if k.endswith(".py") else args.out/k
        assert sha(path) == digest
    d = pd.read_csv(args.out/"decisions.csv")
    # The additional heuristic is post hoc. Never overwrite the primary file.
    d["regime"] = [by_regime(f, f["deployment"]) for f in d.to_dict("records")]
    old = pd.read_csv(args.gate/"decisions.csv").set_index("key")
    choices = {}
    for rec in d[d.policy.eq("off")].to_dict("records"):
        k = rec["key"]
        assert rec["source_hash"] == old.at[k, "source_hash"]
        rec.update(rank=old.at[k, "rank"], off=False, study_only=old.at[k, "study_only"])
        choices[rec["group"], rec["row"], rec["split"], rec["seed"]] = rec
    return choices, d.set_index(["key", "policy"]).to_dict("index")

def measure(args, rows, choices, d, group, i):
    if group == "paper":
        m, _ = get_meta(args.data, rows.iloc[i], args.fm)
        corp = "paper"
    else:
        m, x = data(args, group, i)
        corp = "ag" if group == "ag" else "new_axis" if i >= 20 else "new_tissue"
    classes = pd.Index(sorted(m.label.unique()))
    ident = (group, i if group != "ag" else 0, i if group == "ag" else 0, SEEDS[0])
    desc = choices[ident]
    axis = desc["axis"]
    totals, detail = [], []
    for seed in SEEDS:
        if group == "paper":
            parts = list(outcomes(args, group, i, seed, m, classes, choices,
                                  desc["deployment"] == "observed", axis))
        else:
            parts = list(controls(args, group, i, m, x, classes, seed, choices))
        idx = np.concatenate([t for t, _, _ in parts])
        assert len(set(idx)) == len(idx)
        frame = m.iloc[idx].reset_index(drop=True)
        y = classes.get_indexer(frame.label)
        if group == "ag":
            tab = support_table(frame, axis)
            mask = frame.label.isin(tab.loc[tab.supported_cell, "label"]).to_numpy()
            assert frame.label[mask].nunique() >= 2
        else:
            bins = context_groups(frame, axis)
            folds = np.split(np.arange(len(y)), np.cumsum([len(t) for t, _, _ in parts])[:-1])
        for policy in POLICIES:
            for strategy in STRATEGIES:
                common = dict(cohort=corp, row=i, model=desc["model"], tissue=desc["tissue"],
                              axis=axis, deployment=desc["deployment"], policy=policy,
                              seed=seed, strategy=NAMES.get(strategy, strategy))
                predicted = []
                for test, item, pair in parts:
                    f = d[item["key"], policy]
                    method = strategy if strategy in METHODS else f[strategy]
                    assert f["projected"] == item[policy]
                    a = pair[method][int(item[policy])]
                    assert len(a) == len(test) and a.min() >= 0 and a.max() < len(classes)
                    predicted.append(a)
                    detail.append(dict(**common, key=item["key"], head=NAMES[method],
                                       ba=ba(classes.get_indexer(m.label.iloc[test]), a)))
                p = np.concatenate(predicted)
                if group == "ag":
                    totals.append(dict(**common, supported_ba=ba(y[mask], p[mask]), avg=ba(y, p)))
                else:
                    metrics, _ = scores(y, p, bins, folds)
                    totals.append(dict(**common, **metrics))
    return totals, detail

def summarize(df):
    keys = ["cohort", "row", "tissue", "model", "axis", "deployment", "policy"]
    runs = df.groupby(keys+["strategy"])
    assert runs.size().eq(5).all()
    tab = runs.mean(numeric_only=True).reset_index().drop(columns="seed")
    tab["endpoint"] = tab.worst.fillna(tab.supported_ba)
    assert tab.endpoint.notna().all()
    lc = tab[tab.strategy.eq("LC-Reweight")][keys + ["endpoint", "avg"]]
    tab = tab.merge(lc, on=keys, suffixes=("", "_lc"), validate="m:1")
    tab["delta_pp"] = 100*(tab.endpoint-tab.endpoint_lc)
    tab["avg_delta_pp"] = 100*(tab.avg-tab.avg_lc)
    out = []
    for (cohort, policy, strategy), t in tab.groupby(["cohort", "policy", "strategy"]):
        v = t.delta_pp
        out.append(dict(cohort=cohort, policy=policy, strategy=strategy, rows=len(t),
                        endpoint_pct=100*t.endpoint.mean(), avg_pct=100*t.avg.mean(),
                        min_pct=100*t.endpoint.min(), delta_pp=v.mean(),
                        avg_delta_pp=t.avg_delta_pp.mean(), wins=int((v>1e-9).sum()),
                        losses=int((v < -1e-9).sum()), ties=int((v.abs()<=1e-9).sum())))
    return tab, pd.DataFrame(out)


def main():
    p = arguments()
    p.add_argument("--paper", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--paper-only", action="store_true")
    args = p.parse_args()
    choices, d = load(args)
    rows = tasks(args.data)
    records, folds = [], []
    for group, count in [("paper", 23), ("extra", 26), ("ag", 8)]:
        if args.paper_only and group != "paper":
            break
        for i in range(count):
            result, detail = measure(args, rows, choices, d, group, i)
            records.extend(result)
            folds.extend(detail)
    df, parts = pd.DataFrame(records), pd.DataFrame(folds)
    if args.paper_only:
        df["supported_ba"] = np.nan
    tab, summary = summarize(df)
    ref = pd.read_csv(args.gate/"rows.csv")
    fixed = tab[(tab.cohort == "paper") & tab.strategy.isin(NAMES.values())]
    check = fixed.merge(ref[ref.cohort == "paper"].rename(columns={"method":"strategy"}),
                        on=["row", "policy", "strategy"], validate="1:1")
    assert len(check) == 23 * 2 * 3
    for col in ["worst", "avg", "gap"]:
        np.testing.assert_allclose(check[col+"_x"], check[col+"_y"], atol=1e-9)
    prefix = "paper_" if args.paper_only else ""
    for name, value in [("seeds", df), ("holdouts", parts), ("rows", tab), ("summary", summary)]:
        value.to_csv(args.out/(prefix+name+".csv"), index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
