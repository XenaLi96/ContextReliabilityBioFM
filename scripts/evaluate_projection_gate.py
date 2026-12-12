"""Replay precomputed, strictly donor-disjoint outcomes after freezing decisions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_paper_projection import (
    Composition, NAMES, NK, ba, context_groups, disease_weights, load_abundance, scores,
    supported_groups,
)
from fit_projection_gate import arguments, cases, fingerprint, key, load_source
from run_paper_projection import CV, LC, LO, METHODS, SEEDS, tasks, sha
from run_projection_gate_extra import EXTRA, FRESH

POLICIES = ["off", "on", "study_only", "validation", "geometric", "challenge"]


def load_decisions(args, group, i, j, seed, regime, digest):
    stem = key(group, i, j, seed)
    info = {}
    for which in ("validation", "challenge"):
        if which == "challenge" and regime != "unseen_dataset":
            continue
        d = json.loads((args.output / which / (stem+".json")).read_text())
        assert d["source"] == digest and d["regime"] == regime
        for filename, h in d["code"].items():
            assert sha(Path(__file__).with_name(filename)) == h
        info[which] = d["diagnostics"]
    direct = info["validation"]
    stress = info.get("challenge", {"enable": False, "reason": "not_study"})
    rank = direct["rank"]
    if "challenge" in info:
        assert stress["rank"] == rank
    return dict(key=stem, off=False, on=rank > 0, study_only=rank > 0 and regime == "unseen_dataset",
                validation=direct["enable"], geometric=direct["geometric"], challenge=stress["enable"],
                rank=rank, validation_reason=direct["reason"], challenge_reason=stress["reason"],
                validation_gain=direct.get("tail_gain"), challenge_gain=stress.get("tail_gain"),
                distance_removed=direct.get("distance_removed"), source_hash=digest)


def inventory(args, rows):
    decisions = {}
    last = None
    for group, i, j, seed, axis, regime, idx in cases(args):
        if (group, i) != last:
            m, x = load_source(args, group, i, rows)
            last = group, i
        source = m.iloc[idx]
        if source.label.nunique() < 2:
            continue
        digest = fingerprint(x[idx], source, axis)
        gate = load_decisions(args, group, i, j, seed, regime, digest)
        gate.update(group=group, row=i, split=j, seed=seed, axis=axis, deployment=regime)
        decisions[group, i, j, seed] = gate
    tab = pd.DataFrame(decisions.values())
    tab.to_csv(args.output / "decisions.csv", index=False)
    return decisions


def outcomes(args, group, i, seed, m, classes, decisions, observed, axis):
    original = group == "paper"
    path = (args.paper / f"row_{i:02d}/seed_{seed}.npz" if original else
            args.output / "extra" / f"extra_{i:02d}.npz")
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["classes"], classes)
        info = json.loads(archive["info"].item())
        if original:
            assert (info["row"], info["axis"], info["seed"]) == (i, axis, seed)
        else:
            assert info["runner"] == sha(Path(__file__).with_name("run_projection_gate_extra.py"))
        records = [r for r in info["records"] if r.get("mode", "strict") == "strict"]
        for r in records:
            if r.get("skipped"):
                continue
            j = r["j"]
            gate = decisions[group, i, j, seed if observed else SEEDS[0]]
            assert gate["rank"] == r["rank"]
            test = archive[f"test_{j}"]
            source = archive[("strict_" if original else "")+f"train_{j}"]
            expected = ~m.donor_id.isin(m.donor_id.iloc[test])
            np.testing.assert_array_equal(source, np.flatnonzero(expected))
            if not observed:
                np.testing.assert_array_equal(test, np.flatnonzero(m[axis].eq(r["value"])))
            if original:
                with np.load(args.paper / f"row_{i:02d}/seed_{gate['seed']}.npz") as ref:
                    np.testing.assert_array_equal(source, ref[f"strict_train_{j}"])
            choices = {}

            for method in (METHODS[:3] if original else [LC]):
                pair = []
                for kind in ["raw", "proj"]:
                    name = kind if r["rank"] else "raw"
                    if original:
                        mode = "strict" if r["overlap_removed"] or method == METHODS[2] else "paper"
                        k = f"{mode}_{name}_{method}_{j}"
                    else:
                        k = f"{name}_{j}_{seed}"
                    p = archive[k]
                    assert len(p) == len(test) and p.min() >= 0 and p.max() < len(classes)
                    pair.append(p)
                choices[method] = pair
            yield test, gate, choices


def select(parts, policy, method):
    """Choose one arm per outer split, before aggregating, never per label."""
    return np.concatenate([choice[method][int(gate[policy])] for _, gate, choice in parts])


def score_rows(args, rows, decisions):
    refs = load_abundance(args.data)
    out, ctx = [], []
    jobs = [("paper", i) for i in rows.index] + [("extra", i) for i in range(len(EXTRA))]
    for group, i in jobs:
        m, _ = load_source(args, group, i, rows)
        classes = pd.Index(sorted(m.label.unique()))
        if group == "paper":
            r = rows.iloc[i]
            cohort, task, axis, model = group, r.task, r.context_field, r.model
            observed = r.split_type == CV
        else:
            tissue, axis, model = EXTRA[i]
            task = tissue + ("_dataset" if axis == "dataset_id" else "_assay")
            cohort, observed = "new_tissue" if tissue in FRESH else "new_axis", False
        ref = [d[(d.task == task) & (d.model == model)] for d in refs]
        abundance = group == "paper" and not observed and not ref[0].empty
        for seed in SEEDS:
            parts = list(outcomes(args, group, i, seed, m, classes, decisions, observed, axis))
            idx = np.concatenate([t for t, _, _ in parts])
            assert len(set(idx)) == len(idx)
            frame = m.iloc[idx].reset_index(drop=True)
            y = classes.get_indexer(frame.label)
            fold = np.split(np.arange(len(idx)), np.cumsum([len(t) for t, _, _ in parts])[:-1])
            bins = context_groups(frame, axis)
            supported = supported_groups(frame, axis)
            if abundance:
                donor, context = [Composition(d, frame, classes, axis, y, j) for j, d in enumerate(ref)]
            if group == "paper" and i == 5:
                weight = disease_weights(m, donor.units)[0]
            for method in parts[0][2]:
                common = dict(cohort=cohort, row=i, task=task, model=model, seed=seed,
                              deployment=parts[0][1]["deployment"], method=NAMES[method])
                for policy in POLICIES:
                    p = select(parts, policy, method)
                    keyrow = dict(**common, policy=policy)
                    details = dict(n_splits=len(parts), opens=sum(g[policy] for _, g, _ in parts),
                                   trainable=sum(g["on"] for _, g, _ in parts))
                    for at, (_, gate, _) in zip(fold, parts):
                        ctx.append(dict(**keyrow, key=gate["key"], enabled=gate[policy],
                                        context=gate["key"] if observed else frame[axis].iloc[at[0]],
                                        ba=ba(y[at], p[at])))
                    if len(bins) < 2:
                        out.append(dict(**keyrow, **details, excluded=True))
                        continue
                    metrics, _ = scores(y, p, bins, fold)
                    if len(supported) >= 2:
                        metrics["supported_worst"] = min(ba(y[z], p[z]) for _, z in supported)
                    if abundance:
                        prop = donor.predict(p)
                        metrics["mae"] = np.abs(prop - donor.truth).mean()
                        metrics["worst_mae"] = context.worst(p)
                        if i == 5:
                            metrics["neutrophil_pp"] = weight @ prop[:, classes.get_loc("neutrophil")]
                        if i in (5, 7):
                            nk = (frame.dataset_id.str.startswith("1b9d8702") &
                                  frame.assay.eq("10x 5' v1") & frame.label.eq(NK)).to_numpy()
                            assert nk.sum() == 541
                            metrics["nk"] = (p[nk] == y[nk]).mean()
                    out.append(dict(**keyrow, **details, **metrics, excluded=False))
    return pd.DataFrame(out), pd.DataFrame(ctx)


def ag2(args, decisions):
    d = pd.read_csv(args.ag / "support_projection_20261212/summary/per_seed.csv")
    missing = [pd.read_csv(f) for f in (args.output/"ag_off").glob("*.csv")]
    assert len(missing) == 25
    d = pd.concat([d, *missing], ignore_index=True)
    d = d[d.method.isin([LC, "project_"+LC]) & d.block.ne("pooled")]
    assert not d.duplicated(["task", "scope", "seed", "method"]).any()
    names = sorted(d.task.unique())
    assert len(names) == 8
    rows = []
    for j, name in enumerate(names):
        gate = decisions["ag", 0, j, SEEDS[0]]
        assert name.startswith(gate["axis"]+"__")
        for policy in POLICIES:
            arm = "project_"+LC if gate[policy] else LC
            z = d[(d.task == name) & (d.method == arm)]
            assert set(z[z.block == "old"].seed) == set(SEEDS)
            for scope, g in z.groupby("scope"):
                rows.append(dict(task=name, policy=policy, scope=scope, enabled=gate[policy],
                                 n_seeds=len(g), ba=g.ba.mean(), mae=g.mae.mean(),
                                 nk=g["recall:"+NK].mean()))
    return pd.DataFrame(rows)


def summarize(args, frame):
    paper = frame[(frame.cohort == "paper") & frame.policy.isin(["off", "on"])]
    previous = pd.read_csv(args.paper / "per_seed.csv")
    previous = previous[previous["mode"] == "strict"].copy()
    previous["policy"] = previous.treatment.map(dict(raw="off", proj="on"))
    joined = paper.merge(previous, on=["row", "seed", "policy", "method"], validate="1:1")
    assert len(joined) == 23*5*2*3
    for col in ["worst", "gap", "avg", "mae", "worst_mae", "nk", "supported_worst"]:
        np.testing.assert_allclose(joined[col+"_x"], joined[col+"_y"], atol=1e-9)
    keycols = ["cohort", "row", "task", "model", "method", "deployment"]
    valid = frame[~frame.excluded]
    rows = valid.groupby(keycols + ["policy"]).mean(numeric_only=True).reset_index()
    assert valid.groupby(keycols + ["policy"]).size().eq(len(SEEDS)).all()
    rows = rows.drop(columns=["seed", "excluded"])
    for arm in ["off", "on", "study_only"]:
        x = rows[rows.policy == arm][keycols + ["worst", "avg", "gap"]]
        rows = rows.merge(x, on=keycols, suffixes=("", "_"+arm), validate="m:1")
        for k in ["worst", "avg", "gap"]:
            rows[k+"_vs_"+arm+"_pp"] = 100*(rows[k]-rows[k+"_"+arm])
    return rows


def aggregates(rows):
    records = []
    for cohort, b in rows.groupby("cohort"):
        subsets = dict(all=b, actionable=b[b.trainable > 0])
        if cohort == "paper":
            subsets["excluding_colon"] = b[b.task != "colon_dataset"]
        subsets.update({k: sub for k, sub in b.groupby("deployment")})
        for name, g in subsets.items():
            for (method, policy), u in g.groupby(["method", "policy"]):
                d = u.worst_vs_off_pp
                rec = dict(cohort=cohort, subset=name, method=method, policy=policy, n_rows=len(u),
                           rows_open=int((u.opens > 0).sum()), wins=int((d>1e-9).sum()),
                           losses=int((d < -1e-9).sum()), ties=int((d.abs() <= 1e-9).sum()))
                for k in ["worst", "gap", "avg", "supported_worst", "mae", "worst_mae"]:
                    rec[k+"_pct"] = 100*u[k].mean()
                for k in ["off", "on", "study_only"]:
                    rec["worst_vs_"+k+"_pp"] = u["worst_vs_"+k+"_pp"].mean()
                records.append(rec)
    return pd.DataFrame(records)


def main():
    args = arguments()
    rows = tasks(args.data)
    decisions = inventory(args, rows)
    print("All source fingerprints verified", len(decisions), flush=True)
    seeds, folds = score_rows(args, rows, decisions)
    table = summarize(args, seeds)
    for name, obj in [("per_seed", seeds), ("by_holdout", folds),
                      ("rows", table), ("summary", aggregates(table))]:
        obj.to_csv(args.output / f"{name}.csv", index=False)
    ag2(args, decisions).to_csv(args.output / "ag2.csv", index=False)


if __name__ == "__main__":
    main()
