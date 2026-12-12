"""Paired overall and worst-context changes against an unmitigated head."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

import refit_overall_performance as refit
from analyze_paper_projection import context_groups, NAMES, scores
from run_paper_projection import BASE, LC, SCA, CV, METHODS, SEEDS, run_folder, sha, tasks
from fit_projection_gate import fingerprint, key

GROUP = ["protocol", "key", "task", "model", "axis", "split"]
METRICS = ["avg", "worst", "macro_f1", "accuracy", "pooled", "gap"]
REPS = 5000


def metrics(y, p, bins, folds):
    val, _ = scores(y, p, bins, folds)
    total = 0.
    for ix in folds:
        labels = np.unique(y[ix])
        tp = np.bincount(y[ix][y[ix] == p[ix]], minlength=y.max()+1)[labels]
        counts = np.bincount(np.r_[y[ix], p[ix]])[labels]
        total += len(ix) * np.mean(2*tp/counts)
    val.update(macro_f1=total/len(y), accuracy=np.mean(y == p))
    return {k: val[k] for k in METRICS}


class DonorWeights:
    """Synchronized positive multipliers preserve sparse labels in all folds."""
    def __init__(self, reps=REPS):
        self.rng = np.random.default_rng(20261213)
        self.cache = {}
        self.reps = reps

    def get(self, domain, ids):
        cols = []
        for i in ids:
            key = (domain, str(i))
            if key not in self.cache:
                self.cache[key] = self.rng.exponential(size=self.reps)
            cols.append(self.cache[key])
        return np.stack(cols, axis=1)


def weighted_ba(y, predictions, parts, donor, multipliers):
    """Column 0 is the point estimate, then paired cluster-weight draws."""
    result = np.zeros((len(predictions), len(multipliers)+1))
    correct = np.stack([y == p for p in predictions])
    for ix in parts:
        labels, inv = np.unique(y[ix], return_inverse=True)
        k = len(labels)
        cluster, di = np.unique(donor[ix], return_inverse=True)
        code = di*k + inv
        count = np.bincount(code, minlength=len(cluster)*k).reshape(-1, k)
        hits = np.stack([np.bincount(code, weights=row[ix], minlength=count.size)
                         for row in correct]).reshape(len(correct), -1, k)
        w = np.vstack([np.ones(len(cluster)), multipliers[:, cluster]])
        weight = (w @ count).T
        for i, hit in enumerate(hits):
            recall = (w @ hit).T / weight
            result[i] += (len(ix)/len(y)) * recall.mean(axis=0)
    return result


def saved(args, r, seed, m, idx, ends):
    if r.axis == "site":
        return {}
    classes = pd.Index(sorted(m.label.unique()))
    if r.model != "ag2":
        path = args.paper / "archive" / f"row_{r.key[-2:]}" / f"seed_{seed}.npz"
        with np.load(path) as a:
            for key, value in (("classes", classes), ("idx", idx), ("ends", ends)):
                np.testing.assert_array_equal(a[key], value)
            return {k: a[k] for k in METHODS}
    # The AG2 evaluation labels are the same for all methods, including rare
    # lineages; do not inherit a previously restricted-label case-study score.
    folder = args.ag/"strict_paper"/f"seed_{seed}"
    g = pd.read_csv(folder/"predictions.csv.gz", dtype={"donor_id": str})
    regime = "patient_cv" if r.split == "cv" else "leave_one"
    g = g[g.axis.eq(r.axis) & g.regime.eq(regime)]
    decoded = {}
    for k in METHODS:
        q = g[g.method.eq(k)].set_index("cell_index")
        assert len(q) == len(idx) and q.index.is_unique
        q = q.loc[m.cell_index.iloc[idx]]
        np.testing.assert_array_equal(q.true_label, m.label.iloc[idx])
        np.testing.assert_array_equal(q.donor_id, m.donor_id.iloc[idx])
        decoded[k] = classes.get_indexer(q.pred_label)
    return decoded


def metadata(args, r, pathology):
    if r.axis != "site":
        if r.model != "ag2":
            return refit.get_meta(args.data, tasks(args.data).iloc[int(r.key[-2:])], args.fm)[0]
        meta = json.loads((args.ag/"manifest.json").read_text())["paths"]["strict_paper"]
        return pd.read_csv(meta["metadata"], dtype={"donor_id": str})
    # Independently reconstruct the patient inventory from the logistic audit.
    name = {"conch":"CONCH","hoptimus0":"H-optimus0","uni":"UNI","virchow2":"Virchow2"}[r.model]
    df = pathology[(pathology.task==r.task.upper()+"_status") & (pathology.model==name)]
    m = df.sort_values("patient_id").reset_index(drop=True)
    assert m.patient_id.is_unique and m.n_slides.eq(1).all()
    label = np.where(m.true_positive.eq(1), r.task.upper()+"_mut", r.task.upper()+"_wt")
    g = m.groupby("heldout_site").true_positive
    n, pos = g.transform("size"), g.transform("sum")
    return m.assign(cell_index=m.patient_id, donor_id=m.patient_id, label=label,
                    site=m.heldout_site, eligible=(n>=25) & (pos>=8) & (n-pos>=8))


def route(r, seed, parts, m, x, decisions, pred):
    """Replay frozen decisions on the matched arms, not old outcome scores."""
    selected = {"AlignmentRisk": [], "StudyRule": []}
    for j, (src, _) in enumerate(parts):
        name = key("paper", int(r.key[-2:]), j, seed if r.split == "cv" else SEEDS[0])
        d = decisions.loc[name]
        assert d.model == r.model and d.axis == r.axis
        assert fingerprint(x[src], m.iloc[src], r.axis) == d.source
        selected["AlignmentRisk"].append(d.admissible and d.unseen_enabled)
        selected["StudyRule"].append(d.admissible and r.split == "leave" and r.axis == "dataset_id")
    for name, votes in selected.items():
        on = np.repeat(votes, [len(te) for _, te in parts])
        pred[name] = np.where(on, pred[SCA], pred[LC])


def collect(args, r, m, bank, draws, records, only_saved=False, decisions=None):
    source = refit.fingerprint(m, r)
    classes = pd.Index(sorted(m.label.unique()))
    slide = r.axis == "site"
    replay = decisions is not None and r.model in ("geneformer_v1","scgpt_continual")
    if replay:
        _, x = refit.inputs(args, r)
    domain = "slides" if slide else "cells"
    tag = "pathology" if slide else "ag2" if r.model == "ag2" else "paper"
    for seed in SEEDS:
        parts = list(refit.folds(args, r, m, seed))
        idx = np.concatenate([te for _, te in parts])
        ends = np.cumsum([len(te) for _, te in parts])
        assert len(np.unique(idx)) == len(idx)
        fold = np.split(np.arange(len(idx)), ends[:-1])
        frame = m.iloc[idx].reset_index(drop=True)
        y = classes.get_indexer(frame.label)
        groups = context_groups(frame, r.axis)
        if r.split == "leave":
            assert len(groups) == len(parts)
        unit, donors = pd.factorize(frame.donor_id, sort=True)
        assert unit.min() >= 0
        cluster = bank.get(domain, donors)
        packs = {}
        if not slide:
            packs["archive_"+tag] = saved(args, r, seed, m, idx, ends)
        if not only_saved:
            path = args.out/"refits"/f"{r.key}_{seed}.npz"
            with np.load(path) as a:
                info = json.loads(a["info"].item())
                assert info["key"] == r.key and info["seed"] == seed
                assert info["source"] == source and info["code"] == sha(refit.__file__)
                assert info["backend"] == sha(Path(__file__).with_name(
                    "train_support_calibrated_interventions.py"))
                np.testing.assert_array_equal(a["idx"], idx)
                np.testing.assert_array_equal(a["ends"], ends)
                packs["matched_"+tag] = {k:a[k] for k in refit.ARMS}
            if replay:
                route(r, seed, parts, m, x, decisions, packs["matched_"+tag])
        for protocol, pred in packs.items():
            assert next(iter(pred)) == BASE
            assert all(len(p)==len(y) and p.min()>=0 and p.max()<len(classes) for p in pred.values())
            wa = weighted_ba(y, list(pred.values()), fold, unit, cluster)
            for i, (k, p) in enumerate(pred.items()):
                values = metrics(y, p, groups, fold)
                np.testing.assert_allclose(wa[i,0], values["avg"], atol=1e-10)
                support = info["support"] if protocol.startswith("matched") else []
                records.append(dict(protocol=protocol, key=r.key, task=r.task, split=r.split,
                                    model=r.model, axis=r.axis, seed=seed, method=NAMES.get(k,k),
                                    n=len(y), subjects=len(donors), bins=len(groups), folds=len(parts),
                                    min_aligned_labels=min(support) if support else np.nan,
                                    zero_support=sum(s==0 for s in support) if support else np.nan,
                                    **values))
                change = wa[i,1:]-wa[0,1:]
                key = (protocol, r.key, NAMES.get(k,k))
                draws[key] = draws.get(key, 0.) + 100*change/len(SEEDS)


def subsets(protocol, t):
    if not (protocol.endswith("paper") and t.method.iloc[0] in ("AlignmentRisk", "StudyRule")):
        yield "all", t
    for name, g in t.groupby("model"):
        yield name, g
    if protocol.endswith("paper"):
        fm = t[t.model.ne("scvi_style_vae")]
        yield "FM", fm
        yield "main", fm[fm.key.str[-2:].astype(int) < 8]
        yield "transfer_FM", fm[fm.key.str[-2:].astype(int) >= 8]
        for (split, axis), g in fm.groupby(["split","axis"]):
            yield split+"_"+axis+"_FM", g
        yield "cv_FM", fm[fm.split=="cv"]
        yield "leave_FM", fm[fm.split=="leave"]
    elif protocol.endswith("ag2"):
        for name, g in t.groupby("split"):
            yield name, g
    else:
        for name, g in t.groupby("task"):
            yield name, g


def verify_archive(data, orig, full):
    actual = full[full.protocol.eq("archive_paper")].set_index(["key","seed","method"])
    assert len(actual) == len(orig)*len(SEEDS)*len(METHODS)
    for i, r in orig.iterrows():
        fname = "fold_metrics.csv" if r.split_type == CV else "leave_one_context_metrics.csv"
        for seed in SEEDS:
            f = pd.read_csv(run_folder(data, r, seed)/fname)
            assert set(f.method) == set(METHODS)
            for method, h in f.groupby("method"):
                row = actual.loc[(f"paper{i:02d}",seed,NAMES[method]), :]
                assert h.n.sum() == row.n
                expected = np.average(h[["balanced_accuracy","macro_f1","accuracy"]], axis=0, weights=h.n)
                np.testing.assert_allclose(row[["avg","macro_f1","accuracy"]].to_numpy(float),
                                           expected, rtol=0, atol=1e-10)


def summarize(args, records, draws, dest):
    full = pd.DataFrame(records)
    keys = GROUP+["seed"]
    assert not full.duplicated(keys+["method"]).any()
    ref = full[full.method=="ERM"].set_index(keys)[METRICS]
    full = full.join(ref.add_prefix("erm_"), on=keys)
    assert not full[["erm_avg","erm_worst"]].isna().any().any()
    for k in METRICS:
        full[k+"_pp"] = 100*(full[k]-full["erm_"+k])
    orig = tasks(args.data)
    verify_archive(args.data, orig, full)
    full.to_csv(dest/"seeds.csv", index=False)
    rows = []
    for keys, d in full.groupby(GROUP+["method"]):
        assert sorted(d.seed) == list(SEEDS)
        one = dict(zip(GROUP+["method"], keys))
        lo, hi = np.quantile(draws[(one["protocol"],one["key"],one["method"])],[.025,.975])
        for k in METRICS:
            one[k+"_pct"] = d[k].mean()*100
            one[k+"_pp"] = d[k+"_pp"].mean()
        rows.append(dict(**one, lo_pp=lo, hi_pp=hi, seeds_up=sum(d.avg_pp>1e-9),
                         n=d.n.iloc[0], subjects=d.subjects.iloc[0], bins=d.bins.iloc[0],
                         folds=d.folds.iloc[0], min_aligned_labels=d.min_aligned_labels.min(),
                         zero_support=d.zero_support.sum(min_count=1)))
    rows = pd.DataFrame(rows)
    check = rows[rows.protocol.eq("archive_paper")]
    assert len(check) == 23*4
    for r in check.itertuples():
        arm = next(k for k in METHODS if NAMES[k]==r.method)
        old = orig.iloc[int(r.key[-2:])]
        for k in ("gap","worst"):
            np.testing.assert_allclose(getattr(r,k+"_pct"),100*old[arm+"_"+k],rtol=0,atol=1e-8)
    rows.to_csv(dest/"rows.csv", index=False)
    groups = []
    for (protocol, method), t in rows.groupby(["protocol","method"]):
        for name, g in subsets(protocol, t):
            v = [draws[(protocol,k,method)] for k in g.key]
            lo, hi = np.quantile(np.mean(v,axis=0), [.025,.975])
            avg, worst = g.avg_pp, g.worst_pp
            values = {k:g[k].mean() for k in rows if k.endswith(("_pct","_pp")) and k not in ("lo_pp","hi_pp")}
            groups.append(dict(protocol=protocol, subset=name, method=method, rows=len(g),
                               **values, lo_pp=lo, hi_pp=hi, avg_up=sum(avg>1e-9),
                               avg_drop_gt1=sum(avg < -1-1e-9), worst_up=sum(worst>1e-9),
                               both_up=sum((avg>1e-9) & (worst>1e-9)),
                               tradeoff=sum((avg < -1e-9) & (worst>1e-9)),
                               median_avg_pp=np.median(avg),
                               max_cost_pp=min(0., avg.min())))
    pd.DataFrame(groups).to_csv(dest/"summary.csv", index=False)


def main(args, only_saved, gate_folder=None):
    dest = args.out/"original" if only_saved else args.out
    dest.mkdir(parents=True, exist_ok=True)
    path = args.data / "pathology_prevalence_robustness/patient_leave_one_site_probabilities.csv"
    df = pd.read_csv(path, dtype={"heldout_site":str})
    pathology = df[df.calibration.eq("raw")]
    if not only_saved:
        for _, group in pathology.groupby("task"):
            ids = [set(zip(g.patient_id, g.heldout_site, g.true_positive))
                   for _, g in group.groupby("model")]
            assert len(ids) == 4 and set.intersection(*ids) == set.union(*ids)
    bank, draws, records = DonorWeights(), {}, []
    decisions = None
    if gate_folder is not None and not only_saved:
        from stress_alignment_risk import verify
        decisions = verify(gate_folder)
    for r in refit.inventory(args).itertuples():
        if only_saved and r.axis == "site":
            continue
        m = metadata(args,r,pathology)
        collect(args, r, m, bank, draws, records, only_saved, decisions)
        print(r.key, len(records), flush=True)
    summarize(args, records, draws, dest)


if __name__ == "__main__":
    import sys
    archive_only = "--archive-only" in sys.argv
    if archive_only:
        sys.argv.remove("--archive-only")
    gate_folder = None
    if "--risk" in sys.argv:
        i = sys.argv.index("--risk")
        gate_folder = Path(sys.argv[i+1])
        del sys.argv[i:i+2]
    main(refit.arguments(), archive_only, gate_folder)
