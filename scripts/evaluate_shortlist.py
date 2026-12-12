"""Outer evaluation only. Never imported by the selection or training API."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import complete_router_controls as extra
import refit_overall_performance as refit
import shortlist
from analyze_paper_projection import ba, context_groups, scores
from run_paper_projection import LC, SCA, sha
from run_alphagenome2_paper_recipe import support_table
from shortlist import ARMS, choose, errors
from shortlist_data import cli, inventory, inputs, folds, fingerprint, SEEDS, stem, deployment


def read_cache(path):
    with np.load(path, allow_pickle=False) as a:
        return json.loads(a["info"].item()), {k: a[k] for k in a.files if k != "info"}


def controls(args, r, m, parts, seed, digests):
    supplement = r.key.startswith("extra")
    projected = not supplement or r.axis != "dataset_id"
    if projected:
        aux, projected_preds = read_cache(args.out/"projected"/f"{r.key}_{seed}.npz")
        assert aux["key"] == r.key and aux["seed"] == seed
        assert aux["runner"] == sha(Path(__file__).with_name("shortlist_controls.py"))
    if supplement:
        info, f = read_cache(args.data/"method_router_20261212"/"controls"/f"extra_{r.key[-2:]}.npz")
        assert info["runner"] == sha(extra.__file__)
        np.testing.assert_array_equal(f["classes"], np.unique(m.label))
    else:
        info, f = read_cache(args.data/"performance_tradeoff_20261212"/"refits"/f"{r.key}_{seed}.npz")
        assert info["source"] == refit.fingerprint(m, r) and info["seed"] == seed
        assert info["key"] == r.key and info["code"] == sha(refit.__file__)
        assert info["backend"] == sha(Path(__file__).with_name("train_support_calibrated_interventions.py"))
        np.testing.assert_array_equal(f["idx"], np.concatenate([v[2] for v in parts]))
        np.testing.assert_array_equal(f["ends"], np.cumsum([len(v[2]) for v in parts]))
    for pos, (j, src, test, init) in enumerate(parts):
        digest = digests[j]
        if supplement:
            item = info["records"][pos]
            assert item["j"] == j and item["train"] == digest and item["seeds"][str(seed)] == init
            np.testing.assert_array_equal(f[f"test_{j}"], test)
            rank = item["rank"]
        else:
            start = 0 if not pos else f["ends"][pos-1]
            sl = slice(start, f["ends"][pos])
        if projected:
            rec = aux["records"][pos]
            assert rec["j"] == j and rec["init"] == init and rec["source"] == digest
            np.testing.assert_array_equal(projected_preds[f"idx_{j}"], test)
            if supplement:
                assert rank == rec["rank"]
            rank = rec["rank"]
        out = {}
        for name, (method, use) in ARMS.items():
            if use and rank and projected:
                out[name] = projected_preds[f"{method}_{j}"]
            elif supplement:
                out[name] = f[f"{j}_{int(use and rank>0)}_{method}_{seed}"]
            else:
                out[name] = f[method][sl]
            pred = out[name]
            assert pred.shape == (len(test),) and pred.min() >= 0 and pred.max() < m.label.nunique()
        yield rank, out


def routing(plan, align, rank):
    metrics = plan["metrics"]
    study = plan["deployment"] == "unseen_dataset"
    assert plan["choice"] == choose(metrics)
    assert all(shortlist.eligible(k, rank, align) for k in metrics)
    return {**{a: a for a in ARMS}, "short": plan["choice"],
            "no_projection": choose(metrics, projection=False),
            "unguarded": choose(metrics, guard=False),
            "lc_study": "lc_p" if study and rank else "lc",
            "regime": ("align" if study and align else "lc") + ("_p" if study and rank else "")}


def score_arm(y, p, d, k):
    return dict(ba=ba(y, p), mae=errors(y, p, d, k))


def measure(args, r):
    m, x = inputs(args, r)
    classes = pd.Index(sorted(m.label.unique()))
    y = classes.get_indexer(m.label)
    dep = deployment(r.axis, r.split == "cv")
    header = dict(key=r.key, model=r.model, axis=r.axis, deployment=dep, task=r.task)
    seeds, details, decisions = [], [], {}
    for seed in SEEDS:
        parts = list(folds(args, r, m, seed))
        idx = np.concatenate([p[2] for p in parts])
        assert len(np.unique(idx)) == len(idx)
        frame = m.iloc[idx].reset_index(drop=True)
        bins = context_groups(frame, r.axis)
        segments = np.split(np.arange(len(idx)), np.cumsum([len(p[2]) for p in parts])[:-1])
        assert len(bins) >= 2
        hashes = {}
        for j, src, test, init in parts:
            name = stem(r, j, seed)
            hashes[j] = fingerprint(x[src], m.iloc[src], r.axis)
            if name not in decisions:
                f = json.loads((args.out/"pilots"/(name+".json")).read_text())
                assert f["name"] == name and f["deployment"] == dep and f["n"] == len(src)
                assert f["code"] == sha(shortlist.__file__)
                decisions[name] = f
            assert hashes[j] == decisions[name]["source"]
        full = controls(args, r, m, parts, seed, hashes)
        predictions = {}
        for (j, src, test, init), (rank, pred) in zip(parts, full, strict=True):
            name = stem(r, j, seed)
            plan = decisions[name]
            align = bool(support_table(m.iloc[src], r.axis).alignment_admissible.any())
            choices = routing(plan, align, rank)
            for rule, arm in choices.items():
                predictions.setdefault(rule, []).append(pred[arm])
            common = dict(**header, seed=seed, part=j, name=name, init=init,
                          rank=rank, align_ok=align, n=len(src), n_test=len(test),
                          choice=plan["choice"], n_fit=plan["n_fit"], n_val=plan["n_val"],
                          bins=plan["bins"], candidates=len(plan["metrics"]))
            for arm in ARMS:
                inner = plan["metrics"].get(arm, {})
                detail = score_arm(y[test], pred[arm], m.donor_id.iloc[test], len(classes))
                details.append(dict(**common, arm=arm, **detail,
                                    **{"inner_"+k: v for k, v in inner.items()}))
        for rule, seq in predictions.items():
            z = np.concatenate(seq)
            metrics, _ = scores(y[idx], z, bins, segments)
            seeds.append(dict(**header, seed=seed, rule=rule, avg=metrics["avg"],
                              gap=metrics["gap"], worst=metrics["worst"],
                              mae=errors(y[idx], z, frame.donor_id, len(classes))))
    return seeds, details, decisions


def check_rows(args):
    """Independent shards can be verified as workers finish; no tuning."""
    folder = args.out/"checked"
    folder.mkdir(exist_ok=True, parents=True)
    for key, r in inventory(args).items():
        if args.keys and key not in args.keys:
            continue
        dest = folder/(key+".json")
        if dest.exists():
            continue
        seeds, details, decisions = measure(args, r)
        assert len(seeds) == 10*len(SEEDS)
        content = dict(seeds=seeds, details=details, decisions=decisions,
                       evaluator=sha(__file__), selector=sha(shortlist.__file__))
        temp = dest.with_suffix(".pending")
        temp.write_text(json.dumps(content, allow_nan=False, default=float))
        temp.replace(dest)
        print(key, len(decisions), "verified", flush=True)


if __name__ == "__main__":
    parser = cli()
    parser.add_argument("--keys", nargs="+")
    check_rows(parser.parse_args())
