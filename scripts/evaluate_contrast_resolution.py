"""Evaluate archived CRL probabilities; never choose models here."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_paper_projection import (Composition, context_groups, disease_weights,
                                      get_meta, load_abundance, scores, tasks, SEEDS)
from refit_overall_performance import fingerprint, folds, inventory


def weighted_composition(comp, prob):
    out = np.zeros_like(comp.truth)
    np.add.at(out, comp.u, prob[comp.admit] * comp.weight[:, None])
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
    return out


def summarize(args):
    table = load_abundance(args.data)[0]
    metrics, diagnostics, endpoints = [], [], []
    cfgs, sources = set(), set()
    for i in (5, 7):
        task = tasks(args.data).iloc[i]
        r = inventory(args).iloc[i]
        m, _ = get_meta(args.data, task, args.fm)
        ref = table[(table.task == r.task) & (table.model == r.model)]
        classes = pd.Index(sorted(m.label.unique()))
        draws = {}
        for seed in SEEDS:
            path = args.out / "fits" / f"paper{i:02d}_{seed}.npz"
            with np.load(path) as f:
                meta = json.loads(f["info"].item())
                cfgs.add(json.dumps(meta["config"], sort_keys=True))
                sources.add(meta["source"])
                if meta["fingerprint"] != fingerprint(m, r) or meta["seed"] != seed or meta["row"] != i:
                    raise ValueError("Metadata mismatch")
                idx = f["idx"]
                np.testing.assert_array_equal(idx, np.concatenate([te for _, te in folds(args, r, m, seed)]))
                np.testing.assert_array_equal(f["classes"], classes)
                frame = m.iloc[idx].reset_index(drop=True)
                y = classes.get_indexer(frame.label)
                comp = Composition(ref, frame, classes, r.axis, y, False)
                w = disease_weights(m, comp.units)
                truth = w @ comp.truth
                groups = context_groups(frame, r.axis)
                ix = [v for _, v in groups]
                if sum(map(len, ix)) != len(frame):
                    raise ValueError("Invalid held-out contexts")

                for log, ids in zip(meta["folds"], ix, strict=True):
                    key = "candidate" if log["accepted"] else "erm"
                    np.testing.assert_array_equal(f["crl"][ids], f[key][ids])
                    diagnostics.append(dict(model=r.model, seed=seed, **log))
                for arm in ("erm", "candidate", "crl"):
                    prob = f[arm]
                    pred = prob.argmax(1)
                    val, _ = scores(y, pred, groups, ix)
                    for estimator, p in (("soft", weighted_composition(comp, prob)),
                                         ("hard", comp.predict(pred))):
                        contrast = w @ p
                        draws.setdefault((arm, estimator), []).append(abs(contrast-truth))
                        metrics.append(dict(model=r.model, seed=seed, arm=arm, estimator=estimator,
                                            overall=val["avg"]*100, worst=val["worst"]*100,
                                            mae=100*np.abs(p-comp.truth).mean(),
                                            mono=contrast[0, classes.get_loc("classical monocyte")],
                                            neut=contrast[0, classes.get_loc("neutrophil")]))
        for (arm, estimator), errors in draws.items():
            baseline = np.stack(draws["erm", estimator])
            for label in ("classical monocyte", "neutrophil"):
                col = classes.get_loc(label)
                paired = (baseline - np.stack(errors))[:, :, col]
                low, high = np.quantile(paired[:, 1:].mean(0), [.025, .975])
                endpoints.append(dict(model=r.model, arm=arm, estimator=estimator, label=label,
                                      truth=truth[0, col], distortion=np.mean(np.stack(errors)[:, 0, col]),
                                      reduction=paired[:, 0].mean(), low=low, high=high,
                                      wins=int((paired[:, 0] > 0).sum())))

    if len(cfgs) != 1 or len(sources) != 1:
        raise ValueError("Do not combine different versions")
    df = pd.DataFrame(metrics)
    df.to_csv(args.out/"seeds.csv", index=False)
    df.groupby(["model", "arm", "estimator"]).mean(numeric_only=True).drop(
        columns="seed").to_csv(args.out/"summary.csv")
    pd.DataFrame(diagnostics).to_csv(args.out/"decisions.csv", index=False)
    pd.DataFrame(endpoints).to_csv(args.out/"endpoints.csv", index=False)


def pairs(args):
    files = [args.out/"pairs"/f"pairs_{i}_{seed}.csv" for i in (5, 7) for seed in SEEDS]
    df = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    keys = ["row", "seed", "pair", "estimator"]
    if (not df.groupby(keys).arm.nunique().eq(3).all()
            or df.duplicated(keys + ["arm"]).any()
            or not df.groupby(["row", "pair", "arm", "estimator"]).seed.nunique().eq(len(SEEDS)).all()):
        raise ValueError("Incomplete paired comparison")
    columns = ["distortion", "all_distortion", "ba", "soft_swap_risk", "active", "accepted"]
    df.groupby(["row", "arm", "estimator"])[columns].mean().to_csv(args.out/"pair_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "paper", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--fm", type=Path)
    parser.add_argument("--pairs", action="store_true")
    options = parser.parse_args()
    summarize(options)
    if options.pairs:
        pairs(options)
