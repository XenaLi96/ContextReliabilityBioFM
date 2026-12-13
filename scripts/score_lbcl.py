"""Paired inference on clinical bins and a separate source-to-external drop."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_iidp import SEEDS, summaries

CD8 = "CD8-positive, alpha-beta T cell"
BINS = ["normal", "B-cell non-Hodgkin lymphoma"]


def draw(rng, strata, n):
    """Column per donor, row zero = original. Shared biopsies keep one weight."""
    strata = np.asarray(strata)
    w = np.ones((n + 1, len(strata)))
    for key in np.unique(strata):
        idx = np.flatnonzero(strata == key)
        w[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n)
    return w


def design(src, ext, n=5000):
    rng = np.random.default_rng(20261213)
    source = pd.Index(sorted(src.donor_id.unique()))
    sw = draw(rng, np.zeros(len(source)), n)
    target = pd.Index(sorted(ext.donor_id.unique()))
    assert set(source).isdisjoint(target)
    ids = target.get_indexer(ext.donor_id)
    d = pd.Index(BINS).get_indexer(ext.disease)
    assert d.min() >= 0
    flags = np.zeros((len(target), 2), dtype=int)
    flags[ids, d] = 1
    tw = draw(rng, flags @ [1, 2], n)
    return sw, tw, source.get_indexer(src.donor_id), ids, d


def by_donor(ids, n, y, weight, pred, k):
    """True, correct and reconstructed population mass by donor and class."""
    assert pred.shape == (len(SEEDS), len(ids)) and pred.min() >= 0 and pred.max() < k
    assert y.min() >= 0 and weight.min() > 0 and np.isfinite(weight).all()

    def counts(label, mass):
        a = np.zeros((n, k))
        np.add.at(a, (ids, label), mass)
        return a

    truth = counts(y, weight)
    hit = np.stack([counts(y, weight * (y == p)) for p in pred], axis=1)
    assigned = np.stack([counts(p, weight) for p in pred], axis=1)
    assert np.allclose(assigned.sum(-1), truth.sum(-1)[:, None])
    return truth, hit, assigned


def recalls(w, truth, hit, common):
    denom = w @ truth[:, common]
    if np.any(denom <= 0):
        raise ValueError("Missing shared label in donor draw")
    partial = hit[:, :, common].reshape(len(truth), -1)
    return (w @ partial).reshape(len(w), len(SEEDS), -1) / denom[:, None, :]


def external(pred, y, mass, classes, ids, d, w, common):
    n, k = w.shape[1], len(classes)
    full, hit, totals = by_donor(ids, n, y, mass, pred, k)
    pooled = recalls(w, full, hit, common)
    delta = np.zeros((len(w), len(SEEDS)))
    annotated = np.zeros((len(w), 1))
    cd8 = classes.index(CD8)
    ba = []
    for group, sign in enumerate((-1, 1)):
        ix = d == group
        t, h, z = by_donor(ids[ix], n, y[ix], mass[ix], pred[:, ix], k)
        ba.append(recalls(w, t, h, common).mean(-1))
        active = t.sum(1) > 0
        den = t.sum(1)[active, None]
        norm = w[:, active] / w[:, active].sum(1, keepdims=True)
        delta += sign * (norm @ (z[active, :, cd8] / den))
        annotated += sign * (norm @ (t[active, cd8, None] / den))
    err = np.abs(totals - full[:, None, :]) / full.sum(-1)[:, None, None]
    stats = dict(pooled=pooled.mean(-1), worst=np.minimum(*ba), control=ba[0],
                 lymphoma=ba[1], mae=w @ err.mean(-1) / n, cd8_pred=delta,
                 cd8_annotation=np.broadcast_to(annotated, delta.shape),
                 cd8_distortion=np.abs(delta - annotated))
    stats.update({"recall_" + classes[c]: pooled[:, :, j] for j, c in enumerate(common)})
    return {name: val * 100 for name, val in stats.items()}


def decision(rows, diffs):
    loss = rows[(rows.arm == "erm") & (rows.metric == "drop")].set_index("model")
    mean = loss.loc["equal_mean"]
    assert len(loss) == 3
    high = mean["mean"] >= 10 and mean.lo > 0 and loss["mean"].min() > 0
    comparison = diffs[diffs.arm == "rule"]
    primary = comparison[(comparison.metric == "worst") & (comparison.reference == "lc")]
    assert len(primary) == 3
    agg = comparison[comparison.model == "equal_mean"].set_index(["reference", "metric"])
    checks = dict(high_transfer_loss=high, both_improve=primary["mean"].min() > 0,
                  worst_over_lc=agg.loc[("lc", "worst"), "lo"] > 0,
                  worst_over_erm=agg.loc[("erm", "worst"), "lo"] > 0,
                  pooled_over_erm=agg.loc[("erm", "pooled"), "lo"] > 0,
                  pooled_guard=agg.loc[("lc", "pooled"), "mean"] >= -1,
                  mae_guard=agg.loc[("lc", "mae"), "mean"] <= 1)
    return dict(success=all(checks.values()), **{k: bool(v) for k, v in checks.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    root = parser.parse_args().out
    ext = pd.read_csv(root / "selected.csv", dtype={"donor_id": str})
    src = pd.read_csv(root / "geneformer/source.csv", dtype={"donor_id": str})
    assert ext.donor_id.nunique() == 224 and ext.label.nunique() == 4
    assert len(ext) == 16769 and np.isclose(ext.mass.sum(), 290064)
    sw, tw, sid, tid, d = design(src, ext)
    results = {}
    for model in ["geneformer", "scgpt"]:
        folder = root / model
        for table, file in [(ext, "metadata.csv"), (src, "source.csv")]:
            pd.testing.assert_frame_equal(table, pd.read_csv(folder / file, dtype={"donor_id": str}))
        plan = json.loads((folder / "selection.json").read_text())
        classes = plan["classes"]
        sy, ty = [pd.Index(classes).get_indexer(f.label) for f in [src, ext]]
        common = np.unique(ty)
        with np.load(folder / "reference.npz") as ref:
            assert list(ref["seeds"]) == SEEDS
            assert src.assign(fold=ref["fold"]).groupby("donor_id").fold.nunique().max() == 1
            truth, hit, _ = by_donor(sid, sw.shape[1], sy, np.ones(len(src)), ref["oof"], len(classes))
            sr = recalls(sw, truth, hit, common) * 100
        with np.load(folder / "predictions.npz") as f:
            assert list(f["seeds"]) == SEEDS
            a = {arm: external(f[arm], ty, ext.mass.to_numpy(), classes, tid, d, tw, common)
                 for arm in f.files if arm != "seeds"}
        for stats in a.values():
            stats["source_erm"] = sr.mean(-1)
            stats["drop"] = stats["source_erm"] - stats["pooled"]
            for j, c in enumerate(common):
                stats["source_erm_recall_" + classes[c]] = sr[:, :, j]
        a["rule"] = a[plan["deployment_rule"]]
        a["pilot"] = a[plan["choice"]]
        results[model] = a
    left, right = results.values()
    assert left.keys() == right.keys()
    results["equal_mean"] = {arm: {k: (v + right[arm][k]) / 2 for k, v in stats.items()}
                             for arm, stats in left.items()}
    rows, pairs = summaries(results)
    rows.to_csv(root / "scores.csv", index=False)
    pairs.to_csv(root / "paired.csv", index=False)
    verdict = decision(rows, pairs)
    print(verdict)
    (root / "decision.json").write_text(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
