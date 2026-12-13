"""Paired donor-level inference for the locked IIDP downstream evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = list(range(20260612, 20260617))
BETA = "type B pancreatic cell"
ASSAYS = ["10x 3' v2", "10x 3' v3"]
DISEASE = ["normal", "type 2 diabetes mellitus"]


def draws(strata, n=5000):
    """First row is the actual sample; other rows are paired cluster multiplicities."""
    rng = np.random.default_rng(20261212)
    w = np.ones((n + 1, len(strata)))
    for group in sorted(set(strata)):
        ix = np.flatnonzero(np.asarray(strata) == group)
        w[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=n)
    return w


def design(m, labels, n=5000):
    donors = m.groupby("donor_id", sort=True)
    assert donors[["assay", "disease"]].nunique().eq(1).all().all()
    d = donors.first()
    codes = d.index.get_indexer(m.donor_id)
    weight = m.mass.to_numpy(float)
    y = pd.Index(labels).get_indexer(m.label)
    assert min(y) >= 0 and min(weight) > 0 and np.isfinite(weight).all()
    dc = np.zeros((len(d), len(labels)))
    np.add.at(dc, (codes, y), weight)
    keep = np.flatnonzero(dc.sum(axis=0))
    assert (dc[:, keep] > 0).all()  # every donor has all four types here
    by_assay = draws(d.assay, n)
    masks = [by_assay * (d.assay.to_numpy() == a) for a in ASSAYS]
    assert np.array_equal(masks[0] + masks[1], by_assay)
    by_disease = draws(d.disease, n)
    neg, pos = [by_disease * (d.disease.to_numpy() == a) for a in DISEASE]
    delta = pos / pos.sum(1, keepdims=True) - neg / neg.sum(1, keepdims=True)
    return dict(ids=codes, y=y, weight=weight, dc=dc, keep=keep, masks=masks,
                total=by_assay, delta=delta, labels=labels)


def compute(pred, *, ids, y, weight, dc, keep, masks, total, delta, labels):
    """Return each statistic as replicate x seed, retaining pairing until the end."""
    assert pred.shape[1] == len(y) and 0 <= pred.min() and pred.max() < len(labels)
    hit, recon = [], []
    for p in pred:
        c = np.zeros_like(dc)
        a = np.zeros_like(dc)
        np.add.at(c, (ids, y), weight * (p == y))
        np.add.at(a, (ids, p), weight)
        hit.append(c[:, keep])
        recon.append(a)
    hit = np.stack(hit, axis=1)
    recon = np.stack(recon, axis=1)
    assert np.allclose(recon.sum(-1), dc.sum(1, keepdims=True))

    def recall(w):
        raw = (w @ hit.reshape(len(dc), -1)).reshape(len(w), len(pred), -1)
        return raw / (w @ dc[:, keep])[:, None, :]

    all_types = recall(total)
    v2, v3 = [recall(w).mean(-1) for w in masks]
    err = (recon - dc[:, None, :]) / dc.sum(1)[:, None, None]
    mae = total @ np.abs(err).mean(-1) / len(dc)
    beta = labels.index(BETA)
    ref = delta @ (dc[:, beta] / dc.sum(1))
    bias = delta @ err[:, :, beta]
    out = dict(worst=np.minimum(v2, v3), pooled=all_types.mean(-1), v2=v2, v3=v3,
               signed_gap=v3 - v2, mae=mae, beta_annotation=np.broadcast_to(ref[:, None], bias.shape),
               beta_pred=ref[:, None] + bias, beta_distortion=np.abs(bias))
    out.update({"recall_" + labels[j]: all_types[:, :, k] for k, j in enumerate(keep)})
    return {k: v * 100 for k, v in out.items()}


def summaries(scores):
    rows, paired = [], []
    for model, arms in scores.items():
        for arm, stats in arms.items():
            for metric, vals in stats.items():
                for comparator in [None, "lc", "erm"]:
                    if comparator == arm:
                        continue
                    x = vals if not comparator else vals - arms[comparator][metric]
                    b = x.mean(axis=1)
                    lo, hi = np.quantile(b[1:], [.025, .975])
                    row = dict(model=model, arm=arm, metric=metric, mean=b[0],
                               lo=lo, hi=hi, **{f"s{s}": v for s, v in zip(SEEDS, x[0])})
                    if comparator is None:
                        rows.append(row)
                    else:
                        paired.append(dict(**row, reference=comparator))
    return pd.DataFrame(rows), pd.DataFrame(paired)


def decision(paired):
    primary = paired[(paired.arm == "rule") & (paired.reference == "lc")]
    both = primary[(primary.model != "equal_mean") & (primary.metric == "worst")]
    avg = primary[primary.model == "equal_mean"].set_index("metric")
    assert len(both) == 2
    checks = dict(positive_lower=avg.loc["worst", "lo"] > 0,
                  both_positive=(both["mean"] > 0).all(),
                  pooled_guard=avg.loc["pooled", "mean"] >= -1,
                  mae_guard=avg.loc["mae", "mean"] <= 1)
    return dict(success=all(checks.values()), **{k: bool(v) for k, v in checks.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    m = pd.read_csv(out / "selected.csv")
    assert m.groupby("assay").donor_id.nunique().to_dict() == dict(zip(ASSAYS, [12, 36]))
    assert m.donor_id.nunique() == 48 and len(m) == 18725 and np.isclose(m.mass.sum(), 212256)
    scores = {}
    for model in ["geneformer", "scgpt"]:
        folder = out / model
        pd.testing.assert_frame_equal(pd.read_csv(folder / "metadata.csv"), m)
        plan = json.loads((folder / "selection.json").read_text())
        data = design(m, plan["classes"])
        with np.load(folder / "predictions.npz") as f:
            assert list(f["seeds"]) == SEEDS
            a = {arm: compute(f[arm], **data) for arm in f.files if arm != "seeds"}
        a["rule"] = a[plan["deployment_rule"]]
        a["pilot"] = a[plan["choice"]]
        scores[model] = a
    left, right = scores.values()
    assert left.keys() == right.keys()
    scores["equal_mean"] = {arm: {k: (v + right[arm][k]) / 2 for k, v in stats.items()}
                            for arm, stats in left.items()}
    rows, diffs = summaries(scores)
    rows.to_csv(out / "scores.csv", index=False)
    diffs.to_csv(out / "paired.csv", index=False)
    verdict = decision(diffs)
    print(verdict)
    (out / "decision.json").write_text(json.dumps(verdict, indent=2))
    keys = ["worst", "pooled", "mae", "v2", "v3", "beta_annotation", "beta_pred", "beta_distortion"]
    print(rows.pivot_table(index=["model", "arm"], columns="metric", values="mean")[keys].round(3))
    print(diffs.loc[(diffs.reference == "lc") & (diffs.arm == "rule") & diffs.metric.isin(keys),
                    ["model", "metric", "mean", "lo", "hi"]].round(3))


if __name__ == "__main__":
    main()
