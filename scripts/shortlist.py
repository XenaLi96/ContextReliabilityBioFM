"""One 3-epoch source-only tournament followed by one fresh full fit."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from run_alphagenome2_paper_recipe import support_table
from run_paper_projection import BASE, LC, SCA, assay_basis, paper_args, project

PILOT = 20261212
ARMS = {"lc": (LC, False), "erm": (BASE, False), "align": (SCA, False),
        "lc_p": (LC, True), "align_p": (SCA, True)}


def _groups(y, donor, context, idx):
    return [g for c in np.unique(context[idx])
            if len(g := idx[context[idx] == c]) >= 20
            and len(np.unique(y[g])) >= 2 and len(np.unique(donor[g])) >= 2]


def partition(meta, axis, deployment):
    """Choose one split by metadata, not performance. Indices are positional."""
    if axis not in ("assay", "dataset_id") or deployment not in (
            "observed", "unseen_assay" if axis == "assay" else "unseen_dataset"):
        raise ValueError("Inconsistent deployment")
    y, d, c = (pd.factorize(meta[k], sort=True)[0] for k in ("label", "donor_id", axis))
    n = len(y)
    observed = deployment == "observed"
    if len(np.unique(d)) < 4:
        return None
    if observed:
        proposals = GroupShuffleSplit(n_splits=12, test_size=.25, random_state=PILOT)
        subsets = (te for _, te in proposals.split(y, groups=d))
    else:
        groups = _groups(y, d, c, np.arange(n))
        subsets = (np.concatenate(v) for size in (2, 1) for v in combinations(groups, size))
    best, answer = None, None
    for val in subsets:
        tr = np.flatnonzero(~np.isin(d, np.unique(d[val])))
        if len(tr)*2 < n or len(np.unique(d[tr])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        if observed:
            val = val[np.isin(c[val], np.unique(c[tr]))]
        groups = _groups(y, d, c, val)
        if not groups:
            continue
        val = np.sort(np.concatenate(groups))
        if any(np.intersect1d(y[g], y[tr]).size < 2 for g in groups):
            continue
        key = (min(len(groups), 2), len(np.unique(y[tr])), min(2, len(np.unique(c[tr]))),
               -abs(len(val)/n-.25), len(tr))
        if best is None or key > best:
            best, answer = key, (tr, val)
    return answer


def errors(y, p, donors, k):
    """Donor-equal absolute fraction error using a fixed label vocabulary."""
    d = pd.factorize(donors)[0]
    n = d.max()+1
    true, pred = [np.bincount(d*k+v, minlength=n*k).reshape(n, k) for v in (y, p)]
    return float((np.abs(pred-true)/true.sum(1, keepdims=True)).mean())


def quality(y, pred, donors, groups, k):
    def ba(idx):
        sizes = np.bincount(y[idx])
        correct = np.bincount(y[idx][y[idx] == pred[idx]], minlength=len(sizes))
        return float(np.mean(correct[sizes > 0]/sizes[sizes > 0]))
    worst = min(ba(g) for g in groups)
    avg = ba(np.arange(len(y)))
    mae = errors(y, pred, donors, k)
    return dict(worst=worst, avg=avg, mae=mae, score=(worst+avg)/2-mae)


def choose(metrics, *, guard=True, projection=True):
    if not metrics:
        return "lc"
    base = metrics["lc"]
    winner = "lc"
    for a in ARMS:
        if a not in metrics or (not projection and ARMS[a][1]):
            continue
        v = metrics[a]
        if guard and (v["worst"] < base["worst"]+.01 or v["avg"] < base["avg"]-.01
                      or v["mae"] > base["mae"]+.01):
            continue
        if v["score"] > metrics[winner]["score"] + 1e-12:
            winner = a
    return winner


def prepare(x, m, axis):
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    basis, _ = assay_basis(z, m)
    align = bool(support_table(m, axis).alignment_admissible.any())
    return scaler, z, basis, align


def eligible(arm, rank, align):
    method, projected = ARMS[arm]
    return (not projected or rank > 0) and (method != SCA or align)


def pilot(x_train, meta, axis, deployment, *, fitter=None):
    """Inputs are the outer *source* only. No target data or target identity."""
    from paper_projection_fit import train, tr
    x = np.asarray(x_train, dtype=np.float32)
    if x.ndim != 2 or len(x) != len(meta) or not np.isfinite(x).all():
        raise ValueError("Invalid features")
    m = meta.reset_index(drop=True)
    for key in {"label", "assay", "donor_id", axis}:
        if m[key].isna().any() or m[key].astype(str).str.lower().isin(["", "unknown"]).any():
            raise ValueError("Missing source metadata")
    if m.label.nunique() < 2 or not m.cell_index.is_unique:
        raise ValueError("Need a labeled source with unique cells")
    pair = partition(m, axis, deployment)
    plan = dict(n=len(x), n_fit=0, n_val=0, bins=0, rank=0, metrics={}, choice="lc",
                reason="no_validation", pilot_epochs=3)
    if pair is None:
        return plan
    fit, val = pair
    source, valid = m.iloc[fit], m.iloc[val]
    assert set(source.donor_id).isdisjoint(valid.donor_id)
    if deployment != "observed":
        assert set(source[axis]).isdisjoint(valid[axis])
    scaler, a, basis, align = prepare(x[fit], source, axis)
    b = scaler.transform(x[val])
    if len(basis):
        pa, pb = project(a, basis), project(b, basis)
    cfg = paper_args(tr, axis, "cuda")
    cfg.epochs = 3
    labels = pd.Index(sorted(m.label.unique()))
    y = labels.get_indexer(valid.label)
    groups = list(valid.groupby(axis).indices.values())
    plan.update(n_fit=len(fit), n_val=len(val), bins=len(groups), rank=len(basis),
                n_fit_donors=source.donor_id.nunique(), n_val_donors=valid.donor_id.nunique())
    for arm, (method, projected) in ARMS.items():
        if not eligible(arm, len(basis), align):
            continue
        z, v = (pa, pb) if projected else (a, b)
        pred = (fitter or train)(z, v, source, axis, method, PILOT, cfg, False)
        ids = labels.get_indexer(pred)
        if len(ids) != len(y) or (ids < 0).any():
            raise ValueError("Invalid validation predictions")
        plan["metrics"][arm] = quality(y, ids, valid.donor_id, groups, len(labels))
    plan["choice"] = choose(plan["metrics"])
    plan["reason"] = "switch" if plan["choice"] != "lc" else "retain_lc"
    return plan
