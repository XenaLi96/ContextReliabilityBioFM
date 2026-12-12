"""Fit a projection switch without any input from the deployment cohort."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from run_ag2_support_projection import assay_basis, project
from run_alphagenome2_paper_recipe import support_table


@dataclass
class ProjectionSwitch:
    scaler: StandardScaler
    basis: np.ndarray
    diagnostics: dict
    validation: list

    @property
    def enabled(self):
        return self.diagnostics["enable"]

    def transform(self, x):
        """Standardize individually using frozen training statistics."""
        z = self.scaler.transform(x).astype(np.float32)
        return project(z, self.basis) if self.enabled else z


def inner_splits(source, axis, deployment):
    """Yield positional indices local to source, never to a global table."""
    if deployment == "unseen_dataset":
        for idx in source.groupby(axis, sort=True).indices.values():
            inner = np.flatnonzero(~source.donor_id.isin(source.donor_id.iloc[idx]))
            yield inner, idx
    elif deployment == "observed":
        if source.donor_id.nunique() >= 3:
            yield from GroupKFold(3).split(source, groups=source.donor_id)
    else:
        raise ValueError(deployment)


def ridge_predict(x, valid, source, axis):
    """LC-balanced weighted least squares with a scale-adaptive ridge penalty."""
    y, names = pd.factorize(source.label, sort=True)
    count = source.groupby(["label", axis]).label.transform("size").to_numpy()
    w = 1. / count
    w /= w.sum()
    z = np.asarray(x, dtype=np.float64)
    center = w @ z
    xc = z - center
    xtw = xc.T * w
    gram = xtw @ xc
    gram.flat[::len(gram)+1] += max(1e-8, np.trace(gram)/len(gram))
    target = np.eye(len(names))[y]
    beta = solve(gram, xtw @ target, assume_a="pos")
    return np.asarray(names)[((valid - center) @ beta + w @ target).argmax(1)]


def distortion(z, source, basis, table):
    ratios = []
    for _, g in table[table.supported_cell].groupby("context"):
        if len(g) < 2:
            continue
        means = []
        for row in g.itertuples():
            subset = source[(source.assay == row.context) & (source.label == row.label)]
            means.append(np.mean([z[v.index].mean(0, dtype=float)
                                  for _, v in subset.groupby("donor_id")], axis=0))

        i, j = np.triu_indices(len(means), 1)
        delta = np.asarray(means)[i] - np.asarray(means)[j]
        ratios.append([np.square(delta @ basis.T).sum(1).mean(), np.square(delta).sum(1).mean()])
    num, den = np.sum(ratios, axis=0) if ratios else (0., 0.)
    return (float(num / den) if den > 0 else None), len(ratios)


def source_trials(x, source, axis, deployment):
    eligible = support_table(source, axis)
    eligible = eligible[eligible.supported_cell]
    records = []
    for fold, (idx, val) in enumerate(inner_splits(source, axis, deployment)):
        train, test = source.iloc[idx], source.iloc[val]
        if not len(train) or train.label.nunique() < 2:
            continue
        if set(train.donor_id) & set(test.donor_id):
            raise ValueError("Donor overlap in validation")
        stats = train.groupby("label").donor_id.agg(["size", "nunique"])
        labels = stats.index[(stats["size"] >= 20) & (stats["nunique"] >= 5)]
        cells = eligible[eligible.label.isin(labels) & eligible.context.isin(test[axis])]
        if deployment == "observed":
            cells = cells[cells.context.isin(train[axis])]
        if cells.empty:
            continue
        scaler = StandardScaler()
        a = scaler.fit_transform(x[idx]).astype(np.float32)
        b = scaler.transform(x[val]).astype(np.float32)
        basis, _ = assay_basis(a, train)
        if not len(basis):
            continue
        raw = ridge_predict(a, b, train, axis)
        proj = ridge_predict(project(a, basis), project(b, basis), train, axis)
        counts = test.groupby([axis, "label"]).indices
        for row in cells.itertuples():
            at = counts.get((row.context, row.label))
            if at is None:
                continue
            records.append(dict(context=row.context, label=row.label, fold=fold,
                                n=len(at), donors=test.donor_id.iloc[at].nunique(),
                                rank=len(basis), raw=int((raw[at] == row.label).sum()),
                                proj=int((proj[at] == row.label).sum())))
    if not records:
        return []
    # Donors belong to exactly one validation fold per context.
    total = pd.DataFrame(records).groupby(["context", "label"])[["n", "donors", "raw", "proj"]].sum()
    total = total[(total.n >= 20) & (total.donors >= 5)].copy()
    for key in ["raw", "proj"]:
        total[key] /= total.n
    return total.reset_index().to_dict("records")


def decide(cells):
    out = dict(enable=False, validation_cells=len(cells), reason="insufficient_validation")
    if len({g["context"] for g in cells}) < 2 or len({g["label"] for g in cells}) < 2:
        return out
    a, b = np.asarray([[g["raw"], g["proj"]] for g in cells], dtype=float).T
    if not np.isfinite([a, b]).all():
        raise ValueError("Non-finite recalls")
    k = (len(a)+3)//4
    tail = float((np.sort(b)[:k] - np.sort(a)[:k]).mean())
    avg, low = float((b-a).mean()), float((b-a).min())
    out.update(tail_gain=tail, mean_gain=avg, worst_change=low)
    if low < -.10 - 1e-12:
        out["reason"] = "label_harm"
    elif avg < -.01 - 1e-12:
        out["reason"] = "macro_harm"
    elif tail < .01 - 1e-12:
        out["reason"] = "no_tail_gain"
    else:
        out.update(enable=True, reason="passed")
    return out


def fit_projection_switch(x, metadata, axis, deployment, policy="validation"):
    """Fit on raw source features and source metadata only, before head fitting."""
    if policy not in ("validation", "challenge"):
        raise ValueError("Unknown policy")
    if axis not in ("assay", "dataset_id") or deployment not in (
            "observed", "unseen_assay", "unseen_dataset"):
        raise ValueError("Unknown deployment or axis")
    if deployment != "observed" and (axis == "assay") != (deployment == "unseen_assay"):
        raise ValueError("Deployment does not match the holdout axis")
    keys = ["donor_id", "assay", "label"] + (["dataset_id"] if axis == "dataset_id" else [])
    m = metadata[keys].reset_index(drop=True).copy()
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(m) != len(x) or not np.isfinite(x).all() or len(x) == 0:
        raise ValueError("Invalid or unpaired source data")
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    empty = np.empty((0, x.shape[1]), dtype=float)
    info = dict(enable=False, geometric=False, rank=0, validation_cells=0)
    for k in keys:
        m[k] = m[k].fillna("unknown").astype(str).str.strip()
        if m[k].str.lower().isin(["", "unknown", "nan"]).any():
            return ProjectionSwitch(scaler, empty, dict(info, reason="missing_metadata"), [])
    m["cell_index"] = np.arange(len(m))
    basis, tab = assay_basis(z, m)
    info["rank"] = len(basis)
    cells = []
    if not len(basis):
        info["reason"] = "no_basis"
    elif deployment == "unseen_assay":
        info["reason"] = "unseen_assay"
    elif policy == "challenge":
        if deployment == "unseen_dataset":
            from projection_challenge import missing_pair_trials, challenge_rule
            cells = missing_pair_trials(x, m)
            info.update(challenge_rule(cells))
        else:
            info["reason"] = "observed"
    else:
        if deployment == "unseen_dataset":
            loss, count = distortion(z, m, basis, tab)
            info.update(distance_removed=loss, assays=count,
                        geometric=count >= 2 and loss is not None and loss <= .1)
        cells = source_trials(x, m, axis, deployment)
        info.update(decide(cells))
    return ProjectionSwitch(scaler, basis, info, cells)
