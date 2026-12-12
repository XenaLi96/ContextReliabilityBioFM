"""Fit assay directions that repeat across source labels and distinct donors."""
from itertools import combinations

import numpy as np
from sklearn.preprocessing import StandardScaler

from projection_switch import ProjectionSwitch
from run_ag2_support_projection import assay_basis


def cross_products(left, right, size):
    """Mean dot product across distinct IDs, full and every donor deletion.

    Keys are local integer donor IDs. No individual receives more weight
    because they contributed more cells. Index 0 is the full estimate.
    """
    i, j = np.array(list(left)), np.array(list(right))
    gram = np.stack(list(left.values())) @ np.stack(list(right.values())).T
    mask = i[:, None] != j[None, :]
    gram[~mask] = 0
    def totals(a):
        omit = np.zeros(size+1)
        omit[i+1] += a.sum(axis=1)
        omit[j+1] += a.sum(axis=0)
        return a.sum() - omit

    counts = totals(mask)
    if np.any(counts <= 0):
        raise ValueError("Insufficient distinct donors")
    return totals(gram) / counts


def agreement(groups, size):
    """Minimum average agreement of any label, with/without deleting one ID."""
    if len(groups) < 2:
        raise ValueError("Agreement requires more than one label")
    values = np.zeros((len(groups), size+1))
    for i, j in combinations(range(len(groups)), 2):
        a, b = groups[i]
        c, d = groups[j]
        contrast = (cross_products(a, c, size) + cross_products(b, d, size)
                    - cross_products(a, d, size) - cross_products(b, c, size))
        values[i] += contrast
        values[j] += contrast
    values /= len(groups)-1
    return float(values[:, 0].min()), float(values[:, 1:].min())


def orthogonal_rows(rows, dim):
    if not rows:
        return np.empty((0, dim))
    _, sigma, vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    return vt[sigma > max(vt.shape)*np.finfo(float).eps*sigma.max()]


def bases(z, metadata, *, individual=False):
    """Return the full, pooled and donor-replicated spaces, plus audit records."""
    z = np.asarray(z)
    f = metadata.reset_index(drop=True)
    for key in ["label", "assay", "donor_id"]:
        if f[key].isna().any() or f[key].astype(str).str.strip().str.lower().isin(
                ["", "unknown", "nan"]).any():
            raise ValueError("Unknown training identifier")
    if z.ndim != 2 or len(z) != len(f) or not np.isfinite(z).all():
        raise ValueError("Invalid training features")
    full, support = assay_basis(z, f)
    active = support[support.alignment_admissible]
    eligible = {a: set(g.label) for a, g in active.groupby("context")}
    ids = f.donor_id.astype(str)
    unique = {d: j for j, d in enumerate(sorted(ids.unique()))}
    centers = {}
    for (assay, label), g in f.groupby(["assay", "label"]):
        if label in eligible.get(assay, set()):
            centers[assay, label] = {
                unique[str(d)]: z[block.index].mean(0, dtype=float)
                for d, block in g.groupby("donor_id")}
    raw, passed, audit = [], [], []
    for a, b in combinations(sorted(eligible), 2):
        shared = sorted(eligible[a] & eligible[b])
        if not shared:
            continue
        record = dict(a=a, b=b, labels=len(shared), accepted=False, reason="single_label")
        audit.append(record)
        if len(shared) < 2:
            continue
        groups = [(centers[a, y], centers[b, y]) for y in shared]
        delta = np.stack([np.mean(list(u.values()), axis=0) - np.mean(list(v.values()), axis=0)
                          for u, v in groups])
        norm = np.linalg.norm(delta, axis=1)
        if min(norm) <= 1e-12:
            record.update(reason="zero_shift")
            continue
        direction = (delta/norm[:, None]).mean(0)
        if np.linalg.norm(direction) <= 1e-12:
            record.update(reason="cancelled")
            continue
        rows = delta if individual else [direction]
        raw.extend(rows)
        before, after = agreement(groups, len(unique))
        # Only a numerical zero tolerance; no strength fitted to endpoints.
        eps = 1e-12*max(1., float(max(norm)**2))
        ok = bool(min(before, after) > eps)
        record.update(accepted=ok, minimum=before, deletion_min=after,
                      reason="accepted" if ok else "discordant" if before <= eps else "unstable")
        if ok:
            passed.extend(rows)
    names = ("span", "stable_span") if individual else ("pooled", "replicated")
    return {"erm": full[:0], "assay": full, names[0]: orthogonal_rows(raw, z.shape[1]),
            names[1]: orthogonal_rows(passed, z.shape[1])}, audit


def fit_replicated(x, metadata):
    """Train-only interface. At inference transform() takes just features."""
    scaler = StandardScaler()
    z = scaler.fit_transform(np.asarray(x, dtype=np.float32))
    options, records = bases(z, metadata)
    basis = options["replicated"]
    return ProjectionSwitch(scaler, basis, dict(enable=bool(len(basis)), rank=len(basis),
                            full_rank=len(options["assay"])), records)
