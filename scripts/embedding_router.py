"""Single-embedding routing: no target examples and no candidate head fits."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from auto_sca import ERM, LC, SCA, Plan
from projection_switch import ProjectionSwitch

X_KEYS = ("near", "near_q10", "near_q90", "spread", "neighbor_gap", "hub",
          "rank_ratio", "top", "norm_cv", "pair_rms")
ANNOTATED_KEYS = ("within", "across", "drop", "tail_drop", "across_floor", "within_floor")


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)


def xy(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite training embedding matrix")
    return x


def geometry(z):
    """Subsample after standardizing. No access to metadata or model name."""
    rng = np.random.default_rng(328)
    indices = rng.choice(len(z), min(3072, len(z)), replace=False)
    a = z[indices]
    lengths = np.linalg.norm(a, axis=1)
    ncv = np.std(lengths)/max(np.mean(lengths), 1e-8)
    a = unit(a)
    u = a[:min(len(a), 512)]
    s = u @ a.T
    np.fill_diagonal(s, 0)
    rms = np.sqrt(np.sum(s*s)/(len(u)*(len(a)-1)))
    np.fill_diagonal(s, -np.inf)
    k = min(len(a)-1, 10)
    ids = np.argpartition(s, -k, axis=1)[:, -k:]
    near = np.take_along_axis(s, ids, axis=1)
    density = near.mean(1)
    counts = np.bincount(ids.ravel(), minlength=len(a))
    gram = np.asarray(u @ u.T, dtype=np.float64)
    eig = np.linalg.eigvalsh(gram)
    d = dict(near=density.mean(), near_q10=np.quantile(density,.1),
             near_q90=np.quantile(density,.9), spread=density.std(),
             neighbor_gap=np.ptp(near, axis=1).mean(),
             hub=counts.std()/max(counts.mean(), 1e-8),
             rank_ratio=eig.sum()**2/max(eig@eig, 1e-12)/len(u),
             top=eig[-1]/max(eig.sum(), 1e-12), norm_cv=ncv, pair_rms=rms)
    return {k: float(v) for k, v in d.items()}


def embedding_vote(x_train):
    """Unconstrained X-only diagnostic; enforce support separately before fitting."""
    z = StandardScaler().fit_transform(xy(x_train))
    f = geometry(z)
    return (SCA if f["near"] < .5 else LC), f


def eligible(m, axis):
    groups = m.groupby([axis, "label"], sort=True).indices
    ids = m.donor_id.to_numpy()
    return {k: ix for k, ix in groups.items() if len(ix) >= 20 and len(set(ids[ix])) >= 5}


def retrieval(z, m, axis, groups):
    """Paired retrieval on the same label vocabulary in each context pair."""
    rng = np.random.default_rng(951)
    donors = m.donor_id.to_numpy()
    labels = m.label.to_numpy()
    x = unit(z)
    by_context = {}
    for c, label in groups:
        by_context.setdefault(c, set()).add(label)

    def sample(ix, n):
        return ix if len(ix) <= n else rng.choice(ix, n, replace=False)

    pairs = []
    for a, left in by_context.items():
        for b, right in by_context.items():
            shared = sorted(left & right)
            if a == b or len(shared) < 2:
                continue
            # Same number of references per label within and across contexts.
            budget = {y: min(128, len(groups[a, y]), len(groups[b, y])) for y in shared}
            query = np.concatenate([sample(groups[a, y], 64) for y in shared])
            hits = []
            for c in (a, b):
                ref = np.concatenate([sample(groups[c, y], budget[y]) for y in shared])
                sim = x[query] @ x[ref].T
                sim[donors[query, None] == donors[ref]] = -np.inf
                valid = np.isfinite(sim.max(1))
                same = labels[ref[sim.argmax(1)]] == labels[query]
                hits.append(np.where(valid, same.astype(float), np.nan))
            for label in shared:
                keep = (labels[query] == label) & np.isfinite(hits).all(axis=0)
                if keep.any():
                    pairs.append([h[keep].mean() for h in hits])
    if not pairs:
        return dict.fromkeys(ANNOTATED_KEYS, 0.) | {"comparisons": 0}
    a, b = np.array(pairs).T
    return dict(within=float(a.mean()), across=float(b.mean()), drop=float((a-b).mean()),
                tail_drop=float(np.quantile(a-b, .9)), across_floor=float(np.quantile(b,.1)),
                within_floor=float(np.quantile(a,.1)), comparisons=len(a))


def geometry_choice(f, rule):
    if rule not in ("embedding", "retrieval"):
        raise ValueError("Unknown geometry rule")
    if f.get("missing"):
        return ERM, "missing_metadata"
    if not f["admissible"]:
        return LC, "insufficient_conditional_support"
    if f["near"] <= 0 and f["pair_rms"] < 1e-10:
        return LC, "no_variation"
    if rule == "embedding":
        return (SCA, "diffuse") if f["near"] < .5 else (LC, "compact")
    if f["comparisons"] and f["within"] >= .70 and f["drop"] >= .05:
        return SCA, "cross_context_retrieval_loss"
    return LC, "no_clear_retrieval_loss"


def choose_embedding(x_train, train_meta, axis, *, rule="embedding"):
    """X-only score by default; training metadata is a hard eligibility gate."""
    if axis not in ("dataset_id", "assay") or rule not in ("embedding", "retrieval"):
        raise ValueError("Unknown context axis or rule")
    x = xy(x_train)
    if len(x) != len(train_meta):
        raise ValueError("Mispaired training rows")
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    pre = ProjectionSwitch(scaler, np.empty((0, x.shape[1])),
                           dict(enable=False, rank=0, reason="off"), [])
    f = geometry(z)
    f["x_only"] = SCA if f["near"] < .5 else LC
    m = train_meta.reindex(columns=["label", "donor_id", axis]).reset_index(drop=True)
    for k in m:
        m[k] = m[k].astype(object).fillna("").astype(str).str.strip()
        if m[k].str.lower().isin(["", "unknown", "nan", "none", "<na>"]).any():
            f["missing"] = True
    if m.label.nunique() < 2 or m.label.str.lower().isin(["", "unknown", "nan", "none", "<na>"]).any():
        raise ValueError("Need at least two valid training labels")
    groups = eligible(m, axis) if not f.get("missing") else {}
    f["admissible"] = len({label for _, label in groups}) < len(groups)
    if rule == "retrieval":
        f.update(retrieval(z, m, axis, groups))
    return Plan(*geometry_choice(f, rule), pre, f, {})
