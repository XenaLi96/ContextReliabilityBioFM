"""Select a single head from source descriptors, without training candidate heads."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

from sca_entry import fit_sca_entry
from projection_switch import ProjectionSwitch

ERM, LC, SCA = METHODS = ("erm_mlp", "label_context_reweight", "sca_lite")
FEATURES = ["observed", "study", "projected", "donors", "labels", "contexts", "ess",
            "coverage", "shared", "supported_mass", "shift", "conflict", "separation",
            "donor_noise", "imbalance", "energy"]


def describe(z, m, axis, deployment, projected):
    """No learned probe. Give each donor equal weight within a label/context."""
    groups = m.groupby(["label", axis], sort=True).indices
    sizes = np.array([len(ix) for ix in groups.values()], dtype=float)
    # Normalized effective sample size of inverse-frequency group weights.
    ess = len(groups)**2 / (sizes.sum() * (1/sizes).sum())
    by_label, by_context = {}, {}
    means, noise = {}, {}
    for (label, context), ix in groups.items():
        if len(ix) < 20:
            continue
        donors = m.iloc[ix].groupby("donor_id").indices
        if len(donors) < 5:
            continue
        v = np.stack([z[ix[p]].mean(0, dtype=float) for p in donors.values()])
        means[label, context] = v.mean(0)
        noise[label, context] = v.var(0, ddof=1).sum()/len(v)
        by_label.setdefault(label, []).append(context)
        by_context.setdefault(context, []).append(label)
    shared = {label for label, cs in by_label.items() if len(cs) >= 2}
    changes, ratios, margin, variation = [], [], [], []
    for (y, c), mu in means.items():
        others = [np.square(mu - means[k, c]).sum() for k in by_context[c] if k != y]
        if not others:
            continue
        sep = min(others)
        margin.append(sep/z.shape[1])
        variation.append(noise[y, c]/max(sep, 1e-12))
        if y not in shared or sep < 1e-12:
            continue
        corrected = [np.square(mu - means[y, d]).sum() - noise[y, c] - noise[y, d]
                     for d in by_label[y] if d != c]
        ratios.append(max(0., float(np.mean(corrected)))/sep)
        changes.append(y)
    # Participation ratio of donor-equal class/context means. No model IDs.
    energy = 0.
    if len(means) > 1:
        v = np.stack(list(means.values()))
        v -= v.mean(0)
        gram = v @ v.T
        energy = np.trace(gram)**2 / max(np.square(gram).sum(), 1e-12) / len(v)
    return dict(observed=int(deployment == "observed"), study=int(deployment == "unseen_dataset"),
                projected=int(projected), donors=m.donor_id.nunique(), labels=m.label.nunique(),
                contexts=m[axis].nunique(), ess=float(ess), coverage=len(means)/len(groups),
                shared=len(shared), comparable=len(set(changes)),
                supported_mass=sum(len(groups[k]) for k in means if k[0] in shared)/len(m),
                shift=float(np.median(ratios)) if ratios else 0.,
                conflict=float(np.mean(np.array(ratios) > .25)) if ratios else 0.,
                separation=float(np.median(margin)) if margin else 0.,
                donor_noise=float(np.median(variation)) if variation else 0.,
                imbalance=float(sizes.max()/sizes.min()), energy=float(energy))


def direct(f):
    if f["contexts"] < 2 or f["donors"] < 2:
        return ERM, "insufficient_contexts_or_donors"
    if f["comparable"] >= 2 and f["shared"] >= 2 and f["conflict"] >= .25:
        return SCA, "supported_conditional_shift"
    if f["ess"] < .80:
        return LC, "uneven_label_context_counts"
    return ERM, "limited_reweighting_effect"

class HistoricalSelector:
    """Fit offline on an independent catalog, once for each preprocessing policy."""

    def __init__(self, history):
        self.models = {}
        for name in (LC, SCA):
            h = history[history.shared.gt(0)] if name == SCA else history
            if len(h) < 6 or h["row"].nunique() < 2:
                continue
            weights = 1. / h.groupby("row")["row"].transform("size")
            forest = ExtraTreesRegressor(n_estimators=128, max_depth=3, min_samples_leaf=3,
                                         random_state=20261212, n_jobs=1)
            self.models[name] = forest.fit(h[FEATURES].to_numpy(), h[name].clip(-.20, .20),
                                           sample_weight=weights.to_numpy())

    def choose(self, f):
        if f.get("missing") or f["contexts"] < 2 or f["donors"] < 2:
            return ERM, "insufficient_metadata_or_support", {}
        scores = {ERM: 0.}
        x = np.array([[f[k] for k in FEATURES]])
        for name, model in self.models.items():
            if name == SCA and not f["shared"]:
                continue
            scores[name] = float(model.predict(x)[0])
        if len(scores) == 1:
            return (*direct(f), {})
        threshold = max(scores.values()) - .005
        return next(k for k in METHODS if scores.get(k, -np.inf) >= threshold), "history", scores


@dataclass
class Plan:
    method: str
    reason: str
    preprocessing: ProjectionSwitch
    features: dict
    estimated_gains: dict

    def transform(self, x):
        return self.preprocessing.transform(x)


def choose_sca(x_train, train_meta, axis, deployment, *, projection=False, selector=None):
    """Make a single choice before head training. No deployment samples or model ID."""
    if axis not in ("assay", "dataset_id") or deployment not in (
            "observed", "unseen_assay" if axis == "assay" else "unseen_dataset"):
        raise ValueError("Deployment does not match axis")
    x = np.asarray(x_train, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or len(x) != len(train_meta):
        raise ValueError("Expected paired finite training data")
    if not isinstance(projection, bool):
        raise ValueError("projection must be a boolean (study-only rule or off)")
    keys = ["label", "donor_id", axis]
    m = train_meta.reindex(columns=keys).astype(object).reset_index(drop=True)
    invalid = []
    for key in keys:
        m[key] = m[key].fillna("").astype(str).str.strip()
        if m[key].str.lower().isin(["", "unknown", "nan", "none", "<na>"]).any():
            invalid.append(key)
    if "label" in invalid or m.label.nunique() < 2:
        raise ValueError("Need at least two valid training labels")
    if projection and not invalid:
        gate = fit_sca_entry(x, train_meta, axis, deployment, policy="study_only")
    else:
        gate = ProjectionSwitch(StandardScaler().fit(x), np.empty((0, x.shape[1])),
                                dict(enable=False, rank=0, reason="off"), [])
    if invalid:
        return Plan(ERM, "missing_metadata", gate, {"missing": invalid}, {})
    f = describe(gate.transform(x), m, axis, deployment, gate.enabled)
    if selector is None:
        return Plan(*direct(f), gate, f, {})
    method, why, gains = selector.choose(f)
    return Plan(method, why, gate, f, gains)
