"""Fit a historical geometry score offline; deploy without candidate fits."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from auto_sca import ERM, LC, SCA
from embedding_router import X_KEYS, choose_embedding, embedding_vote


class GeometryCalibration:
    """Fit once on an independent source catalog. Gains are fractions, not pp."""

    def __init__(self, history):
        self.model = None
        if history.tissue.nunique() < 2:
            return
        x = history[list(X_KEYS)].to_numpy(dtype=float)
        y = (history["align"] - history.base).clip(-.10, .10)
        w = 1/history.groupby("tissue").tissue.transform("size").to_numpy(dtype=float)
        w /= w.sum()
        self.mean = w @ x
        self.sd = np.maximum(np.sqrt(w @ np.square(x-self.mean)), 1e-6)
        self.model = Ridge(alpha=1., solver="cholesky").fit((x-self.mean)/self.sd, y,
                                                           sample_weight=w)

    def score(self, features):
        if self.model is None:
            return 0.
        x = np.asarray([[features[k] for k in X_KEYS]], dtype=float)
        return float(self.model.predict((x-self.mean)/self.sd)[0])

    def vote(self, x_train):
        """Only the raw source embedding. An unconstrained score, not permission."""
        _, f = embedding_vote(x_train)
        gain = self.score(f)
        return (SCA if gain > .005 else LC), gain

    def plan(self, x_train, train_meta, axis):
        """Enforce the training support mask before enabling the selected head."""
        plan = choose_embedding(x_train, train_meta, axis)
        if plan.reason in ("missing_metadata", "insufficient_conditional_support", "no_variation"):
            return plan
        gain = self.score(plan.features)
        plan.method = SCA if gain > .005 else LC
        plan.reason = "calibrated_geometry" if self.model is not None else "insufficient_history"
        plan.estimated_gains = {SCA: gain, LC: 0.}
        return plan


class ThreeWayGeometry(GeometryCalibration):
    """Sensitivity including an unweighted head, with LC as default."""

    def __init__(self, history):
        super().__init__(history[history.admissible])
        self.erm = GeometryCalibration(history.assign(align=history.erm))

    def action(self, f, admissible):
        gains = {LC: 0., ERM: self.erm.score(f)}
        if admissible:
            gains[SCA] = self.score(f)
        best = max(gains, key=gains.get)
        return (best if gains[best] > .005 else LC), gains

    def vote(self, x_train):
        _, f = embedding_vote(x_train)
        return self.action(f, True)

    def plan(self, x_train, train_meta, axis):
        plan = choose_embedding(x_train, train_meta, axis)
        if plan.reason in ("missing_metadata", "no_variation"):
            return plan
        plan.method, plan.estimated_gains = self.action(plan.features, plan.features["admissible"])
        plan.reason = "three_way_geometry"
        return plan
