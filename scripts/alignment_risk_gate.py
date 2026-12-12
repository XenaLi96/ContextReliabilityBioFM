"""Source-only alignment risk. Calibration is offline, never on target scores."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import StandardScaler

from auto_sca import LC, SCA
from embedding_router import X_KEYS, choose_embedding, geometry, unit, xy


@dataclass(frozen=True)
class RiskVote:
    enabled: bool
    reason: str
    risk: float
    utility: float
    mean_gain: float
    effective_tissues: float
    stability: float


def sensitivity(x_train):
    """Unlabeled diagnostic only: fractional 10-neighbor turnover after deleting PC1."""
    z = StandardScaler().fit_transform(xy(x_train))
    if len(z) < 21:
        return 1.
    sample = np.random.default_rng(328).choice(len(z), min(2048, len(z)), replace=False)
    a = z[sample].astype(float)
    a -= a.mean(0)
    w, v = np.linalg.eigh(a.T @ a)
    if w[-1] < 1e-10 or w[-2:-1].sum() <= 1e-10*w[-1]:
        return 1.
    pc = v[:, -1]
    b = a - np.outer(a @ pc, pc)

    def neighbors(q):
        u = unit(q)
        sim = u[:512] @ u.T
        np.fill_diagonal(sim, -np.inf)
        return np.argpartition(sim, -10, axis=1)[:, -10:]

    before, after = neighbors(a), neighbors(b)
    retained = (before[:, :, None] == after[:, None, :]).any(axis=2)
    return float(1. - retained.mean())


class AlignmentRiskGate:
    """History must be independent, paired, support-eligible, BA on a 0-1 scale."""

    def __init__(self, history):
        h = history.loc[history.admissible.eq(True)].reset_index(drop=True)
        x = h[list(X_KEYS)].to_numpy(dtype=float)
        outcome = h[["align", "base"]].to_numpy(dtype=float)
        if (not np.isfinite(x).all() or not np.isfinite(outcome).all() or
                (outcome < 0).any() or (outcome > 1).any() or h.tissue.isna().any()):
            raise ValueError("Invalid historical features or paired BA fractions")
        tissue, ids = np.unique(h.tissue.to_numpy(str), return_inverse=True)
        self.n_tissues = len(tissue)
        if self.n_tissues < 3:
            return
        self.groups = np.eye(len(tissue))[ids.reshape(-1)]
        self.groups /= self.groups.sum(0)
        weights = self.groups.mean(1)
        self.mu = weights @ x
        self.sd = np.maximum(np.sqrt(weights @ np.square(x-self.mu)), 1e-6)
        self.train = (x-self.mu)/self.sd
        gain = np.clip(outcome[:, 0]-outcome[:, 1], -.10, .10)
        severe = gain <= -.02 + 1e-12
        self.targets = np.column_stack([severe, gain*(1.+severe), gain])

    def vote(self, x_train):
        """Decision consumes only this model's raw, frozen training matrix."""
        z = StandardScaler().fit_transform(xy(x_train))
        return self.score(geometry(z))

    def score(self, features):
        query = np.array([features[k] for k in X_KEYS], dtype=float)
        if not np.isfinite(query).all():
            raise ValueError("Non-finite geometry")
        if self.n_tissues < 3 or features["pair_rms"] <= 1e-10:
            reason = "insufficient_history" if self.n_tissues < 3 else "degenerate"
            return RiskVote(False, reason, np.nan, np.nan, np.nan, 0., 0.)
        distance = np.square(self.train - (query-self.mu)/self.sd).mean(axis=1)
        affinity = np.exp(-.5*np.minimum(distance, 1400))
        mass = affinity @ self.groups
        prior = self.groups.T @ self.targets
        local = (self.groups.T * affinity) @ self.targets
        n = self.n_tissues
        estimate = (local.sum(0) + prior.mean(0))/(mass.sum()+1)
        risk, utility, gain = map(float, estimate)
        # Exclude one tissue at a time from the evidence and its prior.
        deleted = (local.sum(0) - local + (prior.sum(0)-prior)/(n-1))
        deleted /= (1 + mass.sum()-mass)[:, None]
        stable = float(np.mean(deleted[:, 2] > 0))
        norm = mass / mass.sum()
        eff = float(1. / (norm @ norm))
        if eff < 2 - 1e-12:
            reason = "weak_neighbors"
        elif risk > .15:
            reason = "high_downside"
        elif utility <= 0:
            reason = "no_net_benefit"
        elif stable < 2/3:
            reason = "unstable"
        else:
            reason = "passed"
        return RiskVote(reason=="passed", reason, risk, utility, gain, eff, stable)

    def plan(self, x_train, train_meta, axis):
        """Training metadata can veto the X-only decision but cannot open the gate."""
        plan = choose_embedding(x_train, train_meta, axis)
        vote = self.score(plan.features)
        plan.features.update(risk_vote=vote.enabled, downside=vote.risk,
                             stability=vote.stability, utility=vote.utility)
        plan.estimated_gains = {LC: 0., SCA: vote.mean_gain}
        if not plan.features.get("admissible", False):
            plan.method = LC
            plan.reason = "insufficient_conditional_support"
        else:
            plan.method = SCA if vote.enabled else LC
            plan.reason = vote.reason
        return plan
