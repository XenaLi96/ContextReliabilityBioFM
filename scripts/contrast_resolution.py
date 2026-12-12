"""Donor-supported contrast resolution on frozen embeddings (experimental)."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn


@dataclass(frozen=True)
class Config:
    delta: float = .10
    min_cells: int = 20
    min_donors: int = 5
    folds: int = 3
    steps: int = 60
    lr: float = .002
    radius: float = .5
    ba_budget: float = .01

    def __post_init__(self):
        if not (0 < self.delta <= 1 and 0 <= self.ba_budget <= 1
                and self.folds >= 2 and self.min_cells >= 1 and self.min_donors >= 1
                and self.steps >= 1 and self.lr > 0 and self.radius > 0):
            raise ValueError("Invalid contrast-resolution configuration")


def response_weights(y, c, donor, mass, k, cfg):
    """Columns of M use equal-donor joint mass, then condition on true class."""
    f = pd.DataFrame(dict(y=y, c=c, d=donor, w=mass))
    if f.isna().any().any() or not np.isfinite(f.w).all() or (f.w <= 0).any():
        raise ValueError("Missing IDs or invalid source mass")
    if not f.y.between(0, k - 1).all() or not f.y.isin(range(k)).all():
        raise ValueError("Invalid class index")
    f["w"] /= f.groupby(["c", "d"]).w.transform("sum")
    groups = f.groupby(["c", "y"])
    weight = f.w / groups.w.transform("sum")
    stats = groups.d.agg(["size", "nunique"])
    keep = stats[(stats["size"] >= cfg.min_cells) & (stats["nunique"] >= cfg.min_donors)]
    rows = keep.index
    index = rows.get_indexer(pd.MultiIndex.from_frame(f[["c", "y"]]))
    return rows, index, weight.to_numpy()


def queries(rows):
    """(A, B, i, j): read out i while replacing j by i. Include both readouts."""
    lookup = {key: i for i, key in enumerate(rows)}
    contexts = sorted({c for c, _ in rows})
    pairs = {}
    for a, b in combinations(contexts, 2):
        common = sorted({i for c, i in rows if c == a and (b, i) in lookup})
        for i, j in combinations(common, 2):
            for x, z in ((a, b), (a, a), (b, b)):
                for u, v in ((i, j), (j, i)):
                    pairs[x, z, u, v] = (lookup[x, u], lookup[x, v],
                                         lookup[z, u], lookup[z, v], u)
    return pairs


def parts(response, query, midpoint=.5):
    """Binary composition paths embedded in K classes; no output renormalization."""
    ai, aj, bi, bj, i = query.T
    a1, a0 = response[ai, i], response[aj, i]
    b1, b0 = response[bi, i], response[bj, i]
    offset = midpoint * (a1 - b1) + (1 - midpoint) * (a0 - b0)
    gain = (a1 - a0 + b1 - b0) * .5
    return offset, gain


def risk(offset, gain, delta):
    """Exact max of the two absolute contrast errors divided by delta."""
    return offset.abs() / delta + (1 - gain).abs()


class Design:
    def __init__(self, y, c, donor, mass, k, cfg, device):
        rows, index, weight = response_weights(y, c, donor, mass, k, cfg)
        self.rows = rows
        self.keys = queries(rows)
        self.active = sorted({u for _, _, u, _ in self.keys})
        self.cross = sum(a != b for a, b, _, _ in self.keys)
        self.indices = torch.as_tensor(np.flatnonzero(index >= 0), device=device)
        self.groups = torch.as_tensor(index[index >= 0], device=device)
        self.weight = torch.as_tensor(weight[index >= 0], device=device)
        self.query = torch.as_tensor(list(self.keys.values()), device=device, dtype=torch.long)
        self.delta = cfg.delta

    def response(self, prob):
        values = prob[self.indices] * self.weight[:, None].to(prob.dtype)
        return prob.new_zeros(len(self.rows), prob.size(1)).index_add(0, self.groups, values)

    def loss(self, prob):
        if not self.cross:
            raise ValueError("No shared supported pair")
        return risk(*parts(self.response(prob), self.query), self.delta).amax()


def fit_correction(features, logits, design, cfg):
    """One shared linear residual, exact full-batch minimax objective, projected steps."""
    if not design.cross:
        raise ValueError("No supported comparison")
    x = torch.as_tensor(features, device=logits.device, dtype=logits.dtype).detach()
    z = logits.detach()
    w = z.new_zeros(x.size(1) + 1, z.size(1), requires_grad=True)
    allowed = z.new_zeros(1, z.size(1))
    allowed[:, design.active] = 1
    opt = torch.optim.Adam([w], lr=cfg.lr)
    best, trace = None, []
    for step in range(cfg.steps + 1):
        pred = (z + x @ w[:-1] + w[-1]).softmax(1)
        loss = design.loss(pred)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite CRL loss")
        value = loss.item()
        if best is None or value < min(trace):
            best = w.detach().clone()
        trace.append(value)
        if step == cfg.steps:
            break
        opt.zero_grad()
        loss.backward()
        with torch.no_grad():
            w.grad.mul_(allowed)
            opt.step()
            w.mul_(cfg.radius / w.norm().clamp_min(cfg.radius))
    return best, trace


def split_validation(context, donor, seed):
    """Reserve ~20% of donors per predominant source context. Never split a donor."""
    counts = pd.crosstab(donor, context)
    major = counts.idxmax(axis=1)
    rng = np.random.default_rng(seed)
    reserve = []
    for _, group in major.groupby(major):
        if len(group) >= 2:
            reserve.extend(rng.permutation(group.index)[:max(1, round(.2 * len(group)))])
    valid = np.isin(donor, reserve)
    return np.flatnonzero(~valid), np.flatnonzero(valid)


def guard_scores(y, c, pred):
    def ba(x, z):
        labels, inv = np.unique(x, return_inverse=True)
        return float((np.bincount(inv, weights=(x == z), minlength=len(labels))
                      / np.bincount(inv)).mean())

    bins = [ba(y[c == v], pred[c == v]) for v in np.unique(c)
            if np.unique(y[c == v]).size >= 2]
    if len(bins) < 2:
        return None
    return ba(y, pred), min(bins)


@dataclass
class Fitted:
    classes: np.ndarray
    scaler: StandardScaler
    head: nn.Module
    residual: torch.Tensor
    info: dict

    @torch.no_grad()
    def predict_proba(self, x, arm="crl"):
        """No context, donor, batch statistics or labels required at deployment."""
        if arm not in ("erm", "candidate", "crl"):
            raise ValueError(arm)
        features = torch.as_tensor(self.scaler.transform(x), device=self.residual.device,
                                   dtype=self.residual.dtype)
        logits = self.head(features)[0]
        if arm == "candidate" or (arm == "crl" and self.info["accepted"]):
            logits = logits + features @ self.residual[:-1] + self.residual[-1]
        return logits.softmax(dim=1).cpu().numpy()


def _fit_base(x, y, c, k, seed, args, batch_objective=None):
    from train_support_calibrated_interventions import ProjectorHead
    from paper_projection_fit import orders

    torch.manual_seed(seed)
    scaler = StandardScaler()
    features = torch.as_tensor(scaler.fit_transform(x), dtype=torch.float32, device=args.device)
    target = torch.as_tensor(y, device=args.device, dtype=torch.long)
    head = ProjectorHead(features.shape[1], args.hidden_dim, args.proj_dim, k,
                         len(np.unique(c)), args.dropout).to(args.device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Precompute order so dropout draws cannot change the schedule.
    batches = list(orders(len(y), args.batch_size, seed, args.epochs))
    for batch in batches:
        idx = torch.as_tensor(batch, device=args.device)
        logits, _, z = head(features[idx])
        if batch_objective is None:
            loss = nn.functional.cross_entropy(logits, target[idx])
        else:
            loss = batch_objective(idx, logits, z, target[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return scaler, head.eval().requires_grad_(False)


def fit(x, label, context, donor, args, seed, cfg=Config(), mass=None, *, controls=None,
        objective_context=None):
    """Fit entirely inside a source split. mass = inverse per-cell sampling fraction."""
    if any(pd.isna(v).any() for v in (label, context, donor)):
        raise ValueError("Missing source metadata")
    x = np.asarray(x, dtype=np.float32)
    label, c, d = [np.char.strip(np.asarray(v, str)) for v in (label, context, donor)]
    mass = np.ones(len(label)) if mass is None else np.asarray(mass, dtype=float)
    if (x.ndim != 2 or not np.isfinite(x).all() or not np.isfinite(mass).all()
            or np.any(mass <= 0) or any(v.shape != (len(x),) for v in (label, c, d, mass))
            or any(np.isin(np.char.lower(v), ["", "unknown", "nan"]).any()
                   for v in (label, c, d))):
        raise ValueError("Invalid source data or unknown identifier")
    dev, val = split_validation(c, d, seed)
    classes, y = np.unique(label, return_inverse=True)
    k = len(classes)
    if k < 2:
        raise ValueError("Need at least two source labels")
    # Keep the validation partition untouched. If class coverage is lost, use
    # full-source ERM, not an adapter with a missing or random output column.
    valid_split = len(val) and np.unique(y[dev]).size == k
    if not valid_split:
        dev = np.arange(len(y))
    scaler, head = _fit_base(x[dev], y[dev], c[dev], k, seed, args)
    # Vary only the training objective. Splitting, the head and the validation
    # veto still use the deployment axis, not the experimental context.
    axis = c
    if objective_context is not None:
        axis = np.char.strip(np.asarray(objective_context, str))
        if (axis.shape != c.shape or pd.isna(objective_context).any()
                or np.isin(np.char.lower(axis), ["", "unknown", "nan"]).any()):
            raise ValueError("Invalid objective context")
    design = Design(y[dev], axis[dev], d[dev], mass[dev], k, cfg, args.device)
    info = dict(accepted=False, trained=False, n_dev=len(dev),
                n_val=len(y)-len(dev), active=classes[design.active].tolist(),
                n_cross=design.cross, donor_counts=[int(np.unique(d[dev]).size),
                                                     int(np.unique(d[val]).size) if valid_split else 0])
    result = Fitted(classes, scaler, head,
                    torch.zeros((x.shape[1]+1, k), device=args.device), info)
    if not valid_split:
        info["reason"] = "no_validation_split"
        return result
    if not design.cross:
        info["reason"] = "no_supported_pair"
        return result

    if np.unique(d[dev]).size < cfg.folds:
        info["reason"] = "insufficient_donors"
        return result
    split = list(GroupKFold(cfg.folds).split(x[dev], y[dev], d[dev]))
    if any(np.unique(y[dev[a]]).size != k for a, _ in split):
        info["reason"] = "missing_oof_class"
        return result
    logits = torch.empty(len(dev), k, device=args.device)
    for j, (a, b) in enumerate(split):
        src, held = dev[a], dev[b]
        local, model = _fit_base(x[src], y[src], c[src], k, seed + j + 1, args)
        features = torch.as_tensor(local.transform(x[held]), device=args.device)
        logits[b] = model(features)[0]
    if controls is not None:
        # Optional paired diagnostics see only source data, never the held-out pair.
        controls(result, dev, val, design, logits)
    result.residual, trace = fit_correction(scaler.transform(x[dev]), logits, design, cfg)
    return validate(result, trace, x[val], y[val], c[val], cfg)


def validate(result, trace, x, y, c, cfg):
    """Use exactly the same source-side veto for all residual objectives."""
    info = result.info
    info.update(trained=True, initial=trace[0], final=min(trace), step=int(np.argmin(trace)))
    base, new = [guard_scores(y, c, result.predict_proba(x, arm).argmax(1))
                 for arm in ("erm", "candidate")]
    info.update(validation_erm=base, validation_candidate=new)
    if base is None:
        info["reason"] = "insufficient_validation_bins"
    elif min(trace) >= trace[0]:
        info["reason"] = "no_reduction"
    elif any(after < before - cfg.ba_budget for before, after in zip(base, new)):
        info["reason"] = "validation_ba"
    else:
        info.update(accepted=True, reason="accepted")
    return result
