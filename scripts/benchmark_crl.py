"""Compare the frozen CRL pilot with matched source-only controls."""
import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

import contrast_resolution as crl
from refit_overall_performance import inputs, inventory
from check_contrast_pairs import donor_mean
from run_contrast_resolution import source_mass
from run_paper_projection import SEEDS, LC, SCA, DRO, paper_args
from paper_projection_fit import fixed_regularizer, orders
from run_ag2_support_projection import assay_basis, project
import train_support_calibrated_interventions as tr
from analyze_paper_projection import ba

ANCHOR = "classical monocyte"
BACKBONES = ["paper05", "paper07", "ag_dataset_id_leave"]


def temperature(logits, y):
    """Single positive scalar selected by unweighted source OOF log loss."""
    z = logits.detach().cpu().double().numpy()
    def nll(log_t):
        s = z * np.exp(-log_t)
        return (logsumexp(s, axis=1) - s[np.arange(len(y)), y]).mean()
    solution = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    if not solution.success:
        raise RuntimeError("Calibration optimization failed")
    return np.exp(solution.x)


class DonorLoss:
    """Match natural within-donor fractions with CRL's capacity and output mask."""
    def __init__(self, design, donor, mass, y, k, device):
        self.cross, self.active = design.cross, design.active
        ids = pd.factorize(donor)[0]
        weight = mass / np.bincount(ids, weights=mass)[ids]
        self.ids = torch.as_tensor(ids, device=device)
        self.w = torch.as_tensor(weight[:, None], dtype=torch.float32, device=device)
        target = torch.as_tensor(y, device=device, dtype=torch.long)
        self.truth = self.aggregate(F.one_hot(target, k).float(), int(ids.max()+1))

    def aggregate(self, prob, n):
        return prob.new_zeros(n, prob.size(1)).index_add(0, self.ids, prob * self.w)

    def loss(self, prob):
        return (self.aggregate(prob, len(self.truth))-self.truth).abs().mean()


def objective(method, y, c, d, args):
    _, context = np.unique(c, return_inverse=True)
    idx = torch.as_tensor(context, device=args.device)
    weight = torch.as_tensor(tr.supervised_sample_weights(
        method, y, context, args, donor_train=d), device=args.device, dtype=torch.float32)
    coefs = tr.method_weights(method, args)
    domains = F.one_hot(idx).float()
    if method == SCA:
        labels = F.one_hot(torch.as_tensor(y, device=args.device)).float()
        mask = torch.as_tensor(tr.support_eligible_mask(
            y, context, args.sabca_min_group_size, d, args.support_min_donors), device=args.device)

    def loss(batch, logits, z, target):
        ce = F.cross_entropy(logits, target, reduction="none")
        w = weight[batch]
        value = (ce*w).sum() / w.sum().clamp_min(1e-8)
        if method == SCA:
            value = value + fixed_regularizer(logits, z, ce, labels[batch], domains[batch],
                                               mask[batch], coefs, args, False)
        elif method == DRO:
            group = domains[batch]
            counts = group.sum(0)
            means = (group.T @ ce) / counts.clamp_min(1)
            value = value + coefs["group_dro"]*means.max()*(counts.gt(0).sum() >= 2)
        return value

    return loss


def matched(x, labels, c, d, mass, setup, seed, cfg):
    """Fit all controls before seeing any deployment features."""
    classes, y = np.unique(labels, return_inverse=True)
    controls = {}

    def oof(base, dev, val, design, logits):
        loss = DonorLoss(design, d[dev], mass[dev], y[dev], len(classes), setup.device)
        residual, trace = crl.fit_correction(base.scaler.transform(x[dev]), logits, loss, cfg)
        direct = replace(base, residual=residual, info=base.info.copy())
        crl.validate(direct, trace, x[val], y[val], c[val], cfg)
        controls.update(direct=direct, temp=temperature(logits, y[dev]))

    fitted = crl.fit(x, labels, c, d, setup, seed, cfg, mass, controls=oof)
    dev, _ = crl.split_validation(c, d, seed)
    if fitted.info["reason"] == "no_validation_split":
        dev = np.arange(len(y))
    if len(dev) != fitted.info["n_dev"]:
        raise ValueError("Inconsistent split")
    fixed = {}
    for method in [LC, SCA, DRO]:
        loss = objective(method, y[dev], c[dev], d[dev], setup)
        scaler, head = crl._fit_base(x[dev], y[dev], c[dev], len(classes), seed, setup, loss)
        fixed[method] = replace(fitted, scaler=scaler, head=head)

    @torch.no_grad()
    def predict(xt):
        pred = {name: item.predict_proba(xt, "erm") for name, item in fixed.items()}
        pred.update({a: fitted.predict_proba(xt, a) for a in ("erm", "candidate", "crl")})
        if controls:
            features = torch.as_tensor(fitted.scaler.transform(xt), device=setup.device)
            pred["temperature"] = (fitted.head(features)[0]/controls["temp"]).softmax(1).cpu().numpy()
            pred["direct"] = controls["direct"].predict_proba(xt)
            pred["direct_raw"] = controls["direct"].predict_proba(xt, "candidate")
        return pred

    return predict, dict(active=ANCHOR in fitted.info["active"], reason=fitted.info["reason"],
                         direct_reason=controls["direct"].info["reason"] if controls else "unavailable",
                         temp=controls.get("temp"), n_dev=len(dev), n_cross=fitted.info["n_cross"])


def score(prob, y, frame, mass, sides, readout):
    truth = np.eye(prob.shape[1])[y]
    hard = prob.argmax(1)
    flags = dict(ba=ba(y, hard)*100, worst=min(ba(y[t], hard[t]) for t in sides)*100)
    for estimator, p in (("soft", prob), ("hard", np.eye(prob.shape[1])[hard])):
        actual, estimate, maes = [], [], []
        for t in sides:
            f = frame.iloc[t]
            actual.append(donor_mean(truth[t], f, mass[t]))
            estimate.append(donor_mean(p[t], f, mass[t]))
            ids = pd.factorize(f.donor_id)[0]
            w = mass[t] / np.bincount(ids, weights=mass[t])[ids]
            err = np.zeros((max(ids)+1, prob.shape[1]))
            np.add.at(err, ids, (p[t]-truth[t])*w[:, None])
            maes.append(np.abs(err).mean())
        ref = 100*(actual[0]-actual[1])
        out = 100*(estimate[0]-estimate[1])
        yield dict(**flags, estimator=estimator, truth=ref[readout], pred=out[readout],
                   distortion=abs(out[readout]-ref[readout]),
                   all_distortion=np.abs(out-ref).mean(), mae=100*np.mean(maes))


def projected(x, y, meta, test, args, seed):
    """Match CRL initialization/ordering; remove assay directions after scaling."""
    scaler = StandardScaler()
    train = scaler.fit_transform(x)
    basis, _ = assay_basis(train, meta)
    yield from fit_projection(train, y, meta, scaler.transform(test), basis, args, seed)


def fit_projection(train, y, meta, test, basis, args, seed, *, with_lc=True):
    """Paired readouts on already standardized arrays; basis uses training only."""
    z, v = [torch.as_tensor(project(f, basis), device=args.device)
            for f in (train, test)]
    c = meta.dataset_id.to_numpy()
    if with_lc:
        loss = objective(LC, y, c, meta.donor_id.to_numpy(), args)
    target = torch.as_tensor(y, device=args.device)
    for key in (["projection", "projection_lc"] if with_lc else ["projection"]):
        torch.manual_seed(seed)
        head = tr.ProjectorHead(train.shape[1], args.hidden_dim, args.proj_dim, len(np.unique(y)),
                                len(np.unique(c)), args.dropout).to(args.device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for batch in list(orders(len(y), args.batch_size, seed, args.epochs)):
            idx = torch.as_tensor(batch, device=args.device)
            logits, _, features = head(z[idx])
            value = (F.cross_entropy(logits, target[idx]) if key == "projection"
                     else loss(idx, logits, features, target[idx]))
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
        with torch.no_grad():
            yield key, head.eval()(v)[0].softmax(1).cpu().numpy()


def run(args):
    torch.set_num_threads(2)
    tasks = inventory(args)
    r = tasks.loc[tasks.key == args.key].iloc[0]
    m, x = inputs(args, r)
    mass = source_mass(args.h5ad, m, r.axis)
    setup = paper_args(tr, r.axis, args.device)
    cfg = crl.Config()
    names, y = np.unique(m.label, return_inverse=True)
    c, donors = m[r.axis].to_numpy(), m.donor_id.to_numpy()
    readout = list(names).index(ANCHOR)
    support = crl.response_weights(y, c, donors, mass, len(names), cfg)[0]
    sites = sorted({s for s, i in support if i == readout and sum(t == s for t, _ in support) >= 2})
    if len(sites) != 4:
        raise ValueError("Different study roster; do not combine")
    rows = []
    for j, (a, b) in enumerate(combinations(sites, 2)):
        te = np.flatnonzero((c == a) | (c == b))
        src = np.flatnonzero(~np.isin(c, [a, b]) & ~np.isin(donors, donors[te]))
        sides = [np.flatnonzero(c[te] == s) for s in (a, b)]
        cols = np.unique(y[src])
        seed = args.seed + 1000 + j
        if args.projection_only:
            dev, _ = crl.split_validation(c[src], donors[src], seed)
            tr_idx = src[dev]
            np.testing.assert_array_equal(np.unique(y[tr_idx]), cols)
            info = dict(n_dev=len(dev))
            outputs = projected(x[tr_idx], np.searchsorted(cols, y[tr_idx]),
                                m.iloc[tr_idx], x[te], setup, seed)
        else:
            predict, info = matched(x[src], m.label.to_numpy()[src], c[src], donors[src],
                                    mass[src], setup, seed, cfg)
            outputs = predict(x[te]).items()
        for arm, selected in outputs:
            prob = np.zeros((len(te), len(names)))
            prob[:, cols] = selected
            np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
            for metrics in score(prob, y[te], m.iloc[te], mass[te], sides, readout):
                rows.append(dict(key=args.key, seed=args.seed, pair=j, arm=arm, **info, **metrics))
        print(args.key, args.seed, j, info.get("reason", "projection"), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out/f"{args.key}_{args.seed}.csv", index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["data", "h5ad", "out"]:
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--fm", type=Path)
    p.add_argument("--ag", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--projection-only", action="store_true")
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--key", choices=BACKBONES, required=True)
    run(p.parse_args())
