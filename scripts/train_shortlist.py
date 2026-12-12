"""CUDA deployment: run one short tournament, then one new full-budget fit."""
import numpy as np

from run_paper_projection import paper_args, project
from shortlist import ARMS, eligible, pilot, prepare


def fit_one(x_train, meta, x_target, axis, arm, seed, *, fitter=None):
    """Fresh optimizer, weights, support, scaler and projection from all source donors."""
    from paper_projection_fit import train, tr
    scaler, a, basis, align = prepare(np.asarray(x_train, dtype=np.float32), meta, axis)
    if not eligible(arm, len(basis), align):
        raise ValueError("Unsupported selected intervention")
    b = scaler.transform(np.asarray(x_target, dtype=np.float32))
    method, projected = ARMS[arm]
    if projected:
        a, b = project(a, basis), project(b, basis)
    cfg = paper_args(tr, axis, "cuda")
    return (fitter or train)(a, b, meta, axis, method, seed, cfg, False)


def train_shortlist(x_train, meta, x_target, axis, deployment, *, seed, fitter=None):
    """No target labels, context, statistics or target-dependent stopping."""
    plan = pilot(x_train, meta, axis, deployment, fitter=fitter)
    pred = fit_one(x_train, meta, x_target, axis, plan["choice"], seed, fitter=fitter)
    return plan, pred
