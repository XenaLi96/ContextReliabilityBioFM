"""Use the optional one-shot router with the original, unchanged downstream trainer."""
from __future__ import annotations

import numpy as np

from auto_sca import choose_sca
from regime_sca import choose_by_regime
from run_alphagenome2_paper_recipe import paper_args


def train_auto_sca(x_train, train_meta, x_target, axis, deployment, *, seed, rule,
                   device="cpu", projection=False, selector=None):
    """Fit one selected head; return the decision and its predictions, not a grid.

    x_target is used only for inference. Pass raw features in both arrays.
    Make the donor-disjoint split upstream; never pass the target's metadata.
    """
    import train_support_calibrated_interventions as tr

    if rule == "alignment_risk":
        from alignment_risk_gate import AlignmentRiskGate

        if not isinstance(selector, AlignmentRiskGate) or projection:
            raise ValueError("Use a fitted AlignmentRiskGate and no projection")
        plan = selector.plan(x_train, train_meta, axis)
    elif rule in ("embedding", "retrieval", "calibrated_geometry"):
        from calibrated_geometry import GeometryCalibration
        from embedding_router import choose_embedding

        if projection:
            raise ValueError("Embedding-only diagnostics were evaluated without projection")
        if rule == "calibrated_geometry" and isinstance(selector, GeometryCalibration):
            plan = selector.plan(x_train, train_meta, axis)
        elif rule in ("embedding", "retrieval") and selector is None:
            plan = choose_embedding(x_train, train_meta, axis, rule=rule)
        else:
            raise ValueError("Only calibrated_geometry takes a fitted GeometryCalibration")
    elif rule == "regime" and selector is None:
        plan = choose_by_regime(x_train, train_meta, axis, deployment, projection=projection)
    elif (rule == "direct" and selector is None) or (rule == "transfer" and selector is not None):
        plan = choose_sca(x_train, train_meta, axis, deployment,
                          projection=projection, selector=selector)
    else:
        raise ValueError("Use direct/regime without history or transfer with a fitted selector")
    args = paper_args(tr, axis, device)
    labels = train_meta["label"].astype(str).str.strip().to_numpy()
    axis_values = (train_meta[axis].astype(str).str.strip().to_numpy()
                   if axis in train_meta else np.repeat("unknown", len(labels)))
    donors = (train_meta["donor_id"].astype(str).str.strip().to_numpy()
              if "donor_id" in train_meta else None)
    y = tr.train_predict(plan.transform(x_train), labels, axis_values,
                         plan.transform(x_target), np.repeat("unseen", len(x_target)),
                         plan.method, args, seed, donor_train=donors)
    return plan, y
