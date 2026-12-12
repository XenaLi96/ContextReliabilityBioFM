"""Optional source-only preprocessing before a frozen-feature SCA head."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from projection_switch import ProjectionSwitch, fit_projection_switch
from run_ag2_support_projection import assay_basis


def fit_sca_entry(x_train, train_meta, axis, deployment, *, policy):
    """Choose a rule before evaluation; never switch policies using test scores.

    Pass raw frozen training features. The returned transform includes the
    fitted StandardScaler: do not normalize a second time. No test argument.
    """
    if policy not in ("study_only", "challenge", "validation"):
        raise ValueError("Expected study_only, validation, or challenge")
    if axis not in ("dataset_id", "assay") or deployment not in (
            "observed", {"dataset_id": "unseen_dataset", "assay": "unseen_assay"}[axis]):
        raise ValueError("Deployment does not match the holdout axis")
    keys = ["label", "donor_id", "assay"] + (["dataset_id"] if axis == "dataset_id" else [])
    # Missing columns must disable projection, not silently invent donor IDs.
    meta = train_meta.reindex(columns=keys).astype(object)
    if policy != "study_only":
        return fit_projection_switch(x_train, meta, axis, deployment, policy)
    x = np.asarray(x_train, dtype=np.float32)
    if x.ndim != 2 or not len(x) or len(meta) != len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid training features")
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    empty = np.empty((0, x.shape[1]), dtype=float)

    def off(reason):
        return ProjectionSwitch(scaler, empty, dict(enable=False, reason=reason, rank=0), [])

    if deployment != "unseen_dataset":
        return off(deployment)
    m = meta.reset_index(drop=True)
    for k in m:
        m[k] = m[k].fillna("unknown").astype(str).str.strip()
        if m[k].str.lower().isin(["", "unknown", "nan"]).any():
            return off("missing_metadata")
    m["cell_index"] = np.arange(len(m))
    basis, _ = assay_basis(z, m)
    if not len(basis):
        return off("no_basis")
    return ProjectionSwitch(scaler, basis, dict(enable=True, reason="study_only", rank=len(basis)), [])
