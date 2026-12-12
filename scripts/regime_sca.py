"""Post hoc, support-limited alternative: only align for unseen studies."""
from auto_sca import ERM, LC, SCA, choose_sca


def by_regime(features, deployment):
    if deployment not in ("observed", "unseen_assay", "unseen_dataset"):
        raise ValueError("Invalid deployment")
    if features.get("missing") or features["donors"] < 2 or features["contexts"] < 2:
        return ERM
    return SCA if deployment == "unseen_dataset" and features["shared"] else LC


def choose_by_regime(x_train, train_meta, axis, deployment, *, projection=False):
    plan = choose_sca(x_train, train_meta, axis, deployment, projection=projection)
    plan.method = by_regime(plan.features, deployment)
    plan.reason = {ERM: "insufficient_metadata_or_support", SCA: "supported_study_transfer",
                   LC: "default_balancing"}[plan.method]
    return plan
