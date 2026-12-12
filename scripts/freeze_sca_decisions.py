"""Freeze policies before scoring the chosen heads on paired outer folds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from auto_sca import choose_sca, HistoricalSelector, ERM, LC, SCA
from complete_router_controls import arguments
from fit_projection_gate import cases, key, fingerprint, load_source
from run_paper_projection import tasks, sha
from run_projection_gate_extra import EXTRA
from analyze_paper_projection import NAMES

POLICIES = ("off", "study_only")


def identify(group, i, rows):
    if group == "ag":
        return "bone_marrow", "ag2"
    if group == "extra":
        t, _, model = EXTRA[i]
        return t, model
    return rows.iloc[i].task.rsplit("_", 1)[0], rows.iloc[i].model


def profile(args, rows):
    profiles, donors = [], {}
    last = None
    for group, i, j, seed, axis, regime, idx in cases(args):
        if (group, i) != last:
            m, x = load_source(args, group, i, rows)
            last = group, i
            tissue, model = identify(group, i, rows)
            donors.setdefault(tissue, set()).update(m.donor_id.astype(str))
        source = m.iloc[idx]
        if source.label.nunique() < 2:
            continue
        frame = x[idx]
        digest = fingerprint(frame, source, axis)
        for policy in POLICIES:
            plan = choose_sca(frame, source, axis, regime, projection=policy == "study_only")
            if "missing" in plan.features:
                raise ValueError("Incomplete source metadata")
            profiles.append(dict(key=key(group, i, j, seed), policy=policy, group=group,
                                 row=i, split=j, seed=seed, axis=axis, deployment=regime,
                                 model=model, tissue=tissue, source_hash=digest,
                                 direct=plan.method, reason=plan.reason,
                                 rank=plan.preprocessing.diagnostics["rank"], **plan.features))
    return pd.DataFrame(profiles), donors

def route(args, profiles, donors):
    # Prior catalog used as labels only for eligible disjoint rows.
    known = pd.read_csv(args.gate / "by_holdout.csv")
    known = known[(known.cohort == "paper") & known.policy.isin(POLICIES)]
    known = known.groupby(["key", "policy", "method"]).ba.mean().unstack()
    for head in [LC, SCA]:
        known[head] = known[NAMES[head]] - known[NAMES[ERM]]
    written, audit = [], []
    for (policy, model, tissue), target in profiles.groupby(["policy", "model", "tissue"]):
        eligible = {t for t in donors if t != tissue and donors[t].isdisjoint(donors[tissue])}
        other = profiles[(profiles.group == "paper") & (profiles.policy == policy) &
                         profiles.model.ne(model) & profiles.tissue.isin(eligible)]
        assert not set(target.source_hash) & set(other.source_hash)
        history = other.merge(known[[LC, SCA]].reset_index(), on=["key", "policy"],
                              how="left", validate="1:1")
        assert history[[LC, SCA]].notna().all().all()
        selector = HistoricalSelector(history)
        for f in target.to_dict("records"):
            method, reason, gain = selector.choose(f)
            assert f["shared"] or SCA not in (method, f["direct"])
            written.append(dict(**f, transfer=method, transfer_reason=reason,
                                estimated_lc=gain.get(LC), estimated_sca=gain.get(SCA)))
        audit.append(dict(policy=policy, model=model, tissue=tissue, n_folds=len(history),
                          n_rows=history.row.nunique(), training_rows=sorted(history.row.unique().tolist()),
                          training_models=sorted(history.model.unique().tolist()),
                          training_tissues=sorted(history.tissue.unique().tolist())))
    return pd.DataFrame(written), audit


def main():
    p = arguments()
    p.add_argument("--paper", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    args = p.parse_args()
    args.output = args.gate
    rows = tasks(args.data)
    profiles, donors = profile(args, rows)
    checks = pd.read_csv(args.gate / "decisions.csv").set_index("key")
    for policy in POLICIES:
        t = profiles[profiles.policy == policy].set_index("key").sort_index()
        assert t.index.is_unique and t.index.equals(checks.sort_index().index)
        np.testing.assert_array_equal(t.source_hash, checks.loc[t.index, "source_hash"])
        np.testing.assert_array_equal(t.projected, checks.loc[t.index, policy])
    result, audit = route(args, profiles, donors)
    path = args.out / "decisions.csv"
    result.to_csv(path, index=False)
    (args.out/"catalog.json").write_text(json.dumps(audit, indent=2))
    files = [Path(__file__), Path(__file__).with_name("auto_sca.py"), path, args.out/"catalog.json"]
    (args.out/"routing_hashes.json").write_text(json.dumps({f.name: sha(f) for f in files}, indent=2))
    print("Locked", len(result), "decisions")
    print(result.groupby(["policy", "group"]).direct.value_counts())
    print(result.groupby(["policy", "group"]).transfer.value_counts())


if __name__ == "__main__":
    main()
