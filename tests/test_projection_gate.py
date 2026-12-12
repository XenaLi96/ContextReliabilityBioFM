"""No deployment samples or private artifacts required."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from projection_switch import fit_projection_switch, decide, inner_splits
from projection_challenge import blocked_pairs, challenge_rule
from evaluate_projection_gate import select
from fit_projection_gate import fingerprint
from sca_entry import fit_sca_entry


def sample():
    m = pd.DataFrame([dict(assay="a"+str(a), label=str(y), donor_id=f"{a}-{d}",
                           dataset_id="s"+str(a), cell_index=100*a+10*d+4*y+j)
                      for a in range(3) for d in range(6) for y in range(2) for j in range(4)])
    x = np.random.default_rng(23).normal(size=(len(m), 12))
    x[:, 0] += m.label.astype(int)*4
    x[:, 1] += m.assay.str[-1].astype(int)*5
    return x, m


def test_validation_requires_coverage_and_harm_guard():
    rows = [dict(context=str(i), label=str(i), assay=str(i), raw=.5, proj=.6) for i in range(4)]
    assert decide(rows)["enable"] and challenge_rule(rows)["enable"]
    assert not decide(rows[:1])["enable"] and not challenge_rule(rows[:1])["enable"]
    rows[1]["proj"] = .35
    assert decide(rows)["reason"] == "label_harm"
    assert challenge_rule(rows)["reason"] == "assay_harm"


def test_gate_fails_closed_for_new_assays_or_insufficient_support():
    x, m = sample()
    g = fit_projection_switch(x, m, "assay", "unseen_assay")
    assert not g.enabled and g.diagnostics["reason"] == "unseen_assay"
    np.testing.assert_allclose(g.transform(x), g.scaler.transform(x).astype(np.float32), atol=1e-6)
    for policy in ["validation", "challenge"]:
        g = fit_projection_switch(x, m.assign(donor_id="one"), "dataset_id",
                                  "unseen_dataset", policy=policy)
        assert not g.enabled and g.diagnostics["reason"] == "no_basis"
    g = fit_projection_switch(x, m.assign(donor_id=None), "dataset_id", "unseen_dataset")
    assert not g.enabled and g.diagnostics["reason"] == "missing_metadata"
    with pytest.raises(ValueError):
        fit_projection_switch(x, m, "dataset_id", "unseen_assay")


def test_decision_does_not_use_outer_targets_or_predictive_outputs():
    x, m = sample()
    idx = np.flatnonzero(m.dataset_id != "s2")
    def fit():
        return fit_projection_switch(x[idx], m.iloc[idx], "dataset_id", "unseen_dataset")
    old = fit()
    x[m.dataset_id == "s2"] = np.nan
    m.loc[m.dataset_id == "s2", ["label", "donor_id"]] = "unavailable"
    m["pred_label"] = "unavailable"
    new = fit()
    assert old.diagnostics == new.diagnostics and old.validation == new.validation
    np.testing.assert_allclose(old.scaler.mean_, x[idx].mean(0), atol=1e-6)
    np.testing.assert_allclose(old.basis, new.basis)
    assert fingerprint(x[idx], m.iloc[idx], "dataset_id") == fingerprint(
        x[idx], m.iloc[idx].reset_index(drop=True), "dataset_id")


def test_inner_blocking_and_pair_masking():
    x, m = sample()
    for axis, regime in [("assay", "observed"), ("dataset_id", "unseen_dataset")]:
        for tr, te in inner_splits(m, axis, regime):
            assert not set(m.donor_id.iloc[tr]) & set(m.donor_id.iloc[te])
            if regime != "observed":
                assert not set(m[axis].iloc[tr]) & set(m[axis].iloc[te])
    pairs = list(blocked_pairs(m))
    assert len(pairs) == 6
    for label, assay, folds in pairs:
        assert len(folds) == 2
        seen = []
        for tr, te in folds:
            assert not set(m.donor_id.iloc[tr]) & set(m.donor_id.iloc[te])
            assert not ((m.label.iloc[tr] == label) & (m.assay.iloc[tr] == assay)).any()
            assert (m.label.iloc[te] == label).all() and (m.assay.iloc[te] == assay).all()
            seen.extend(te)
        assert len(set(seen)) == len(seen) == 24


def test_one_choice_per_split():
    parts = [(None, {"validation": False}, {"m": [[1, 2], [3, 4]]}),
             (None, {"validation": True}, {"m": [[5, 6], [7, 8]]})]
    np.testing.assert_array_equal(select(parts, "validation", "m"), [1, 2, 7, 8])


def test_entry_strictly_matches_projection_and_fails_closed():
    from run_ag2_support_projection import assay_basis, project
    x, m = sample()
    fitted = fit_sca_entry(x, m, "dataset_id", "unseen_dataset", policy="study_only")
    assert fitted.enabled
    z = fitted.scaler.transform(x.astype(np.float32))
    basis, _ = assay_basis(z, m)
    np.testing.assert_allclose(fitted.transform(x.astype(np.float32)), project(z, basis), atol=1e-6)
    for axis, setting in [("assay", "observed"), ("assay", "unseen_assay")]:
        assert not fit_sca_entry(x, m, axis, setting, policy="study_only").enabled
    assert not fit_sca_entry(x, m.assign(donor_id="d"), "dataset_id",
                             "unseen_dataset", policy="study_only").enabled
    for policy in ("study_only", "challenge", "validation"):
        g = fit_sca_entry(x, m.drop(columns="donor_id"), "dataset_id", "unseen_dataset", policy=policy)
        assert not g.enabled and g.diagnostics["reason"] == "missing_metadata"
    with pytest.raises(ValueError):
        fit_sca_entry(x, m, "dataset_id", "unseen_dataset", policy="bad")
