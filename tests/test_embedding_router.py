"""An embedding-only vote must not depend on deployment labels or on a peer."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from auto_sca import ERM, LC, SCA
from calibrated_geometry import GeometryCalibration, ThreeWayGeometry
from embedding_router import X_KEYS, choose_embedding, embedding_vote
from evaluate_embedding_router import calibration
from train_auto_sca import train_auto_sca


def inputs():
    m = pd.DataFrame([(y, c, f"{c}-{d}") for c in ("a", "b") for d in range(6)
                      for y in ("u", "v") for _ in range(5)], columns=["label","assay","donor_id"])
    x = np.random.default_rng(1).normal(size=(len(m), 36))
    return m, x


def test_metadata_free_vote_and_support_veto():
    m, x = inputs()
    vote, stats = embedding_vote(x)
    assert vote == SCA
    assert set(stats) == set(X_KEYS)
    plan = choose_embedding(x, m.assign(pred_label="unused", model="any"), "assay")
    assert plan.method == vote
    weak = choose_embedding(x, m.assign(donor_id="one"), "assay")
    assert weak.method == LC and weak.features["x_only"] == vote
    for key in stats:
        assert weak.features[key] == stats[key] == plan.features[key]
    np.testing.assert_allclose(plan.transform(x[:3]), plan.transform(x)[:3])
    with pytest.raises(ValueError):
        embedding_vote(x*np.nan)


def test_calibration_parity_and_disjoint_history():
    m, x = inputs()
    _, f = embedding_vote(x)
    history = pd.DataFrame([{**f, "tissue": str(i//3), "near": i/6,
                             "align": .61+i*.005, "base": .60} for i in range(6)])
    fitted = GeometryCalibration(history)
    vote, score = fitted.vote(x)
    assert score == pytest.approx(calibration(history, pd.DataFrame([f]), X_KEYS)[0])
    assert fitted.plan(x, m, "assay").method == vote
    assert GeometryCalibration(history[:2]).vote(x) == (LC, 0.)
    assert fitted.plan(x, m.assign(donor_id="only"), "assay").method == LC


def test_other_donors_only_and_retrieval_gap():
    m, x = inputs()
    signal = np.where(m.label == "u", 1., -1.)
    x[:, :32] = signal[:,None]*np.where(m.assay=="a", 1., -1.)[:,None]
    plan = choose_embedding(x, m, "assay", rule="retrieval")
    assert plan.method == SCA
    assert plan.features["within"] > .90 and plan.features["across"] < .10
    assert plan.features["comparisons"] == 4


def test_three_way_veto_and_no_feature_leakage():
    m, x = inputs()
    _, f = embedding_vote(x)
    history = pd.DataFrame([{**f, "tissue": str(i//2), "base": .7, "align": .78,
                             "erm": .74, "admissible": True} for i in range(6)])
    router = ThreeWayGeometry(history)
    assert router.vote(x)[0] == SCA
    assert router.plan(x, m.assign(donor_id="one"), "assay").method == ERM
    changed = dict(f, label="anything", context="any", name="never", score=99.)
    assert router.action(f, True) == router.action(changed, True)


def test_one_head_path(monkeypatch):
    pytest.importorskip("torch")
    import train_support_calibrated_interventions as tr
    m, x = inputs()
    calls = []
    original = tr.train_predict

    def tracked(*args, **kwargs):
        calls.append(args[5])
        return original(*args, **kwargs)

    monkeypatch.setattr(tr, "train_predict", tracked)
    plan, pred = train_auto_sca(x, m, x[:2], "assay", "unseen_assay", rule="embedding", seed=41)
    assert calls == [plan.method] and len(pred) == 2
    with pytest.raises(ValueError):
        train_auto_sca(x, m, x[:2], "assay", "unseen_assay", rule="embedding", projection=True, seed=41)
