"""Risk score uses training X only. Support can veto but never force alignment."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from alignment_risk_gate import AlignmentRiskGate, sensitivity
from auto_sca import LC, SCA
from embedding_router import embedding_vote
from evaluate_alignment_risk import summary
from train_auto_sca import train_auto_sca


@pytest.fixture
def source():
    meta = pd.DataFrame([(y, a, f"{a}{i}") for a in ("a", "b") for i in range(5)
                         for y in ("u", "v") for _ in range(4)],
                        columns=["label", "assay", "donor_id"])
    x = np.random.default_rng(17).normal(size=(len(meta), 16))
    _, f = embedding_vote(x)
    h = pd.DataFrame([{**f, "tissue": str(i), "admissible": True,
                       "base": .60, "align": .63} for i in range(4)])
    return meta, x, h


def test_risk_source_and_support(source):
    m, x, h = source
    model = AlignmentRiskGate(h)
    vote = model.vote(x)
    assert vote.enabled and vote.risk == 0 and vote.stability == 1
    assert vote == model.score(dict(h.iloc[0], model="unknown", target_ba=-3))
    assert model.plan(x, m, "assay").method == SCA
    denied = model.plan(x, m.assign(donor_id="one"), "assay")
    assert denied.method == LC and denied.features["risk_vote"]
    assert model.vote(x*0).reason == "degenerate"
    assert AlignmentRiskGate(h[:2]).vote(x).reason == "insufficient_history"
    assert AlignmentRiskGate(h.assign(align=.58)).vote(x).reason == "high_downside"
    with pytest.raises(ValueError):
        AlignmentRiskGate(h.assign(base=73))
    with pytest.raises(ValueError):
        model.vote(x*np.nan)
    assert 0 <= sensitivity(x) <= 1
    assert sensitivity(x*0) == 1


def test_cost_asymmetry_and_tissue_weighting(source):
    _, x, h = source
    # One harmed tissue in eight. Raw gain positive, doubled cost negative.
    h = pd.concat([h, h.assign(tissue=h.tissue+"b")], ignore_index=True)
    h["align"] = .61
    h.loc[0, "align"] = .55
    repeated = pd.concat([h, h.iloc[[0]*40], h.assign(admissible=False, align=.99)])
    vote = AlignmentRiskGate(repeated).vote(x)
    assert vote.risk == pytest.approx(1/8)
    assert vote.utility < 0 < vote.mean_gain
    assert not vote.enabled and vote.reason == "no_net_benefit"


def test_matched_budget():
    f = pd.DataFrame(dict(base=[.60]*4, align=[.57,.64,.62,.40],
                          admissible=[True,True,True,False], gate=[False,True,False,False]))
    w = summary(f, "gate", 2)
    assert w["blocked"] == 2 and w["kept"] == 1 and w["missed"] == 1
    assert w["expected_remaining"] == pytest.approx(1/3)
    assert w["expected_kept"] == pytest.approx(2/3)
    assert w["delta"] == pytest.approx(1.)


@pytest.mark.parametrize("align,expected", [(.64, SCA), (.55, LC)])
def test_one_fit(source, monkeypatch, align, expected):
    pytest.importorskip("torch")
    import train_support_calibrated_interventions as tr

    m, x, h = source
    gate = AlignmentRiskGate(h.assign(align=align))
    calls = []
    original = tr.train_predict

    def tracked(*args, **kwargs):
        calls.append(args[5])
        return original(*args, **kwargs)

    monkeypatch.setattr(tr, "train_predict", tracked)
    plan, pred = train_auto_sca(x, m, x[:2], "assay", "unseen_assay", rule="alignment_risk",
                                seed=41, selector=gate)
    assert calls == [expected] and plan.method == expected and len(pred) == 2
    with pytest.raises(ValueError):
        train_auto_sca(x, m, x[:2], "assay", "unseen_assay", rule="alignment_risk",
                       projection=True, seed=41, selector=gate)
