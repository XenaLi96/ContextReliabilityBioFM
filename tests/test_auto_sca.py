"""Synthetic tests for the one-shot source-only head selector."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from auto_sca import ERM, LC, SCA, FEATURES, HistoricalSelector, choose_sca
from train_auto_sca import train_auto_sca
from regime_sca import choose_by_regime
from stress_sca_router import blocks


def sample(shift=False, uneven=False):
    m = pd.DataFrame([dict(label=str(y), assay=str(a), donor_id=f"{a}-{d}", dataset_id=str(a))
                      for a in range(2) for d in range(5) for y in range(2)
                      for _ in range(30 if uneven and a == y == 0 else 4)])
    x = np.c_[m.label.astype(float), m.assay.astype(float)*int(shift)]
    return x, m


@pytest.mark.parametrize("shift,uneven,expected", [(False, False, ERM), (False, True, LC),
                                                  (True, False, SCA)])
def test_direct_uses_only_source(shift, uneven, expected):
    x, m = sample(shift, uneven)
    plan = choose_sca(x, m, "assay", "unseen_assay")
    assert plan.method == expected
    flip = np.arange(len(m))[::-1]
    alt = m.assign(backbone="anything", pred_label="wrong", outcome=-100).iloc[flip]
    other = choose_sca(x[flip], alt, "assay", "unseen_assay")
    assert other.method == plan.method
    assert other.features == pytest.approx(plan.features)
    assert not plan.preprocessing.enabled
    np.testing.assert_allclose(plan.transform(x[:4]), plan.transform(x)[:4])


def test_alignment_requires_donors_and_support_on_decision_axis():
    x, m = sample(shift=True)
    for other in [m.drop(columns="donor_id"), m.assign(donor_id="1"),
                  m.assign(dataset_id="same")]:
        p = choose_sca(x, other, "dataset_id", "unseen_dataset", projection=True)
        assert p.method == ERM
    rare = m.copy()
    rare["donor_id"] = np.where(rare.assay == "1", "one", rare.donor_id)
    assert choose_sca(x, rare, "assay", "observed").method != SCA
    assert choose_sca(x, m, "dataset_id", "unseen_dataset", projection=True).preprocessing.enabled
    with pytest.raises(ValueError):
        choose_sca(x, m, "assay", "unseen_dataset")
    with pytest.raises(ValueError):
        choose_sca(x[:-1], m, "assay", "observed")


def test_transfer_abstains_and_prefers_simpler_eligible_head():
    x, m = sample(shift=True)
    f = choose_sca(x, m, "assay", "observed").features
    history = pd.DataFrame([dict(f, row=i//3) for i in range(9)])
    history[LC] = .02
    history[SCA] = .023
    assert HistoricalSelector(history).choose(f)[0] == LC
    history[SCA] = .06
    selector = HistoricalSelector(history)
    assert selector.choose(f)[0] == SCA
    assert selector.choose(dict(f, shared=0))[0] == LC
    assert HistoricalSelector(history[:2]).choose(f)[0] == SCA
    assert not {"tissue", "model", "row", LC, SCA}.intersection(FEATURES)


@pytest.mark.parametrize("rule, expected", [("direct", SCA), ("regime", LC)])
def test_one_fit_only(monkeypatch, rule, expected):
    pytest.importorskip("torch")
    import train_support_calibrated_interventions as tr
    calls = []
    orig = tr.train_predict

    def counted(*args, **kwargs):
        calls.append(args[5])
        return orig(*args, **kwargs)

    monkeypatch.setattr(tr, "train_predict", counted)
    x, m = sample(shift=True)
    plan, labels = train_auto_sca(x, m, x[:3], "assay", "unseen_assay", seed=41, rule=rule)
    assert calls == [plan.method] == [expected]
    assert len(labels) == 3


def test_regime_requires_shared_label_on_the_right_axis():
    x, m = sample(shift=True)
    assert choose_by_regime(x, m, "dataset_id", "unseen_dataset").method == SCA
    assert choose_by_regime(x, m, "dataset_id", "observed").method == LC
    no_overlap = m.assign(dataset_id=m.label)
    assert choose_by_regime(x, no_overlap, "dataset_id", "unseen_dataset").method == LC
    assert choose_by_regime(x, m.drop(columns="donor_id"), "assay", "unseen_assay").method == ERM


def test_new_split_blocks_donors_across_studies():
    _, m = sample()
    m = pd.concat([m.assign(dataset_id=str(i), donor_id=str(i)+m.donor_id)
                   for i in range(6)], ignore_index=True)
    m.loc[[1, 41, 81], "donor_id"] = "shared"
    parts = list(blocks(m))
    assert len(parts) == 3
    for _, train, test in parts:
        assert m.iloc[test].dataset_id.nunique() >= 2
        assert not set(m.iloc[train].donor_id) & set(m.iloc[test].donor_id)
