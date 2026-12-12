"""Audit weighting, prediction pairing and evaluation units."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate_overall_performance import DonorWeights, metrics, weighted_ba, route
from fit_projection_gate import fingerprint, key
from run_paper_projection import LC, SCA, SEEDS


def test_fold_size_vs_pooled_and_worst():
    y = np.array([0,1,0,0,0,0,1,1,1,1])
    p = np.array([1,1,0,0,0,0,0,0,0,1])
    ix = [np.arange(2), np.arange(2,10)]
    m = metrics(y,p,list(enumerate(ix)),ix)
    ba = [balanced_accuracy_score(y[g],p[g]) for g in ix]
    f = [f1_score(y[g], p[g], average="macro") for g in ix]
    assert m["avg"] == pytest.approx(.2*ba[0]+.8*ba[1])
    assert m["pooled"] == pytest.approx(balanced_accuracy_score(y,p))
    assert m["macro_f1"] == pytest.approx(.2*f[0]+.8*f[1])
    assert m["worst"] == min(ba)
    assert m["accuracy"] == np.mean(y==p)


def test_cluster_pairing_across_folds_and_tasks():
    bank = DonorWeights(30)
    w = bank.get("cells", ["a","b","c"])
    np.testing.assert_equal(w[:,1], bank.get("cells", ["b"])[:,0])
    y = np.array([0,0,1,1,0,1,1])
    p = np.array([1,0,0,1,1,0,1])
    ids = np.array([0,1,0,1,2,2,1])
    folds = [np.arange(4), np.arange(4,7)]
    first, duplicate, perfect = weighted_ba(y, [p,p,y], folds, ids, w)
    np.testing.assert_array_equal(first, duplicate)
    np.testing.assert_allclose(perfect, 1)
    for i, weights in enumerate(w):
        expected = sum(len(j)*balanced_accuracy_score(y[j],p[j],sample_weight=weights[ids[j]])
                       for j in folds)/len(y)
        assert first[i+1] == pytest.approx(expected)


def test_saved_route_cannot_cross_training_partitions():
    r = pd.Series(dict(key="paper04", axis="assay", model="geneformer_v1", split="leave"))
    meta = pd.DataFrame(dict(label=list("aabb"), donor_id=list("1234"), assay=list("xxyy")))
    x = np.arange(8).reshape(4,2)
    parts = [(np.arange(2),np.arange(2,4)), (np.arange(2,4),np.arange(2))]
    d = pd.DataFrame([dict(key=key("paper",4,j,SEEDS[0]), source=fingerprint(x[src],meta.iloc[src],"assay"),
                           admissible=(j == 0), axis="assay", model=r.model, unseen_enabled=True)
                      for j,(src,_) in enumerate(parts)]).set_index("key")
    predictions = {LC:np.zeros(4), SCA:np.ones(4)}
    route(r, SEEDS[1], parts, meta, x, d, predictions)
    np.testing.assert_array_equal(predictions["AlignmentRisk"], [1,1,0,0])
    np.testing.assert_array_equal(predictions["StudyRule"], [0,0,0,0])
    with pytest.raises(AssertionError):
        route(r, SEEDS[1], parts, meta, x[::-1], d, predictions)
