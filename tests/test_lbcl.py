import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_lbcl import BINS, CD8, SEEDS, decision, design, external


def test_one_donor_in_both_bins_and_weighted_contrast():
    src = pd.DataFrame({"donor_id": ["a", "b", "c"]})
    ext = pd.DataFrame({"donor_id": ["x", "x", "x", "x", "y", "y", "z", "z"],
                        "disease": [BINS[0]] * 2 + [BINS[1]] * 2 + [BINS[0]] * 2 + [BINS[1]] * 2})
    sw, tw, _, tid, d = design(src, ext, n=30)
    assert sw.shape == tw.shape == (31, 3)
    np.testing.assert_array_equal(tw, 1)
    np.testing.assert_array_equal(tid[:4], 0)
    truth = np.tile([0, 1], 4)
    mass = np.array([1, 3, 3, 1, 1, 3, 3, 1])
    pred = np.tile(truth, (len(SEEDS), 1))
    pred[:, 2] = 2
    stats = external(pred, truth, mass, [CD8, "other", "extra"], tid, d, tw, [0, 1])
    for metric, expected in dict(control=100, lymphoma=75, worst=75, pooled=81.25,
                                 cd8_annotation=50, cd8_pred=12.5, cd8_distortion=37.5,
                                 mae=100 / 12).items():
        np.testing.assert_allclose(stats[metric], expected)


def test_donor_draws_are_shared_not_individual_cells():
    ext = pd.DataFrame({"donor_id": list("aabbcdef"), "disease": [BINS[0]] * 5 + [BINS[1]] * 3})
    _, w, _, tid, _ = design(pd.DataFrame({"donor_id": ["g", "h"]}), ext)
    np.testing.assert_array_equal(w[:, :3].sum(1), 3)
    np.testing.assert_array_equal(w[:, 3:].sum(1), 3)
    np.testing.assert_array_equal(w[:, tid[0]], w[:, tid[1]])
    assert w[:, 0].std() > 0


@pytest.mark.parametrize("loss,lo,second,passes", [
    (10, .01, .25, True), (9.99, 1, .25, False),
    (11, 0, .25, False), (15, .01, -.1, False)])
def test_high_loss_and_gain_are_separate(loss, lo, second, passes):
    models = ["geneformer", "scgpt", "equal_mean"]
    rows = pd.DataFrame(dict(model=models, metric="drop", arm="erm", mean=loss, lo=2))
    pairs = pd.DataFrame([("rule", model, ref, key, 0 if key == "mae" else (second if
                           model == "scgpt" else 2), lo) for model in models
                          for ref in ["erm", "lc"] for key in ["worst", "pooled", "mae"]],
                         columns=["arm", "model", "reference", "metric", "mean", "lo"])
    assert decision(rows, pairs)["success"] is passes
