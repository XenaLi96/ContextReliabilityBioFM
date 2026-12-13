from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_iidp import ASSAYS, BETA, DISEASE, compute, decision, design, draws


def fixture():
    labels = [BETA, "A", "unshared"]
    m = pd.DataFrame([(i, ASSAYS[i // 2], DISEASE[i % 2], lab, weight)
                      for i in range(4) for lab, weight in
                      [(BETA, 2 if i % 2 else 1), ("A", 1)]],
                     columns=["donor_id", "assay", "disease", "label", "mass"])
    return design(m, labels, n=64)


def test_donor_draws_preserve_strata():
    w = draws(["A", "B", "B", "A", "B"], n=64)
    np.testing.assert_array_equal(w[0], 1)
    np.testing.assert_array_equal(w[:, [0, 3]].sum(1), 2)
    np.testing.assert_array_equal(w[:, [1, 2, 4]].sum(1), 3)
    np.testing.assert_array_equal(w, draws(["A", "B", "B", "A", "B"], n=64))


def test_perfect_reconstruction():
    data = fixture()
    r = compute(data["y"][None], **data)
    for k in ("worst", "pooled", "v2", "v3"):
        np.testing.assert_allclose(r[k], 100)
    for k in ("signed_gap", "mae", "beta_distortion"):
        np.testing.assert_allclose(r[k], 0)
    np.testing.assert_allclose(r["beta_pred"], 100 / 6)


def test_weighted_misclassification_outside_target_and_per_seed_minimum():
    data = fixture()
    pred = np.stack([data["y"]] * 2)
    pred[0, 2] = 2
    pred[1, 6] = 2
    r = compute(pred, **data)
    np.testing.assert_allclose(r["worst"][0], 100 * 2 / 3)
    np.testing.assert_allclose(r["pooled"][0], 100 * 5 / 6)
    np.testing.assert_allclose(r["mae"][0], 100 / 9)
    np.testing.assert_allclose(r["beta_distortion"][0], 100 / 3)
    assert r["worst"][0].mean() < min(r["v2"][0].mean(), r["v3"][0].mean())


@pytest.mark.parametrize("metric,value,passes", [
    ("worst", 1., True), ("worst", 0., False), ("mae", 1., True),
    ("mae", 1.01, False), ("pooled", -1.1, False)])
def test_locked_success(metric, value, passes):
    rows = [("gf", "worst", 1.), ("gpt", "worst", 1.),
            ("equal_mean", "worst", 1.), ("equal_mean", "pooled", 0.),
            ("equal_mean", "mae", 0.)]
    table = pd.DataFrame(rows, columns=["model", "metric", "mean"]).assign(
        reference="lc", arm="rule", lo=.1)
    table.loc[table.metric.eq(metric), "mean"] = value
    assert decision(table)["success"] is passes
