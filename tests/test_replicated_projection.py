"""Independent checks for same-cell-type assay agreement and donor deletions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replicated_projection import agreement, bases, cross_products, fit_replicated


def test_deletions_against_explicit_ordered_pairs():
    rng = np.random.default_rng(17)
    left = {d: rng.normal(size=6) for d in [4, 1, 0, 7]}
    right = {d: rng.normal(size=6) for d in [3, 4, 7, 1, 5]}
    expected = [np.mean([x @ y for i, x in left.items() for j, y in right.items()
                         if i != j and i != drop and j != drop]) for drop in range(-1, 9)]
    np.testing.assert_allclose(cross_products(left, right, 9), expected)


def test_shift_carried_by_one_donor():
    def vectors(a):
        return {j: np.array([v], dtype=float) for j, v in enumerate(a)}
    zero = vectors([0]*5)
    before, after = agreement([(vectors([8, -1, -1, -1, -1]), zero),
                               (vectors([1]*5), zero)], 5)
    assert before == pytest.approx(.8) and after == pytest.approx(-1.)


def toy(second=-1.):
    frame = pd.DataFrame([(d, a, y) for a in "ab" for y in "uv"
                          for d in range(6) for _ in range(5)],
                         columns=["donor_id", "assay", "label"])
    frame["cell_index"] = np.arange(len(frame))
    x = np.array([[int(a=="a")*(1 if y=="u" else second), int(y=="v"),
                   int(a=="a" and y=="v"), d] for d, a, y in
                  frame[["donor_id", "assay", "label"]].to_numpy()], float)
    return frame, x


def test_disagreement_and_subspace_dimension():
    frame, x = toy()
    opts, checks = bases(x, frame)
    assert len(opts["pooled"]) == 1 and not len(opts["replicated"])
    assert checks[0]["reason"] == "discordant"
    frame, x = toy(1.)
    opts, checks = bases(x, frame)
    spans, _ = bases(x, frame, individual=True)
    assert checks[0]["accepted"] and len(opts["replicated"]) == 1
    assert len(spans["stable_span"]) == 2
    q = opts["replicated"]
    np.testing.assert_allclose(q @ q.T, np.eye(1))
    np.testing.assert_allclose(q @ spans["stable_span"].T @ spans["stable_span"], q, atol=1e-10)


def test_rare_labels_and_inductive_transform():
    f, x = toy(1.)
    trained = fit_replicated(x, f)
    assert trained.enabled
    np.testing.assert_allclose(trained.transform(x[:4]), trained.transform(x)[:4], atol=1e-6)
    sparse = (f.label == "u") | (f.donor_id < 4)
    disabled = fit_replicated(x[sparse], f[sparse])
    assert not disabled.enabled and disabled.diagnostics["full_rank"] == 1
    np.testing.assert_allclose(disabled.transform(x), disabled.scaler.transform(x), atol=1e-6)
    with pytest.raises(ValueError, match="Unknown"):
        fit_replicated(x, f.assign(donor_id="unknown"))
    with pytest.raises(ValueError, match="features"):
        fit_replicated(x[:-1], f)


def test_invariance_to_donor_cell_duplication_and_row_order():
    f, x = toy(1.)
    idx = np.r_[np.arange(len(x)), np.flatnonzero(f.donor_id == 1)]
    order = np.random.default_rng(3).permutation(idx)
    # Keep the feature scaler fixed for this test of donor weighting.
    a, _ = bases(x, f)
    b, _ = bases(x[order], f.iloc[order])
    for name, basis in a.items():
        np.testing.assert_allclose(basis.T @ basis, b[name].T @ b[name], atol=1e-12)


def test_policy_never_uses_held_assay_score():
    from summarize_replicated_projection import MAIN, paper_summary
    rows = []
    for key, axis in [("a", "assay"), ("b", "dataset_id")]:
        for arm in MAIN:
            rows.append(dict(key=key, axis=axis, task=key, model="geneformer", arm=arm,
                             worst=10 if arm == "erm" else 90, gap=0, ba=90,
                             rank=0, active=0, n_folds=2))
    frame, _ = paper_summary(pd.DataFrame(rows))
    gated = frame[frame.arm == "replicated_study_only"].set_index("key")
    assert gated.loc["a", "worst"] == 10
    assert gated.loc["b", "worst"] == 90
