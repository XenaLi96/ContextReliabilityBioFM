"""Unit checks for the paired paper-transfer protocol; no private data required."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_paper_projection import Composition, ba, context_groups, scores, paired, supported_groups
from run_paper_projection import CV, LO, splits, paper_args


def test_scorer_uses_per_seed_extremes_and_present_labels():
    m = pd.DataFrame({"label": np.tile([0, 1], 30), "assay": np.repeat(["a", "b", "c"], 20)})
    m.loc[40:, "label"] = 0
    y = m.label.to_numpy()
    pred = y.copy()
    pred[:20] = 2
    groups = context_groups(m, "assay")
    val, bins = scores(y, pred, groups, [np.arange(60)])
    assert bins == {"a": 0., "b": 1.}
    assert val["worst"] == 0 and val["gap"] == 1
    assert val["avg"] == ba(y, pred)
    rows = []
    for seed in [3, 4]:
        for kind, out in [("raw", val), ("proj", dict(worst=.25, gap=.75))]:
            rows.append(dict(row=1, task="a", model="b", regime="c", mode="paper",
                             method="test", seed=seed, treatment=kind, **out))
    _, row = paired(pd.DataFrame(rows))
    assert row.wins.item() == 2 and row.gap_gain_pp.item() == row.worst_gain_pp.item() == 25


def test_original_splits_filter_bins_and_check_cv_donor_overlap():
    n = 200
    m = pd.DataFrame(dict(label=np.tile([0, 1], 250), assay=np.repeat(["a", "b", "c"], [n, n, 100]),
                          donor_id=np.arange(500)))
    parts = list(splits(m, "assay", LO, 0))
    assert [t["value"] for t, _, _ in parts] == ["a", "b"]
    assert [t["original_ordinal"] for t, _, _ in parts] == [0, 1]
    m.loc[1, "donor_id"] = 0
    with pytest.raises(AssertionError):
        list(splits(m, "assay", CV, 0, np.tile([1, 2], 250)))


def test_support_sensitivity_excludes_sparse_labels_not_single_errors():
    f = pd.DataFrame(dict(assay=["a"] * 60 + ["b"] * 39,
                          label=np.repeat(["x", "y", "z", "x", "y"], [20, 20, 20, 20, 19]),
                          donor_id=np.arange(99) % 5))
    f.loc[f.label == "z", "donor_id"] = 1
    groups = supported_groups(f, "assay")
    assert len(groups) == 1 and groups[0][0] == "a"
    np.testing.assert_array_equal(groups[0][1], np.arange(40))


def test_merged_label_sensitivity_keeps_cross_lineage_errors():
    from summarize_paper_controls import endpoints
    f = pd.DataFrame(dict(label=["fibroblast"] * 20 + ["plasma cell"] * 20,
                          donor_id=np.arange(40) % 5))
    p = np.asarray(["fibroblast"]*20 + ["IgA plasma cell"]*15 + ["goblet cell"]*5)
    result = endpoints(f, p[None, None, :], np.ones((1, 5)))
    assert result["BA_merged"].item() == 87.5
    assert result["BA_supported"].item() == 50
    assert result["plasma_to_goblet"].item() == 25


@pytest.mark.parametrize("per_context", [True, False])
def test_composition_reweights_within_donor_and_label(per_context):
    frame = pd.DataFrame(dict(donor_id=["a", "a", "a", "b"], assay=["c"]*4))
    ref = pd.DataFrame(dict(donor_id=["a"]*2, label=["x", "y"], context_value=["c"]*2,
                            true_abundance=[.1, .9], reconstruction_coverage=[1., 1.]))
    comp = Composition(ref, frame, pd.Index(["x", "y"]), "assay",
                       np.array([0, 0, 1, 1]), per_context)
    p = np.array([1, 0, 1, 0])
    np.testing.assert_allclose(comp.predict(p), [[.05, .95]])
    if per_context:
        assert comp.worst(p) == pytest.approx(.05)


@pytest.mark.parametrize("n_supported", [0, 1, 2, 6, 25, 36])
@pytest.mark.parametrize("legacy", [True, False])
def test_vectorized_values_and_gradients(n_supported, legacy):
    torch = pytest.importorskip("torch")
    from paper_projection_fit import fixed_regularizer, tr
    cfg = paper_args(tr, "assay", "cpu")
    weights = tr.method_weights("sca_lite", cfg)
    torch.manual_seed(19)
    y, c = torch.arange(36) % 3, torch.arange(36) // 3 % 3
    mask = torch.arange(36) < n_supported
    z = torch.randn(36, 7, dtype=torch.float64, requires_grad=True)
    logits = torch.randn(36, 3, dtype=torch.float64, requires_grad=True)
    ce = torch.nn.functional.cross_entropy(logits, y, reduction="none")
    yy, cc = [torch.nn.functional.one_hot(k).double() for k in [y, c]]
    actual = fixed_regularizer(logits, z, ce, yy, cc, mask, weights, cfg, legacy)
    subset = torch.ones_like(mask) if legacy and n_supported < 2 else mask
    expected = tr.weighted_context_regularizer(
        weights, ce[subset], y[subset], c[subset], logits[subset], z[subset], cfg)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    def grad(v):
        return torch.autograd.grad(v + 0 * (z.sum() + logits.sum()), (z, logits), retain_graph=True)
    for a, b in zip(grad(actual), grad(expected)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_full_and_partial_batch_order_matches_original_loader():
    torch = pytest.importorskip("torch")
    from paper_projection_fit import orders
    from torch.utils.data import DataLoader, TensorDataset
    seed = 51
    for n in [24, 29]:
        torch.manual_seed(seed)
        seq = torch.as_tensor(np.random.default_rng(seed).permutation(n))
        loader = DataLoader(TensorDataset(seq), batch_size=8, shuffle=True, drop_last=False)
        expected = [t.numpy() for _ in range(3) for t, in loader]
        torch.manual_seed(seed)
        actual = list(orders(n, 8, seed, 3))
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
