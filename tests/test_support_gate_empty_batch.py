"""A missing supported subset is an abstention, never an ungated fallback."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_support_calibrated_interventions import (
    consistency_pref_loss, method_weights, regularizer_view, support_eligible_mask, supervised_sample_weights,
    weighted_context_regularizer,
)


@pytest.mark.parametrize("n_supported", [0, 1])
def test_gate_does_not_expand_small_supported_subset(n_supported):
    mask = torch.arange(6) < n_supported
    tensors = (torch.ones(6), torch.tensor([0, 0, 0, 0, 1, 1]),
               torch.tensor([0, 0, 1, 1, 0, 1]), torch.randn(6, 2), torch.randn(6, 3))
    view = regularizer_view(mask, *tensors, True)
    assert all(len(tensor) == n_supported for tensor in view)
    weights = {key: 1.0 for key in method_weights("erm_mlp", SimpleNamespace())}
    loss = weighted_context_regularizer(weights, *view, SimpleNamespace())
    assert loss.item() == 0 and torch.isfinite(loss)


def test_ungated_view_preserves_full_batch():
    tensors = (torch.ones(6), torch.zeros(6, dtype=torch.long), torch.zeros(6, dtype=torch.long),
               torch.randn(6, 2), torch.randn(6, 3))
    view = regularizer_view(torch.zeros(6, dtype=torch.bool), *tensors, False)
    assert all(len(tensor) == 6 for tensor in view)


def test_one_supported_context_does_not_allow_alignment():
    y = np.zeros(10, dtype=int)
    c = np.repeat([0, 1], 5)
    donors = ["a", "b", "c", "d", "e", "f", "f", "f", "f", "f"]
    assert not support_eligible_mask(y, c, 2, donors, 5).any()


def test_vectorized_consistency_preserves_loss_and_gradients():
    torch.manual_seed(4)
    logits = torch.randn(12, 3, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0] * 6 + [1] * 4 + [2] * 2)
    c = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 0, 1, 0, 0])
    probabilities = torch.softmax(logits, dim=1)
    expected_parts = []
    for label in torch.unique(y):
        idx = torch.where(y == label)[0]
        pairs = [(int(i), int(idx[c[idx] != c[i]][0])) for i in idx if (c[idx] != c[i]).any()]
        if pairs:
            left, right = zip(*pairs)
            expected_parts.append(torch.nn.functional.mse_loss(probabilities[list(left)], probabilities[list(right)]))
    expected = torch.stack(expected_parts).mean()
    actual = consistency_pref_loss(logits, y, c)
    torch.testing.assert_close(actual, expected)
    expected_gradient = torch.autograd.grad(expected, logits, retain_graph=True)[0]
    actual_gradient = torch.autograd.grad(actual, logits)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_controlled_family_can_share_supervised_weights():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    c = np.array([0, 0, 0, 1, 0, 0, 1, 1])
    config = SimpleNamespace(sabca_max_sample_weight=1e6)
    lc = supervised_sample_weights("label_context_reweight", y, c, config)
    sca = supervised_sample_weights("sca_lite", y, c, config)
    np.testing.assert_allclose(lc, sca, rtol=1e-6)
