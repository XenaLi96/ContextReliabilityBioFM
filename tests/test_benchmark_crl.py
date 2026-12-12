"""Matched controls, fallback, and endpoint invariants."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_crl as bm
import contrast_resolution as crl


def data():
    rng = np.random.default_rng(400)
    d = np.repeat(np.arange(30), 12)
    c = d // 10
    y = np.arange(len(d)) % 2
    x = np.column_stack([y*2-1, c-1, rng.normal(size=(len(d), 2))]).astype(np.float32)
    args = bm.paper_args(bm.tr, "dataset_id", "cpu")
    args.epochs, args.hidden_dim, args.proj_dim, args.batch_size = 2, 8, 4, 128
    return x, y, c, d, args


@pytest.mark.parametrize("method", [bm.LC, bm.SCA, bm.DRO])
def test_matched_loss_against_paper(method):
    _, y, c, d, args = data()
    torch.manual_seed(10)
    indices = torch.cat([torch.arange(16)+start for start in (0, 120, 240)])
    target = torch.as_tensor(y)[indices]
    context = torch.as_tensor(c)[indices]
    logits = torch.randn(len(indices), 2, requires_grad=True)
    z = torch.randn(len(indices), 4, requires_grad=True)
    got = bm.objective(method, y, c, d, args)(indices, logits, z, target)
    losses = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    w = torch.as_tensor(bm.tr.supervised_sample_weights(method, y, c, args, donor_train=d))[indices]
    expected = (w * losses).sum()/w.sum() + bm.tr.weighted_context_regularizer(
        bm.tr.method_weights(method, args), losses, target, context, logits, z, args)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(got, logits)[0],
                               torch.autograd.grad(expected, logits)[0], atol=1e-5, rtol=1e-4)


def test_controls_do_not_change_crl():
    x, y, c, d, args = data()
    cfg = crl.Config(steps=5)
    plain = crl.fit(x, y, c, d, args, 101, cfg)
    predict, info = bm.matched(x, y, c, d, np.ones(len(d)), args, 101, cfg)
    pred = predict(x[:30])
    assert len(pred) == 9 and info["reason"] == plain.info["reason"]
    for key in ("erm", "candidate", "crl"):
        np.testing.assert_array_equal(plain.predict_proba(x[:30], key), pred[key])
    for p in pred.values():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    assert info["temp"] > 0
    np.testing.assert_array_equal(pred["erm"].argmax(1), pred["temperature"].argmax(1))


def test_weighted_score_and_direct_control():
    y = np.array([0, 1, 1, 0, 1])
    frame = pd.DataFrame({"donor_id": ["a", "a", "b", "c", "c"]})
    mass = np.array([3, 1, 1, 1, 1])
    prob = np.eye(2)[y]
    sides = [np.arange(3), np.arange(3, 5)]
    soft, hard = bm.score(prob, y, frame, mass, sides, 0)
    assert soft["truth"] == pytest.approx(-12.5)
    assert soft["distortion"] == hard["mae"] == 0.
    assert soft["ba"] == soft["worst"] == 100.
    design = crl.Design(y, np.array([0, 0, 0, 1, 1]), frame.donor_id.to_numpy(),
                        mass, 2, crl.Config(min_cells=1, min_donors=1), "cpu")
    loss = bm.DonorLoss(design, frame.donor_id.to_numpy(), mass, y, 2, "cpu")
    assert loss.loss(torch.as_tensor(prob).float()) == 0
    assert loss.loss(torch.full((5, 2), .5)).item() == pytest.approx(.25)
