"""Data-free unit and integration checks for contrast-resolution pilots."""
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import contrast_resolution as crl
from run_paper_projection import paper_args
import train_support_calibrated_interventions as tr


def test_weights_normalize_joint_mass_before_conditioning():
    # Donor 0: 90% class 0, donor 1: 30%. First column weights = .75/.25
    y = np.array([0, 1, 0, 1])
    c = np.zeros(4, int)
    rows, idx, w = crl.response_weights(y, c, [0, 0, 1, 1], [9, 1, 6, 14],
                                        2, crl.Config(min_cells=2, min_donors=2))
    assert list(rows) == [(0, 0), (0, 1)]
    np.testing.assert_array_equal(idx, y)
    np.testing.assert_allclose(w, [.75, .125, .25, .875])


def test_support_excludes_missing_cells_and_unshared_classes():
    y = np.tile([0, 1, 2], 4)
    c = np.repeat([0, 1], 6)
    donor = np.repeat(np.arange(4), 3)
    donor[-1] = 2
    cfg = crl.Config(min_cells=2, min_donors=2)
    design = crl.Design(y, c, donor, np.ones(len(y)), 3, cfg, "cpu")
    assert design.active == [0, 1] and design.cross == 2
    assert len(design.keys) == 6
    p = torch.eye(3)[y]
    assert design.loss(p).item() == pytest.approx(0)
    assert design.loss(torch.full_like(p, 1/3)).item() == pytest.approx(1)
    # If all positives go to class 2, this cannot look like good resolution.
    p[y == 1] = torch.tensor([0., 0., 1.])
    assert design.loss(p).item() >= 1
    w, trace = crl.fit_correction(p, torch.zeros_like(p), design, cfg)
    assert not w[:, 2].count_nonzero()
    assert w.norm() <= cfg.radius + 1e-6
    assert np.isfinite(trace).all()


def test_closed_form_matches_explicit_swaps_and_gradients():
    m = torch.tensor([[.8, .2], [.3, .7], [.7, .3], [.15, .85]],
                     dtype=torch.float64, requires_grad=True)
    q = torch.tensor([[0, 1, 2, 3, 0], [0, 1, 0, 1, 0]])
    for delta in [.1, .5, 1.]:
        b, g = crl.parts(m, q)
        errors = []
        for sign in [-1, 1]:
            p = .5 + sign*delta/2
            a = m[0, 0]*p + m[1, 0]*(1-p)
            other = m[2, 0]*(1-p) + m[3, 0]*p
            errors.append((a-other-sign*delta).abs()/delta)
        expected = torch.stack(errors).amax()
        got = crl.risk(b, g, delta)
        torch.testing.assert_close(got[0], expected)
        torch.testing.assert_close(got[1], 2 * (1 - (m[0, 0] + m[1, 1])/2))
        torch.testing.assert_close(torch.autograd.grad(got[0], m)[0],
                                   torch.autograd.grad(expected, m)[0])


def synthetic():
    rng = np.random.default_rng(5)
    d = np.repeat(np.arange(30), 12)
    c = d // 10
    y = np.arange(len(d)) % 2
    x = np.column_stack([y*2-1, c-1, rng.normal(size=(len(d), 2))])
    return x, y, c, d


def settings():
    a = paper_args(tr, "dataset_id", "cpu")
    a.epochs, a.hidden_dim, a.proj_dim = 2, 8, 4
    return a


def test_validation_and_inference_are_inductive():
    x, y, c, d = synthetic()
    dev, val = crl.split_validation(c, d, 11)
    assert not set(d[dev]) & set(d[val])
    cfg = crl.Config(steps=12, ba_budget=1.)
    model = crl.fit(x, y, c, d, settings(), 11, cfg)
    assert model.info["accepted"]
    assert model.info["final"] < model.info["initial"]
    np.testing.assert_allclose(model.predict_proba(x[:2]), model.predict_proba(x)[:2],
                               atol=1e-6)
    x[val] += 110
    again = crl.fit(x, y, c, d, settings(), 11, cfg)
    torch.testing.assert_close(model.residual, again.residual)
    for a, b in zip(model.head.parameters(), again.head.parameters()):
        torch.testing.assert_close(a, b)


def test_fallback_and_invalid_metadata(monkeypatch):
    x, y, c, d = synthetic()
    model = crl.fit(x, y, c, d, settings(), 11, crl.Config(min_donors=12))
    assert model.info["reason"] == "no_supported_pair"
    np.testing.assert_array_equal(model.predict_proba(x), model.predict_proba(x, "erm"))
    scores = iter([(.9, .8), (.9, .7)])
    monkeypatch.setattr(crl, "guard_scores", lambda *args: next(scores))
    rejected = crl.fit(x, y, c, d, settings(), 11, crl.Config(steps=12))
    assert rejected.info["reason"] == "validation_ba"
    np.testing.assert_array_equal(rejected.predict_proba(x), rejected.predict_proba(x, "erm"))
    with pytest.raises(ValueError):
        crl.fit(x, y, c, np.full_like(d, "unknown", dtype=object), settings(), 11)
    with pytest.raises(ValueError):
        crl.Config(delta=-.1)


def test_donor_scoring_and_sampled_mass(tmp_path):
    import h5py
    import pandas as pd
    from run_contrast_resolution import source_mass
    from check_contrast_pairs import donor_mean
    from analyze_paper_projection import Composition
    from evaluate_contrast_resolution import weighted_composition

    path = tmp_path / "test.h5ad"
    with h5py.File(path, "w") as f:
        for field, cats, code in (("donor_id", ["d", "e"], [0, 0, 0, 0, 1]),
                                  ("dataset_id", ["a"], [0]*5),
                                  ("cell_type", ["x", "y"], [0, 0, 0, 1, 1])):
            group = f.create_group("obs/" + field)
            group.create_dataset("categories", data=np.asarray(cats, dtype="S"))
            group.create_dataset("codes", data=code)
    frame = pd.DataFrame(dict(donor_id=["d", "d", "e"], label=["x", "y", "y"],
                              dataset_id=["a"]*3, cell_index=range(3)))
    mass = source_mass(path, frame, "dataset_id")
    np.testing.assert_array_equal(mass, [3, 1, 1])
    label = np.array([0, 1, 1])
    prob = np.eye(2)[label]
    np.testing.assert_allclose(donor_mean(prob, frame, mass), [.375, .625])
    ref = pd.DataFrame(dict(donor_id=["d", "d", "e", "e"], label=["x", "y"]*2,
                            true_abundance=[.75, .25, 0., 1.], reconstruction_coverage=1.))
    comp = Composition(ref, frame, ["x", "y"], "dataset_id", label, False)
    np.testing.assert_allclose(weighted_composition(comp, prob), comp.predict(label))
