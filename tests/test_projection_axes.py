"""Train-only axes, paired comparisons and protection invariants."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_crl as bm
import check_projection_axes as ax
import check_projection_geometry as geom
import check_protected_projection as keep
import contrast_resolution as crl
from summarize_projection_axes import compare


def example():
    d = np.repeat(np.arange(24), 16)
    y = np.arange(len(d)) % 2
    assay = d // 12
    frame = pd.DataFrame(dict(donor_id=d, cell_index=range(len(y)), label=y,
                              assay=assay, dataset_id=d // 6))
    x = np.column_stack([2*y+assay, assay, np.zeros(len(d))]).astype("float32")
    return x, frame


def test_axis_and_dropout_controls():
    x, f = example()
    cfg = crl.Config(steps=4)
    setup = bm.paper_args(bm.tr, "dataset_id", "cpu")
    setup.epochs, setup.hidden_dim, setup.proj_dim = 1, 8, 4
    args = (x, f.label, f.dataset_id, f.donor_id, setup, 54, cfg)
    baseline = crl.fit(*args)
    one = crl.fit(*args, objective_context=np.zeros(len(x)))
    assert one.info["reason"] == "no_supported_pair" and baseline.info["n_cross"] > 0
    np.testing.assert_array_equal(one.predict_proba(x), baseline.predict_proba(x, "erm"))
    with pytest.raises(ValueError, match="objective context"):
        crl.fit(*args, objective_context=["unknown"]*len(x))
    models = list(ax.models(x, f, np.ones(len(x)), x[:4], setup, 54))
    assert len(models) == 8
    dev, _ = crl.split_validation(f.dataset_id.to_numpy(), f.donor_id.to_numpy(), 54)
    expected = next(bm.projected(x[dev], f.label.to_numpy()[dev], f.iloc[dev], x[:4], setup, 54))[1]
    np.testing.assert_array_equal(models[3][1], expected)


def test_projection_removes_only_unprotected_component():
    x, f = example()
    opt, n_keep = keep.bases(x, f)
    assert n_keep == 1
    np.testing.assert_allclose(opt["protected"] @ np.array([1., 0., 0.]), 0., atol=1e-10)
    np.testing.assert_allclose(bm.project(x, opt["protected"])[:, 0], x[:, 0])
    np.testing.assert_allclose(bm.project(x, opt["protected"])[:, 1], 0., atol=1e-6)
    assert len(keep.paired_lineages(x[:64], f.iloc[:64])) == 0
    same = np.array([[1., 0., 0.]])
    assert len(keep.protected(same, same)) == 0


def test_block_permutation_and_geometry():
    x, f = example()
    a = list(ax.directions(x, f, 1))
    assert len(a[0][1]) == len(a[2][1]) == 1
    assert a[3][2] > 0 and a[4][2] == 0
    np.testing.assert_allclose(a[0][1], a[4][1])
    unit, w, n = ax.separation(x, f)
    assert n == 24 and w.sum() == pytest.approx(1.)
    np.testing.assert_allclose(abs(unit[:, 0]), 1.)
    block = f.iloc[:32].copy()
    block["donor_id"] = 0
    block["assay"] = np.repeat([0, 1], 16)
    z = np.stack([block.label, block.assay], axis=1)
    pairs = geom.rectangles(z, block)
    assert len(pairs) == 1
    result = geom.effects(pairs, np.array([[0., 1.]]))
    assert result.technology.item() == 100 and result.lineage.item() == 0
    assert not geom.rectangles(z, block, min_cells=9)


def test_compare_counts_pairs_after_averaging_seeds():
    rows = []
    for pair, gains in enumerate([[4., -1.], [-2., 1.]]):
        for seed, gain in enumerate(gains):
            for arm, delta in [("assay", gain), ("erm", 0.)]:
                rows.append(dict(key="paper05", pair=pair, seed=seed, arm=arm, ba=80+delta,
                                 worst=70+delta, mae=10-delta, distortion=10-delta,
                                 all_distortion=10-delta))
    result = compare(pd.DataFrame(rows))
    assert result.gain.eq(.5).all()
    assert result.improved_pairs.eq(1).all() and result.improved_seeds.eq(1).all()
