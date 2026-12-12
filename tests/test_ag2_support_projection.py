import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_ag2_support_projection import assay_basis, project, JOBS, methods, HEALTHY
from control_ag2_projection_rank import bases
from summarize_ag2_support_projection import donor_grid, paired_stats, scientific_contrasts


def test_excluded_donors_and_labels_do_not_set_offsets():
    # Unequal cells but equal donors: donor means cancel in coordinate 2.
    rows, emb = [], []
    for label in ["a", "b"]:
        for assay in ["alpha", "beta"]:
            for donor in range(4 if (label, assay) == ("b", "beta") else 5):
                for _ in range(20 if donor == 0 else 5):
                    rows.append(dict(label=label, assay=assay, donor_id=f"{assay}{donor}",
                                     cell_index=len(rows)))
                    emb.append([assay == "alpha", (4 if donor == 0 else -1) * (assay == "beta"),
                                1000 if label == "b" and assay == "beta" else 1])
    x = np.asarray(emb, dtype=np.float32)
    meta = pd.DataFrame(rows, index=np.arange(len(x)) + 50)
    basis, support = assay_basis(x, meta)
    assert basis.shape == (1, 3)
    assert not support.loc[support.label.eq("b")].alignment_admissible.any()
    np.testing.assert_allclose(basis.T @ basis, np.diag([1, 0, 0]), atol=1e-12)
    a = project(x, basis)
    np.testing.assert_allclose(a[:, 1:], x[:, 1:])
    np.testing.assert_allclose(project(a, basis), a)
    np.testing.assert_allclose(project(x[:1], basis), a[:1])
    b, _ = assay_basis(x, meta.assign(donor_id="only_one"))
    np.testing.assert_array_equal(project(x, b), x)


def test_rank_controls_orthonormal_and_same_rank():
    x = np.random.default_rng(23).normal(size=(100, 6))
    controls = bases(x, np.eye(6)[:2], 1)
    for name, b in controls.items():
        assert len(b) == (0 if name == "unprojected" else 2)
        np.testing.assert_allclose(b @ b.T, np.eye(len(b)), atol=1e-10)
    assert np.linalg.norm(project(x, controls["leading_pcs"])) <= np.linalg.norm(project(x, controls["random"]))


def test_jobs_and_methods():
    assert len(set(JOBS)) == len(JOBS) == 45
    assert sum(n == HEALTHY for n, _ in JOBS) == 10
    assert sum(len(methods(n)) for n, _ in JOBS) == 215


def test_paired_resampling_preserves_units():
    frame = pd.DataFrame([{"seed": s, "method": method, "donor_id": d, "mae": .2,
                           "n:A": d + 2, "ok:A": d + (method != "erm_mlp"),
                           "n:B": 2, "ok:B": 2}
                          for s in range(2) for d in range(5)
                          for method in ["erm_mlp", "project_erm_mlp"]])
    seeds, effects = paired_stats(frame, ["A", "B"])
    assert len(seeds) == 4
    ba = effects[effects.method.eq("project_erm_mlp") & effects.metric.eq("ba")].iloc[0]
    assert ba.donors == 5 and ba.seeds == 2 and ba.higher == 2 and ba.lo > 0
    assert np.isclose(ba.delta, 1 / 8)


def test_scientific_errors_are_absolute_before_seed_average():
    frame = pd.DataFrame([dict(seed=s, method=m, donor_id=d, nk_reference=.5, mono_reference=.4,
                               nk_predicted=(.5 if m == "LC" else .3 + .4 * s), mono_predicted=.4)
                          for d in range(5) for s in range(2) for m in ["erm_mlp", "LC"]])
    results = scientific_contrasts(frame).set_index("method")
    assert results.loc["erm_mlp", "same_sign"] == 1
    assert np.isclose(results.loc["LC", "reduction_vs_erm"], .2)


def test_reconstruction_pools_source_counts_not_assay_percentages():
    frame = pd.DataFrame(dict(dataset_id=["study"] * 2, donor_id=["donor"] * 2,
                              assay=["first", "second"], true_label=["A", "B"],
                              pred_label=["B", "B"]))
    source = frame.drop(columns="pred_label").assign(source_cells=[30, 90])
    shares = donor_grid(frame, source, ["A", "B"]).set_index("label")
    assert np.isclose(shares.loc["A", "reference"], .25)
    assert np.isclose(shares.loc["B", "predicted"], 1.)
