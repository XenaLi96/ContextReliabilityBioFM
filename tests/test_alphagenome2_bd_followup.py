import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_alphagenome2_bd_followup import METHODS, atomic_csv, inner_donor_split, pca_features, strict_holdout, validate_prediction_checkpoint
from analyze_alphagenome2_bd_consequences import sampling_corrected_units
from summarize_alphagenome2_bd_followup import paired_ba_intervals


def test_strict_holdout_excludes_shared_donor():
    meta = pd.DataFrame({"assay": ["a", "b", "b", "b"], "donor_id": ["x", "x", "y", "z"]})
    train, test = strict_holdout(meta, "a")
    assert train.tolist() == [2, 3] and test.tolist() == [0]


def test_inner_validation_is_donor_disjoint():
    meta = pd.DataFrame([{"donor_id": str(i), "label": label, "assay": "a"} for i in range(20) for label in ["A", "B"]])
    train, valid = inner_donor_split(meta, 1)
    assert not set(meta.iloc[train].donor_id) & set(meta.iloc[valid].donor_id)


def test_pca_does_not_fit_test_distribution():
    x = np.random.default_rng(4).poisson(3, (50, 20)).astype(np.float32)
    train, test = np.arange(40), np.arange(40, 50)
    a, _, genes_a = pca_features(sparse.csr_matrix(x), train, test, n_top=12, n_components=4)
    x[test] *= np.arange(20)[None, :] + 1
    b, _, genes_b = pca_features(sparse.csr_matrix(x), train, test, n_top=12, n_components=4)
    np.testing.assert_array_equal(genes_a, genes_b)
    np.testing.assert_allclose(a, b)


def test_sampling_correction_undoes_label_caps_and_keeps_false_positives():
    source = pd.DataFrame({"dataset_id": ["s", "s"], "donor_id": ["d", "d"], "assay": ["a", "a"],
                           "true_label": ["A", "B"], "source_cells": [90, 10]})
    prediction = pd.DataFrame({"dataset_id": ["s"] * 4, "donor_id": ["d"] * 4, "assay": ["a"] * 4,
                               "true_label": ["A", "A", "B", "B"], "pred_label": ["A", "C", "B", "B"]})
    grid, coverage = sampling_corrected_units(prediction, source, ["A", "B", "C"])
    by_label = grid.set_index("label")
    np.testing.assert_allclose(by_label.loc[["A", "B", "C"], "true_abundance"], [.9, .1, 0])
    np.testing.assert_allclose(by_label.loc[["A", "B", "C"], "predicted_abundance"], [.45, .1, .45])
    assert coverage.coverage.iloc[0] == 1


def test_insufficient_source_stratum_coverage_is_not_imputed():
    source = pd.DataFrame({"dataset_id": ["s", "s"], "donor_id": ["d", "d"], "assay": ["a", "a"],
                           "true_label": ["A", "B"], "source_cells": [10, 90]})
    prediction = pd.DataFrame({"dataset_id": ["s"], "donor_id": ["d"], "assay": ["a"],
                               "true_label": ["A"], "pred_label": ["A"]})
    grid, coverage = sampling_corrected_units(prediction, source, ["A", "B"])
    assert grid.empty and coverage.coverage.iloc[0] == .1


def test_paired_effect_bootstrap_does_not_inflate_donor_count_with_seeds():
    rows = []
    for seed in range(5):
        for donor in range(8):
            for label in ["A", "B"]:
                for repeat in range(4):
                    for method, correct in [("erm_mlp", 2), ("label_context_reweight", 3), ("sca_lite", 4), ("group_dro", 1)]:
                        rows.append({"seed": seed, "donor_id": str(donor), "cell_index": donor * 8 + (label == "B") * 4 + repeat,
                                     "method": method, "true_label": label,
                                     "pred_label": label if repeat < correct else ("B" if label == "A" else "A")})
    result = paired_ba_intervals(pd.DataFrame(rows), draws=100).set_index("method")
    assert result.donors.eq(8).all()
    np.testing.assert_allclose(result.loc[["label_context_reweight", "sca_lite", "group_dro"], "ba_gain"], [.25, .5, -.25])
    np.testing.assert_allclose(result.ci_low, result.ba_gain)
    np.testing.assert_allclose(result.ci_high, result.ba_gain)


def test_atomic_partial_method_checkpoint_is_resumable(tmp_path):
    meta = pd.DataFrame({"cell_index": [0, 1], "donor_id": ["a", "b"], "label": ["A", "B"]})
    rows = pd.DataFrame({"cell_index": [0, 1], "donor_id": ["a", "b"], "true_label": ["A", "B"],
                         "pred_label": ["A", "A"], "method": [METHODS[0]] * 2, "split": ["test"] * 2})
    path = tmp_path / "predictions.csv.gz"
    atomic_csv(rows, path)
    complete = validate_prediction_checkpoint(pd.read_csv(path), meta, {"test": (np.array([], dtype=int), np.array([0, 1]))})
    assert complete == {("test", METHODS[0])}
    assert not list(tmp_path.glob("*.pending"))
