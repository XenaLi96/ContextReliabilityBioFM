import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_alphagenome2_paper_recipe import eligible_contexts, holdout, method_seed, paper_args, support_table
from summarize_alphagenome2_paper_recipe import cases, metric_rows, validate_run_predictions


def test_paper_config_restores_clipping_and_fixed_budget():
    pytest.importorskip("torch")
    import train_support_calibrated_interventions as training
    args = paper_args(training, "assay", "cpu")
    assert (args.epochs, args.batch_size, args.hidden_dim, args.proj_dim) == (20, 1024, 256, 128)
    assert args.sabca_max_sample_weight == 5 and args.support_min_donors == 5
    y = np.zeros(100, dtype=int)
    c = np.array([0] * 99 + [1])
    lc = training.supervised_sample_weights("label_context_reweight", y, c, args)
    sca = training.supervised_sample_weights("sca_lite", y, c, args)
    assert lc.max() > sca.max() and np.isclose(lc.mean(), 1) and np.isclose(sca.mean(), 1)
    assert not np.allclose(lc, sca)


def test_strict_and_exact_legacy_donor_policy_are_distinct():
    frame = pd.DataFrame(dict(assay=["a", "b", "b"], donor_id=["x", "x", "y"]))
    strict, test = holdout(frame, "assay", "a", True)
    legacy, _ = holdout(frame, "assay", "a", False)
    assert strict.tolist() == [2] and legacy.tolist() == [1, 2] and test.tolist() == [0]


def test_all_eligible_contexts_are_selected_without_metrics():
    frame = pd.DataFrame([dict(label=label, assay=axis, donor_id=str(d), cell_index=i)
                          for axis in ["a", "b"] for label in ["A", "B"]
                          for d in range(5) for i in range(4)])
    assert eligible_contexts(frame, "assay") == ["a", "b"]
    assert support_table(frame, "assay").alignment_admissible.all()
    frame.loc[frame.assay.eq("b"), "donor_id"] = "one"
    assert eligible_contexts(frame, "assay") == ["a"]
    assert not support_table(frame, "assay").alignment_admissible.any()


def test_seeds_match_original_method_specific_arithmetic():
    module = SimpleNamespace(METHODS=["erm_mlp", "other", "sca_lite"])
    cv = dict(regime="patient_cv", fold=2)
    lo = dict(regime="leave_one", original_ordinal=3)
    assert method_seed(module, 100, cv, "sca_lite") == 302
    assert method_seed(module, 100, lo, "sca_lite") == 100 + (3 * 4 + 2) * 17 + 2


def test_cv_cases_keep_each_context_separate_and_preserve_holdouts():
    frame = pd.DataFrame(dict(protocol=["strict_paper"] * 4, axis=["assay"] * 4,
        regime=["patient_cv", "patient_cv", "leave_one", "leave_one"],
        context=["ALL", "ALL", "a", "b"], assay=["a", "b", "a", "b"]))
    result = list(cases(frame, {"assay": ["a", "b"]}))
    assert len(result) == 4 and all(len(group) == 1 for _, group in result)
    assert {key[2:] for key, _ in result} == {("patient_cv", "a"), ("patient_cv", "b"), ("leave_one", "a"), ("leave_one", "b")}


def test_supported_label_metric_does_not_ignore_predictions_into_other_classes():
    frame = pd.DataFrame(dict(seed=[1] * 3, method=["erm_mlp"] * 3,
        true_label=["A", "B", "C"], pred_label=["C", "B", "C"], donor_id=["x", "y", "z"]))
    row = metric_rows(frame, {}, ["A", "B"])[0]
    assert row["ba_all_labels"] == 2 / 3 and row["ba_supported_labels"] == .5
    assert row["supported_cells"] == 2 and row["supported_labels"] == 2


def test_independent_summary_qc_detects_label_mismatch_and_donor_overlap():
    metadata = pd.DataFrame(dict(cell_index=[0, 1, 2], donor_id=["x", "y", "z"],
                                 label=["A", "A", "B"], assay=["source", "target", "target"]))
    task = dict(task="t", regime="leave_one", axis="assay", context="target")
    arrays = {"t_train": np.array([0]), "t_test": np.array([1, 2])}
    frames = []
    for method in ["erm_mlp", "label_context_reweight", "sca_lite", "group_dro"]:
        frames.append(pd.DataFrame(dict(task=["t"] * 2, method=[method] * 2,
            cell_index=[1, 2], donor_id=["y", "z"], true_label=["A", "B"])))
    frame = pd.concat(frames, ignore_index=True)
    assert validate_run_predictions(frame, metadata, [task], arrays, True)
    changed = frame.copy()
    changed.loc[0, "true_label"] = "B"
    with pytest.raises(AssertionError):
        validate_run_predictions(changed, metadata, [task], arrays, True)
    metadata.loc[0, "donor_id"] = "y"
    with pytest.raises(AssertionError):
        validate_run_predictions(frame, metadata, [task], arrays, True)
