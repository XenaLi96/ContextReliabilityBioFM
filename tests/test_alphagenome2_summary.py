"""Synthetic checks for donor-joint intervals and support-only pair enumeration."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("ag2_summary", SCRIPTS / "summarize_alphagenome2_audit.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def paired_frame():
    rows = []
    for donor in range(8):
        for context in ["a", "b"]:
            for label in ["A", "B"]:
                number_correct = (2 if donor < 4 else 4) - (2 if context == "b" else 0)
                for repeat in range(4):
                    prediction = label if repeat < number_correct else ("B" if label == "A" else "A")
                    rows.append({"donor_id": f"d{donor}", "assay": context,
                                 "true_label": label, "pred_label": prediction})
    return pd.DataFrame(rows)


def test_bootstrap_uses_shared_donor_weights():
    profile, bins = summary.bootstrap_profile(paired_frame(), "assay", 200, 5)
    assert profile["gap"] == 0.5
    assert profile["gap_ci_low"] == profile["gap_ci_high"] == 0.5
    assert profile["gap_ci_admissible_d5"]


def test_single_donor_degenerate_interval_is_not_reported():
    data = paired_frame()
    data["donor_id"] = "only_one"
    profile, bins = summary.bootstrap_profile(data, "assay", 100, 5)
    assert not profile["gap_ci_admissible_d5"]
    assert np.isnan(profile["gap_ci_low"])
    assert profile["diagnostic_gap_ci_low"] == 0.5


def test_pair_eligibility_is_support_only_not_gap_selection():
    data = paired_frame()
    rare = data.loc[data.assay.eq("a") & data.true_label.eq("A")].copy()
    rare["assay"] = "c"
    data = pd.concat([data, rare], ignore_index=True)
    pairs = summary.supported_pairs(data, "assay", 100, 5)
    assert len(pairs) == 1
    assert pairs[0]["shared_label_count"] == 2
    data["pred_label"] = data["true_label"]
    assert len(summary.supported_pairs(data, "assay", 100, 5)) == 1


def test_umi_subset_keeps_embedding_order(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    metadata = pd.DataFrame({"cell_index": [4, 2, 7],
                             "donor_id": ["d1", "d2", "d3"],
                             "assay": ["10x", "Smart-seq2", "10x"]})
    metadata.to_csv(source / "metadata.csv", index=False)
    np.savez_compressed(source / "alphagenome2_cell_embeddings.npz",
                        embeddings=np.array([[4., 0.], [2., 0.], [7., 0.]]),
                        cell_index=np.array([4, 2, 7]))
    output = tmp_path / "subset"
    summary.umi_subset(source, output)
    with np.load(output / "alphagenome2_cell_embeddings.npz") as data:
        np.testing.assert_array_equal(data["cell_index"], [4, 7])
        np.testing.assert_array_equal(data["embeddings"][:, 0], [4., 7.])
