"""Verify optional strict leave-one donor isolation without using real data."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/eval_cellxgene_embedding_audit.py"
spec = importlib.util.spec_from_file_location("ag2_audit", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.parametrize("strict", [False, True])
def test_context_holdout_can_exclude_shared_donors(monkeypatch, strict):
    rows, features = [], []
    for donor in range(18):
        for repeat in range(8):
            context = "a" if donor < 6 else "b" if donor < 12 else ("a" if repeat < 4 else "b")
            rows.append({"cell_index": len(rows), "donor_id": f"d{donor}",
                         "label": "A" if repeat % 2 == 0 else "B", "assay": context})
            features.append([donor, repeat % 2])
    metadata = pd.DataFrame(rows)
    checks = []

    def fit(method, x_train, y_train, context_train, x_test, **kwargs):
        overlapping = np.intersect1d(x_train.toarray()[:, 0], x_test.toarray()[:, 0])
        checks.append(len(overlapping))
        return np.full(x_test.shape[0], "A")

    monkeypatch.setattr(audit, "fit_predict_method", fit)
    metrics, gaps, predictions, skipped = audit.run_leave_one_context(
        x=sparse.csr_matrix(features), metadata=metadata,
        y=metadata.label.to_numpy(), context_values=metadata.assay.to_numpy(),
        methods=["erm"], context_fields=["assay"], leave_one_fields=["assay"],
        min_holdout_cells=10, min_holdout_labels=2, seed=1,
        group_dro_epochs=1, group_dro_lr=0.01, group_dro_weight_decay=0.0,
        exclude_heldout_donors=strict,
    )
    assert not skipped
    assert len(metrics) == 2 and len(predictions) == len(metadata)
    assert checks == ([0, 0] if strict else [6, 6])
    assert all(row["n_train_cells"] == (48 if strict else 72) for row in metrics)
    if strict:
        assert all(row["excluded_overlapping_train_cells"] == 24 for row in metrics)
