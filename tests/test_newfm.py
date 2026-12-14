"""Small fixtures: count identity, no target input to pilot, and matched seeds."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import newfm_transfer as ext
from extract_newfm import load
import stage_counts


def test_csr_round_trip_and_mismatch(tmp_path, monkeypatch):
    path, meta, dst = [tmp_path / k for k in ("raw.h5ad", "order.csv", "cache.npz")]
    x = csr_matrix(([4, 7, 3], ([0, 1, 1], [2, 3, 4])), shape=(2, 60530))
    with h5py.File(path, "w") as f:
        a = f.create_group("X")
        a.attrs["shape"] = x.shape
        a.attrs["encoding-type"] = "csr_matrix"
        for k in ("indices", "data", "indptr"):
            a[k] = getattr(x, k)
        f["obs/donor_id"] = np.array(["one", "two"], dtype="S3")
        genes = np.arange(60530).astype("S6")
        f["var/feature_id"] = genes
        f["var/feature_name"] = genes
    m = pd.DataFrame(dict(cell_index=[1, 0], donor_id=["two", "one"]))
    m.to_csv(meta, index=False)
    monkeypatch.setattr(sys, "argv", ["stage", "--h5ad", str(path), "--meta", str(meta), "--out", str(dst)])
    stage_counts.main()
    ids, y, _, _ = load(dst)
    np.testing.assert_array_equal(ids, [1, 0])
    assert (x[[1, 0]] != y).nnz == 0
    m.assign(donor_id=["one", "two"]).to_csv(meta, index=False)
    with pytest.raises(AssertionError):
        stage_counts.main()


def test_source_plan_saved_before_target_and_ineligible_methods_skipped(tmp_path, monkeypatch):
    x = np.ones((4, 2), dtype="f")
    m = pd.DataFrame(dict(label=["a", "b", "a", "b"]))
    seen = []

    def pilot(train, table, axis, dep):
        assert train is x and table is m
        return {"choice": "lc"}

    def target():
        plan = json.loads((tmp_path / "selection.json").read_text())
        assert plan["choice"] == "lc" and not plan["source_align"]
        return np.array([77]), x[:1]

    def estimator(a, b, table, axis, method, seed, cfg, legacy):
        seen.append(seed)
        return ["a"]

    class Identity:
        def transform(self, v):
            return v

    monkeypatch.setattr(ext, "pilot", pilot)
    monkeypatch.setattr(ext, "prepare", lambda *args: (Identity(), x, np.empty((0, 2)), False))
    monkeypatch.setattr(ext, "train", estimator)
    seeds = list(range(5))
    _, _, pred = ext.fit(x, m, "dataset_id", "unseen_dataset", tmp_path,
                         pd.Index(["a", "b"]), target, seeds)
    assert set(pred) == {"erm", "lc"}
    assert seen == seeds * 2
