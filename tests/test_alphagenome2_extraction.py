"""Data-free checks; fake API values here are not experimental results."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/extract_alphagenome2_cell_embeddings.py"
spec = importlib.util.spec_from_file_location("ag2_extract", SCRIPT)
ag2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ag2)


def prepared_fixture(tmp_path):
    source = tmp_path / "source.h5ad"
    metadata_path = tmp_path / "selection.csv"
    obs = pd.DataFrame({"cell_type": ["A", "B", "A"],
                        "donor_id": ["d0", "d1", "d2"],
                        "assay": ["10x", "Smart-seq2", "10x"],
                        "dataset_id": ["s0", "s1", "s0"]}, index=["private0", "private1", "private2"])
    ad.AnnData(X=sparse.csr_matrix([[1., 0.], [3., 2.], [0., 4.]]), obs=obs,
               var=pd.DataFrame(index=["ENSG00000000001", "ENSG00000000002"])).write_h5ad(source)
    metadata = obs.iloc[[2, 0, 1]].reset_index(drop=True).rename(columns={"cell_type": "label"})
    metadata["cell_index"] = [2, 0, 1]
    metadata.to_csv(metadata_path, index=False)
    output = tmp_path / "prepared"
    args = argparse.Namespace(output_dir=output, selected_cells_csv=metadata_path,
                              h5ad=source, matrix_source="X", expected_cells=3,
                              read_chunk_size=2, pilot_cells=2, seed=1)
    ag2.prepare(args)
    return output, metadata


def test_integer_counts_contract():
    result = ag2.integer_counts([[1., 0.], [0., 3.]])
    assert result.dtype == np.int32
    for invalid in ([[1.1, 0.]], [[-1., 2.]], [[np.nan, 1.]], [[0., 0.]], [[2**31, 1]]):
        with pytest.raises(ValueError):
            ag2.integer_counts(invalid)


def test_gene_id_contract():
    indices, names = ag2.human_gene_ids(pd.DataFrame(index=["ENSG00000000001.2", "fake"]))
    np.testing.assert_array_equal(indices, [0])
    assert names == ["ENSG00000000001"]
    with pytest.raises(ValueError, match="Duplicate"):
        ag2.human_gene_ids(pd.DataFrame(index=["ENSG00000000001.1", "ENSG00000000001.2"]))


def test_preparation_preserves_order_and_excludes_metadata(tmp_path):
    directory, metadata = prepared_fixture(tmp_path)
    cells = ad.read_h5ad(directory / "counts.h5ad")
    np.testing.assert_array_equal(cells.X.toarray(), [[0, 4], [1, 0], [3, 2]])
    assert not list(cells.obs.columns)
    assert not list(cells.var.columns)
    assert not cells.uns
    assert not any(name.startswith("private") for name in cells.obs_names)
    pd.testing.assert_frame_equal(pd.read_csv(directory / "metadata.csv"), metadata)
    manifest = json.loads((directory / "preparation.json").read_text())
    assert manifest["api_requests_sent"] == 0
    assert manifest["status"] == "prepared_offline_not_encoded"
    notes = pd.read_csv(directory / "input_assay_review.csv")
    assert "Non-UMI" in notes.loc[notes.assay == "Smart-seq2", "input_contract_note"].iloc[0]


def test_pilot_is_reproducible_without_predictions():
    metadata = pd.DataFrame({"label": ["a", "b"] * 6, "assay": ["x"] * 12,
                             "donor_id": [f"d{i//2}" for i in range(12)]})
    first = ag2.pilot_positions(metadata, 8, 5)
    np.testing.assert_array_equal(first, ag2.pilot_positions(metadata, 8, 5))
    assert len(np.unique(first)) == 8


def test_key_does_not_accept_publicly_readable_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ALPHA_GENOME_API_KEY", raising=False)
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Missing"):
        ag2.get_api_key(None)
    keyfile = tmp_path / "fake-key"
    keyfile.write_text("unit-test-not-a-real-key")
    keyfile.chmod(0o644)
    with pytest.raises(ValueError, match="owner"):
        ag2.get_api_key(keyfile)
    keyfile.chmod(0o600)
    assert ag2.get_api_key(keyfile) == "unit-test-not-a-real-key"


def test_embedding_shape_and_finiteness():
    assert ag2.checked_embedding([[1, 2], [3, 4]], 2).dtype == np.float32
    for values in ([[1, np.nan]], [1, 2], np.zeros((2, 0))):
        with pytest.raises(ValueError):
            ag2.checked_embedding(values, 2)


def test_offline_sdk_serialization_never_calls_api(tmp_path, monkeypatch):
    dna_client = pytest.importorskip("alphagenome.models.v2.dna_client")
    directory, _ = prepared_fixture(tmp_path)
    monkeypatch.setattr(dna_client, "create", lambda *a, **k: pytest.fail("unexpected network call"))
    output = tmp_path / "offline"
    args = argparse.Namespace(prepared_dir=directory, output_dir=output,
                              pilot=False, dry_run=True, batch_size=2, api_key_file=None)
    ag2.encode(args)
    assert json.loads((output / "dry_run.json").read_text())["api_requests_sent"] == 0
    assert not list(output.glob("*.npz"))


def test_checkpoint_resume_and_hash_guard(tmp_path, monkeypatch):
    dna_client = pytest.importorskip("alphagenome.models.v2.dna_client")
    directory, _ = prepared_fixture(tmp_path)
    calls = []

    class FakeEncoder:
        def encode_cells(self, cells, **kwargs):
            assert not list(cells.obs.columns) and not list(cells.var.columns)
            calls.append(cells.n_obs)
            return cells.X.toarray().astype(np.float32)

    monkeypatch.setenv("ALPHA_GENOME_API_KEY", "unit-test-not-a-real-key")
    monkeypatch.setattr(dna_client, "create", lambda *a, **k: FakeEncoder())
    output = tmp_path / "fake-api-unit-test"
    args = argparse.Namespace(prepared_dir=directory, output_dir=output,
                              pilot=False, dry_run=False, batch_size=2, api_key_file=None)
    ag2.encode(args)
    ag2.encode(args)
    assert calls == [2, 1]
    with np.load(output / "alphagenome2_cell_embeddings.npz") as result:
        np.testing.assert_array_equal(result["cell_index"], [2, 0, 1])
        np.testing.assert_array_equal(result["embeddings"], [[0, 4], [1, 0], [3, 2]])
    (directory / "metadata.csv").write_text("changed input\n")
    with pytest.raises(ValueError, match="checksum"):
        ag2.encode(args)


def test_batch_dependent_fake_output_fails_consistency_check(tmp_path, monkeypatch):
    dna_client = pytest.importorskip("alphagenome.models.v2.dna_client")
    directory, _ = prepared_fixture(tmp_path)

    class InconsistentEncoder:
        def encode_cells(self, cells, **kwargs):
            return cells.X.toarray() + np.arange(cells.n_obs)[:, None]

    monkeypatch.setenv("ALPHA_GENOME_API_KEY", "unit-test-not-a-real-key")
    monkeypatch.setattr(dna_client, "create", lambda *a, **k: InconsistentEncoder())
    output = tmp_path / "inconsistent-unit-test"
    args = argparse.Namespace(prepared_dir=directory, output_dir=output, pilot=False,
                              dry_run=False, batch_size=2, api_key_file=None, check_consistency=True)
    with pytest.raises(SystemExit, match="disagree"):
        ag2.encode(args)
    assert json.loads((output / "status.json").read_text())["status"] == "consistency_check_failed"
    assert not (output / "alphagenome2_cell_embeddings.npz").exists()
