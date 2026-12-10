#!/usr/bin/env python3
"""Prepare anonymous count inputs and extract hosted AlphaGenome 2 cell latents.

This evaluates ONLY the single-cell autoencoder exposed by ``encode_cells``.
Preparation is offline. API requests contain counts and Ensembl gene IDs only,
never donor IDs, labels, contexts, or the source cell identifiers. No weights
are trained, and no DNA prediction or variant-effect claim is made.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse


MODEL_NAME = "alphagenome2_cell_encoder"
SCHEMA_VERSION = 1


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {**data, "written_at_utc": datetime.now(timezone.utc).isoformat()}
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(data, out, indent=2, sort_keys=True)
        out.write("\n")
        temporary = Path(out.name)
    temporary.replace(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_hash(matrix: sparse.csr_matrix, gene_ids: list[str]) -> str:
    digest = hashlib.sha256("\n".join(gene_ids).encode())
    for array in (np.asarray(matrix.shape, dtype="<i8"),
                  matrix.indptr.astype("<i8"), matrix.indices.astype("<i8"),
                  matrix.data.astype("<i4")):
        digest.update(array.tobytes())
    return digest.hexdigest()


def integer_counts(matrix) -> sparse.csr_matrix:
    result = sparse.csr_matrix(matrix, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    data = result.data
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Counts must be finite and nonnegative.")
    if not np.equal(data, np.trunc(data)).all():
        raise ValueError("Non-integer counts: normalized expression is not valid input.")
    if (data > np.iinfo(np.int32).max).any():
        raise ValueError("Counts exceed the API int32 range.")
    result = result.astype(np.int32)
    if (np.diff(result.indptr) == 0).any():
        raise ValueError("At least one selected cell has no nonzero retained genes.")
    return result


def human_gene_ids(var: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    values = var["feature_id"] if "feature_id" in var else pd.Series(var.index)
    cleaned = [str(value).strip().split(".")[0] for value in values]
    keep = np.asarray([bool(re.fullmatch(r"ENSG[0-9]{11}", gene)) for gene in cleaned])
    gene_ids = [gene for gene, valid in zip(cleaned, keep) if valid]
    if not gene_ids:
        raise ValueError("No human Ensembl gene IDs found.")
    if len(set(gene_ids)) != len(gene_ids):
        raise ValueError("Duplicate Ensembl IDs after version removal; resolve explicitly.")
    return np.flatnonzero(keep), gene_ids


def anonymous_input(counts, gene_ids: list[str]) -> ad.AnnData:
    return ad.AnnData(
        X=integer_counts(counts),
        obs=pd.DataFrame(index=[f"cell_{i:07d}" for i in range(counts.shape[0])]),
        var=pd.DataFrame(index=pd.Index(gene_ids)),
    )


def pilot_positions(metadata: pd.DataFrame, size: int, seed: int) -> np.ndarray:
    """Round-robin label/assay/donor strata, without using model outcomes."""
    if size <= 0:
        raise ValueError("pilot size must be positive")
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(group.index.to_numpy()).tolist() for _, group in
              metadata.groupby(["label", "assay", "donor_id"], sort=True)]
    rng.shuffle(groups)
    positions = []
    while len(positions) < min(size, len(metadata)):
        for group in groups:
            if group:
                positions.append(group.pop())
                if len(positions) == min(size, len(metadata)):
                    break
    return np.sort(np.asarray(positions, dtype=np.int64))


def h5_column(group: h5py.Group, name: str, positions: np.ndarray | None = None) -> np.ndarray:
    """Read one column, not all obs/obsm/uns from a tissue-scale AnnData."""
    node = group[name]
    order = np.argsort(positions) if positions is not None else None

    def selected(dataset, strings=False):
        reader = dataset.asstr() if strings else dataset
        if positions is None:
            return reader[:]
        return reader[np.asarray(positions)[order]][np.argsort(order)]

    if isinstance(node, h5py.Group):
        if "codes" not in node or "categories" not in node:
            raise ValueError(f"Unsupported encoded metadata column: {name}")
        codes = selected(node["codes"])
        categories = node["categories"].asstr()[:]
        values = np.full(len(codes), "", dtype=object)
        valid = codes >= 0
        values[valid] = categories[codes[valid]]
        return values
    return selected(node, strings=node.dtype.kind in {"O", "S", "U"})


def prepare(args: argparse.Namespace) -> None:
    started = time.monotonic()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "preparation.json").exists():
        raise FileExistsError("Preparation already exists; use its prepared inputs or a new directory.")
    metadata = pd.read_csv(args.selected_cells_csv)
    required = {"cell_index", "donor_id", "label", "assay", "dataset_id"}
    if required - set(metadata):
        raise ValueError(f"Missing metadata columns: {sorted(required - set(metadata))}")
    if metadata[list(required)].isna().any().any():
        raise ValueError("Missing cohort metadata; resolve before preparing inputs.")
    source_selection_rows = len(metadata)
    if getattr(args, "prepare_pilot_only", False):
        metadata = metadata.iloc[pilot_positions(metadata, args.pilot_cells, args.seed)].reset_index(drop=True)
    indices = pd.to_numeric(metadata.cell_index, errors="raise").to_numpy()
    if not np.equal(indices, np.trunc(indices)).all() or len(set(indices)) != len(indices):
        raise ValueError("cell_index must contain unique integers.")
    indices = indices.astype(np.int64)
    if args.expected_cells is not None and len(metadata) != args.expected_cells:
        raise ValueError("Cohort size does not match the predefined expected size.")
    source = h5py.File(args.h5ad, "r")
    try:
        matrix_group = source["raw"] if args.matrix_source == "raw" and "raw" in source else source
        if args.matrix_source == "raw" and matrix_group is source:
            raise ValueError("Requested raw counts but AnnData.raw is absent.")
        try:
            from anndata.io import sparse_dataset
        except ImportError:
            from anndata.experimental import sparse_dataset
        expression = sparse_dataset(matrix_group["X"])
        if not len(indices) or indices.min() < 0 or indices.max() >= expression.shape[0]:
            raise ValueError("Selected cell indices fall outside the source matrix.")
        for local_name, source_name in [("label", "cell_type"), ("donor_id", "donor_id"),
                                        ("assay", "assay"), ("dataset_id", "dataset_id")]:
            if source_name in source["obs"]:
                original = h5_column(source["obs"], source_name, indices).astype(str)
                if not np.array_equal(original, metadata[local_name].astype(str).to_numpy()):
                    raise ValueError(f"Selected metadata does not align with source {source_name}.")
        var_group = matrix_group["var"]
        gene_column = "feature_id" if "feature_id" in var_group else var_group.attrs.get("_index", "_index")
        var = pd.DataFrame({"feature_id": h5_column(var_group, gene_column)})
        gene_positions, genes = human_gene_ids(var)
        order = np.argsort(indices)
        pieces = []
        for start in range(0, len(indices), args.read_chunk_size):
            rows = indices[order[start:start + args.read_chunk_size]]
            pieces.append(integer_counts(sparse.csr_matrix(expression[rows, :])[:, gene_positions]))
            print(f"Validated count rows {min(start + args.read_chunk_size, len(indices))}/{len(indices)}", flush=True)
        counts = sparse.vstack(pieces, format="csr")[np.argsort(order), :]
    finally:
        source.close()
    payload = anonymous_input(counts, genes)
    payload.write_h5ad(out / "counts.h5ad", compression="gzip")
    metadata.to_csv(out / "metadata.csv", index=False)
    pilot = pilot_positions(metadata, args.pilot_cells, args.seed)
    payload[pilot].copy().write_h5ad(out / "pilot_counts.h5ad", compression="gzip")
    metadata.iloc[pilot].to_csv(out / "pilot_metadata.csv", index=False)
    assay_rows = metadata.groupby("assay", observed=True).agg(
        cells=("cell_index", "size"), donors=("donor_id", "nunique"),
        labels=("label", "nunique"))
    assay_rows["input_contract_note"] = [
        "Non-UMI assay: outside the documented UMI input contract; sensitivity only"
        if "smart-seq" in str(assay).lower() else
        "Raw integer counts verified; assay-level UMI provenance still requires review"
        for assay in assay_rows.index
    ]
    assay_rows.to_csv(out / "input_assay_review.csv")
    summary = {
        "schema_version": SCHEMA_VERSION, "model_component": MODEL_NAME,
        "source_h5ad": str(args.h5ad.resolve()), "matrix_source": args.matrix_source,
        "source_selection_rows": source_selection_rows,
        "preparation_scope": "engineering_pilot_only" if getattr(args, "prepare_pilot_only", False) else "full_selected_cohort",
        "source_size_bytes": args.h5ad.stat().st_size,
        "source_mtime_ns": args.h5ad.stat().st_mtime_ns,
        "selected_metadata_sha256": file_hash(args.selected_cells_csv),
        "prepared_counts_sha256": file_hash(out / "counts.h5ad"),
        "prepared_metadata_sha256": file_hash(out / "metadata.csv"),
        "pilot_counts_sha256": file_hash(out / "pilot_counts.h5ad"),
        "pilot_metadata_sha256": file_hash(out / "pilot_metadata.csv"),
        "count_content_sha256": count_hash(counts, genes),
        "cells": len(metadata), "donors": int(metadata.donor_id.nunique()),
        "labels": int(metadata.label.nunique()), "genes": len(genes),
        "dropped_invalid_id_features": int(len(var) - len(genes)),
        "pilot_cells": len(pilot), "pilot_seed": args.seed,
        "pilot_positions": pilot.tolist(), "prepare_seconds": time.monotonic() - started,
        "api_requests_sent": 0, "status": "prepared_offline_not_encoded",
        "outgoing_fields": ["gene_ids", "gene_indices", "gene_counts"],
        "pretraining_overlap": "CELLxGENE-trained encoder; cohort overlap not excluded",
        "non_umi_policy": "Do not interpret non-UMI sensitivity results as in-contract failure",
    }
    write_json(out / "preparation.json", summary)
    print(json.dumps({key: summary[key] for key in
                     ["status", "cells", "donors", "labels", "genes", "pilot_cells", "prepare_seconds"]}, indent=2))


def get_api_key(path: Path | None) -> str:
    if path is not None:
        if stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise ValueError("API key file must be readable only by its owner (chmod 600).")
        value = path.read_text().strip()
    else:
        value = os.environ.get("ALPHA_GENOME_API_KEY", os.environ.get("ALPHAGENOME_API_KEY", "")).strip()
    if not value:
        raise RuntimeError("Missing AlphaGenome API key. Set ALPHA_GENOME_API_KEY or --api-key-file.")
    return value


def checked_embedding(values, rows: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != rows or not array.shape[1]:
        raise ValueError("API output has an invalid embedding shape.")
    if not np.isfinite(array).all():
        raise ValueError("API output contains nonfinite values.")
    return array


def encode(args: argparse.Namespace) -> None:
    from alphagenome.models.v2 import dna_client, gene_counts_condition
    import grpc

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepared = args.prepared_dir
    prefix = "pilot_" if args.pilot else ""
    inputs, metadata_path = prepared / f"{prefix}counts.h5ad", prepared / f"{prefix}metadata.csv"
    preparation = json.loads((prepared / "preparation.json").read_text())
    for key, path in [(f"{prefix or 'prepared_'}counts_sha256", inputs),
                      (f"{prefix or 'prepared_'}metadata_sha256", metadata_path)]:
        if file_hash(path) != preparation[key]:
            raise ValueError(f"Prepared input checksum mismatch: {path.name}")
    cells = ad.read_h5ad(inputs)
    if list(cells.obs.columns) or list(cells.var.columns) or len(cells.uns):
        raise ValueError("Prepared API inputs unexpectedly contain metadata.")
    # Offline serialization validates exactly the same count contract as the SDK.
    for start in range(0, cells.n_obs, args.batch_size):
        gene_counts_condition.from_anndata(cells[start:start + args.batch_size])
    base = {
        "model_component": MODEL_NAME, "cells": cells.n_obs, "genes": cells.n_vars,
        "sdk_version": importlib.metadata.version("alphagenome"),
        "sdk_encode_cells_sha256": hashlib.sha256(inspect.getsource(dna_client.DnaClient.encode_cells).encode()).hexdigest(),
        "input_sha256": file_hash(inputs), "metadata_sha256": file_hash(metadata_path),
        "batch_size": args.batch_size,
        "encoder_version": "hosted encoder default; EncodeCells request exposes no checkpoint selector",
        "dna_sequence_model_evaluated": False, "api_requests_sent": 0,
    }
    if args.dry_run:
        write_json(args.output_dir / "dry_run.json", {**base, "status": "offline_serialization_passed"})
        print("Offline SDK serialization passed; no API requests or embeddings generated.")
        return
    try:
        api_key = get_api_key(args.api_key_file)
    except (OSError, ValueError, RuntimeError) as error:
        write_json(args.output_dir / "status.json", {**base, "status": "blocked_missing_or_invalid_api_key"})
        raise SystemExit(str(error)) from None
    try:
        client = dna_client.create(api_key, timeout=30)
    except Exception:
        write_json(args.output_dir / "status.json", {**base, "status": "api_connection_failed"})
        raise SystemExit("Could not establish the AlphaGenome API connection; no embeddings generated.") from None
    del api_key
    checkpoint_dir = args.output_dir / "batches"
    checkpoint_dir.mkdir(exist_ok=True)
    matrices, timings = [], []
    requests_this_run = 0
    for start in range(0, cells.n_obs, args.batch_size):
        end = min(start + args.batch_size, cells.n_obs)
        path = checkpoint_dir / f"{start:07d}-{end:07d}.npz"
        expected = json.dumps({**base, "start": start, "end": end}, sort_keys=True)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["provenance"]) != expected:
                    raise ValueError("Checkpoint provenance mismatch; use a new output directory.")
                values = checked_embedding(saved["embeddings"], end - start)
                seconds = float(saved["seconds"])
        else:
            t0 = time.monotonic()
            for attempt in range(3):
                try:
                    requests_this_run += 1
                    values = checked_embedding(client.encode_cells(
                        cells=cells[start:end].copy(), progress_bar=False, max_workers=1), end - start)
                    break
                except grpc.RpcError as error:
                    code = error.code().name
                    write_json(args.output_dir / "status.json", {
                        **base, "status": "api_error", "grpc_code": code,
                        "api_requests_sent": requests_this_run,
                        "failed_start": start, "failed_end": end, "attempt": attempt + 1})
                    if code not in {"UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED"} or attempt == 2:
                        raise SystemExit(f"AlphaGenome API request failed ({code}); completed batches retained.") from None
                    time.sleep(2 ** (attempt + 1))
            seconds = time.monotonic() - t0
            with tempfile.NamedTemporaryFile("wb", dir=checkpoint_dir, delete=False) as handle:
                np.savez_compressed(handle, embeddings=values, provenance=np.asarray(expected), seconds=seconds)
                temporary = Path(handle.name)
            temporary.replace(path)
            print(f"Encoded rows {start}:{end} in {seconds:.2f}s", flush=True)
        matrices.append(values)
        timings.append({"start": start, "end": end, "seconds": seconds})
    embeddings = checked_embedding(np.concatenate(matrices), cells.n_obs)
    consistency = {"checked": False}
    if getattr(args, "check_consistency", False):
        n_check = min(16, cells.n_obs)
        positions = np.arange(n_check - 1, -1, -1)
        requests_this_run += 1
        try:
            repeated = checked_embedding(client.encode_cells(
                cells=cells[positions].copy(), progress_bar=False, max_workers=1), n_check)
        except grpc.RpcError as error:
            raise SystemExit(f"Consistency request failed ({error.code().name}); completed batches retained.") from None
        reference = embeddings[positions]
        agrees = bool(np.allclose(reference, repeated, rtol=1e-5, atol=1e-5))
        consistency = {"checked": True, "cells": n_check, "rtol": 1e-5, "atol": 1e-5,
                       "reordered_repeat_agrees": agrees,
                       "max_absolute_difference": float(np.max(np.abs(reference - repeated)))}
        if not agrees:
            write_json(args.output_dir / "status.json", {**base, "status": "consistency_check_failed",
                       "api_requests_sent": requests_this_run, "consistency": consistency})
            raise SystemExit("Repeated/reordered pilot embeddings disagree; stop before a full-cohort run.")
    metadata = pd.read_csv(metadata_path)
    np.savez_compressed(args.output_dir / "alphagenome2_cell_embeddings.npz", embeddings=embeddings,
                        cell_index=metadata.cell_index.to_numpy())
    metadata.to_csv(args.output_dir / "metadata.csv", index=False)
    write_json(args.output_dir / "status.json", {**base, "status": "encoded",
               "api_requests_sent": requests_this_run,
               "request_count_scope": "this invocation, including retries; cached batches excluded",
               "consistency": consistency,
               "embedding_shape": list(embeddings.shape), "batch_timings": timings,
               "output_sha256": file_hash(args.output_dir / "alphagenome2_cell_embeddings.npz")})
    print(f"Saved {embeddings.shape[0]} x {embeddings.shape[1]} cell embeddings.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare", help="Offline count and cohort validation")
    prep.add_argument("--h5ad", type=Path, required=True)
    prep.add_argument("--selected-cells-csv", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--matrix-source", choices=["X", "raw"], default="X")
    prep.add_argument("--expected-cells", type=int)
    prep.add_argument("--read-chunk-size", type=int, default=512)
    prep.add_argument("--pilot-cells", type=int, default=128)
    prep.add_argument("--prepare-pilot-only", action="store_true", help="Read only the fixed engineering pilot from the source")
    prep.add_argument("--seed", type=int, default=20261209)
    extract = commands.add_parser("encode", help="Use the official hosted cell encoder")
    extract.add_argument("--prepared-dir", type=Path, required=True)
    extract.add_argument("--output-dir", type=Path, required=True)
    extract.add_argument("--api-key-file", type=Path)
    extract.add_argument("--batch-size", type=int, default=512)
    extract.add_argument("--pilot", action="store_true")
    extract.add_argument("--dry-run", action="store_true", help="Validate SDK inputs without network access")
    extract.add_argument("--check-consistency", action="store_true", help="Check repeated/reordered pilot inputs")
    args = parser.parse_args()
    if args.action == "prepare":
        if args.read_chunk_size <= 0:
            parser.error("read-chunk-size must be positive")
        prepare(args)
    else:
        if not 1 <= args.batch_size <= 1000:
            parser.error("batch-size must be between 1 and 1000")
        encode(args)


if __name__ == "__main__":
    main()
