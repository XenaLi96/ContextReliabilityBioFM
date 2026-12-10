#!/usr/bin/env python3
"""Prepare an assay-compatible subset or summarize saved AG2 audit predictions.

Intervals resample donor IDs jointly across contexts. They condition on fixed
predictions and on retaining every observed class in the relevant contexts.
No p-value, FDR claim, or training-seed uncertainty is inferred from these CIs.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extract_alphagenome2_cell_embeddings import file_hash, write_json
from run_systematic_audit_robustness import balanced_accuracy, support_stats


def umi_subset(embedding_dir: Path, output_dir: Path) -> None:
    metadata = pd.read_csv(embedding_dir / "metadata.csv")
    with np.load(embedding_dir / "alphagenome2_cell_embeddings.npz", allow_pickle=False) as data:
        embeddings = data["embeddings"]
        np.testing.assert_array_equal(data["cell_index"], metadata.cell_index.to_numpy())
    excluded = metadata.assay.astype(str).str.contains("smart-seq", case=False, regex=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata.loc[~excluded].to_csv(output_dir / "metadata.csv", index=False)
    np.savez_compressed(output_dir / "alphagenome2_cell_embeddings.npz",
                        embeddings=embeddings[~excluded],
                        cell_index=metadata.loc[~excluded, "cell_index"].to_numpy())
    write_json(output_dir / "subset.json", {
        "scope": "UMI-compatible assay subset; exclude known non-UMI Smart-seq assays before head fitting",
        "source_cells": len(metadata), "cells": int((~excluded).sum()),
        "donors": int(metadata.loc[~excluded, "donor_id"].nunique()),
        "excluded_cells": int(excluded.sum()),
        "excluded_assays": sorted(metadata.loc[excluded, "assay"].unique().tolist()),
        "source_embedding_sha256": file_hash(embedding_dir / "alphagenome2_cell_embeddings.npz"),
        "sampling_based_on_model_outputs": False,
    })
    print(f"UMI-compatible subset: {(~excluded).sum()} cells; excluded {excluded.sum()} Smart-seq cells.")


def bootstrap_profile(frame, axis, draws, seed):
    donors = sorted(frame.donor_id.astype(str).unique())
    contexts = sorted(frame[axis].astype(str).unique())
    labels = sorted(frame.true_label.astype(str).unique())
    donor_code = pd.Categorical(frame.donor_id.astype(str), categories=donors).codes
    context_code = pd.Categorical(frame[axis].astype(str), categories=contexts).codes
    label_code = pd.Categorical(frame.true_label.astype(str), categories=labels).codes
    shape = (len(donors), len(contexts), len(labels))
    totals = np.zeros(shape, dtype=np.float64)
    correct = np.zeros_like(totals)
    np.add.at(totals, (donor_code, context_code, label_code), 1)
    np.add.at(correct, (donor_code, context_code, label_code),
              frame.true_label.astype(str).eq(frame.pred_label.astype(str)).to_numpy())
    original_totals = totals.sum(axis=0)
    present = original_totals > 0
    point = np.divide(correct.sum(axis=0), original_totals,
                      out=np.zeros_like(original_totals), where=present).sum(axis=1) / present.sum(axis=1)
    eligible = (present.sum(axis=1) >= 2) & (original_totals.sum(axis=1) >= 20)
    if eligible.sum() < 2:
        raise ValueError("Fewer than two evaluable contexts.")
    best = np.flatnonzero(eligible)[np.argmax(point[eligible])]
    worst = np.flatnonzero(eligible)[np.argmin(point[eligible])]
    rng = np.random.default_rng(seed)
    multiplicity = rng.multinomial(len(donors), np.full(len(donors), 1 / len(donors)), size=draws)
    sampled_total = np.einsum("bd,dck->bck", multiplicity, totals)
    sampled_correct = np.einsum("bd,dck->bck", multiplicity, correct)
    recall = np.divide(sampled_correct, sampled_total, out=np.zeros_like(sampled_correct), where=sampled_total > 0)
    scores = recall.sum(axis=2) / present.sum(axis=1)
    complete = np.all((sampled_total > 0) | ~present[None, :, :], axis=2)
    scores[~complete] = np.nan
    fixed_gap = scores[:, best] - scores[:, worst]
    valid = np.isfinite(fixed_gap)
    gap_ci = np.quantile(fixed_gap[valid], [0.025, 0.975]) if valid.any() else [np.nan, np.nan]
    rows = []
    for i, context in enumerate(contexts):
        group = frame.loc[frame[axis].astype(str).eq(context)]
        values = scores[np.isfinite(scores[:, i]), i]
        interval = np.quantile(values, [0.025, 0.975]) if len(values) else [np.nan, np.nan]
        rows.append({"context_value": context, "cells": len(group),
                     "donors": int(group.donor_id.nunique()), "labels": int(group.true_label.nunique()),
                     "balanced_accuracy": point[i], "ci_low": interval[0], "ci_high": interval[1],
                     "bootstrap_complete_label_fraction": len(values) / draws,
                     "evaluable_context": bool(eligible[i])})
    result = {"average_ba": balanced_accuracy(frame), "best_ba": point[best],
              "worst_ba": point[worst], "gap": point[best] - point[worst],
              "gap_ci_low": gap_ci[0], "gap_ci_high": gap_ci[1],
              "gap_bootstrap_valid_fraction": float(valid.mean()),
              "best_context": contexts[best], "worst_context": contexts[worst],
              "worst_context_donors": rows[worst]["donors"],
              "cells": len(frame), "donors": len(donors), "contexts": int(eligible.sum())}
    min_label_donors = []
    for index in [best, worst]:
        group = frame.loc[frame[axis].astype(str).eq(contexts[index])]
        min_label_donors.append(int(group.groupby("true_label").donor_id.nunique().min()))
    result["best_context_min_label_donors"] = min_label_donors[0]
    result["worst_context_min_label_donors"] = min_label_donors[1]
    result["diagnostic_gap_ci_low"] = result["gap_ci_low"]
    result["diagnostic_gap_ci_high"] = result["gap_ci_high"]
    result["gap_ci_admissible_d5"] = bool(min(min_label_donors) >= 5)
    if not result["gap_ci_admissible_d5"]:
        result["gap_ci_low"], result["gap_ci_high"] = np.nan, np.nan
    return result, rows


def supported_pairs(frame, axis, draws, seed):
    counts = frame.groupby([axis, "true_label"], observed=True).agg(
        cells=("true_label", "size"), donors=("donor_id", "nunique")).reset_index()
    adequate = counts.loc[counts.cells.ge(20) & counts.donors.ge(5)]
    label_sets = {str(context): set(group.true_label.astype(str))
                  for context, group in adequate.groupby(axis, observed=True)}
    records = []
    for left, right in combinations(sorted(label_sets), 2):
        shared = sorted(label_sets[left] & label_sets[right])
        if len(shared) < 2:
            continue
        comparison = frame.loc[frame[axis].astype(str).isin([left, right])
                               & frame.true_label.astype(str).isin(shared)].copy()
        profile, _ = bootstrap_profile(comparison, axis, draws, seed + len(records))
        records.append({"context_a": left, "context_b": right,
                        "shared_labels": json.dumps(shared), "shared_label_count": len(shared),
                        "ba_a": balanced_accuracy(comparison.loc[comparison[axis].eq(left)]),
                        "ba_b": balanced_accuracy(comparison.loc[comparison[axis].eq(right)]),
                        **profile})
    return records


def summarize(run_root: Path, output_dir: Path, draws: int, seed: int):
    results, bins, support_rows, pair_rows = [], [], [], []
    for scope in ["full_cohort_sensitivity", "full_cohort_strict", "umi_compatible_strict"]:
        for axis in ["assay", "dataset_id"]:
            directory = run_root / scope / f"{axis}_erm"
            for regime, filename in [("observed_context", "predictions.csv"),
                                      ("unseen_context", "leave_one_context_predictions.csv")]:
                path = directory / filename
                if not path.exists():
                    continue
                frame = pd.read_csv(path)
                if "method" in frame:
                    frame = frame.loc[frame.method.eq("erm")].copy()
                if regime == "unseen_context":
                    frame = frame.loc[frame.context_field.eq(axis)].copy()
                frame["_cluster"] = frame.donor_id.astype(str)
                profile, context_rows = bootstrap_profile(frame, axis, draws, seed + len(results))
                provenance = {"scope": scope, "context_axis": axis, "regime": regime,
                              "source_predictions": str(path), "prediction_sha256": file_hash(path)}
                pair_rows.extend({**provenance, **row} for row in
                                 supported_pairs(frame, axis, draws, seed + 10000 + len(results) * 100))
                thresholds = []
                for minimum in [3, 5, 8]:
                    info = support_stats(frame, axis, "_cluster", 20, minimum)
                    thresholds.append({**provenance, "min_donors": minimum, **info})
                counts = frame.groupby(["true_label", axis], observed=True).agg(
                    cells=("true_label", "size"), donors=("donor_id", "nunique")).reset_index()
                counts.to_csv(output_dir / f"support_cells_{scope}_{axis}_{regime}.csv", index=False)
                support_rows.extend(thresholds)
                main_support = thresholds[1]
                results.append({**provenance, **profile,
                                "support_coverage_d5": main_support["support_coverage"],
                                "n_bootstrap": draws,
                                "interval_method": "joint_donor_resampling_fixed_contexts_complete_original_labels",
                                "training_seed": 20260612, "training_seeds": 1})
                bins.extend({**provenance, **row} for row in context_rows)
    result = pd.DataFrame(results)
    result.to_csv(output_dir / "audit_summary.csv", index=False)
    pd.DataFrame(bins).to_csv(output_dir / "context_bins.csv", index=False)
    pd.DataFrame(support_rows).to_csv(output_dir / "support_sensitivity.csv", index=False)
    pair_table = pd.DataFrame(pair_rows)
    pair_table.to_csv(output_dir / "support_adequate_pairs.csv", index=False)
    report = ["# AlphaGenome 2 cell-encoder bone-marrow audit", "",
              "This is an audit of the hosted single-cell autoencoder, not the full DNA/variant model.", "",
              "## UMI-compatible assays, donor-disjoint evaluation", "",
              "Raw context profiles below are descriptive; low-support worst bins are not inferential claims.", "",
              "| Evaluation | Average BA | Worst BA | Context gap | Worst-bin donors | Reportable gap CI |",
              "|---|---:|---:|---:|---:|---|" ]
    primary = result.loc[result.scope.eq("umi_compatible_strict")]
    for row in primary.itertuples():
        interval = f"[{row.gap_ci_low:.3f}, {row.gap_ci_high:.3f}]" if row.gap_ci_admissible_d5 else "Withheld: label-level donor support <5"
        report.append(f"| {row.context_axis} / {row.regime} | {row.average_ba:.3f} | {row.worst_ba:.3f} | "
                      f"{row.gap:.3f} | {row.worst_context_donors} | {interval} |")
    report.extend(["", "## All support-adequate, label-matched pairs in the UMI-compatible strict audit", "",
                   "Pairs are enumerated by metadata support alone: at least two shared labels, each with >=20 cells and >=5 donor IDs in BOTH contexts. Scores use the identical shared-label set. No pair is selected by its observed gap.", "",
                   "| Axis / evaluation | Context A | Context B | Shared labels | BA A | BA B | Absolute gap | Fixed-direction 95% donor CI |",
                   "|---|---|---|---:|---:|---:|---:|---|" ])
    if not pair_table.empty:
        for row in pair_table.loc[pair_table.scope.eq("umi_compatible_strict")].itertuples():
            report.append(f"| {row.context_axis} / {row.regime} | {row.context_a} | {row.context_b} | "
                          f"{row.shared_label_count} | {row.ba_a:.3f} | {row.ba_b:.3f} | {row.gap:.3f} | "
                          f"[{row.gap_ci_low:.3f}, {row.gap_ci_high:.3f}] |")
    report.extend(["", "## Interpretation boundaries", "",
                   f"- CIs use {draws:,} joint donor resamples and fixed observed best/worst bins; they are not significance tests for an adaptively selected maximum gap.",
                   "- Intervals condition on replicates retaining every original label in both fixed bins. The valid-replicate fraction is reported; sparse contexts warrant caution.",
                   "- Raw gap CIs are withheld if either fixed bin contains a label with <5 donor IDs; degenerate one-donor bootstrap intervals are not presented as population precision. Diagnostic numerical intervals remain explicitly labeled in the CSV.",
                   "- Label-matched pair intervals are exploratory effect-size summaries, not multiplicity-corrected significance tests or evidence of a causal assay effect.",
                   "- Only one fixed training seed and two grouped CV folds are included. The intervals do not quantify training-seed variation.",
                   "- The UMI-compatible subset excludes Smart-seq2 before downstream head fitting. Full mixed-assay results are descriptive sensitivities.",
                   "- Strict leave-one evaluation excludes all held-out-context donor identifiers from training. Historical context-only runs are retained separately.",
                   "- CELLxGENE pretraining overlap has not been excluded. Donor grouping applies to downstream fitting only.",
                   "- Support coverage and all label-context donor counts are reported, including low-support worst contexts. No biological mechanism or mitigation-superiority claim is made.",
                   "- No historical FDR headline was modified; no p-values or new significant-failure proportion are asserted here.", ""])
    (output_dir / "REPORT.md").write_text("\n".join(report))
    print(result[["scope", "context_axis", "regime", "average_ba", "worst_ba", "gap", "worst_context_donors", "support_coverage_d5"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["umi-subset", "report"])
    parser.add_argument("--embedding-dir", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "umi-subset":
        umi_subset(args.embedding_dir, args.output_dir)
    else:
        summarize(args.run_root, args.output_dir, args.n_bootstrap, args.seed)


if __name__ == "__main__":
    main()
