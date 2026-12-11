#!/usr/bin/env python3
"""Donor-level sampling correction and expression-only marker sensitivities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from run_alphagenome2_bd_followup import BD, MARKERS, log_normalize, save_json

UNIT = ["dataset_id", "donor_id", "assay"]


def sampling_corrected_units(prediction, source, labels, minimum_coverage=.9):
    """Propagate within-stratum error distributions to uncapped source counts.

    Donor IDs are qualified by dataset and assay. Labels absent from the sample
    are not imputed; coverage is reported and incomplete donor units excluded.
    """
    keys = UNIT + ["true_label"]
    frequencies = prediction.groupby(keys + ["pred_label"]).size().rename("sample_cells").reset_index()
    frequencies["sample_total"] = frequencies.groupby(keys).sample_cells.transform("sum")
    weighted = frequencies.merge(source, on=keys, validate="many_to_one")
    weighted["estimated_predicted_cells"] = weighted.sample_cells / weighted.sample_total * weighted.source_cells
    covered = source.merge(prediction[keys].drop_duplicates(), on=keys, validate="one_to_one")
    coverage = source.groupby(UNIT).source_cells.sum().rename("source_total").to_frame()
    coverage = coverage.join(covered.groupby(UNIT).source_cells.sum().rename("covered_source_cells")).fillna(0).reset_index()
    coverage["coverage"] = coverage.covered_source_cells / coverage.source_total
    actual = covered.rename(columns={"true_label": "label", "source_cells": "true_cells"})
    estimated = weighted.groupby(UNIT + ["pred_label"]).estimated_predicted_cells.sum().reset_index().rename(columns={"pred_label": "label", "estimated_predicted_cells": "predicted_cells"})
    units = coverage.loc[coverage.coverage.ge(minimum_coverage), UNIT]
    grid = units.assign(_key=1).merge(pd.DataFrame({"label": list(labels), "_key": 1}), on="_key").drop(columns="_key")
    grid = grid.merge(actual[UNIT + ["label", "true_cells"]], on=UNIT + ["label"], how="left")
    grid = grid.merge(estimated, on=UNIT + ["label"], how="left").merge(coverage, on=UNIT)
    grid[["true_cells", "predicted_cells"]] = grid[["true_cells", "predicted_cells"]].fillna(0)
    grid["true_abundance"] = grid.true_cells / grid.covered_source_cells
    grid["predicted_abundance"] = grid.predicted_cells / grid.covered_source_cells
    grid["signed_error"] = grid.predicted_abundance - grid.true_abundance
    grid["absolute_error"] = grid.signed_error.abs()
    if len(grid):
        totals = grid.groupby(UNIT)[["true_abundance", "predicted_abundance"]].sum()
        np.testing.assert_allclose(totals, 1, atol=1e-6)
    return grid, coverage


def bootstrap_mean(values, draws=5000, seed=20261210):
    values = np.asarray(values, dtype=float)
    if len(values) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), (draws, len(values)))].mean(axis=1)
    return tuple(np.quantile(sampled, [.025, .975]))


def marker_analysis(args):
    prepared = args.output_dir / "prepared"
    metadata = pd.read_csv(prepared / "metadata.csv")
    metadata["donor_id"] = metadata.donor_id.astype(str)
    genes = pd.read_csv(prepared / "genes.csv")
    counts = sparse.load_npz(prepared / "counts_umi.npz")
    panel = set(np.load(prepared / "bd_detected_gene_union.npy").tolist())
    norm = log_normalize(counts)
    out = args.output_dir / "markers"
    out.mkdir(exist_ok=True)
    gene_map = {name: idx for idx, name in enumerate(genes.feature_name.astype(str))}
    cells = metadata[["cell_index", *UNIT, "label"]].copy()
    coverage = []
    for module, markers in MARKERS.items():
        available = [gene_map[gene] for gene in markers if gene in gene_map and gene_map[gene] in panel]
        for gene in markers:
            coverage.append({"module": module, "gene": gene, "in_feature_index": gene in gene_map,
                             "detected_in_BD": gene in gene_map and gene_map[gene] in panel,
                             "module_comparison_admissible": len(available) >= 2})
        cells[module + "_score"] = np.asarray(norm[:, available].mean(axis=1)).ravel() if len(available) >= 2 else np.nan
    cells["NK_minus_plasma"] = cells.NK_score - cells.plasma_score
    cells["monocyte_minus_neutrophil"] = cells.monocyte_score - cells.neutrophil_score
    original = pd.read_csv(args.project_root / "data/alphagenome2_bone_marrow/run/umi_compatible_strict/assay_erm/leave_one_context_predictions.csv")
    bd_pred = original.loc[original.assay.eq(BD), ["cell_index", "true_label", "pred_label"]]
    cells = cells.loc[cells.assay.eq(BD)].merge(bd_pred, on="cell_index", validate="one_to_one")
    cells["prediction_group"] = np.where(cells.true_label.eq(cells.pred_label), "annotation_retained", "assigned_other")
    cells.loc[cells.true_label.str.contains("natural killer") & cells.pred_label.eq("plasma cell"), "prediction_group"] = "NK_assigned_plasma"
    cells.loc[cells.true_label.eq("classical monocyte") & cells.pred_label.eq("neutrophil"), "prediction_group"] = "monocyte_assigned_neutrophil"
    columns = [key + "_score" for key in MARKERS] + ["NK_minus_plasma", "monocyte_minus_neutrophil"]
    donor = cells.groupby(UNIT + ["true_label", "prediction_group"])[columns].mean().reset_index()
    donor = donor.merge(cells.groupby(UNIT + ["true_label", "prediction_group"]).size().rename("cells").reset_index(), on=UNIT + ["true_label", "prediction_group"])
    summary = donor.groupby(["true_label", "prediction_group"]).agg(
        donors=("donor_id", "nunique"), median_cells=("cells", "median"),
        median_NK_score=("NK_score", "median"), median_plasma_score=("plasma_score", "median"),
        median_NK_minus_plasma=("NK_minus_plasma", "median"),
        median_monocyte_score=("monocyte_score", "median")).reset_index()
    nk = donor.loc[donor.true_label.str.contains("natural killer") & donor.cells.ge(5)]
    paired = nk.pivot(index=UNIT, columns="prediction_group", values="NK_minus_plasma")
    if {"annotation_retained", "NK_assigned_plasma"} <= set(paired.columns):
        paired = paired.dropna(subset=["annotation_retained", "NK_assigned_plasma"])
        paired["misassigned_minus_retained"] = paired.NK_assigned_plasma - paired.annotation_retained
        paired.to_csv(out / "NK_paired_donor_marker_comparison.csv")
        interval = bootstrap_mean(paired.misassigned_minus_retained)
        save_json(out / "NK_paired_summary.json", {"paired_donors": len(paired),
            "minimum_cells_per_prediction_group": 5, "mean_difference": float(paired.misassigned_minus_retained.mean()),
            "donor_bootstrap_ci_low": interval[0], "donor_bootstrap_ci_high": interval[1]})
    cells.to_csv(out / "cell_scores.csv.gz", index=False)
    donor.to_csv(out / "donor_scores.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "marker_coverage.csv", index=False)
    save_json(out / "limitations.json", {"measurement": "same expression measurements as encoder input; NOT independent biological validation",
        "normalization": "log1p counts per 10000; use only prespecified markers detected in the BD feature union; >=2 per module",
        "absence": "unmeasured panel genes do not count as evidence of lineage absence",
        "reference": "annotated plasma available within BD; annotated neutrophils absent in this selected BD cohort",
        "labels": "source annotations, no blinded expert adjudication"})
    print(summary.to_string(index=False), flush=True)


def abundance_analysis(args):
    metadata = pd.read_csv(args.output_dir / "prepared/metadata.csv")
    labels = sorted(metadata.label.unique())
    source = pd.read_csv(args.output_dir / "prepared/source_stratum_counts.csv")
    source["donor_id"] = source.donor_id.astype(str)
    paths = [args.output_dir / "linear_controls/predictions.csv.gz"]
    paths.extend(path for path in sorted((args.output_dir / "interventions").glob("seed_*/predictions.csv.gz"))
                 if (path.parent / "completed.json").exists())
    grids, coverages = [], []
    for path in paths:
        if not path.exists():
            continue
        pred = pd.read_csv(path)
        pred["donor_id"] = pred.donor_id.astype(str)
        pred["regime"] = np.where(pred.split.str.startswith("cv_"), "observed_donor_cv", "unseen_assay")
        for key, frame in pred.groupby(["representation", "method", "seed", "regime"]):
            if frame.cell_index.duplicated().any():
                raise ValueError("Each cell must appear once per regime/method/seed.")
            grid, coverage = sampling_corrected_units(frame, source, labels)
            for name, value in zip(["representation", "method", "seed", "regime"], key):
                grid[name] = value
                coverage[name] = value
            grids.append(grid)
            coverages.append(coverage)
    if not grids:
        raise FileNotFoundError("No completed prediction files yet.")
    out = args.output_dir / "abundance"
    out.mkdir(exist_ok=True)
    grid = pd.concat(grids, ignore_index=True)
    grid.to_csv(out / "donor_label_reconstruction.csv.gz", index=False)
    pd.concat(coverages).to_csv(out / "reconstruction_coverage.csv", index=False)
    group = ["representation", "method", "seed", "regime", "assay"]
    summary = grid.groupby(group).agg(donor_units=("donor_id", "nunique"),
        abundance_mae=("absolute_error", "mean"), mean_coverage=("coverage", "mean")).reset_index()
    summary.to_csv(out / "summary_per_seed.csv", index=False)
    composition = grid.groupby(group + ["label"])[["true_abundance", "predicted_abundance", "signed_error", "absolute_error"]].mean().reset_index()
    composition.to_csv(out / "donor_mean_composition_per_seed.csv", index=False)
    donor_mae = grid.groupby(group + ["dataset_id", "donor_id"]).absolute_error.mean().reset_index()
    improvements = []
    for regime in ["observed_donor_cv", "unseen_assay"]:
        frame = donor_mae.loc[donor_mae.assay.eq(BD) & donor_mae.representation.eq("AG2") & donor_mae.regime.eq(regime)]
        if "erm_mlp" not in set(frame.method):
            continue
        paired = frame.pivot(index=["seed", "dataset_id", "donor_id"], columns="method", values="absolute_error")
        for method in ["label_context_reweight", "sca_lite", "group_dro"]:
            if method not in paired:
                continue
            matched = paired[["erm_mlp", method]].dropna().reset_index()
            matched["reduction"] = matched.erm_mlp - matched[method]
            # Average training seeds within donor first; do not count donor-seed
            # repetitions as independent biological observations.
            donor_gain = matched.groupby("donor_id").reduction.mean()
            low, high = bootstrap_mean(donor_gain)
            seed_gain = matched.groupby("seed").reduction.mean()
            improvements.append({"regime": regime, "method": method, "donors": len(donor_gain),
                "training_seeds": matched.seed.nunique(), "baseline_mae": matched.erm_mlp.mean(),
                "intervention_mae": matched[method].mean(), "mae_reduction": donor_gain.mean(),
                "mae_reduction_ci_low": low, "mae_reduction_ci_high": high,
                "seed_reduction_min": seed_gain.min(), "seed_reduction_max": seed_gain.max(),
                "seeds_improved": int(seed_gain.gt(0).sum())})
    pd.DataFrame(improvements).to_csv(out / "BD_paired_intervention_gain.csv", index=False)
    save_json(out / "protocol.json", {"minimum_unit_coverage": .9, "bootstrap": "5000 donor resamples after averaging fixed-model training seeds within each donor; no seed-bootstrap inference",
        "population": "six selected annotated lineages, donor/dataset/assay strata; not all bone-marrow cell types",
        "estimator": "source stratum size times sampled conditional prediction frequencies; capped sample correction; source annotations not independent truth",
        "gene_panel": "no biological-remodeling or disease causality claim"})
    print(summary.loc[summary.assay.eq(BD)].to_string(index=False), flush=True)
    if improvements:
        print(pd.DataFrame(improvements).to_string(index=False), flush=True)


def disease_analysis(args):
    """Inventory all six-lineage disease contrasts, including inadmissible ones.

    Biological groups are within the BD assay. Their reference is source
    annotation, not independent clinical validation. No claim is made that
    an imprecise reference contrast establishes a disease effect.
    """
    prepared = args.output_dir / "prepared"
    metadata = pd.read_csv(prepared / "metadata.csv")
    metadata["donor_id"] = metadata.donor_id.astype(str)
    metadata = metadata.loc[metadata.assay.eq(BD)]
    if metadata.groupby(UNIT).disease.nunique().max() != 1:
        raise ValueError("Mixed disease annotations within a donor unit.")
    disease = metadata[UNIT + ["disease"]].drop_duplicates()
    abundance = pd.read_csv(args.output_dir / "abundance/donor_label_reconstruction.csv.gz")
    abundance["donor_id"] = abundance.donor_id.astype(str)
    abundance = abundance.loc[abundance.assay.eq(BD) & abundance.regime.eq("unseen_assay")]
    abundance = abundance.merge(disease, on=UNIT, validate="many_to_one")
    disease_counts = disease.groupby("disease").donor_id.nunique()
    cases = [name for name in ["acute myeloid leukemia", "acute promyelocytic leukemia"]
             if disease_counts.get(name, 0) >= 5 and disease_counts.get("normal", 0) >= 5]
    rows, gains = [], []
    rng = np.random.default_rng(20261210)
    for case in cases:
        # One common resampling of each biological group is reused by all methods.
        groups = {name: sorted(disease.loc[disease.disease.eq(name), "donor_id"].unique()) for name in ["normal", case]}
        draws = {name: rng.integers(0, len(donors), (5000, len(donors))) for name, donors in groups.items()}
        for label in sorted(abundance.label.unique()):
            local = abundance.loc[abundance.label.eq(label) & abundance.disease.isin(["normal", case])]
            methods = {}
            reference_boot = None
            for (representation, method), frame in local.groupby(["representation", "method"]):
                # Fixed models/initialization seeds averaged per biological donor.
                donor = frame.groupby(["disease", "donor_id"])[["true_abundance", "predicted_abundance", "true_cells"]].mean()
                arrays = {}
                for name, ids in groups.items():
                    group = donor.loc[name].reindex(ids)
                    if group.isna().any().any():
                        raise ValueError("Incomplete donor set across methods; do not compare different cohorts.")
                    arrays[name] = group
                true_delta = arrays[case].true_abundance.mean() - arrays["normal"].true_abundance.mean()
                pred_delta = arrays[case].predicted_abundance.mean() - arrays["normal"].predicted_abundance.mean()
                true_boot = (arrays[case].true_abundance.to_numpy()[draws[case]].mean(axis=1)
                             - arrays["normal"].true_abundance.to_numpy()[draws["normal"]].mean(axis=1))
                pred_boot = (arrays[case].predicted_abundance.to_numpy()[draws[case]].mean(axis=1)
                             - arrays["normal"].predicted_abundance.to_numpy()[draws["normal"]].mean(axis=1))
                if reference_boot is not None:
                    np.testing.assert_allclose(true_boot, reference_boot, atol=1e-7)
                reference_boot = true_boot
                distortion = pred_boot - true_boot
                observed_distortion = pred_delta - true_delta
                normal_positive = int(arrays["normal"].true_cells.gt(0).sum())
                case_positive = int(arrays[case].true_cells.gt(0).sum())
                support = normal_positive >= 5 and case_positive >= 5 and arrays["normal"].true_cells.sum() >= 20 and arrays[case].true_cells.sum() >= 20
                row = {"comparison": case + " - normal", "label": label, "representation": representation,
                       "method": method, "training_seeds": frame.seed.nunique(),
                       "normal_donors": len(groups["normal"]), "disease_donors": len(groups[case]),
                       "normal_positive_donors": normal_positive, "disease_positive_donors": case_positive,
                       "support_n20_d5": support, "reference_contrast": true_delta,
                       "predicted_contrast": pred_delta, "distortion": observed_distortion,
                       "reference_ci_low": np.quantile(true_boot, .025), "reference_ci_high": np.quantile(true_boot, .975),
                       "distortion_ci_low": np.quantile(distortion, .025), "distortion_ci_high": np.quantile(distortion, .975),
                       "point_direction_reversed": bool(true_delta * pred_delta < 0)}
                rows.append(row)
                methods[(representation, method)] = (observed_distortion, distortion)
            if ("AG2", "erm_mlp") in methods:
                base, base_boot = methods[("AG2", "erm_mlp")]
                for method in ["label_context_reweight", "sca_lite", "group_dro"]:
                    if ("AG2", method) not in methods:
                        continue
                    value, boot = methods[("AG2", method)]
                    reduction = np.abs(base_boot) - np.abs(boot)
                    gains.append({"comparison": case + " - normal", "label": label, "method": method,
                                  "absolute_distortion_reduction": abs(base) - abs(value),
                                  "ci_low": np.quantile(reduction, .025), "ci_high": np.quantile(reduction, .975)})
    out = args.output_dir / "disease_comparisons"
    out.mkdir(exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out / "all_annotation_anchored_contrasts.csv", index=False)
    result.loc[result.support_n20_d5].to_csv(out / "support_eligible_contrasts.csv", index=False)
    pd.DataFrame(gains).to_csv(out / "paired_intervention_distortion_reduction.csv", index=False)
    save_json(out / "protocol.json", {"comparisons": cases, "source": "within BD Targeted, annotation-anchored six-lineage abundance",
        "selection": "all six labels for each disease with >=5 cohort donors; no effect-size/direction filtering",
        "bootstrap": "5000 stratified donor draws shared across methods; model seeds averaged within donor",
        "support": "source label count>=20 and positive donors>=5 in both cohorts; zero-lineage controls still inventoried but not support-eligible",
        "reference": "annotation contrast is a point estimate, not proof of a biological disease effect; inspect its CI",
        "multiple_testing": "exploratory effect-size inventory; no p-values or FDR claims"})
    print(result.loc[result.support_n20_d5, ["comparison", "label", "representation", "method", "reference_contrast", "predicted_contrast", "distortion", "point_direction_reversed"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["markers", "abundance", "disease"])
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    {"markers": marker_analysis, "abundance": abundance_analysis, "disease": disease_analysis}[args.action](args)


if __name__ == "__main__":
    main()
