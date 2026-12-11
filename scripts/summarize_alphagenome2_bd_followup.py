#!/usr/bin/env python3
"""Summarize a complete five-seed follow-up, including unfavorable outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_alphagenome2_bd_followup import BD, METHODS, score

NAMES = {"erm_mlp": "Baseline MLP", "label_context_reweight": "LC-Reweight",
         "sca_lite": "SCA-Align", "group_dro": "GroupDRO"}


def paired_ba_intervals(frame, draws=5000):
    """Joint donor bootstrap, training seeds averaged within each test cell."""
    donors = sorted(frame.donor_id.unique())
    labels = sorted(frame.true_label.unique())
    frame = frame.copy()
    frame["correct"] = frame.true_label.eq(frame.pred_label).astype(float)
    avg = frame.groupby(["cell_index", "donor_id", "true_label", "method"]).correct.mean().reset_index()
    base = avg.loc[avg.method.eq("erm_mlp")]
    totals = np.zeros((len(donors), len(labels)))
    dc, lc = {d: i for i, d in enumerate(donors)}, {label: i for i, label in enumerate(labels)}
    for row in base.itertuples():
        totals[dc[row.donor_id], lc[row.true_label]] += 1
    weights = np.random.default_rng(20261210).multinomial(len(donors), np.full(len(donors), 1 / len(donors)), size=draws)
    denominator = weights @ totals
    valid = (denominator > 0).all(axis=1)
    records = []
    for method in METHODS[1:]:
        local = avg.loc[avg.method.eq(method)].merge(base[["cell_index", "correct"]], on="cell_index", suffixes=("", "_baseline"), validate="one_to_one")
        assert len(local) == len(base)
        delta = np.zeros_like(totals)
        for row in local.itertuples():
            delta[dc[row.donor_id], lc[row.true_label]] += row.correct - row.correct_baseline
        values = ((weights[valid] @ delta) / denominator[valid]).mean(axis=1)
        low, high = np.quantile(values, [.025, .975])
        records.append({"method": method, "ba_gain": float((delta.sum(axis=0) / totals.sum(axis=0)).mean()),
                        "ci_low": low, "ci_high": high, "valid_bootstrap_fraction": valid.mean(),
                        "donors": len(donors), "bootstrap": draws,
                        "interval_scope": "fixed fitted models, paired donors, seed-averaged predictions; exploratory"})
    return pd.DataFrame(records)


def plot_review(output, linear, metrics, reconstruction):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    representations = ["AG2", "training_HVG_PCA", "BD_panel_PCA_diagnostic"]
    names = ["AG2", "Training-only\nHVG/PCA", "Matched-panel PCA\n(target-aware diagnostic)"]
    bd = linear.loc[linear.split.eq("holdout_2")]
    values = [score(g.true_label.to_numpy(), g.pred_label.to_numpy()) for r in representations for _, g in [(r, bd.loc[bd.representation.eq(r)])]]
    axes[0, 0].bar(np.arange(3), np.asarray(values) * 100, color=["#648293", "#99B7AA", "#D6B57B"], width=.6)
    axes[0, 0].set(xticks=np.arange(3), xticklabels=names, ylim=(0, 105), ylabel="BD balanced accuracy (%)", title="a  Gene coverage is a major diagnostic factor")
    for i, value in enumerate(values):
        axes[0, 0].text(i, value * 100 + 2, f"{value*100:.1f}", ha="center")
    ag = bd.loc[bd.representation.eq("AG2")]
    truth = sorted(ag.true_label.unique())
    pred = sorted(set(ag.pred_label) | set(truth))
    matrix = pd.crosstab(ag.true_label, ag.pred_label).reindex(index=truth, columns=pred, fill_value=0).to_numpy(dtype=float)
    matrix = matrix / matrix.sum(axis=1, keepdims=True) * 100
    label = lambda x: "NK" if "natural killer" in x else {"classical monocyte": "Monocyte", "precursor B cell": "Pre-B", "plasma cell": "Plasma", "neutrophil": "Neutrophil"}.get(x, x)
    axes[0, 1].imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    axes[0, 1].set(xticks=np.arange(len(pred)), xticklabels=[label(x) for x in pred],
                   yticks=np.arange(len(truth)), yticklabels=[label(x) for x in truth],
                   xlabel="Predicted lineage", ylabel="Source annotation", title="b  Errors systematically change lineage identity")
    for i in range(len(truth)):
        for j in range(len(pred)):
            if matrix[i, j] >= 1:
                axes[0, 1].text(j, i, f"{matrix[i,j]:.0f}", ha="center", va="center", color="white" if matrix[i,j] > 50 else "#243746", fontsize=9)
    colors = ["#78858E", "#D28A39", "#258778", "#8775A4"]
    for i, method in enumerate(METHODS):
        values = metrics.loc[metrics.method.eq(method) & metrics.split.eq("holdout_2"), "balanced_accuracy"].to_numpy() * 100
        axes[1, 0].bar(i, values.mean(), width=.6, color=colors[i], alpha=.75)
        axes[1, 0].scatter(i + np.linspace(-.12, .12, len(values)), values, s=25, facecolor="white", edgecolor=colors[i], zorder=3)
    axes[1, 0].set(xticks=range(4), xticklabels=["Baseline\nMLP", "LC-Reweight", "SCA-Align", "GroupDRO"],
                   ylim=(0, 105), ylabel="BD balanced accuracy (%)", title="c  Matched head and tuning budget · 5 seeds")
    bd_reconstruction = reconstruction.loc[reconstruction.assay.eq(BD) & reconstruction.regime.eq("unseen_assay") & reconstruction.representation.eq("AG2") & reconstruction.method.isin(METHODS)]
    donor = bd_reconstruction.groupby(["method", "seed", "dataset_id", "donor_id"]).absolute_error.mean().reset_index()
    donor = donor.groupby(["method", "dataset_id", "donor_id"]).absolute_error.mean().reset_index()
    data = [donor.loc[donor.method.eq(method), "absolute_error"].to_numpy() * 100 for method in METHODS]
    violin = axes[1, 1].violinplot(data, positions=range(4), widths=.7, showextrema=False)
    for body, color in zip(violin["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(.25)
    for i, values in enumerate(data):
        axes[1, 1].scatter(i + np.linspace(-.17, .17, len(values)), values, s=15, color=colors[i], alpha=.65)
        axes[1, 1].plot([i-.2, i+.2], [values.mean()]*2, color="#263746", lw=2)
    axes[1, 1].set(xticks=range(4), xticklabels=["Baseline\nMLP", "LC-Reweight", "SCA-Align", "GroupDRO"],
                   ylabel="Donor abundance MAE (percentage points)", title="d  Does intervention repair cell composition?")
    fig.savefig(output / "BD_followup_review.pdf", bbox_inches="tight")
    fig.savefig(output / "BD_followup_review.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir
    out = root / "summary"
    out.mkdir(exist_ok=True)
    complete = sorted((root / "interventions").glob("seed_*/completed.json"))
    if len(complete) != 5:
        raise RuntimeError(f"Need all five completed seeds, found {len(complete)}.")
    records = [json.loads(path.read_text()) for path in complete]
    assert {record["seed"] for record in records} == set(range(20260612, 20260617))
    assert len({record["source_training_code_sha256"] for record in records}) == 1
    frames, metrics = [], []
    for path in complete:
        frame = pd.read_csv(path.parent / "predictions.csv.gz")
        frame["donor_id"] = frame.donor_id.astype(str)
        assert len(frame) == 4 * (21531 + 15841)
        frames.append(frame)
        metrics.append(pd.read_csv(path.parent / "metrics.csv"))
    pred = pd.concat(frames, ignore_index=True)
    metric = pd.concat(metrics, ignore_index=True)
    recall = pred.assign(correct=pred.true_label.eq(pred.pred_label)).groupby(["seed", "split", "method", "assay", "true_label"]).agg(cells=("cell_index", "size"), recall=("correct", "mean")).reset_index()
    recall.to_csv(out / "cell_type_recall_per_seed.csv", index=False)
    metric.to_csv(out / "all_metrics_per_seed.csv", index=False)
    bd_metrics = metric.loc[metric.split.eq("holdout_2")].groupby("method").balanced_accuracy.agg(["mean", "std", "min", "max"])
    bd_metrics.to_csv(out / "BD_BA_across_seeds.csv")
    gain = paired_ba_intervals(pred.loc[pred.split.eq("holdout_2")])
    gain.to_csv(out / "BD_paired_BA_gain.csv", index=False)
    linear = pd.read_csv(root / "linear_controls/predictions.csv.gz")
    reconstruction = pd.read_csv(root / "abundance/donor_label_reconstruction.csv.gz")
    plot_review(out, linear, metric, reconstruction)
    abundance = pd.read_csv(root / "abundance/summary_per_seed.csv")
    abundance = abundance.loc[abundance.assay.eq(BD) & abundance.regime.eq("unseen_assay")]
    lines = ["# AlphaGenome 2 BD follow-up", "", "## Linear controls: same frozen cohort and exact original split", "",
             "| Representation | BD BA (%) | Sampling-corrected donor MAE (pp) |", "|---|---:|---:|"]
    for representation in ["AG2", "training_HVG_PCA", "BD_panel_PCA_diagnostic"]:
        local = linear.loc[linear.representation.eq(representation) & linear.split.eq("holdout_2")]
        mae = abundance.loc[abundance.representation.eq(representation) & abundance.method.eq("linear_ERM"), "abundance_mae"].iloc[0]
        lines.append(f"| {representation} | {100*score(local.true_label.to_numpy(),local.pred_label.to_numpy()):.2f} | {mae*100:.2f} |")
    lines.extend(["", "Panel PCA uses unlabeled target gene availability: a transductive diagnostic, not a training-only intervention.", "",
                  "## Matched-head interventions: five seeds", "", "| Method | BD BA mean ± seed SD (%) | Donor MAE mean (pp) |", "|---|---:|---:|"])
    for method in METHODS:
        mae = abundance.loc[abundance.method.eq(method), "abundance_mae"].mean()
        row = bd_metrics.loc[method]
        lines.append(f"| {NAMES[method]} | {row['mean']*100:.2f} ± {row['std']*100:.2f} | {mae*100:.2f} |")
    lines.extend(["", "## Paired BD BA changes versus matched Baseline MLP", "",
                  "| Method | BA gain (pp) | Exploratory paired-donor 95% interval (pp) |", "|---|---:|---:|"])
    for row in gain.itertuples():
        lines.append(f"| {NAMES[row.method]} | {row.ba_gain*100:.2f} | [{row.ci_low*100:.2f}, {row.ci_high*100:.2f}] |")
    lines.extend(["", "Intervals condition on five fixed fitted models; seeds are averaged within donor, not treated as extra independent donors.",
        "This is an exploratory selected-case follow-up, not a confirmatory/FDR benchmark.",
        "Abundance is reconstructed for six selected lineages using uncapped source strata; source labels are not independently adjudicated.",
        "NK/monocyte do not have two support-adequate training assays under BD holdout, so gains cannot be attributed to direct alignment of these labels.",
        "All source-side context results, negative outcomes, selected configurations and training support are retained.", ""])
    (out / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
