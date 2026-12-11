#!/usr/bin/env python3
"""All-case accounting for the fixed manuscript-recipe AG2 experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_alphagenome2_bd_consequences import sampling_corrected_units, bootstrap_mean
from run_alphagenome2_bd_followup import BD, METHODS, score
from run_alphagenome2_paper_recipe import PROTOCOLS, SEEDS, support_table, sha
from summarize_alphagenome2_bd_followup import paired_ba_intervals, NAMES

KEYS = ["protocol", "axis", "regime", "context"]


def validate_run_predictions(frame, metadata, tasks, arrays, strict):
    """Independent post-fit QC against the frozen split and input row order."""
    assert not frame.duplicated(["task", "method", "cell_index"]).any()
    assert set(frame.method) == set(METHODS)
    assert frame.groupby(["task", "method"]).ngroups == len(tasks) * len(METHODS)
    for task in tasks:
        train = arrays[task["task"] + "_train"]
        test = arrays[task["task"] + "_test"]
        assert set(train).isdisjoint(test)
        if strict:
            assert not set(metadata.iloc[train].donor_id) & set(metadata.iloc[test].donor_id)
        if task["regime"] == "leave_one":
            assert metadata.iloc[test][task["axis"]].eq(task["context"]).all()
            assert not metadata.iloc[train][task["axis"]].eq(task["context"]).any()
        for method in METHODS:
            actual = frame.loc[frame.task.eq(task["task"]) & frame.method.eq(method)]
            expected = metadata.iloc[test]
            for target, original in [("cell_index", "cell_index"), ("donor_id", "donor_id"), ("true_label", "label")]:
                assert np.array_equal(actual[target].to_numpy(), expected[original].to_numpy())
    return True


def cases(pred, selected):
    for key, frame in pred.groupby(KEYS[:3], sort=True):
        protocol, axis, regime = key
        if regime == "patient_cv":
            for context in selected[axis]:
                yield (*key, context), frame.loc[frame[axis].eq(context)].copy()
        else:
            for context, group in frame.groupby("context", sort=True):
                yield (*key, context), group.copy()


def metric_rows(frame, prefix, eligible):
    rows = []
    for (seed, method), group in frame.groupby(["seed", "method"]):
        sub = group.loc[group.true_label.isin(eligible)]
        rows.append(dict(**prefix, seed=seed, method=method,
            ba_all_labels=score(group.true_label.to_numpy(), group.pred_label.to_numpy()),
            ba_supported_labels=score(sub.true_label.to_numpy(), sub.pred_label.to_numpy()),
            cells=len(group), supported_cells=len(sub), labels=group.true_label.nunique(),
            supported_labels=len(eligible), donors=group.donor_id.nunique()))
    return rows


def interval_rows(frame, prefix, metrics):
    result = paired_ba_intervals(frame)
    base = metrics.loc[metrics.method.eq("erm_mlp")].set_index("seed")
    for idx, row in result.iterrows():
        current = metrics.loc[metrics.method.eq(row.method)].set_index("seed")
        gain = current.ba_supported_labels - base.ba_supported_labels
        result.loc[idx, "seeds_improved"] = int(gain.gt(0).sum())
        result.loc[idx, "seed_gain_min"] = gain.min()
        result.loc[idx, "seed_gain_max"] = gain.max()
        result.loc[idx, "seed_gain_sd"] = gain.std()
        # Descriptive exploratory screen declared before complete results.
        result.loc[idx, "promising_local_repair"] = bool(row.ba_gain >= .01 and row.ci_low > 0 and gain.gt(0).sum() >= 4)
    return result.assign(**prefix)


def abundance_rows(frame, prefix, source, labels):
    grids, rows = [], []
    for (seed, method), group in frame.groupby(["seed", "method"]):
        grid, coverage = sampling_corrected_units(group, source, labels)
        if grid.empty:
            continue
        grid = grid.assign(seed=seed, method=method, **prefix)
        grids.append(grid)
        rows.append(dict(**prefix, seed=seed, method=method,
                         abundance_mae=grid.absolute_error.mean(), donor_units=grid.donor_id.nunique()))
    return grids, rows


def summarize_abundance(grid):
    rows = []
    donor = grid.groupby(KEYS + ["seed", "method", "donor_id"]).absolute_error.mean().reset_index()
    for key, frame in donor.groupby(KEYS):
        paired = frame.pivot(index=["seed", "donor_id"], columns="method", values="absolute_error")
        for method in METHODS[1:]:
            gain = paired.erm_mlp - paired[method]
            donor_gain = gain.groupby("donor_id").mean()
            low, high = bootstrap_mean(donor_gain)
            rows.append(dict(zip(KEYS, key), method=method, baseline_mae=paired.erm_mlp.mean(),
                intervention_mae=paired[method].mean(), reduction=donor_gain.mean(), ci_low=low, ci_high=high,
                donors=len(donor_gain), seeds_improved=int(gain.groupby("seed").mean().gt(0).sum())))
    return pd.DataFrame(rows)


def make_plot(out, metrics, gains):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"label_context_reweight": "#D48B34", "sca_lite": "#2A8C7D", "group_dro": "#81729F"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    local = gains.loc[gains.protocol.eq("strict_paper") & gains.regime.eq("leave_one")]
    contexts = list(local[["axis", "context"]].drop_duplicates().itertuples(index=False, name=None))
    for index, (axis, context) in enumerate(contexts):
        group = local.loc[local.axis.eq(axis) & local.context.eq(context)]
        for offset, method in zip([-.23, 0, .23], METHODS[1:]):
            row = group.loc[group.method.eq(method)].iloc[0]
            axes[0].plot([row.ci_low * 100, row.ci_high * 100], [index + offset] * 2, color=colors[method], lw=1.5)
            axes[0].scatter(row.ba_gain * 100, index + offset, color=colors[method], s=28,
                            label=NAMES[method] if index == 0 else None)
    axes[0].axvline(0, color="#888888", linestyle="--", lw=1)
    axes[0].set(yticks=range(len(contexts)), yticklabels=[("Assay: " + c if a == "assay" else "Dataset: " + c[:8]) for a, c in contexts],
                xlabel="Supported-label BA gain versus Baseline (pp)", title="a  All eight supported context holdouts")
    axes[0].invert_yaxis()
    axes[0].legend(loc="best", frameon=False, fontsize=9)
    bd = metrics.loc[metrics.protocol.eq("strict_paper") & metrics.axis.eq("assay") &
                     metrics.regime.eq("leave_one") & metrics.context.eq(BD)]
    for index, method in enumerate(METHODS):
        values = bd.loc[bd.method.eq(method), "ba_all_labels"].to_numpy() * 100
        color = "#78858E" if method == "erm_mlp" else colors[method]
        axes[1].bar(index, values.mean(), color=color, alpha=.65, width=.6)
        axes[1].scatter(index + np.linspace(-.12, .12, len(values)), values, edgecolor=color, facecolor="white", zorder=3)
    axes[1].set(xticks=range(4), xticklabels=["Baseline", "LC-Reweight", "SCA-Align", "GroupDRO"],
                ylabel="BD Targeted balanced accuracy (%)", ylim=(0, 103),
                title="b  Original fixed recipe · five training seeds")
    axes[1].tick_params(axis="x", rotation=15)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "paper_recipe_review.pdf", bbox_inches="tight")
    fig.savefig(out / "paper_recipe_review.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_joint_plot(out, metrics, abundance):
    import matplotlib.pyplot as plt
    colors = ["#78858E", "#D48B34", "#2A8C7D", "#81729F"]
    protocol = "matched_init_dataset_1b9d8702"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for axis, source, column, title, ylabel in [
        (axes[0], metrics, "ba_all_labels", "a  Held-out healthy-donor dataset", "Balanced accuracy (%)"),
        (axes[1], abundance, "abundance_mae", "b  Sampling-corrected composition", "Donor abundance MAE (pp)")]:
        for index, method in enumerate(METHODS):
            values = source.loc[source.protocol.eq(protocol) & source.method.eq(method), column].to_numpy() * 100
            axis.bar(index, values.mean(), color=colors[index], width=.6, alpha=.65)
            axis.scatter(index + np.linspace(-.12, .12, len(values)), values,
                         edgecolor=colors[index], facecolor="white", zorder=3)
        axis.set(xticks=range(4), xticklabels=["Baseline", "LC-Reweight", "SCA-Align", "GroupDRO"],
                 title=title, ylabel=ylabel)
        axis.tick_params(axis="x", rotation=18)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 103)
    axes[1].set_ylim(bottom=0)
    fig.suptitle("Same initialization · fixed paper recipe · all five seeds", fontsize=12)
    fig.savefig(out / "matched_joint_case_review.pdf", bbox_inches="tight")
    fig.savefig(out / "matched_joint_case_review.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-counts", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir
    out = root / "summary"
    out.mkdir(exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text())
    frames, completion = [], []
    for protocol in PROTOCOLS:
        for key in ["metadata", "embedding"]:
            assert sha(manifest["paths"][protocol][key]) == manifest["paths"][protocol]["hashes"][key]
        protocol_metadata = pd.read_csv(manifest["paths"][protocol]["metadata"], dtype={"donor_id": str})
        for seed in SEEDS:
            directory = root / protocol / f"seed_{seed}"
            record = json.loads((directory / "completed.json").read_text())
            assert record["seed"] == seed and record["protocol"] == protocol
            assert record["runner_sha256"] == manifest["runner_sha256"]
            source = "strict_training.py" if protocol == "strict_paper" else "legacy_training.py"
            assert record["source_sha256"] == manifest["sources"][source]
            assert sha(root / "provenance" / source) == manifest["sources"][source]
            tasks = json.loads((directory / "tasks.json").read_text())
            frame = pd.read_csv(directory / "predictions.csv.gz", dtype={"donor_id": str})
            assert frame.groupby(["task", "method"]).ngroups == len(tasks) * 4
            assert not frame.duplicated(["task", "method", "cell_index"]).any()
            assert frame.protocol.eq(protocol).all() and frame.seed.eq(seed).all()
            with np.load(directory / "splits.npz", allow_pickle=False) as arrays:
                validate_run_predictions(frame, protocol_metadata, tasks, arrays, protocol == "strict_paper")
            frames.append(frame)
            completion.append(record)
    # Both initialization controls are retained, including an unsuccessful one.
    control_specs = {"matched_init_bd": ("assay", BD),
                     "matched_init_dataset_965386e9": ("dataset_id", "965386e9-1e4f-466d-bf59-ebdca4b66b9b"),
                     "matched_init_dataset_1b9d8702": ("dataset_id", "1b9d8702-5af8-4142-85ed-020eb06ec4f6")}
    for control, (axis, context) in control_specs.items():
        for seed in SEEDS:
            directory = root / control / f"seed_{seed}"
            record = json.loads((directory / "completed.json").read_text())
            assert record["seed"] == seed and record["fixed_paper_recipe"] and record["baseline_reused"]
            assert record["source_sha256"] == manifest["sources"]["strict_training.py"]
            assert record["runner_sha256"] == sha(Path(__file__).with_name("run_alphagenome2_paper_matched_bd.py"))
            frame = pd.read_csv(directory / "predictions.csv.gz", dtype={"donor_id": str})
            assert frame.protocol.eq(control).all() and frame.seed.eq(seed).all()
            assert frame.training_seed.eq(record["same_initialization_seed"]).all()
            original = root / "strict_paper" / f"seed_{seed}"
            tasks = [task for task in json.loads((original / "tasks.json").read_text()) if task["context"] == context and task["axis"] == axis]
            with np.load(original / "splits.npz", allow_pickle=False) as arrays:
                validate_run_predictions(frame, pd.read_csv(manifest["paths"]["strict_paper"]["metadata"], dtype={"donor_id": str}), tasks, arrays, True)
            baseline = pd.read_csv(original / f"{tasks[0]['task']}__erm_mlp.csv.gz")
            assert np.array_equal(frame.loc[frame.method.eq("erm_mlp"), "pred_label"], baseline.pred_label)
            frames.append(frame)
    all_pred = pd.concat(frames, ignore_index=True)
    source = pd.read_csv(args.source_counts, dtype={"donor_id": str})
    metadata = pd.read_csv(manifest["paths"]["strict_paper"]["metadata"], dtype={"donor_id": str})
    labels = sorted(metadata.label.unique())
    metrics, gains, label_rows, label_gains, grids, abundances = [], [], [], [], [], []
    for key, frame in cases(all_pred, manifest["selected_contexts"]):
        prefix = dict(zip(KEYS, key))
        unique = frame.drop_duplicates("cell_index").rename(columns={"true_label": "label"})
        support = support_table(unique, prefix["axis"])
        eligible = support.loc[support.supported_cell, "label"].tolist()
        assert len(set(eligible)) >= 2
        current = pd.DataFrame(metric_rows(frame, prefix, eligible))
        metrics.extend(current.to_dict("records"))
        supported = frame.loc[frame.true_label.isin(eligible)]
        gains.append(interval_rows(supported, prefix, current))
        for label in sorted(frame.true_label.unique()):
            sub = frame.loc[frame.true_label.eq(label)]
            for (seed, method), group in sub.groupby(["seed", "method"]):
                label_rows.append(dict(**prefix, label=label, seed=seed, method=method, recall=group.true_label.eq(group.pred_label).mean(),
                                       cells=len(group), donors=group.donor_id.nunique(), eligible=label in eligible))
            if label in eligible:
                intervals = paired_ba_intervals(sub).rename(columns={"ba_gain": "recall_gain"})
                label_gains.append(intervals.assign(**prefix, label=label))
        group_grids, group_abundance = abundance_rows(frame, prefix, source, labels)
        grids.extend(group_grids)
        abundances.extend(group_abundance)
    metric = pd.DataFrame(metrics)
    gain = pd.concat(gains, ignore_index=True)
    grid = pd.concat(grids, ignore_index=True)
    abundance = pd.DataFrame(abundances)
    abundance_gain = summarize_abundance(grid)
    metric.to_csv(out / "all_cases_per_seed.csv", index=False)
    gain.to_csv(out / "all_cases_paired_BA_gains.csv", index=False)
    pd.DataFrame(label_rows).to_csv(out / "all_cell_type_recall_per_seed.csv", index=False)
    pd.concat(label_gains, ignore_index=True).to_csv(out / "eligible_cell_type_paired_recall_gains.csv", index=False)
    grid.to_csv(out / "sampling_corrected_donor_composition.csv.gz", index=False)
    abundance.to_csv(out / "all_cases_abundance_MAE_per_seed.csv", index=False)
    abundance_gain.to_csv(out / "all_cases_paired_abundance_gains.csv", index=False)
    average = metric.groupby(KEYS + ["method"])[["ba_all_labels", "ba_supported_labels"]].agg(["mean", "std"])
    average.to_csv(out / "all_cases_BA_mean_SD.csv")
    # Match the support-eligible task universe across methods, not only successes.
    regimes = []
    for key, frame in metric.loc[metric.protocol.eq("strict_paper")].groupby(["axis", "regime", "seed", "method"]):
        values = frame.ba_all_labels
        regimes.append(dict(zip(["axis", "regime", "seed", "method"], key),
                            worst_context_ba=values.min(), context_gap=values.max() - values.min(), eligible_contexts=len(frame)))
    pd.DataFrame(regimes).to_csv(out / "regime_worst_gap_per_seed.csv", index=False)
    make_plot(out, metric, gain)
    make_joint_plot(out, metric, abundance)
    lines = ["# AG2：原论文固定配方复测", "", "## 范围与协议", "",
        "仅AG2 single-cell autoencoder缓存，不是DNA/variant模型。未调用API、未改论文。",
        "主分析：21531个UMI细胞，严格donor隔离；全部3个合格assay与5个合格dataset留出，加donor-CV。",
        "原论文固定MLP256/128、20epochs、batch1024、lr0.001、五seed，LC不截断，SCA先clip5再重归一化，n20/d5。无新loss、无测试侧调参。",
        "各方法初始化seed沿用原代码算式，并非完全相同初始化；因此同时报告五seed变化，不把donor区间当训练随机性的区间。",
        "历史敏感性：完整22047细胞+原context-only BD划分+原代码。包含非UMI训练细胞、跨context donor标识重叠及旧空support fallback，只能作复现，不能证明严格部署修复。",
        "主分析使用修正后的空support abstention（而非旧fallback）；其余固定目标保持原配方。", "",
        "## BD：五seed总体BA", "", "| 协议 | 方法 | BA均值 ± seed SD (%) |", "|---|---|---:|"]
    for protocol in [*PROTOCOLS, "matched_init_bd"]:
        subset = metric.loc[metric.protocol.eq(protocol) & metric.axis.eq("assay") & metric.context.eq(BD) & metric.regime.eq("leave_one")]
        for method in METHODS:
            vals = subset.loc[subset.method.eq(method), "ba_all_labels"]
            lines.append(f"| {protocol} | {NAMES[method]} | {vals.mean()*100:.2f} ± {vals.std()*100:.2f} |")
    lines.extend(["", "## 同初始化的额外控制", "",
        "所有方法复用对应Baseline的初始化seed和固定配方。BD为原定焦点；dataset 965386e9因前三个种子的改善而选作探索性复核；dataset 1b9d8702因完整筛查中BA与丰度同时改善而追加同初始化复核。后两者不是独立验证或预注册发现。全部控制无论正负均保留。", "",
        "| Case | 方法 | BA均值(%) | 相对Baseline增益及donor 95%CI(pp) | 改善seeds |", "|---|---|---:|---:|---:|"])
    for control in control_specs:
        subset = metric.loc[metric.protocol.eq(control)]
        for method in METHODS:
            vals = subset.loc[subset.method.eq(method), "ba_supported_labels"]
            if method == "erm_mlp":
                delta, improved = "Reference", "--"
            else:
                row = gain.loc[gain.protocol.eq(control) & gain.method.eq(method)].iloc[0]
                delta = f"{row.ba_gain*100:+.2f} [{row.ci_low*100:+.2f}, {row.ci_high*100:+.2f}]"
                improved = f"{int(row.seeds_improved)}/5"
            lines.append(f"| {control} | {NAMES[method]} | {vals.mean()*100:.2f} | {delta} | {improved} |")
    lines.extend(["", "## 全部严格留出任务：相对匹配Baseline的变化", "",
        "下表按同一任务中至少20cells/5donors的labels计算BA；完整所有label的BA另存CSV。区间为5000次配对donor bootstrap，先在每个cell内平均五个已训练模型；不是seed总体推断，未作FDR。",
        "探索性候选筛选预先固定为：平均增益≥1pp、donor区间下界>0、至少4/5seed改善。通过不等于普遍修复或独立验证。", "",
        "| Context | 方法 | BA增益(pp) | donor 95%CI(pp) | 改善seeds | 候选 |", "|---|---|---:|---:|---:|---|"])
    local = gain.loc[gain.protocol.eq("strict_paper") & gain.regime.eq("leave_one")]
    for row in local.itertuples():
        name = row.context if row.axis == "assay" else "Dataset " + row.context[:8]
        lines.append(f"| {name} | {NAMES[row.method]} | {row.ba_gain*100:+.2f} | [{row.ci_low*100:+.2f}, {row.ci_high*100:+.2f}] | {int(row.seeds_improved)}/5 | {'Yes' if row.promising_local_repair else 'No'} |")
    lines.extend(["", "## BD：采样校正的donor丰度误差", "",
        "六个预选lineages，来源注释作为reference，并非独立生物学真值；每个source stratum用未封顶原始细胞数校正。不是全骨髓细胞群或生物学因果结论。", "",
        "| 方法 | Baseline MAE(pp) | 方法MAE(pp) | 误差减少(pp), donor 95%CI | 改善seeds |", "|---|---:|---:|---:|---:|"])
    subset = abundance_gain.loc[abundance_gain.protocol.eq("strict_paper") & abundance_gain.axis.eq("assay") & abundance_gain.context.eq(BD) & abundance_gain.regime.eq("leave_one")]
    for row in subset.itertuples():
        lines.append(f"| {NAMES[row.method]} | {row.baseline_mae*100:.2f} | {row.intervention_mae*100:.2f} | {row.reduction*100:+.2f} [{row.ci_low*100:+.2f}, {row.ci_high*100:+.2f}] | {row.seeds_improved}/5 |")
    lines.extend(["", "## Dataset 965386e9：分类改善是否也改善组成", "",
        "该来源为17位B-cell non-Hodgkin lymphoma donor、3494个细胞，含monocyte/plasma/precursor B三类。分类BA的改善不能自动解释为科学比较或丰度已修复。", "",
        "| 协议 | 方法 | Baseline MAE(pp) | 方法MAE(pp) | 误差减少及donor 95%CI(pp) | 改善seeds |", "|---|---|---:|---:|---:|---:|"])
    subset = abundance_gain.loc[abundance_gain.protocol.isin(["strict_paper", "matched_init_dataset_965386e9"]) &
        abundance_gain.axis.eq("dataset_id") & abundance_gain.context.eq("965386e9-1e4f-466d-bf59-ebdca4b66b9b") & abundance_gain.regime.eq("leave_one")]
    for row in subset.itertuples():
        lines.append(f"| {row.protocol} | {NAMES[row.method]} | {row.baseline_mae*100:.2f} | {row.intervention_mae*100:.2f} | {row.reduction*100:+.2f} [{row.ci_low*100:+.2f}, {row.ci_high*100:+.2f}] | {row.seeds_improved}/5 |")
    lines.extend(["", "## Dataset 1b9d8702：同时检查BA与丰度的候选", "",
        "10位normal donor、2810个细胞，四个注释lineages分别有10/10/8/7 donor支持。包含10x3v3/5v1/5v2；严格留出整个dataset及其donor标识。该候选从完整结果中选择，需独立队列确认。", "",
        "| 协议 | 方法 | Baseline MAE(pp) | 方法MAE(pp) | 误差减少及donor 95%CI(pp) | 改善seeds |", "|---|---|---:|---:|---:|---:|"])
    subset = abundance_gain.loc[abundance_gain.protocol.isin(["strict_paper", "matched_init_dataset_1b9d8702"]) &
        abundance_gain.axis.eq("dataset_id") & abundance_gain.context.eq("1b9d8702-5af8-4142-85ed-020eb06ec4f6") & abundance_gain.regime.eq("leave_one")]
    for row in subset.itertuples():
        lines.append(f"| {row.protocol} | {NAMES[row.method]} | {row.baseline_mae*100:.2f} | {row.intervention_mae*100:.2f} | {row.reduction*100:+.2f} [{row.ci_low*100:+.2f}, {row.ci_high*100:+.2f}] | {row.seeds_improved}/5 |")
    lines.extend(["", "## 边界", "",
        "所有入选任务与负向结果均保留；不能从这里宣称AG2整体有bias，也不能宣称我们普遍修复AG2。",
        "BD留出中NK/monocyte各只有一个训练assay满足n20/d5，不能将变化归因于直接对齐这两类细胞。",
        "预训练CELLxGENE重叠、跨assay donor标识的语义及来源注释未经独立审定等限制仍在。",
        "低support的microwell/Whole Transcriptome极端错误仍在原完整库存中，未因数值更差而升格成强案例。", ""])
    (out / "REPORT_ZH.md").write_text("\n".join(lines))
    json_save = lambda path, obj: path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    json_save(out / "QC_SUMMARY.json", dict(complete_runs=len(completion), matched_init_control_runs=15,
        models=sum(r["models"] for r in completion), additional_matched_models=45, matched_baselines_reused=15,
        total_unique_fits=sum(r["models"] for r in completion) + 45,
        rows=len(all_pred), api_calls=0, manifest_sha256=sha(root / "manifest.json"),
        intervals="5000 paired-donor draws conditional on fixed five models; no FDR, exploratory",
        all_cases_retained=True))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
