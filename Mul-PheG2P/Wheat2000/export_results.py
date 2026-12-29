import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
TRAITS = ["TGW", "TW", "GrL", "GrW", "GrH", "GrP"]
sys.path.insert(0, str(ROOT / "author_code"))
from models import SNPEncoderCNN
from utils.metrics import pearson_loss


def calculate_metrics(observed, predicted):
    residual = predicted - observed
    return {"PCC": float(pearsonr(observed, predicted).statistic), "MAE": float(np.abs(residual).mean()), "RMSE": float(np.sqrt(np.mean(residual ** 2)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "holdout_results")
    parser.add_argument("--output", type=Path, default=ROOT.parents[1] / "outputs" / "Wheat2000_TGW_holdout")
    args = parser.parse_args()
    results = args.results.resolve()
    if not (results / "fusion.done.json").exists():
        raise RuntimeError("The formal holdout experiment has not completed")
    configuration = json.loads((results / "configuration.json").read_text())
    profile = json.loads((ROOT / "inputs" / "data_profile.json").read_text())
    observed_source = pd.read_csv(ROOT / "inputs" / "phenotypes.csv")["TGW"].to_numpy()
    indices = {name: np.load(results / f"{name}_idx.npy") for name in ("train", "val", "test")}
    assert [len(indices[name]) for name in ("train", "val", "test")] == [1280, 320, 400]
    assert np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(2000))
    predictions = pd.read_csv(results / "test_predictions.csv")
    assert predictions.shape == (400, 10)
    assert np.array_equal(predictions["sample_row"].to_numpy(), indices["test"] + 1)
    assert predictions["sample_row"].is_unique
    assert np.allclose(predictions["TGW_observed"], observed_source[indices["test"]], atol=1e-6)
    assert np.isfinite(predictions.to_numpy()).all()
    weights = predictions[["weight_" + trait for trait in TRAITS]].to_numpy()
    assert (weights >= 0).all() and np.allclose(weights.sum(axis=1), 1.0, atol=1e-5)

    records = []
    original = pd.read_csv(results / "fusion_val_best.csv").iloc[0]
    for name, column, suffix in (("Calibrated fusion", "TGW_predicted_calibrated", "cal"), ("Raw fusion", "TGW_predicted_raw", "raw")):
        values = calculate_metrics(predictions["TGW_observed"].to_numpy(), predictions[column].to_numpy())
        for metric, author_name in (("PCC", "pearson"), ("MAE", "mae"), ("RMSE", "rmse")):
            if not math.isclose(values[metric], original[f"test_{author_name}_{suffix}"], abs_tol=1e-6):
                raise ValueError("Exported predictions do not reproduce the training output metrics")
        records.append({"method": name, "n_test": 400, **values})
    summary = pd.DataFrame(records)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "test_metrics.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    attention = pd.DataFrame({"trait": TRAITS, "mean_test_weight": weights.mean(axis=0), "sd_test_weight": weights.std(axis=0, ddof=1)})
    attention.to_csv(output / "attention_weights.csv", index=False)
    split_rows = []
    for name, rows in indices.items():
        split_rows.extend((int(row) + 1, name) for row in rows)
    pd.DataFrame(split_rows, columns=["sample_row", "partition"]).sort_values("sample_row").to_csv(output / "split_assignments.csv", index=False)
    shutil.copy2(results / "configuration.json", output / "configuration.json")
    shutil.copy2(ROOT / "inputs" / "data_profile.json", output / "data_profile.json")

    torch.set_num_threads(4)
    genotype = np.load(ROOT / "inputs" / "genotype.npy", mmap_mode="r")
    phenotypes = pd.read_csv(ROOT / "inputs" / "phenotypes.csv")
    validation_records = []
    for trait in TRAITS:
        saved = torch.load(results / f"pretrain_{trait}.pth", map_location="cpu", weights_only=False)
        assert np.array_equal(saved["train_idx"], indices["train"])
        assert np.array_equal(saved["val_idx"], indices["val"])
        encoder = SNPEncoderCNN(**saved["config"]).eval()
        head = nn.Linear(128, 1).eval()
        encoder.load_state_dict(saved["model_state_dict"])
        head.load_state_dict(saved["head_state_dict"])
        predictions_for_trait = []
        losses = []
        with torch.inference_mode():
            for start in range(0, len(indices["val"]), 32):
                batch = indices["val"][start:start + 32]
                x_batch = torch.tensor(genotype[batch], dtype=torch.float32)
                y_batch = torch.tensor(phenotypes.loc[batch, trait].to_numpy(), dtype=torch.float32)
                prediction = head(encoder(x_batch)).flatten()
                losses.append((nn.functional.mse_loss(prediction, y_batch) + 0.2 * pearson_loss(prediction, y_batch)).item())
                predictions_for_trait.extend(prediction.numpy())
        values = calculate_metrics(phenotypes.loc[indices["val"], trait].to_numpy(), np.asarray(predictions_for_trait))
        validation_records.append({"trait": trait, "n_validation": 320, "validation_combined_loss": float(np.mean(losses)), **values})
    pd.DataFrame(validation_records).to_csv(output / "pretraining_validation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    truth = predictions["TGW_observed"].to_numpy()
    estimate = predictions["TGW_predicted_calibrated"].to_numpy()
    axes[0].scatter(truth, estimate, s=20, alpha=0.65, color="#216E9C", edgecolors="none")
    lower = min(truth.min(), estimate.min())
    upper = max(truth.max(), estimate.max())
    axes[0].plot([lower, upper], [lower, upper], "--", color="#777777", linewidth=1)
    axes[0].set(xlabel="Observed TGW (source standardized scale)", ylabel="Predicted TGW", title=f"400 held-out lines | PCC = {records[0]['PCC']:.3f}")
    axes[1].bar(TRAITS, weights.mean(axis=0), color=["#C67D27"] + ["#418AB3"] * 5)
    axes[1].set(ylabel="Mean test attention weight", title="Six pretrained encoders", ylim=(0, max(0.25, weights.mean(axis=0).max() * 1.2)))
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "prediction_and_attention.png", dpi=220)
    plt.close(fig)

    durations = {trait: json.loads((results / f"pretrain_{trait}.done.json").read_text())["seconds"] for trait in TRAITS}
    durations["fusion"] = json.loads((results / "fusion.done.json").read_text())["seconds"]
    end_epoch = min(configuration["fu_epoch"], int(original["best_epoch"]) + configuration["patience"])
    verification_text = ""
    verification_file = results / "inference_verification.json"
    if verification_file.exists():
        verification = json.loads(verification_file.read_text())
        maximum_difference = verification["max_absolute_difference"]["TGW_predicted_calibrated"]
        verification_text = f"保存模型在 CPU 上重新加载后，{verification['n_test']} 条校准预测与原生 GPU 结果的最大绝对差为 {maximum_difference:.3g}。"
        shutil.copy2(verification_file, output / verification_file.name)
    metrics_table = "\n".join(f"| {row['method']} | {row['PCC']:.4f} | {row['MAE']:.4f} | {row['RMSE']:.4f} |" for row in records)
    weights_table = "\n".join(f"| {row.trait} | {row.mean_test_weight:.4f} |" for row in attention.itertuples(index=False))
    report = f"""# Wheat-2000 TGW 单次留出实验

本次使用六个性状 TGW、TW、GrL、GrW、GrH、GrP 独立预训练的编码器，通过可学习的特征层注意力预测 TGW。TGW 自身编码器参与融合。

2,000 个品系按种子 42 做一次随机划分，训练 1,280、验证 320、测试 400。六个模型共用这份划分。数据含 33,709 个二元标记，基因型和六列表型均无缺失值。六列表型在公开文件中均已接近均值 0、样本标准差 1。预训练前保留源文件的数值尺度。原文件没有独立的表型样本 ID，沿用同一数据发布包中的行顺序。

| 测试输出 | PCC | MAE | RMSE |
|---|---:|---:|---:|
{metrics_table}

主报告采用作者默认的验证集线性校准后成绩，原始融合结果同时保留。MAE、RMSE 以公开 TGW 文件的标准化数值为单位。

| 来源模型 | 测试品系的平均注意力权重 |
|---|---:|
{weights_table}

六个性状各训练 300 轮，损失为 MSE + 0.2×(1−PCC)，每个模型选验证损失最低的权重。六个编码器冻结后，用 Smooth L1(beta=0.5) 与系数 0.001 的注意力正则训练融合层，上限 200 轮，连续 50 轮验证 PCC 未提升则早停。融合权重选择依据验证 PCC，线性校准也由验证集拟合。

融合层验证最佳轮次为第 {int(original['best_epoch'])} 轮，验证 PCC 为 {original['val_pearson']:.4f}，实际训练到第 {end_epoch} 轮结束。{verification_text}

六个预训练权重均核对了训练、验证索引，并在 CPU 上重新计算验证损失与指标，见 pretraining_validation.csv。作者预训练函数没有保存最佳轮次编号，本次保留了最佳权重及复算的验证成绩。融合层的最佳轮次保存在原始指标文件中。

本次运行使用 {configuration['torch']}、{configuration['device_name']}，保留 FP32 计算。为使用 Intel 原生 GPU，运行库升级至 PyTorch 2.7.1。作者代码的模型结构、损失和缺失值规则保留。执行补丁包含设备选择、分批提取特征、复制验证最优权重，以及导出逐品系预测。分批提取特征用于控制内存，融合层仍按作者实现整批更新。

数据版本为 fdf01dec7c4ec5424d34cb5cbcdf1618ec8dfc96，基因型 SHA-256 为 {profile['source_sha256']['2000gene.pkl']}。作者代码固定到 e20ca6847c7dec6ce80386e94df4378ad2d1fbec。各性状预训练耗时与融合耗时之和约 {sum(durations.values()) / 60:.1f} 分钟。

六性状完整组合是本次依据论文描述选定的配置。本次按用户要求只评价一次测试集，论文报告五折结果。作者用于论文图表的原始划分和完整 TGW 配置尚未取得。

[作者代码](https://github.com/wjhhh2928/Mul-PheG2P/tree/e20ca6847c7dec6ce80386e94df4378ad2d1fbec) · [数据来源](https://huggingface.co/datasets/AIBreeding/DNNGP-example-data/tree/fdf01dec7c4ec5424d34cb5cbcdf1618ec8dfc96/wheat2000/SNP_origin) · [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13539974/)
"""
    (output / "实验结果说明.md").write_text(report, encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(attention.to_string(index=False), flush=True)
    print(f"Verified all 400 held-out predictions. Outputs saved in {output}", flush=True)


if __name__ == "__main__":
    main()
