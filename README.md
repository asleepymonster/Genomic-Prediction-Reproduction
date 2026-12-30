# 植物基因组预测 · 论文复现

这里保存三个模型的实验代码、固定划分和实测结果。以下为本地运行的测试集 Pearson 相关系数（PCC）。各任务的性状和划分不同，不能据此给模型排出高低。

| 实验 | 预测目标和评估方法 | 测试 PCC | 原始记录 |
|---|---|---:|---|
| [Mul-PheG2P](Mul-PheG2P/) | Wheat599 ENV1 · 五折平均，特征融合 / 预测值融合 | 0.1779 / 0.2838 | [分支对照](Mul-PheG2P/Wheat599/results/wheat599_env1_summary.csv) |
| [Mul-PheG2P](Mul-PheG2P/) | Wheat2000 千粒重 · 一次留出 400 个品系 | 0.5017 | [测试指标](Mul-PheG2P/Wheat2000/results/test_metrics.csv) |
| [RAGP](RAGP/) | Wheat599 ENV4 · 固定 15 轮 / 100 次调参 / 200 次调参后重拟合 | 0.5841 / 0.5810 / 0.6230 | [重拟合指标](RAGP/results/refit200/final_test/metrics.json) |
| [GE-BiFormer](GE-BiFormer/) | G2F 玉米产量 · CV1 单次随机划分 | 0.7952 | [训练、验证与测试指标](GE-BiFormer/results/metrics.csv) |

## 如何恢复实验

[Mul-PheG2P 多性状预测](Mul-PheG2P/README.md) · [RAGP 小麦籽粒产量预测](RAGP/README.md) · [GE-BiFormer 玉米产量预测](GE-BiFormer/README.md)

1. 进入相应模型目录查看 README，按实验各自的依赖创建独立 Python 环境。若仅查看结果，可直接打开 `results`。
2. 在 [Releases](https://github.com/asleepymonster/Genomic-Prediction-Reproduction/releases) 中按模型查找实验包。将下载的文件按 [SHA256SUMS.txt](SHA256SUMS.txt) 的相对路径存放。用 `Get-FileHash 文件名 -Algorithm SHA256` 校对文件。
3. 输入数据另有本地备份，见 [输入包校验清单](DATA-SHA256SUMS.txt)。完整下载的代码仓库不包含独立数据备份和全部权重。用新目录重跑，保留历史结果。

原始研究及代码归相应作者。各目录保留上游来源和实验改动，第三方代码、数据按各自授权使用。本仓库用于个人研究。
