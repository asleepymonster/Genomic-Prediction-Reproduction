# Wheat599 Env4 完整 RAGP：200 组调参与全量重拟合

实验沿用原定的 383 个训练品系、96 个验证品系和 120 个测试品系。模型依据论文实现，作者代码用于补充模型和训练细节。PCA 固定为 95% 累计解释方差。训练随机种子、数据加载随机种子和 Optuna 采样种子均为 3407。

## 实验流程

1. 在 383 个品系上拟合标准化与 PCA，使用同一变换处理 96 个验证品系。
2. 调整 11 项超参数。第 1 组使用公开默认配置和此前约定的补充值。后续 199 组由 Optuna 5.1.0 多变量 TPE 提出，设置 n_startup_trials=1。完整组合重复时重新采样。
3. 每组训练 15 至 45 轮，验证 PCC 的最小改善量为 0.0001，早停耐心为 8 轮。以保存的最佳验证 PCC 排序，分数相同选最佳轮次较早者，仍相同则选择编号较小者。
4. 合并训练和验证品系。用全部 479 个品系重新拟合标准化和 95% PCA，重新初始化模型，按锁定参数和轮数训练。参考池也扩展到这 479 个品系。
5. 仅用重拟合权重预测 120 个测试品系，计算一次测试 PCC。该留出集曾用于报告历史成绩，因此是固定的历史对照留出集。

## 本地重跑

在完整压缩包解压后的目录运行以下命令。轻量报告包提供代码和结果，原始标记矩阵及权重放在完整本地包中。

    python -m pip install -r requirements.txt optuna==5.1.0
    python search_refit200.py --data-dir data --original-split original_split.csv --result-dir results_new
    python refit_env4.py refit --data-dir data --original-split original_split.csv --result-dir results_new
    python refit_env4.py test --data-dir data --original-split original_split.csv --result-dir results_new

测试命令会校验已锁定的配置、原始输入和重拟合权重。已有测试目录时会退出。

## 文件

- results/final_test/metrics.json：最终测试 PCC、默认与最佳验证 PCC、历史结果对照。
- results/final_test/predictions.csv：120 个测试品系的真实值与预测值。
- results/final_test/test_neighbors.csv：从 479 个品系组成的参考池中检索的邻居与权重。
- results/trials.csv 和 results/validation_curves/：200 组候选配置、排名依据与逐轮曲线。
- results/locked_selection.json：根据验证集冻结的超参数和轮次。
- results/full_refit/：全量重拟合的权重、预处理、训练日志与清单。说明文件中列出的权重与预处理数组存于完整本地包。

论文 <https://doi.org/10.1186/s13007-026-01574-x>

代码与数据版本 <https://github.com/l00907l/RAGP/tree/85675b1e8054fe3e91fdb3e974150f1dde81eee3>
