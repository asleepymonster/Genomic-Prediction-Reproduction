# Wheat599 Env4 完整 RAGP 调优

从公开标记矩阵和 Env4 表型开始，固定 383 个训练品系、96 个验证品系、120 个测试品系。外层测试索引沿用固定 15 轮的基准实验。内层划分种子为 2026，模型初始化、批次顺序和 Optuna 采样的种子均为 3407。

## 从头运行

使用 Python 3.12，并在本目录运行以下命令。使用新的输出目录。

```sh
python -m pip install -r requirements.txt
python -m pip install optuna==5.1.0
python tune_env4.py tune --data-dir data --original-split original_split.csv --result-dir rerun_optuna100 --threads 4
python tune_env4.py test --data-dir data --result-dir rerun_optuna100
```

`tune` 运行 100 组不同配置。第 1 组采用默认配置，随后随机预热 19 组，再由 Optuna 多变量 TPE 搜索 80 组。重复提案不训练。每组从头训练，无跨组权重共享。标准化、PCA 和参考池均基于训练集。

每轮使用全部验证品系计算一次 Pearson 相关系数。在 15 至 45 轮内早停，最小改善为 0.0001，耐心为 8 轮，以保留权重对应的验证 PCC 决定排名。分数相同则优先选最佳轮次较早的配置，再按试验顺序决定。训练完全部 100 组后锁定最终模型。

`test` 校验锁定文件和输入版本后，读取第 1 名的权重，对固定的 120 个测试品系评分一次。输出目录已含该次测试的结果时，命令会终止。最终模型训练阶段使用 383 个品系。旧实验的 0.5841 来自用 479 个品系训练的模型，因此两个测试结果的差异还包含训练样本数变化。

## 结果文件

| 文件 | 内容 |
|---|---|
| `results/search_protocol.json` | 参数搜索空间、默认值、早停规则和随机种子 |
| `results/split_indices.csv` | 本轮三组品系的行号和顺序 |
| `results/trials.csv` | 100 组试验的配置、验证 PCC、最佳轮次和耗时 |
| `results/validation_curves/` | 每组逐轮的训练损失与验证 PCC |
| `results/locked_selection.json` | 搜索结果、选中的模型配置以及锁定文件的校验值 |
| `results/selected_model.pt` | 选中的最佳轮次权重 |
| `results/selected_preprocessing.npz` | 选定模型的标准化和 PCA 参数 |
| `results/final_test/metrics.json` | 本轮仅一次的测试 PCC 和对照值 |
| `results/final_test/predictions.csv` | 120 个测试样本的输出和真实 Env4 产量 |
| `results/final_test/test_neighbors.csv` | 测试样本的训练邻居和注意力权重 |

模型依据论文的对比目标、逐批重新编码检索池和加权融合公式实现。论文报告的 Env4 PCC 为 0.7482。公开代码的参考池更新方式、对比损失和评估口径有所区别。

论文 <https://doi.org/10.1186/s13007-026-01574-x>

代码与数据版本 <https://github.com/l00907l/RAGP/tree/85675b1e8054fe3e91fdb3e974150f1dde81eee3>
