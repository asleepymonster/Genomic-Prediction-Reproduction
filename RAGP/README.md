# RAGP · Wheat599 ENV4

[论文](https://doi.org/10.1186/s13007-026-01574-x) · [上游版本](https://github.com/l00907l/RAGP/tree/85675b1e8054fe3e91fdb3e974150f1dde81eee3)

模型利用训练参考集中的邻近品系辅助预测籽粒产量。三次实验都使用同一组 120 个历史测试品系，不能视为三次独立重复。

| 运行方式 | 测试 PCC | 记录 | 完整包 |
|---|---:|---|---|
| [固定 15 轮](DEFAULT.md) | 0.5841 | [指标](results/default/metrics.json) | Wheat599_Env4_RAGP.zip |
| [100 次调参](TUNING.md) | 0.5810 | [候选配置](results/optuna100/trials.csv) | Wheat599_Env4_Optuna100.zip |
| [200 次调参及重拟合](REFIT200.md) | 0.6230 | [候选配置](results/refit200/trials.csv) · [最终测试指标](results/refit200/final_test/metrics.json) | Wheat599_Env4_Refit200.zip |

优先恢复第三组实验。先在 383 个品系上训练，用 96 个品系验证，选中第 153 组参数与 19 轮，再合并 479 个品系重新拟合，最后评估测试集。论文报告值为 0.7482，评估协议存在差异。

原运行说明中的 `results` 指对应压缩包内的目录。仓库中为便于对照，按上表分开保存。完整包保留权重、预处理参数和数据，报告包 `Wheat599_Env4_Refit200_report.zip` 仅供查阅。若从仓库重跑，将独立输入包中的 `RAGP/data` 放到本目录，使用 `original_split.csv` 并另设输出目录。
