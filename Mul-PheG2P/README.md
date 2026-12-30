# Mul-PheG2P · 多性状预测

[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13539974/) · [上游代码](https://github.com/wjhhh2928/Mul-PheG2P/tree/e20ca6847c7dec6ce80386e94df4378ad2d1fbec)

辅助表型可以提供预测目标性状的线索。每个性状先单独训练编码器，再融合各分支的信息。

## Wheat599 / ENV1

[运行说明](Wheat599/README_wheat599.md) · [五折结果](Wheat599/results/wheat599_env1_folds.csv) · [分支对照](Wheat599/results/wheat599_env1_summary.csv)

ENV2–4 用于预训练。直接 CNN 的五折平均 PCC 为 0.4828，特征融合为 0.1779，按论文思路进行预测值融合为 0.2838。两个融合分支都低于直接 CNN，应保留这次差异用于后续检查。原始分折与完整作者配置尚未核实。

解压 `Wheat599_ENV1_reproduction.zip` 取得运行脚本及输入，另解压 `Wheat599_folds.zip` 取得五折权重与划分。仓库中的 `Wheat599/author_code` 已包含本地调整，直接用作 `--author-code` 参数时跳过补丁步骤。

## Wheat2000 / TGW

[运行与推理说明](Wheat2000/README.md) · [测试指标](Wheat2000/results/test_metrics.csv) · [逐样本预测](Wheat2000/results/test_predictions.csv)

六个性状分别训练，融合时包含 TGW 自身分支。训练、验证、测试各 1,280、320、400 个品系。`Wheat2000_TGW_reproduction.zip` 含六个预训练模型和融合权重。可按说明下载基因型，或从独立输入包 `Mul-PheG2P-inputs.zip` 恢复 `Wheat2000/data` 和 `Wheat2000/inputs`。
