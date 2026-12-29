# Wheat-599 ENV1 五折实验

实验使用论文列出的 BGLR `wheat.RData`。输入包含 599 个小麦品系、1,279 个二元标记以及 4 列产量。ENV1 是目标，ENV2、ENV3、ENV4 用于预训练。BGLR 表型已经按环境标准化，MAE 和 RMSE 以数据文件中的标准化尺度报告。与 DNNGP 发布的 `SNP_origin` 数据逐项比对，标记矩阵完全一致，表型最大绝对差小于 `5e-8`。

## 怎样重跑

1. 使用 Python 3.12，在独立环境中安装 `requirements_wheat599.txt`。命令为 `python -m pip install -r requirements_wheat599.txt`。
2. 下载并解压固定版本的[作者代码 ZIP](https://codeload.github.com/wjhhh2928/Mul-PheG2P/zip/e20ca6847c7dec6ce80386e94df4378ad2d1fbec)。把 `--author-code` 指向解压后的作者目录。若要重新下载输入，使用[论文给出的 BGLR 文件](https://raw.githubusercontent.com/gdlc/BGLR-R/master/data/wheat.RData)。本次使用文件的 SHA-256 是 `8710523389007dd8b7c88a5deb74ee16aea0bae158496bc11f0626fb43b5ea21`。
3. 在实验包目录打开 PowerShell。下面用 `$author` 指代解压后的实际路径。

```powershell
$author = 'C:\path\to\Mul-PheG2P-e20ca6847c7dec6ce80386e94df4378ad2d1fbec'
$patch = (Resolve-Path .\wheat599_cpu.patch).Path
git -C $author apply $patch
$env:MPLBACKEND = 'Agg'
python .\run_wheat599.py --author-code $author
python .\score_wheat599.py .\wheat599_results $author .\results
```

本次修改保存在 `wheat599_cpu.patch`。直接预测只从训练子集估计表型缩放范围。直接预测、预训练和仓库默认融合在 CPU 上复制验证最优的模型权重，避免权重随训练继续更新。训练种子和分折种子均设为 42。分折沿用仓库的普通随机 `KFold`，每个外层折留出测试后，从其余样本中再划出 20% 验证。汇总脚本直接读取第 1 至 5 折的输出，每折计入一次。

仓库默认融合在编码器向量上应用注意力。为了同时检验论文描述的做法，汇总脚本还用同一折的三个预训练模型生成标量预测，并训练仓库已有的 `MetaTraitFusion`。这个分支沿用标量注意力结构，用 MSE 训练融合层，以验证 MSE 选择权重。隐藏维度 128、训练 200 轮等设置是本次实现的配置。两个分支都保留仓库的 CNN 编码器。该编码器没有正文描述的 BatchNorm 和 Dropout 层。论文报告随机分层五折，原始分折和该实验的完整作者配置未核实。

从论文图 3 读取的 Wheat-599 ENV1 结果约为 PCC 0.88、MAE 0.34、RMSE 0.55。读图值仅供对照，未取得可核对精确数值的补充表 S3。

## 输出文件

- `wheat599_env1_summary.csv` 包含五折均值和折间标准误。
- `wheat599_env1_folds.csv` 包含每种方法的逐折 PCC、MAE 和 RMSE。
- `wheat599_env1_predictions.csv` 包含标量预测融合对 599 个品系的折外预测，`sample_row` 是 BGLR 数据中的一基行号。
- `wheat599_split_assignments.csv` 记录每个品系在各折的训练、验证或测试身份。
- `author_metrics/` 保留作者训练脚本逐折输出的指标。主汇总采用仓库默认融合校准后的指标，该目录也保留校准前的指标。
