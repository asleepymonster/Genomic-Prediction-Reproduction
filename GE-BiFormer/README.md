# GE-BiFormer · G2F 玉米产量

[上游代码](https://github.com/Zhoushuchang-lab/GE-BiFormer/tree/6563b1209e0169b3264ffd9a2bb1f9a69a2d1080/algorithm) · [原始运行记录](EXPERIMENT.md) · [完整指标](results/metrics.csv) · [测试集逐样本预测](results/test_predictions.csv)

模型联合使用 2,425 个 SNP 和 654 个环境变量。CV1 单次随机划分共 93,722 条记录。验证损失选出的第 97 轮在测试集上的 PCC 为 0.7952，R² 为 0.6320。此处保留第 34 轮的记录作为中间结果。测试集含训练中见过的杂交种和环境，不能解释为跨环境泛化。

## 在其他电脑上复跑

解压 `GE-BiFormer-inputs.zip`，将其中的 `GE-BiFormer/data` 放在 `run.py` 旁边，或把环境变量 `G2F_DATA` 设为包含 1、5、6 号文件的目录。仓库副本仅调整了数据路径的读取方式。请在新副本中执行，训练脚本会在自身目录写入文件。

```powershell
python -m pip install -r requirements.txt
python -u run.py
```

`GE-BiFormer_CV1.zip` 保留原版脚本、训练记录、划分、预测、`best.pt` 和 `epoch34.pt`。压缩包内的原版脚本仍使用原机路径。需要在新电脑上加载权重时请保留一份未修改的归档。

![训练与验证损失](figures/loss.png)
