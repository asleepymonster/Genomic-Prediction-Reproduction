# Wheat-2000 TGW 单次测试集复现

六个性状分别预训练，TGW 自身编码器与另外五个编码器共同参与可学习的特征层注意力融合。目标是 TGW。训练、验证、测试分别为 1,280、320、400 个品系，采用一次随机划分，种子为 42。

## 文件

- `data/` 包含公开数据的版本索引及六份表型文件。
- `author_code/` 包含固定版本作者代码，执行修改记录在 `execution.patch`。
- `holdout_results/` 包含六个预训练模型、融合模型、推理缩放参数和划分索引。
- `results/` 包含指标、逐品系预测、注意力权重、图和实验说明。
- `prepare_data.py` 按源文件行顺序准备输入，验证基因型 SHA-256，并统计缺失情况。
- `run_experiment.py` 执行已确定的单次划分及训练。已完成的模型有校验标记，可在同一配置下续跑。
- `predict_tgw.py` 加载训练好的模型，对相同标记顺序的基因型矩阵作预测。

## 本次运行环境

Python 3.12，PyTorch 2.7.1+xpu，Intel Core Ultra 5 125H 的 Intel Arc 显卡。原生 Intel XPU 使用 FP32 计算，样例前向与 CPU 的最大绝对差约 1.5e-8，梯度相对误差约 1.1e-4。模型结构、损失和训练轮数按已审核方案保留。

安装所需包时，先在独立 Python 环境安装通用依赖，然后从 PyTorch 官方 XPU 源安装 PyTorch。

```powershell
python -m pip install numpy==1.26.4 pandas==2.2.3 scipy==1.14.1 scikit-learn==1.5.2 matplotlib==3.9.4
python -m pip install torch==2.7.1+xpu --index-url https://download.pytorch.org/whl/xpu
```

本机使用了已有的 Intel GPU 驱动。其他电脑需要按 PyTorch 官方说明确认 XPU 支持。CPU 推理可用 PyTorch 的 CPU 安装包，指定 `--device cpu`。

## 重跑同一实验

基因型原始文件约 540 MB，使用下载脚本按固定版本重新获取。准备输入后执行完整训练。

```powershell
python download_data.py
python prepare_data.py
python run_experiment.py --device xpu --output rerun_results
python verify_inference.py --results rerun_results
python export_results.py --results rerun_results --output rerun_report
```

源文件没有独立的表型样本 ID，训练输入沿用同一发布包中的行顺序。测试集不参与权重选择。程序在融合前读取目标列，并按作者规则用整列均值填补目标列 NaN。此次六个表型和标记矩阵均无缺失，这条规则没有触发。

## 使用训练好的模型

`new_genotypes.npy` 应为 N×33,709 的数值矩阵，标记顺序与原始数据一致。

```powershell
python predict_tgw.py --geno new_genotypes.npy --models holdout_results --output predictions.csv --device cpu
```

输出包括公开标准化表型尺度上的校准前和校准后预测，以及每个品系的六个注意力权重。融合层输入为六组 128 维特征，权重由训练得到。

## 复现依据与执行修改

数据版本 fdf01dec7c4ec5424d34cb5cbcdf1618ec8dfc96。作者代码版本 e20ca6847c7dec6ce80386e94df4378ad2d1fbec。六性状的完整来源组合是依据论文描述选定的配置，作者用于论文 TGW 图表的完整配置未公开。

执行修改包括 XPU 设备选择、分批计算冻结编码器的特征、复制验证最优参数，以及保存逐品系预测和推理参数。缺失值填补、预训练损失、融合损失、验证 PCC 选模、早停与线性校准规则保留作者默认实现。分批提取特征控制内存，融合层仍整批更新。

[作者仓库](https://github.com/wjhhh2928/Mul-PheG2P/tree/e20ca6847c7dec6ce80386e94df4378ad2d1fbec) · [数据](https://huggingface.co/datasets/AIBreeding/DNNGP-example-data/tree/fdf01dec7c4ec5424d34cb5cbcdf1618ec8dfc96/wheat2000/SNP_origin) · [论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13539974/) · [PyTorch XPU 说明](https://docs.pytorch.org/docs/2.7/notes/get_start_xpu.html)
