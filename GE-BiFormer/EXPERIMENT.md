# GE-BiFormer 玉米产量单次 CV1

来源 https://github.com/Zhoushuchang-lab/GE-BiFormer/tree/6563b1209e0169b3264ffd9a2bb1f9a69a2d1080/algorithm
保留原 model.py、config.py、dataset.py、utils.py、train.py 和 LICENSE。入口为 run.py，trainer.py 从原 train_fold 提取并加入进度、历史和最低验证损失权重保存。日志中的 Fold 1 仅表示这一次训练。复跑请在单独目录复制所有 .py 文件，用 D:\anaconda\python.exe -u run.py，避免覆盖已有结果。

## 数据
D:\桌面\data 下的 1、5、6 号文件。按原始行序对 Hybrid 和 Env 保留首条再去掉缺失产量，剩 106967 条。精确匹配两个特征表后 93722 条、4937 个杂交种、241 个环境。原文全性状报告 4923 个杂交种，无法从公开加载脚本确定差异来源，未人为删样。直接读取原始矩阵方向，保留 2425 SNP 和 654 环境变量。无需另加 2 号元数据。
两次随机留出 20%，种子均为 42。split.csv 的 row 是表型表从零开始的数据行号。训练 59981，验证 14996，测试 18745。组合不跨集合。所有环境都在训练中出现，验证与测试各 46 条为未见杂交种，按随机划分原样保留。
沿用 SNP 编码、RobustScaler 和环境 StandardScaler，环境缺失均值和缩放参数只用训练集唯一实体估计。产量单位 Mg/ha。无超参搜索。按源码用 ReduceLROnPlateau，区别于论文的余弦退火。

## 查看结果
run.log 记录进度，error.log 记录异常。每轮写 history.csv。best.pt 按最低验证 Huber 损失保存。早停耐心 30，最小改进 0.0001，上限 100 轮。history 的训练指标是更新过程的软聚类结果。结束后重新加载 best.pt，用硬聚类统一计算三组 metrics.csv，输出各组 *_predictions.csv 与 loss、pcc、r2、test 四幅 PNG。PCC 为 Pearson 相关，R² 为 sklearn 决定系数。仅以独立测试集评价泛化，不能直接等同论文五折均值。
另在临时目录用 128/64/64 条记录验证输出流程，含测试集前 64 条，未据此调参、选模型或修改正式运行。
