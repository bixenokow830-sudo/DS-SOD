# DS-SOD｜遥感显著目标检测中的提示框整组替换与显著图修正

[论文正文](paper/DS-SOD_Chinese_Review.pdf) · [主模型权重](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1) · [八项指标](reproduction/metrics.csv) · [训练说明](TRAINING.md) · [English](README.md)

训练时，按概率用同一幅图像的整组预测框替换模拟框。推理时，对齐四个视角的预测，再结合提示框位置与两个分支的预测修正显著图。

![DS-SOD 总体框架](paper/framework.png)

## 主模型结果

| 官方测试集 | 图像数 | Sα ↑ | MAE ↓ |
|---|---:|---:|---:|
| ORSSD | 200 | 0.950976 | 0.008056 |
| EORSSD | 600 | 0.936450 | 0.007169 |
| ORSI-4199 | 2,199 | 0.890949 | 0.026770 |

按数据集等权平均，**Sα 为 0.926125，MAE 为 0.013998**。论文表 3 的 DS-SOD 对应 [metrics.csv](reproduction/metrics.csv) 中的 `Guarded` 行。

## 离线核对结果

使用 Python 3.11 标准库即可，无需 GPU、原始图像或模型权重。

```bash
git clone --depth 1 https://github.com/bixenokow830-sudo/DS-SOD.git
cd DS-SOD
python reproduction/check.py
```

脚本检查文件校验值、数据划分和提示框记录，再利用 2,999 条逐图得分与阈值曲线核对 Sα、MAE、最大及平均 F 值、最大及平均 E 值。

## 重新生成显著图并评测

1. 按[环境安装步骤](README.md#install)配置 Linux、CUDA、PyTorch 和 SAM 2.1，获取上游权重与两份任务权重。
2. 按[数据目录说明](README.md#prepare-official-data)放置三套官方测试集，保留原文件名和划分。仓库已提供测试提示框，无需调用在线模型。
3. 按[推理与评测命令](README.md#reproduce-predictions-and-all-eight-metrics)先在每个测试集核对两幅图，再生成完整预测并分别计算八项指标。每次运行请使用新的输出目录。
4. 将三个测试集的输出分别与指标表对照。记录代码提交号、数据划分与权重版本，便于复核。

如需重新微调或拟合各阶段参数，请参阅[训练说明](TRAINING.md)。
