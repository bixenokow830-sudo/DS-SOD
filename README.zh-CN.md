# DS-SOD｜遥感显著目标检测中的提示框整组替换与显著图修正

[中文审阅稿 V25 · 12 页](paper/DS-SOD_Chinese_Review.pdf) · [按页查阅](docs/REVIEW.zh-CN.md) · [模型权重](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1) · [训练说明](TRAINING.md) · [English](README.md)

DS-SOD 用 DeepSeek 定位遥感图像中的显著目标，再由共享 SAM 2.1 图像编码器的提示分割分支与全局显著性预测分支生成显著图。

![图 1　DS-SOD 训练与推理流程](docs/assets/framework-zh.png)

[图 1　总体框架](paper/figures/fig01-framework.pdf) · [图 2　局部修正的 3 个分支](paper/figures/fig02-adapter.pdf)

## 两项方法及实验结果

**训练时整组替换提示框。** 每次抽到一幅有有效模拟框的图像时，按概率决定是否将这组模拟框全部换成同一幅图像的预测框。没有有效预测框时保留模拟框，始终使用完整的人工标注掩码监督训练。

[表 4（第 8 页）](paper/DS-SOD_Chinese_Review.pdf#page=8)区分了两种训练起点。进一步微调时，50% 整组替换相对仅用模拟框在 6 组同种子对照中均提高了 Sα，ORSI-4199 和 EORSSD 分别平均提高 0.000332 和 0.002397。从预训练权重重新训练并完成显著图修正后，整组替换的平均 Sα 比仅用模拟框低 0.000310。

**推理时修正显著图。** 模型将原图和 3 种翻转图的预测对齐，结合提示框位置、两个分支的预测和视角间差异进行融合。局部修正阶段从前景恢复、背景抑制和区域细化中至多选一种，评分未超过阈值时保留原结果。9 个重训模型经过修正后，Sα 均高于各自的四视角预测均值，MAE 均降低。

## 主模型结果

| 官方测试集 | 图像数 | Sα ↑ | MAE ↓ |
|---|---:|---:|---:|
| ORSSD | 200 | 0.950976 | 0.008056 |
| EORSSD | 600 | 0.936450 | 0.007169 |
| ORSI-4199 | 2,199 | 0.890949 | 0.026770 |
| 按数据集等权平均 | 合计 2,999 | **0.926125** | **0.013998** |

[表 5（第 9 页）](paper/DS-SOD_Chinese_Review.pdf#page=9)中，和四视角预测均值相比，完整修正使 Sα 提高 0.002147，MAE 降低 0.000315。Sα 的提升主要来自初步融合，局部修正进一步降低了 MAE。[表 6（第 10 页）](paper/DS-SOD_Chinese_Review.pdf#page=10)分别考察了各类信息与局部修正分支的作用。

## 复现主实验

1. 论文引用的[实验代码和数据](https://github.com/bixenokow830-sudo/DS-SOD/tree/590f0f371011c5e3d5518f18152d1f9269b5e76d)固定在提交 `590f0f3`。最新正文位于 `main` 分支。记录当前提交号后，运行 `python reproduction/check.py` 核对 2,999 条归档记录，无需 GPU。
2. 按[安装说明](README.md#install)配置 PyTorch 和 SAM 2.1，获取上游 Base Plus 权重，运行 `python ds_sod/scripts/download_weights.py` 下载并校验论文权重。
3. 按[数据目录说明](README.md#prepare-official-data)从原作者处获取数据，保留原文件名和官方划分。使用缓存的提示框可离线推理。
4. 按[推理与评测命令](README.md#reproduce-predictions-and-all-eight-metrics)生成显著图并计算八项指标。表 3 的 DS-SOD 对应[原始指标文件](reproduction/Table6_Verified.csv)中的 `Guarded` 行。

[训练和消融的复现范围](TRAINING.md) · [论文与历史版本](paper/README.md) · [引用说明](CITATION.md)
