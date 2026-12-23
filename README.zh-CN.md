# DS-SOD｜同图提示框组适配的遥感显著目标检测

[中文审阅稿 · V2 · 14 页](paper/DS-SOD_Chinese_Review.pdf) · [下载 PDF](https://raw.githubusercontent.com/bixenokow830-sudo/DS-SOD/main/paper/DS-SOD_Chinese_Review.pdf) · [论文导读](docs/REVIEW.zh-CN.md) · [English](README.md) · [模型权重](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1)

DS-SOD 在微调 SAM 2.1 时引入多模态大语言模型（MLLM）对同一幅图像预测的整组框，让模型在训练阶段接触定位偏移、漏选和错选共同出现的情况。推理时，模型再次利用框的位置，结合两个分支的判断和四个视角的分歧，决定修正哪些区域，以及整幅图是否采用修正结果。

## 方法与实验

![论文图 1，同图实际框组替换与四视角推理](docs/assets/framework-zh.png)

图 1（第 3 页）上半部分的 EORSSD 测试图像 1787 仅用于演示训练流程。下半部分展示 ORSSD 图像 0071 的推理过程。

[图 1 总体流程](paper/figures/fig01-framework.pdf) · [图 2 整组替换（第 4 页）](paper/figures/fig02-group-replacement.pdf) · [图 3 末级适配器（第 5 页）](paper/figures/fig03-adapter.pdf) · [600 dpi 插图](docs/REVIEW.zh-CN.md#figures)

**训练时整组替换。** 有可用的同图预测框组时，以概率 q 将整组模拟框换成实际框组。没有可用框组时保留模拟框，训练监督始终使用人工掩码。[表 5（第 8 页）](paper/DS-SOD_Chinese_Review.pdf#page=8)中，EORSSD 和 ORSI-4199 各使用 3 个随机种子，50% 替换相对纯模拟框的 6 组配对实验均提高了 Sα。[表 6（第 9 页）](paper/DS-SOD_Chinese_Review.pdf#page=9)的跨图重组只交换了匹配池中 12.2% 的框，尚难单独确定框组共现的贡献。[训练与消融](TRAINING.md)

**推理时局部修正、逐图选择。** 原图及水平、垂直、双向翻转图分别融合提示分支和密集分支的预测，翻回原方向后取均值。基础合并与风险门控先得到保守预测。末级依据框邻域、双分支共识和视角分歧，逐图选择区域细化、前景恢复、背景抑制中的一项，或保留原结果。

## 官方测试集结果

| 测试集 | 图像数 | 冻结直接解码 Sα ↑ | 微调直接解码 Sα ↑ | 四视角均值 Sα ↑ | Guarded Sα ↑ | Guarded MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| ORSSD | 200 | 0.780508 | 0.946212 | 0.947405 | 0.950976 | 0.008056 |
| EORSSD | 600 | 0.769858 | 0.931172 | 0.934042 | 0.936450 | 0.007169 |
| ORSI-4199 | 2,199 | 0.735119 | 0.890708 | 0.890486 | 0.890949 | 0.026770 |
| 三集等权平均 | — | 0.761828 | 0.922698 | 0.923978 | **0.926125** | **0.013998** |

各配置使用同一批测试图像与缓存提示。[第 3.6 节（第 10 页）](paper/DS-SOD_Chinese_Review.pdf#page=10)说明直接解码设置，[表 10（第 11 页）](paper/DS-SOD_Chinese_Review.pdf#page=11)给出对照结果。完整模型与微调直接解码之间的差异还涉及密集分支、视角聚合和后处理。单独考察四视角之后的修正，Sα 从 0.923978 提高到 0.926125，增量为 **0.002147**。主要收益来自基础合并，末级单独增加 0.000029，配对 95% 置信区间包含零。详见[表 11、12 和图 7（第 12 页）](paper/DS-SOD_Chinese_Review.pdf#page=12)。

[表 14（第 13 页）](paper/DS-SOD_Chinese_Review.pdf#page=13) 按预测框数分组后，三个数据集的多框组平均 Sα 均提高，单框组均下降。这是事后观察，无法据此断定增加框数就能提分。[分组明细](reproduction/box_groups.csv)

![ORSSD 0071 的直接解码、四视角均值与最终预测对照](docs/assets/direct-decoding-orssd-0071.png)

[图 6（第 12 页）](paper/DS-SOD_Chinese_Review.pdf#page=12)展示 ORSSD 中相对四视角均值增益最大的样例。主要改善发生在基础合并阶段，末级修正未进一步提高该图的结构得分。还可查看[按得分选取的代表性样例](docs/assets/representative-predictions.png)和[下载 7 张原尺寸预测图](https://github.com/bixenokow830-sudo/DS-SOD/releases/download/manuscript-v1/DS-SOD-saliency-samples.zip)。下载包含样本编号、逐图指标及 SHA-256 校验值。

## 复现步骤

1. 检出 `main`，记录提交号，运行 `python reproduction/check.py`，在 CPU 上核验 2,999 条归档记录。历史版本 [manuscript-v1](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/manuscript-v1) 保留早期稿件与代码快照。
2. 按[环境安装说明](README.md#install)安装 PyTorch 和 SAM2.1，下载上游 Base Plus 权重，再运行 `python ds_sod/scripts/download_weights.py` 下载论文权重并校验 SHA-256。
3. 从数据集作者渠道取得官方数据，按目录要求保存原始文件名和划分。
4. 运行 `reproduce.py` 生成显著图。测试框已随版本提供，可离线推理。再用 `evaluate_maps.py` 计算八项指标。

发布验证覆盖 2,999 条归档记录的复算、ORSSD 全部 200 张图的完整推理与八项指标核验、EORSSD 和 ORSI-4199 的抽样推理，以及一次 EORSSD 训练更新。训练消融的公开范围及原实验的额外依赖见训练说明。

[完整复现命令](README.md) · [训练配置](TRAINING.md) · [权重下载](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1)

[表 4 八项指标（第 8 页，沿用旧文件名）](reproduction/Table6_Verified.csv) · [图 4、5、7 的 MATLAB 代码与数据](reproduction/matlab/)
