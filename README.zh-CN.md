# DS-SOD 复现说明

[导师审阅入口](docs/REVIEW.zh-CN.md) · [中文审阅稿 · MATLAB 图表版](paper/DS-SOD_Chinese_Review.pdf) · [下载中文 PDF](https://raw.githubusercontent.com/bixenokow830-sudo/DS-SOD/main/paper/DS-SOD_Chinese_Review.pdf) · [英文审阅稿 PDF](paper/DS-SOD_IEEEtran_English.pdf)

论文主模型 **Guarded** 在 ORSSD、EORSSD、ORSI-4199 的 Sα 分别为 **0.950976、0.936450、0.890949**，三集等权平均为 **0.926125**。

[图 4、5、7 的 MATLAB 绘图代码与实验数据](reproduction/matlab/)

## 方法与真实预测

![DS-SOD 总体框架](docs/assets/framework.png)

[中文稿第 3.6 节（表 10，第 12 页）](paper/DS-SOD_Chinese_Review.pdf#page=12)在同一批测试图像上比较三种方案，并统一使用同一份 MLLM 提示缓存。冻结 SAM2.1 直接解码、微调 SAM2.1 直接解码、完整 DS-SOD 的三集等权平均 Sα 分别为 **0.761828、0.922698、0.926125**。

![ORSSD 0071 的直接解码、四视角均值与最终预测对照](docs/assets/direct-decoding-orssd-0071.png)

上图是相对于四视角均值提分较大的样例。还可查看[按得分选取的代表性样例](docs/assets/representative-predictions.png)和[下载 7 张原尺寸预测图](https://github.com/bixenokow830-sudo/DS-SOD/releases/download/manuscript-v1/DS-SOD-saliency-samples.zip)。下载包含样本编号、逐图指标及 SHA-256 校验值。

## 复现步骤

1. 检出固定版本 [`manuscript-v1`](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/manuscript-v1)，运行 `python reproduction/check.py`。此步骤在 CPU 上核验归档指标和数据划分。
2. 按英文说明安装 PyTorch 和 SAM2.1，下载上游 Base Plus 权重，再运行 `python ds_sod/scripts/download_weights.py` 下载论文权重并校验 SHA-256。
3. 从数据集作者渠道取得官方数据，按目录要求保存原始文件名和划分。
4. 运行 `reproduce.py` 生成显著图。测试框已随版本提供，可离线推理。再用 `evaluate_maps.py` 计算八项指标。

发布验证覆盖 2,999 条归档记录的复算、ORSSD 全部 200 张图的完整推理与八项指标核验、EORSSD 和 ORSI-4199 的抽样推理，以及一次 EORSSD 训练更新。训练消融的公开范围及原实验的额外依赖见训练说明。

[完整复现命令](README.md) · [训练配置](TRAINING.md) · [权重下载](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1)
