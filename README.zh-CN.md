# DS-SOD 复现说明

[导师审阅入口](docs/REVIEW.zh-CN.md) · [中文审阅稿 PDF](paper/DS-SOD_Chinese_Review.pdf) · [英文审阅稿 PDF](paper/DS-SOD_IEEEtran_English.pdf)

论文主模型 **Guarded** 在 ORSSD、EORSSD、ORSI-4199 的 Sα 分别为 **0.950976、0.936450、0.890949**，三集等权平均为 **0.926125**。

1. 下载固定版本并运行 `python reproduction/check.py`。此步骤在 CPU 上核验归档指标和数据划分。
2. 按英文说明安装 PyTorch 和 SAM2.1，下载上游 Base Plus 权重，再运行 `python ds_sod/scripts/download_weights.py` 下载论文权重并校验 SHA-256。
3. 从数据集作者渠道取得官方数据，按目录要求保存原始文件名和划分。
4. 运行 `reproduce.py` 生成显著图。测试框已随版本提供，可离线推理。再用 `evaluate_maps.py` 计算八项指标。

发布验证包括全部 2,999 张图的归档分数复算、每集两张图的逐图推理校验，以及一次 EORSSD 训练更新。训练消融的公开范围及原实验的额外依赖见训练说明。

[完整复现命令](README.md) · [训练配置](TRAINING.md) · [权重下载](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1)
