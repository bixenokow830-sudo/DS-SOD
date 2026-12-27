# 遥感显著目标检测中的提示框整组替换与显著图修正

[中文审阅稿 V25](../paper/DS-SOD_Chinese_Review.pdf) · [中文复现说明](../README.zh-CN.md) · [模型权重](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1)

正文共 12 页，含 4 幅图和 6 张表。两项方法分别见第 2.3 节和第 2.5 节。如果浏览器未跳转到指定页，可按下表查阅。

| 正文页码 | 内容 | 阅读要点 |
|---|---|---|
| [1–2](../paper/DS-SOD_Chinese_Review.pdf#page=1) | 摘要与研究背景 | 预测框可能同时漏掉目标和框入背景。多视角预测取均值也可能削弱小目标响应。 |
| [3](../paper/DS-SOD_Chinese_Review.pdf#page=3) | 图 1 | 训练时如何替换同一图像的整组提示框，推理时如何融合四个视角。 |
| [4–5](../paper/DS-SOD_Chinese_Review.pdf#page=4) | 显著图修正与图 2 | 前景恢复、背景抑制和区域细化并行生成候选，每幅图像至多采用一个。 |
| [6](../paper/DS-SOD_Chinese_Review.pdf#page=6) | 表 1、表 2 | 官方划分、训练策略的比较子集以及各方法的 Sα 和 MAE。 |
| [7](../paper/DS-SOD_Chinese_Review.pdf#page=7) | 表 3、图 3 | 对照八项指标与三个测试集的显著图样例。 |
| [8](../paper/DS-SOD_Chinese_Review.pdf#page=8) | 表 4 | 分开比较进一步微调和从预训练权重重训。逐框替换是对照策略。 |
| [9](../paper/DS-SOD_Chinese_Review.pdf#page=9) | 表 5 | 固定分割权重与提示，比较四视角均值、中位数、固定融合和完整修正。 |
| [10](../paper/DS-SOD_Chinese_Review.pdf#page=10) | 表 6 | 分别查看可用信息和三个局部修正分支的影响。 |
| [11](../paper/DS-SOD_Chinese_Review.pdf#page=11) | 图 4、讨论与结论 | 结合增益和损失样例理解修正效果。按预测框数分组的分析属于探索性比较。 |
| [12](../paper/DS-SOD_Chinese_Review.pdf#page=12) | 参考文献 | 查阅相关方法与数据集来源。 |

## 方法图

[图 1　总体框架](../paper/figures/fig01-framework.pdf)

![图 1　训练时的整组替换与推理时的显著图修正](assets/framework-zh.png)

[图 2　局部修正的 3 个分支](../paper/figures/fig02-adapter.pdf)

![图 2　前景恢复、背景抑制和区域细化](assets/adapter.png)

## 复核主实验

- 表 3 中 DS-SOD 的八项指标见 [Table6_Verified.csv](../reproduction/Table6_Verified.csv) 的 `Guarded` 行。文件名沿用早期版本。
- 表 4 区分了训练起点与提示框策略。[早期微调记录](../reproduction/Table3_Ablation.csv)只含部分策略，不能用来复算整张表。
- [代码与得分快照](https://github.com/bixenokow830-sudo/DS-SOD/tree/590f0f371011c5e3d5518f18152d1f9269b5e76d)对应正文引用的提交。[当前论文目录](../paper/README.md)列出 V25 正文和独立图件。
