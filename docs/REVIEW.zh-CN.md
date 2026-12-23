# DS-SOD 论文审阅

[中文审阅稿 · MATLAB 图表版](../paper/DS-SOD_Chinese_Review.pdf) · [下载中文 PDF](https://raw.githubusercontent.com/bixenokow830-sudo/DS-SOD/main/paper/DS-SOD_Chinese_Review.pdf) · [英文 IEEEtran 审阅稿 PDF](../paper/DS-SOD_IEEEtran_English.pdf)

DS-SOD 用与训练图像对应的 MLLM 实际框组替换一部分模拟框组，让 SAM2.1 在训练中接触推理时会遇到的定位偏差、漏框及多框组合。模型仍使用人工像素掩码监督。推理时，方法融合提示分支与密集显著性分支的四视角预测，并对局部结果做限幅修正。

[历史快照 manuscript-v1](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/manuscript-v1) · [真实预测对照](assets/direct-decoding-orssd-0071.png) · [原尺寸预测图下载](https://github.com/bixenokow830-sudo/DS-SOD/releases/download/manuscript-v1/DS-SOD-saliency-samples.zip)

## 审阅顺序

1. **方法与流程图**。第 4 页的图 1、2 展示总体框架和同图框组替换规则。第 6 页的图 3 解释轻量化适配器，第 10 页的图 5 对比更换训练框来源后的得分。
2. **直接解码对照与局部修正**。[中文稿第 3.6 节（表 10，第 12 页）](../paper/DS-SOD_Chinese_Review.pdf#page=12)比较相同 MLLM 提示下冻结 SAM2.1、微调 SAM2.1 与完整方法的表现。主表报告三套官方测试集的结果。第 13 页的图 7 展示四视角聚合后各项修正的增益与配对置信区间。
3. **图像示例**。正文的定性对照与局部放大图展示了目标覆盖、边界和背景误检的差异。

## 成绩与复现

| 官方测试集 | 图像数 | S-measure ↑ |
| --- | ---: | ---: |
| ORSSD | 200 | 0.950976 |
| EORSSD | 600 | 0.936450 |
| ORSI-4199 | 2,199 | 0.890949 |
| 三集等权平均 | | **0.926125** |

这些结果对应同一个 Guarded 配置。可以先在 CPU 上核验 2,999 条已发布测试记录，或按复现说明下载官方数据与模型权重，重新生成显著图并计算指标。随版本提供的测试框缓存支持离线推理。

- [图 4、5、7 的 MATLAB 绘图代码与实验数据](../reproduction/matlab/)
- [八项指标原表](../reproduction/Table6_Verified.csv)
- [模型权重与固定版本 guarded-v1](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/guarded-v1)
- [完整复现命令](../README.md#check-the-archived-scores) · [中文复现说明](../README.zh-CN.md) · [训练与消融](../TRAINING.md)
