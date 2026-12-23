# 同图提示框组适配的遥感显著目标检测

[阅读中文审阅稿](../paper/DS-SOD_Chinese_Review.pdf) · [下载 15 页 PDF](https://raw.githubusercontent.com/bixenokow830-sudo/DS-SOD/main/paper/DS-SOD_Chinese_Review.pdf) · [中文复现说明](../README.zh-CN.md)

## 按研究问题阅读

| 研究问题 | 论文位置 | 阅读要点 |
|---|---|---|
| 同一组提示怎样参与训练和推理？ | [第 3–4 页，图 1、2](../paper/DS-SOD_Chinese_Review.pdf#page=3) | 训练时按图像整组替换，推理时复用几何位置。 |
| 适配器怎样控制修正幅度？ | [第 6 页，图 3](../paper/DS-SOD_Chinese_Review.pdf#page=6) | 区域细化限于 ±0.12，前景恢复和背景抑制分别最多增、减 0.06。整幅图只选择一个结果。 |
| 三套测试集的表现如何？ | [第 8–9 页，表 2–4、图 4](../paper/DS-SOD_Chinese_Review.pdf#page=8) | 比较 21 种外部方法时区分文献值和公开预测图复评。表 4 列出八项指标。 |
| 同图替换的证据有多强？ | [第 9–10 页，表 5、6、图 5](../paper/DS-SOD_Chinese_Review.pdf#page=9) | 50% 替换在六组同种子对照中均提高 Sα。跨图重组覆盖有限，尚不能单独量化框组共现的贡献。 |
| 提示质量、聚合方式和随机种子有何影响？ | [第 11 页，表 7–9](../paper/DS-SOD_Chinese_Review.pdf#page=11) | 区分框的几何重叠、单视角实验与基础合并门控的重复拟合。 |
| 固定提示后直接解码表现如何？ | [第 12 页，表 10、图 6](../paper/DS-SOD_Chinese_Review.pdf#page=12) | 冻结、微调直接解码和完整模型的三集等权 Sα 依次为 0.761828、0.922698、0.926125。 |
| 哪一步贡献最大，哪些图像获益？ | [第 13 页，表 11–14、图 7](../paper/DS-SOD_Chinese_Review.pdf#page=13) | 分开考察各阶段的增量和整套修正的分组结果。 |
| 哪些局部响应仍有误差？ | [第 14 页，图 8 与讨论](../paper/DS-SOD_Chinese_Review.pdf#page=14) | 对照目标覆盖、边界与背景误检，结合样本差异理解平均增益。 |

## 四视角之后的增益

| 累积配置 | 三集等权 Sα | 相对上一步 |
|---|---:|---:|
| 四视角均值 | 0.923978 | — |
| 基础合并 | 0.925909 | +0.001930 |
| 风险门控 | 0.926096 | +0.000188 |
| 完整配置 Guarded | 0.926125 | +0.000029 |

增量使用未舍入记录计算。整套修正提高 **0.002147**，配对 95% 置信区间为 [0.000907, 0.003699]。末级单独增量的区间为 [−0.000015, 0.000073]，包含零。[配对结果](../reproduction/matlab/output/paired_ci.csv)

## 单框和多框的差异

下表比较完整配置与四视角均值，正值表示结构得分提高。

| 数据集 | 单框图像数 | 单框 ΔSα | 多框图像数 | 多框 ΔSα |
|---|---:|---:|---:|---:|
| ORSSD | 87 | −0.000453 | 108 | +0.007164 |
| EORSSD | 274 | −0.000165 | 303 | +0.004984 |
| ORSI-4199 | 913 | −0.000768 | 1,283 | +0.001328 |

共 1,274 张单框、1,694 张多框，另有 31 张无框。分组依据为预测框数，不能由此推断主动增加框数的效果。[表 14 数据、置信区间与敏感性分析](../reproduction/box_groups.csv)

[ORSSD 0071](assets/direct-decoding-orssd-0071.png) 是该测试集上相对四视角均值提升最大的样例。可结合[其他样例](assets/representative-predictions.png)与[原尺寸预测图](https://github.com/bixenokow830-sudo/DS-SOD/releases/download/manuscript-v1/DS-SOD-saliency-samples.zip)阅读。

## 复核入口

[表 4 八项指标](../reproduction/Table6_Verified.csv) · [图 4、5、7 的 MATLAB 源码](../reproduction/matlab/) · [归档核验](../README.md#check-the-archived-scores) · [训练与消融](../TRAINING.md) · [历史快照](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/manuscript-v1)
