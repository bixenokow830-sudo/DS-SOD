# 同图提示框组适配的遥感显著目标检测

[阅读中文审阅稿 V2](../paper/DS-SOD_Chinese_Review.pdf) · [下载 14 页 PDF](https://raw.githubusercontent.com/bixenokow830-sudo/DS-SOD/main/paper/DS-SOD_Chinese_Review.pdf) · [中文复现说明](../README.zh-CN.md)

## 按页查阅

下表按 V2 的实际页码列出全部 8 幅图和 14 张表。部分图表排在相应正文之后。若预览器没有跳转到指定页，可下载 PDF 后按页码查阅。

| 页码 | 图表与章节 | 阅读要点 |
|---|---|---|
| [第 1 页](../paper/DS-SOD_Chinese_Review.pdf#page=1) | 中英文摘要 | 区分训练提示来源的配对对照与完整模型的测试结果。 |
| [第 2 页](../paper/DS-SOD_Chinese_Review.pdf#page=2) | 引言、相关工作、总体框架 | 为什么逐框扰动难以保留同一场景中漏选、错选和偏移的组合？ |
| [第 3 页](../paper/DS-SOD_Chinese_Review.pdf#page=3) | 图 1 · 训练与推理 | 上图用 EORSSD 测试图像 1787 演示训练流程，仅供图示。下图用 ORSSD 图像 0071 展示推理。 |
| [第 4 页](../paper/DS-SOD_Chinese_Review.pdf#page=4) | 图 2 · 同图整组替换 | 黄框为实际预测，青框为模拟示例。每幅图只抽样一次，无有效预测框组时保留模拟框组。 |
| [第 5 页](../paper/DS-SOD_Chinese_Review.pdf#page=5) | 图 3 · 末级适配器 | 区域细化幅度不超过 0.12，前景恢复和背景抑制各不超过 0.06。整幅图选择一个候选或保留风险门控输出。 |
| [第 6 页](../paper/DS-SOD_Chinese_Review.pdf#page=6) | 第 3.1—3.3 节 | 查阅评测协议、置信区间与提示来源对照。每次 600 步更新仅适用于表 5 的对照。 |
| [第 7 页](../paper/DS-SOD_Chinese_Review.pdf#page=7) | 表 1、2 | 核对训练与测试划分、结构度量及平均绝对误差。21 种外部方法的结果包含文献值和公开显著图复评值。 |
| [第 8 页](../paper/DS-SOD_Chinese_Review.pdf#page=8) | 表 3、4、5 | 比较最大 F、最大 E 和完整配置的八项指标。表 5 中，50% 替换相对纯模拟框在六组同种子对照中均提高 Sα。 |
| [第 9 页](../paper/DS-SOD_Chinese_Review.pdf#page=9) | 图 4、5 · 表 6 | 查看阈值曲线、各随机种子的结构得分差值和跨图重组结果。匹配池中只有 12.2% 的框发生交换，框组共现的独立作用仍不确定。 |
| [第 10 页](../paper/DS-SOD_Chinese_Review.pdf#page=10) | 表 7 · 第 3.5—3.7 节 | 提示框覆盖了 82.0% 的标注前景像素，框内像素的前景比例为 38.4%。第 3.6 节介绍直接解码设置。 |
| [第 11 页](../paper/DS-SOD_Chinese_Review.pdf#page=11) | 表 8、9、10 · 第 3.8—3.9 节 | 查看聚合策略与基础门控重拟合。表 10 中，冻结直接解码、微调直接解码、完整模型的三集等权 Sα 分别为 0.761828、0.922698、0.926125。 |
| [第 12 页](../paper/DS-SOD_Chinese_Review.pdf#page=12) | 图 6、7 · 表 11、12 | 图 6 展示直接解码样例。表 11 与图 7 给出逐级结果和配对区间，表 12 报告训练集折外增益。 |
| [第 13 页](../paper/DS-SOD_Chinese_Review.pdf#page=13) | 表 13、14 · 图 8 | 对照末级选择次数、得分变化幅数和按预测框数分组的结果。图 8 同时展示背景误响应减弱和前景误抑制。 |
| [第 14 页](../paper/DS-SOD_Chinese_Review.pdf#page=14) | 局限性、结论与参考文献 | 阅读复现范围与后续独立验证建议。 |

<a id="figures"></a>

## 图 1—3 高清文件

| 图号 | 可缩放 PDF | 600 dpi PNG |
|---|---|---|
| 图 1 | [训练与推理流程](../paper/figures/fig01-framework.pdf) | [4158 × 2044](assets/framework-zh.png) |
| 图 2 | [同图整组替换](../paper/figures/fig02-group-replacement.pdf) | [4158 × 1242](assets/group-replacement.png) |
| 图 3 | [末级适配器](../paper/figures/fig03-adapter.pdf) | [3992 × 1830](assets/adapter.png) |

提示响应、密集响应和视角极差按原始 128 × 128 网格绘制。600 dpi 描述插图导出分辨率，模型输出的采样精度保持不变。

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

[ORSSD 0071](assets/direct-decoding-orssd-0071.png) 是该测试集上相对四视角均值提升最大的样例。其主要改善来自基础合并门控。可结合[其他样例](assets/representative-predictions.png)与[原尺寸预测图](https://github.com/bixenokow830-sudo/DS-SOD/releases/download/manuscript-v1/DS-SOD-saliency-samples.zip)阅读。

## 复核入口

[表 4 八项指标](../reproduction/Table6_Verified.csv) · [图 4、5、7 的 MATLAB 源码](../reproduction/matlab/) · [归档核验](../README.md#check-the-archived-scores) · [训练与消融](../TRAINING.md) · [历史快照](https://github.com/bixenokow830-sudo/DS-SOD/releases/tag/manuscript-v1)


V2 的代码可用性说明指向[实验代码和数据快照 590f0f3](https://github.com/bixenokow830-sudo/DS-SOD/tree/590f0f371011c5e3d5518f18152d1f9269b5e76d)。该快照附带的是早期稿件，当前论文请使用本页顶部的 V2 链接。
