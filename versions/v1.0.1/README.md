# OHR-UIE v1.0.1：无参考评分补测

**代码快照**：[v1.0.1 发布标签](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.0.1)。网络与 v1.0.0 相同；新增 `tools/score_no_reference_supplement.py`，逐图计算 UIQM、NIQE、URanker 并与原图配对。没有新训练。

**协议**：使用 v1.0.0 UIEB 第 76 轮权重已生成的原尺寸 PNG；原图与增强图均双线性缩放到 256×256 进行指标评估。U45 为 45 张，C60 为 60 张。NIQE 依赖指定参数文件，URanker 依赖作者权重；代码校验参数哈希。

| 无参考集 | UIQM ↑ 原图→增强 | NIQE ↓ 原图→增强 | URanker ↑ 原图→增强 |
|---|---:|---:|---:|
| U45 | 2.5551→3.2020 | 4.4763→4.4566 | −0.2743→1.9923 |
| C60 | 2.0820→2.7188 | 7.1859→6.5965 | −0.1562→1.2551 |

两库 UIQM 与 URanker 均值上升；C60 NIQE 下降 0.5894。U45 NIQE 配对差的区间跨零，不能宣称其稳定改善。无参考指标只评估这份 UIEB 权重在这两库的图像，不代表五库专用模型都经过同样补测。[逐图 CSV](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.0.1/reports/no_reference_supplement_per_image.csv) · [汇总与参数校验](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.0.1/reports/no_reference_supplement.json)。
