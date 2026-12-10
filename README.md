# OHR-UIE v1.3.0-rc.1：亮度与色度干预

**版本代码**：[v1.3.0-rc.1 分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.3.0-rc.1)。使用冻结的 UIEB 父模型，不改训练后的基础权重。新增 `tools/residual_components.py`，比较完整增强、半强度、仅亮度、仅色度与原图；DUO 检测器保持冻结。

**协议**：UIEB 89 张验证图测复原；DUO 631 张验证图测检测。五个条件对同图配对。预先设定复原保留率、总体 AP 与小目标 AP 门槛。以下均为**验证集**数值。

| 条件 | UIEB PSNR dB | DUO AP50:95 | 小目标 AP |
|---|---:|---:|---:|
| 原图 | 18.0728 | 0.5652 | 0.4784 |
| 完整增强 | 23.5779 | 0.4795 | 0.3427 |
| 半强度 | 21.3344 | 0.5355 | 0.4383 |
| 仅亮度 | 20.0818 | 0.5116 | 0.3485 |
| 仅色度 | 19.1617 | 0.4983 | 0.4164 |

半强度保留 59.25% 的 PSNR 增益，但总体与小目标 AP 分别比原图低 0.0297、0.0401，未通过预设检测容忍线。该冻结检测器继续使用原图输入。亮度/色度两条件的修正能量不同，不能仅凭此表判断检测下降的唯一成因。[结果报告](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.3.0-rc.1/reports/components/REPORT.md) · [协议](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.3.0-rc.1/docs/OHR-Residual-Components.md)。
