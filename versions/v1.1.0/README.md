# OHR-UIE v1.1.0：损失精简与自适应平衡

**代码快照**：[v1.1.0 发布标签](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.1.0)。推理网络仍是 v1.0.0 的 307,149 参数 OHR-Small。新增 `tools/minimal_loss.py`、`train_minimal.py` 和筛选分析入口。

**方案**：R0 固定八项原损失；R1 仅 Charbonnier 像素；R2 加固定权重 Box5 SSIM；R3 按每图输出梯度范数平衡像素与结构目标，结构梯度近零时回退到像素项。梯度权重停止反传。

**协议**：UIEB 与 EUVP-d 各四组，各从同一父权重微调 16 轮，固定种子 42、数据划分和学习率。表格是每组自身最佳检查点的**验证** PSNR，不是独立测试。

| 验证库 | 父权重 | R0 | R1 | R2 | R3 |
|---|---:|---:|---:|---:|---:|
| UIEB | 23.5779 | 23.5737 | 23.5823 | 23.5664 | 23.5881 |
| EUVP-d | 22.6496 | 22.5947 | 22.5961 | 22.6011 | 22.6017 |

R3 相对 R2 在 UIEB +0.0217 dB，在 EUVP-d +0.0006 dB；后者区间跨零，所有微调组均低于父权重。R1 与 R0 的 PSNR 差小于 0.01 dB，峰值保留显存 294 MiB 对 342 MiB。此版支持“精简配方可行”的有限结论，不支持跨库稳定质量提升。[完整报告](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.1.0/reports/loss_minimal/REPORT.md) · [配对区间](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.1.0/reports/loss_minimal/PAIRED_CONTRASTS.md)。
