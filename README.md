# OHR-UIE v1.4.0-rc.1：一套权重覆盖五个已见域

**版本代码**：[v1.4.0-rc.1 分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.4.0-rc.1)。默认 OHR-Small 推理结构保持 307,149 参数。新增 `tools/five_domain.py`，五库均衡采样、按五域等权验证 PSNR 选模，并核查解码 RGB 精确重复。

**协议**：每轮每库抽 256 对，R3 训练 64 轮，选中第 60 轮；一套权重用于 UIEB、LSUI、EUVP-s、EUVP-d、UFO-120 的 1,411 张冻结测试图。LSUI 训练/验证剔除精确重复 227/7 对，UFO 剔除 156/24 对。五库均参与训练，结果是**已见域共享**能力。

| 测试集 | 原图 PSNR | UIEB 单源权重 | 共享权重 PSNR |
|---|---:|---:|---:|
| UIEB | 17.036 | 23.863 | 21.368 |
| LSUI | 17.985 | 21.517 | 25.888 |
| EUVP-s | 20.727 | 19.855 | 26.873 |
| EUVP-d | 15.821 | 18.187 | 22.247 |
| UFO-120 | 20.815 | 19.381 | 26.381 |
| 五库等权 | 18.477 | 20.561 | 24.551 |

共享模型五域平均较原图 +6.074 dB，五库的平均 PSNR/SSIM/ΔE00 均改善；但 UIEB 比专用权重低 2.496 dB。专用模型和共享模型同时改变了训练数据、轮数与损失，不是严格同预算结构消融。精确去重不能排除同场景近重复。[完整报告](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.4.0-rc.1/reports/five_domain/REPORT.md) · [协议](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.4.0-rc.1/docs/Five-Domain.md)。
