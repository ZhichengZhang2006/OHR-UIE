# OHR-UIE v1.0.0：五库专用模型

**代码快照**：[v1.0.0 发布标签](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.0.0)。这是基础版，不含后续 R3 损失、留一校准或 v1.6 消融。

**模块**：307,149 参数 OHR-Small；三级正交 Haar 分解，低分辨率主干生成校正系数；高频按可靠性筛选并做方向、尺度相关跨通道混合；逆变换后做有界空间 RGB 仿射补偿。使用固定八项损失。核心代码为 `ohr/model.py`、`ohr/wavelet.py`、`ohr/losses.py` 和 `train.py`。

**协议**：UIEB、LSUI、EUVP-s、EUVP-d、UFO-120 分别从头训练 128 轮，各用自己的验证集 PSNR 选权重；256×256、FP32 截断后计算测试 PSNR、Gaussian11 SSIM、ΔE00。UFO 输入和目标分别缩放至同尺寸。U45/C60 复用 UIEB 第 76 轮权重，在原尺寸推理。

| 测试集 | 图数 | 入选轮次 | PSNR dB | SSIM | ΔE00 |
|---|---:|---:|---:|---:|---:|
| UIEB | 89 | 76 | 23.8635 | 0.9119 | 8.2346 |
| LSUI | 428 | 124 | 29.5220 | 0.9236 | 4.7459 |
| EUVP-s | 219 | 120 | 28.8771 | 0.8967 | 4.0830 |
| EUVP-d | 555 | 52 | 22.7191 | 0.9120 | 11.2179 |
| UFO-120 | 120 | 126 | 27.9306 | 0.8710 | 4.5952 |

五库各自测试的 PSNR 均高于原图。U45/C60 原尺寸 UCIQE 分别为 0.3630/0.3327，灰度熵 7.5775/7.3027。128 轮到达预算上限时，训练损失未满足当时的平台判据。模块独立贡献没有在本版得到消融证明。[完整报告](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.0.0/reports/OHRSmall_%E5%AE%9E%E9%AA%8C%E6%8A%A5%E5%91%8A_2026-11-25.md) · [结果 JSON](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.0.0/reports/results.json)。
