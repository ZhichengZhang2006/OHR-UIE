# OHR-UIE v2.0.0｜原生小波风格解耦、增益-噪声耦合门控与安全自调制

本版本从方法与骨干上与 `ORM-UIE` 彻底解耦，面向 **All-in-One 五域共享单权重** 与 **五折逐库留一（LODO）未知域安全增强**，参数量 **344,152（0.3442M）**，`256×256` 计算量 **1.0195G MACs**。

## 三个核心创新

1. **原生小波风格解耦金字塔编码器（`WaveletNativeEncoder`）**
   - 摒弃 `PixelUnshuffle(4)` 空间主干，直接在 3 级正交 Haar 子带 $(LL_3, \{LH_l, HL_l, HH_l\}_{l=1}^3)$ 上进行方向感知编码（$LH$: `3×1`、$HL$: `1×3`、$HH$: `3×3`）。
   - 引入 `StyleDebiasedNorm`（通道对半拆分：`InstanceNorm2d` 消除水体色偏风格 + `GroupNorm` 保留绝对衰减/光照线索），提升 LODO 未知海域泛化。
2. **解析增益-噪声方差耦合的可靠性门控（`GainNoiseReliabilityGate`）**
   - 结合 `HH1` 全局与 7×7 局部 MAD 估计空间异方差噪声 $\sigma_{l,c}(x)$。
   - 将颜色增益放大噪声的物理定律（$\tilde{\sigma}^2 = G_c(x)^2 \sigma^2$）解析耦合进高频子带信噪比门控 $q_{l,o,c}(x)$，在跨通道细节混合前自适应抑制高增益低信噪比区域，从源头阻断深水暗域噪声放大。
3. **低频 $LL_3$ 跨通道色彩恢复 + 端到端区域风险安全自调制（`CrossChannelLL3` + `RegionSafetyGate`）**
   - 在逆小波变换前对低频 $LL_3$ 施加有界非对角 $3\times 3$ 跨通道色彩补偿，使严重衰减的红通道安全借用绿/蓝通道低频结构。
   - 结合出界风险、增益放大噪声风险与增强残差幅值，在网络末端预测亮度/色度解耦的空间安全系数 $\alpha_L(x), \alpha_C(x) \in [0.25, 1.0]$，降低未知域相对原图的退化率。

## 代码与 Colab 入口

- 模型、数据、损失、训练与评测：[ohr_v2/model.py](../../ohr_v2/model.py)、[ohr_v2/data.py](../../ohr_v2/data.py)、[ohr_v2/losses.py](../../ohr_v2/losses.py)、[ohr_v2/train.py](../../ohr_v2/train.py)、[ohr_v2/evaluate.py](../../ohr_v2/evaluate.py)、[ohr_v2/check.py](../../ohr_v2/check.py)。
- Colab 云端训练笔记本与数据打包：[colab/OHR_v2_Colab.ipynb](../../colab/OHR_v2_Colab.ipynb)、[tools/pack_dataset_for_colab.py](../../tools/pack_dataset_for_colab.py)。

## 本地自检命令

```bash
python -m ohr_v2.check
```

本地 RTX 5070（`mmcv` 环境，`PyTorch 2.7.0+cu128`）已验证全部 6 组消融配置（`full`, `no_style_debias`, `no_gain_noise`, `spatial_mean_q`, `no_cross_ll`, `no_safety_gate`）前向/反向、多分辨率兼容与端到端训练-续训-评测冒烟测试通过。
