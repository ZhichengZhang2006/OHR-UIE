# OHR-UIE v1.2.0-rc.1：恢复表达与下游诊断

**版本代码**：[v1.2.0-rc.1 分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.2.0-rc.1)。基础推理结构不变；增加低频残差候选与高频软收缩等诊断代码，入口为 `tools/recovery_diagnose.py`、`tools/train_recovery.py`、`tools/run_recovery.py`，另有 `tools/keypoints.py`、`tools/detection.py`。

**协议**：先对 UIEB/EUVP-d 同一父权重做门控敏感性与三级低频误差诊断；再以 R3、同父权重微调 24 轮筛选低频残差 L1；最后用原结构在同预算 64 轮从头训练 R1/R3。U45/C60 在原尺寸作无参考与合成变换 ORB 对照；DUO 使用冻结检测器。

| 关键读数 | UIEB | EUVP-d |
|---|---:|---:|
| LL3 占总平方误差 | 88.21% | 90.58% |
| 24 轮 L1 相对父权重验证 ΔPSNR | +0.0446 dB | −0.0534 dB |
| 64 轮原结构 R3 相对 R1 验证 ΔPSNR | +0.2014 dB | −0.0275 dB |

L1 在两库都提高 LL3 总平方误差，**没有通过保留标准**，默认结构不切换。DUO 官方测试 1,111 图上 AP50:95：原图 0.5511、父增强 0.4580、L1 增强 0.4533；固定检测器前置增强不成立。ORB 正确匹配数增加，但重复率与 RANSAC 内点率下降，且只适用于合成视图变换。[完整报告](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.2.0-rc.1/reports/recovery/REPORT.md) · [协议](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.2.0-rc.1/docs/OHR-Recovery-Protocol.md)。
