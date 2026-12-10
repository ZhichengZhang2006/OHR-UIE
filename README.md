# OHR-UIE v1.6.0-rc.1：长训练与首种子消融

**版本代码**：[v1.6.0-rc.1 分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.6.0-rc.1)。新增 `tools/paper_experiment.py` 与 `tools/paper_compare.py`；模型 `ModelConfig` 增加 `gain_blind_q`、`spatial_mean_q` 开关，用于与完整模型匹配的机制消融。

**方案**：完整 F 使用显式颜色增益条件与空间可靠性系数。G-blind-q 仅屏蔽**可靠性路径**接收的颜色增益，最终 RGB 补偿与通道混合仍使用增益。Q-mean 对门控系数做空间均值再广播，测试空间选择。三组种子 42、各跑同一条 256 轮余弦日程；完整 F 在三个预定窗口选 64/128/256 预算的权重。

| 验证项 | 结果 |
|---|---:|
| F 64/128/256 轮窗口等权 PSNR | 24.249 / 25.264 / 26.030 dB |
| F−G-blind-q，256 轮窗口 | +0.1339 dB，95% 图像区间 `[+0.0404,+0.2246]` |
| F−Q-mean，256 轮窗口 | +0.0786 dB，区间 `[−0.0076,+0.1636]` |

128 与 256 轮通过预设验证门槛，256 轮胜出；锁定第 255 轮权重作为下一阶段测试候选。此版还**没有正式测试，也没有第二种子复验**；上述都是 1,549 张冻结验证图上的首种子结果。Q-mean 的 PSNR 区间跨零，不能宣称稳定收益。G-blind-q 不检验混合次序或“只调残差”的设计。[首种子报告](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.6.0-rc.1/reports/paper_v16/REPORT.md) · [协议](https://github.com/ZhichengZhang2006/OHR-UIE/blob/v1.6.0-rc.1/docs/Paper-Experiment.md)。
