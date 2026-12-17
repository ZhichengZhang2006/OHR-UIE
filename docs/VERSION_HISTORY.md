# OHR-UIE 版本索引与结果边界

这是本仓库的**代码版本**。LAUD-UIE 和 Multiband-UIE 是其他项目，不属于这些版本。每个链接打开该版本独立的源码、README 和当时已有的结果；新研究助手先读 [接手指南](AI_START_HERE.md)。

| 版本 | 代码与版本 README | 本版新增模块或实验 | 已测结果与决策 |
|---|---|---|---|
| v1.0.0 | [发布标签](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.0.0) | 三级 Haar、可靠性高频路径、有界 RGB 仿射；五库专用模型 | 各训练 128 轮，各自测试 PSNR：UIEB 23.864、LSUI 29.522、EUVP-s 28.877、EUVP-d 22.719、UFO-120 27.931 dB |
| v1.0.1 | [发布标签](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.0.1) | 补充 UIQM/NIQE/URanker 评分代码 | U45/C60 的 UIQM、URanker 均值上升；C60 NIQE 7.186→6.597 |
| v1.1.0 | [发布标签](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.1.0) | Charbonnier+Box5 SSIM 与逐图梯度平衡 R3 | 同父权重 16 轮验证：UIEB R3 23.5881、EUVP-d R3 22.6017 dB；后者没有优于父权重 |
| v1.2.0-rc.1 | [版本分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.2.0-rc.1) | 高频门控诊断、低频残差候选、R1/R3 从头对照、ORB 与 DUO | LL3 误差占比 UIEB/EUVP-d 88.21%/90.58%；低频残差未通过保留标准；UIEB 从头 R3 比 R1 高 0.2014 dB |
| v1.3.0-rc.1 | [版本分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.3.0-rc.1) | 半强度、仅亮度、仅色度干预与冻结检测器 | 半强度 UIEB 验证 PSNR 21.3344 dB；DUO AP50:95 0.5355，低于原图 0.5652，未通过检测门槛 |
| v1.4.0-rc.1 | [版本分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.4.0-rc.1) | 五库均衡采样与等权选模，一套共享权重 | 64 轮、五库已见域冻结测试等权 PSNR 24.551 dB；相对原图 +6.074 dB |
| v1.5.0-rc.1 | [版本分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.5.0-rc.1) | 五折四源训练、逐库留一；逐图残差强度校准 | 未见域全强度 22.378 dB；逐图强度 22.015 dB，退化率 10.03%→7.15%；默认保留全强度 |
| v1.6.0-rc.1 | [版本分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.6.0-rc.1) | 64/128/256 轮预算曲线、颜色条件与空间门控消融 | 种子 42 验证 PSNR 24.249/25.264/26.030 dB；颜色条件 +0.1339，空间门控 +0.0786 dB；当时未完成正式测试 |
| v1.6.0-rc.2 | [版本分支](https://github.com/ZhichengZhang2006/OHR-UIE/tree/v1.6.0-rc.2) | 锁定权重正式测试、颜色条件第二种子复验 | 五库已见域测试 25.995 dB，相对 v1.4 +1.444 dB；种子 43 颜色条件 +0.0425 dB，区间跨零 |
| v2.0.0 | [原始架构](../versions/v2.0.0/README.md) | 三级 Haar、增益与噪声门控、区域调制 | 早期原型，使用后续清洗协议进行评测 |
| v2.0.1 | [联合训练归档](../versions/v2.0.1/README.md) | 清洗缓存、采样核对、逐图统计 | 160 轮，第 159 轮 EMA 等权 PSNR 26.516 dB |
| v2.1.0-rc.1 | [抗噪微调](../versions/v2.1.0-rc.1/README.md) | 同步数对照、增强与损失调整 | 15/255 合成噪声下 +2.632 dB，未额外加噪时 SSIM 下降 0.00115 |

## 结果怎样读

- v1.0 专用模型、v1.4/v1.6 共享模型、v1.5 留一模型的训练域不同，不能把表中分数直接当作“某模块提升”。
- v1.4→v1.6 的 +1.444 dB 包含训练日程从 64 轮扩至 256 轮的效应；机制贡献请看 v1.6 同预算消融。
- v1.5 的五个留一测试分别使用独立权重；“未见域”只指该折的目标库没有参与训练与选模。
- v1.6 的颜色条件有两个种子的验证证据，第二个区间跨零；空间门控只有一个种子且区间跨零。两项都不应表述为已证明跨域稳定有效。

各版本的详细协议和逐图数值见 `reports/`。v1.6 [最终报告](../reports/paper_v16_confirmation/REPORT.md) 与 [机器可读测试汇总](../reports/paper_v16_confirmation/test_summary.json) 是最新已见域结果；v1.5 [留一报告](../reports/lodo/REPORT.md) 是独立的未见域证据。
