# 从零接手 OHR-UIE

本文面向首次看到项目的研究助手。先读本页，再读 [版本索引](VERSION_HISTORY.md) 和所需版本的 README。不同版本的测试协议不一定相同，不能把跨版本分数直接解释为单个模块的因果收益。

## 1. 项目是什么

OHR-Small 是 PyTorch 水下 RGB 图像增强网络，默认模型为 307,149 参数。输入是 `[N,3,H,W]`、范围 `[0,1]` 的 RGB 浮点张量；网络输出未经截断的 RGB，评价时截断到 `[0,1]`。它先做三级正交 Haar 分解，用低分辨率主干估计系数修正；高频路径有可靠性筛选与有界跨通道混合；逆变换后应用空间变化 RGB 仿射补偿。`gain`、`noise` 等内部量是学习到的代理变量，**不能解释为已标定的水下成像物理量**。

## 2. 找代码

| 目的 | 入口 |
|---|---|
| 模型与开关 | [`ohr/model.py`](../ohr/model.py)，`ModelConfig`、`OHRSmall` |
| Haar 分解与重建 | [`ohr/wavelet.py`](../ohr/wavelet.py) |
| 损失 | [`ohr/legacy_loss.py`](../ohr/legacy_loss.py)、[`tools/minimal_loss.py`](../tools/minimal_loss.py)、[`train_minimal.py`](../train_minimal.py) |
| 数据与评分 | [`ohr/data.py`](../ohr/data.py)、[`ohr/metrics.py`](../ohr/metrics.py)、[`prepare_local.py`](../prepare_local.py) |
| 五库共享训练 | [`tools/five_domain.py`](../tools/five_domain.py) |
| 逐库留一与强度校准 | [`tools/lodo.py`](../tools/lodo.py)、[`tools/lodo_report.py`](../tools/lodo_report.py) |
| 256 轮预算与消融 | [`tools/paper_experiment.py`](../tools/paper_experiment.py)、[`tools/paper_compare.py`](../tools/paper_compare.py)、[`tools/paper_confirm.py`](../tools/paper_confirm.py) |
| 单次训练／测试／推理 | [`train.py`](../train.py)、[`evaluate.py`](../evaluate.py)、[`infer.py`](../infer.py) |

早期五库专用模型用固定八项损失。v1.1 引入 R1/R2/R3：像素 Charbonnier、固定双目标、自适应双目标；v1.4 及 v1.6 的共享训练采用 R3。v1.2 的低频残差只作为候选进行筛选，未取代默认模型。v1.5 的逐图强度调节在已做的留一实验里降低退化率但损失平均 PSNR，默认推理仍是全强度。

## 3. 看结果前先确认协议

1. **数据与划分**：UIEB、LSUI、EUVP-s、EUVP-d、UFO-120 五套有参考数据；U45、C60 是无参考集。五库测试图数为 89、428、219、555、120，总计 1,411。v1.4 以后的共享模型在 256×256 解码 RGB 上检查训练／验证与测试的精确重复；并不能排除近重复或同场景相关。
2. **训练域**：v1.0 五个专用模型分别训练；v1.4/v1.6 一套权重在五个已见域上训练和测试；v1.5 每折用四库训练、在未见的第五库测试。v1.5 的五行对应五套权重，不是一套模型覆盖五个未见域。
3. **指标**：PSNR、Gaussian11 SSIM 越高越好，ΔE00 越低越好。五库“等权平均”是先对每库逐图取平均，再对五库取平均。退化率是增强后逐图 PSNR 低于原图的比例。
4. **证据等级**：`reports/` 中的 JSON、CSV、历史曲线是数值证据；研究假设与待做实验在报告中单列。单次训练的图像重采样区间不能替代跨种子方差。v1.6 只有种子 42 的正式测试，颜色条件另有种子 43 验证复验。

## 4. 已经得到什么

- **基础模型**：v1.0 的五个专用模型各完成 128 轮，在各自测试集上均优于原图；训练损失当时没有满足平台判据。
- **已见域共享**：v1.6 种子 42 的 256 轮共享模型在五库冻结测试集等权 PSNR 25.995 dB，比 v1.4 的 64 轮共享模型高 1.444 dB；这是长训练版本对照，不能把全部收益归因于新增机制。
- **未见域测试**：v1.5 的五折四源训练、留一测试，全强度等权 PSNR 22.378 dB；逐图强度降低退化率 10.03%→7.15%，同时平均 PSNR 降 0.364 dB。
- **机制信号**：v1.6 显式颜色条件的配对验证差在种子 42/43 分别为 +0.1339/+0.0425 dB，第二次区间跨零；空间门控仅单种子 +0.0786 dB、区间跨零。亮度／色度单独干预、低频残差和冻结 DUO 检测器前置增强有负结果。

## 5. 复现与归档边界

先安装兼容的 CUDA PyTorch 与 [`requirements.txt`](../requirements.txt)，运行 `python -m pytest -q`。本机专用模型入口在根目录 [`README.md`](../README.md)；五库、留一、论文实验的具体参数与数据准备分别在 [`Five-Domain.md`](Five-Domain.md)、[`LODO.md`](LODO.md)、[`Paper-Experiment.md`](Paper-Experiment.md)。不要直接套用一个版本的权重或清单去复现另一版本的表格。

GitHub 保存**全部受版本控制的源码、配置、报告与数值结果**。原始图像、模型检查点、解码缓存和大体量增强图不在 Git 中；它们的已知归档位置与校验信息写在各报告中。代码可审阅，已发布的数值可核查，但从仓库单独下载后仍需准备数据与权重才能复跑推理。
