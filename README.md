# OHR-UIE · OHR-Small / OHR-v2

**v2.1.0-rc.1 抗噪微调候选** · [复现说明](versions/v2.1.0-rc.1/README.md) · [同轮次对照](reports/v21_20261217/REPORT.md) · [v2.0.1 基线](versions/v2.0.1/README.md) · [研究目标](docs/OHR-Research-Goals.md)

344,152 参数，单套权重。五域常规 PSNR 从 26.516 变为 26.503 dB，15/255 合成噪声下提高 2.632 dB。以下 v1.6 记录保留作历史比较。

第一次接手本项目，请依次阅读 [从零接手指南](docs/AI_START_HERE.md)、[完整版本索引](docs/VERSION_HISTORY.md) 与所需版本的独立 README。每个版本入口保留当时的完整源码快照，`versions/` 则提供统一格式的模块、训练协议、结果和证据边界说明。项目只有 OHR-UIE 一条版本线；LAUD-UIE 与 Multiband-UIE 的实验不属于本仓库。

锁定首种子第 255 轮共享权重，在 1,411 张五库冻结测试图上取得等权 PSNR 25.995 dB，相对 v1.4 提升 1.444 dB，退化率从 4.09% 降到 2.74%。 颜色条件在种子 42、43 的验证集分别提升 0.134、0.043 dB，种子 43 的图像级区间跨零。 [完整实验报告](reports/paper_v16_confirmation/REPORT.md)

**v1.6.0-rc.1**

五域共享完整模型的 256 轮长日程在冻结验证集达到 26.030 dB，比 v1.4 验证锚点高 1.541 dB。同预算颜色条件与空间选择消融差值分别为 +0.134 和 +0.079 dB。论文终测及跨种子确认待后续执行。 [首种子实验报告](reports/paper_v16/REPORT.md)

**v1.5.0-rc.1**

五库逐库留一，四源训练的全强度模型在五个留出域上均超过原图，等权 PSNR 为 22.378 dB。逐图强度将退化率从 10.03% 降至 7.15%，等权 PSNR 降至 22.015 dB。保留全强度作为默认推理设置。 [完整报告](reports/lodo/REPORT.md)

**v1.4.0-rc.1**

同一组权重在五个数据集上测试，等权平均 PSNR 达到 24.551 dB。五库共享模型在四个外部数据集上超过 UIEB 单源模型，UIEB 自身下降 2.496 dB。 [五库实验报告](reports/five_domain/REPORT.md)

**v1.3.0-rc.1**

本版增加亮度、色度和半强度干预。五组条件已在 UIEB 和 DUO 验证集完成评估。半强度保留 59.25% 的 PSNR 增益，总体与小目标检测 AP 均低于预设门槛。 [实验报告](reports/components/REPORT.md)

OHR-Small 是一个用于水下 RGB 图像增强的 **307,149 参数**网络。仓库收录训练、断点恢复、批量推理、逐图评价，以及本机实验的配置、曲线和数值记录。

| 版本 | 内容 | 实验覆盖 |
|---|---|---|
| [v1.0.0](versions/v1.0.0/README.md) | OHR-Small 基础模型及本机训练、评价流程 | 5 个有参考数据集独立训练和测试，UIEB 权重迁移至 U45、C60 |
| [v1.0.1](versions/v1.0.1/README.md) | UIQM、NIQE、URanker 补测 | U45、C60 共 105 对原图与增强图 |
| [v1.1.0](versions/v1.1.0/README.md) | 精简损失与逐图输出梯度平衡 | UIEB、EUVP-d 各 4 组、每组 16 轮 |
| [v1.2.0-rc.1](versions/v1.2.0-rc.1/README.md) | 低频残差筛选、R1/R3 从头对照与下游诊断 | UIEB/EUVP-d 恢复实验、ORB 与冻结 DUO；低频残差未保留 |
| [v1.3.0-rc.1](versions/v1.3.0-rc.1/README.md) | 半强度、仅亮度、仅色度干预 | UIEB 与 DUO 验证；半强度未通过检测门槛 |
| [v1.4.0-rc.1](versions/v1.4.0-rc.1/README.md) | 五库均衡采样、一套已见域共享权重 | 五库测试等权 PSNR 24.551 dB |
| [v1.5.0-rc.1](versions/v1.5.0-rc.1/README.md) | 四源训练逐库留一、逐图输出强度 | 五个未见域测试等权 PSNR 22.378 dB；默认保留全强度 |
| [v1.6.0-rc.1](versions/v1.6.0-rc.1/README.md) | 256 轮训练曲线与首种子机制消融 | 五库验证 26.030 dB；当时未做正式测试 |
| [v1.6.0-rc.2](versions/v1.6.0-rc.2/README.md) | 锁定测试与第二种子颜色条件复验 | 五库测试 25.995 dB；颜色条件跨种子效应不稳定 |

## v1.2.0 恢复表达实验

以相同的父权重和 R3 目标比较低频校正、软收缩和高频邻域残差。诊断阶段、24 轮微调筛选及 64 轮从头验证各有独立结果。当前为实验预发行版，筛选阈值、训练日程和断点恢复方式见 [实验协议](docs/OHR-Recovery-Protocol.md)。

阶段 A 显示两库 88.21% 和 90.58% 的总平方误差集中在 LL3，随后完成低频分支的 24 轮筛选。

| 验证集 | 父权重 PSNR | S0 原结构 | L1 低频残差 | L1 相对父权重 |
|---|---:|---:|---:|---:|
| UIEB | 23.5779 | 23.5704 | 23.6225 | +0.0446 |
| EUVP-d | 22.6496 | 22.5917 | 22.5962 | -0.0534 |

保留父权重。原结构 R1、R3 各完成 64 轮从头训练。相对 R1，R3 的 UIEB 验证 PSNR 增加 0.2014 dB，EUVP-d 变化为 −0.0275 dB。U45、C60 原尺寸评估和 ORB 合成视图匹配均已完成。冻结 DUO 检测比较中，原图、父权重增强和 L1 增强的 AP50:95 分别为 0.5511、0.4580 和 0.4533。

[完整实验报告](reports/recovery/REPORT.md) · [微调筛选](reports/recovery/screen_summary.json) · [从头训练](reports/recovery/scratch_summary.json) · [无参考与推理资源](reports/recovery/followup_summary.json) · [冻结 DUO](reports/recovery/duo_summary.json)

## v1.1.0 损失精简与自适应训练

新增两目标训练配方。以 Charbonnier 为像素目标，用 Box5 SSIM 提供结构监督。R3 对逐图输出梯度范数求比并停止权重梯度，在结构梯度近零时只用像素项。训练记录梯度比值、余弦、回退比例和输出越界率。OHR-Small 的推理网络为 307,149 参数。

UIEB 和 EUVP-d 各完成 4 组 16 轮微调。各数据集内共用父权重、训练划分、学习率和种子 42。下表为**验证** PSNR，来自各组独立选出的同一个最佳检查点。

| 验证集 | 父权重 | R0 原八项 | R1 像素 | R2 固定双目标 | R3 自适应双目标 |
|---|---:|---:|---:|---:|---:|
| UIEB | 23.5779 | 23.5737 | 23.5823 | 23.5664 | **23.5881** |
| EUVP-d | **22.6496** | 22.5947 | 22.5961 | 22.6011 | 22.6017 |

- R3 相对 R2 在 UIEB 上高 0.0217 dB，在 EUVP-d 上高 0.0006 dB。EUVP-d 的配对区间跨过零，微调四组的最佳 PSNR 均低于父权重。
- R1 相对 R0 的验证 PSNR 差异在两个数据集上都小于 0.01 dB，峰值保留显存为 294 MiB，对照 R0 为 342 MiB。
- 这是同父权重、单种子验证筛选。独立测试、多种子和从头训练的对照仍待验证。 [完整筛选报告](reports/loss_minimal/REPORT.md) · [逐图配对区间](reports/loss_minimal/PAIRED_CONTRASTS.md)

完成基础训练后，在同一工作副本中运行。入口从本地训练的 `selection.json` 读取父权重。若使用现有父权重，保留 `runs/train/UIEB/` 和 `runs/train/EUVP-d/` 中的入选权重、原 `selection.json` 和相应数据清单。

```powershell
python -m tools.run_minimal_loss --prepare-only
python -m tools.run_minimal_loss
python -m tools.analyze_minimal_loss
```

另开 PowerShell 可运行 `./Watch-MinimalLoss.ps1` 查看八组进度。 [独立训练入口](train_minimal.py) · [原始方案](docs/OHRSmall_精简与自适应损失方案.md)

## v1.0.1 无参考评价补全

新增 UIQM、NIQE、URanker 的逐图评分和原图配对对照。以 UIEB 第 76 轮已生成的原尺寸增强 PNG 为输入，将原图和增强图分别双线性缩放到 256×256 后评分。表中列出原图到增强的均值变化。

| 数据集 | UIQM ↑ | NIQE ↓ | URanker ↑ |
|---|---:|---:|---:|
| U45 | 2.5551 → 3.2020 | 4.4763 → 4.4566 | −0.2743 → 1.9923 |
| C60 | 2.0820 → 2.7188 | 7.1859 → 6.5965 | −0.1562 → 1.2551 |

两个数据集的 UIQM 与 URanker 均值均提高。C60 的 NIQE 下降 0.5894，U45 的 NIQE 配对差值区间跨过零。 [逐图补测](reports/no_reference_supplement_per_image.csv) · [区间和参数校验值](reports/no_reference_supplement.json)

运行 `python -m tools.score_no_reference_supplement` 前需要完成 v1.0.0 的推理结果，将 `niqe_modelparameters.mat` 和含 `net` 键的 `URanker_ckpt.pth` 放入 `metric_assets/`，并安装 `pyiqa==0.1.16`。脚本校验参数文件的 SHA-256。 [评分入口](tools/score_no_reference_supplement.py) · [NIQE 参数](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/blob/main/niqe_modelparameters.mat) · [URanker 作者仓库](https://github.com/RQ-Wu/UnderwaterRanker)

## v1.0.0 基础模型与实验

### 设计贡献

- 使用三层正交 Haar 分解，将低分辨率主干预测的系数用于原分辨率重建。
- 在高频子带上估计可靠性并抑制低可靠性系数，再进行方向和尺度相关的跨通道混合。
- 在小波逆变换后施加有界的空间变化 RGB 仿射补偿。训练使用八项固定加权损失。

### 有参考测试

五个数据集分别从头训练 128 轮，以各自验证集平均 PSNR 选权重。测试使用 256×256、FP32、截断后的浮点输出。UFO 的原图和参考图从不同原始尺寸分别缩放到 256×256。

| 数据集 | 测试图像 | 入选轮次 | PSNR（dB）↑ | Gaussian11 SSIM ↑ | ΔE00 ↓ |
|---|---:|---:|---:|---:|---:|
| UIEB | 89 | 76 | 23.8635 | 0.9119 | 8.2346 |
| LSUI | 428 | 124 | 29.5220 | 0.9236 | 4.7459 |
| UFO | 120 | 126 | 27.9306 | 0.8710 | 4.5952 |
| EUVP-s | 219 | 120 | 28.8771 | 0.8967 | 4.0830 |
| EUVP-d | 555 | 52 | 22.7191 | 0.9120 | 11.2179 |

相对相同测试图像的未增强输入，五个数据集的平均 PSNR 提升 6.83–11.54 dB，SSIM 均提高，ΔE00 均下降。各组达到 128 轮预算上限时仍未满足该轮的训练损失平台判据。收益以未增强原图为参照，模型模块各自的贡献仍需独立消融。 [完整实验报告](reports/OHRSmall_实验报告_2026-11-25.md) · [汇总与原图对照](reports/raw_input_comparison.json)

### 无参考测试

用 UIEB 第 76 轮的同一份权重在两套数据上推理。C60 在原始数据目录中也可能命名为 CH60。

| 数据集 | 图像数 | 原尺寸 UCIQE-LabUnit-v1 | 原尺寸灰度熵 | 原尺寸触界像素比例 |
|---|---:|---:|---:|---:|
| U45 | 45 | 0.3630 | 7.5775 | 4.30% |
| C60 | 60 | 0.3327 | 7.3027 | 1.52% |

## 本机复现

在仓库根目录运行。已验证的环境是 Windows、RTX 5070 Laptop GPU、Python 3.9.25、PyTorch 2.7.0+cu128。先安装与你的显卡兼容的 CUDA 版 PyTorch，再安装项目依赖。训练用 BF16，使用单卡和有效 batch 8。

```powershell
python -m pip install -r requirements.txt
python -m tools.check_environment --device cuda
python -m pytest -q
python prepare_local.py --data-root 'D:/DataSet/UnderWaterDataset' UIEB LSUI UFO EUVP-s EUVP-d U45 C60
python run_local.py
```

有参考数据按 `<数据根目录>/<数据集>/{train,val,test}/{input,GT}` 组织。无参考图像按 `<数据集>/test` 组织。数据准备脚本从相对文件名配对，检测跨划分完全相同的解码图像并保留测试划分。另开 PowerShell 可运行 `./Watch-OHR.ps1` 查看进度。快捷入口见下表。

| 工作 | 文件 |
|---|---|
| 单次训练或从检查点续训 | [train.py](train.py) |
| 有参考／无参考评分 | [evaluate.py](evaluate.py) |
| 单图或目录推理 | [infer.py](infer.py) |
| 绝对数据路径无关的运行证据 | [reports/evidence](reports/evidence) |
| 原始设计说明与历史操作说明 | [操作与实验指南](docs/OHRSmall_操作与实验指南.md) |

代码仓库收录配置、汇总、划分审计和逐轮／逐图数值证据。复现时需要本地准备数据与权重。新运行的报告写入 `reports/`，输入清单写入 `manifests/`，模型检查点和增强图写入 `runs/`。需要保留仓库中的历史报告时，可另建一份工作副本执行复现。
