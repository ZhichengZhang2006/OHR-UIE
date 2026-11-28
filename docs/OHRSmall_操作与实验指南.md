# OHR-Small：从模型设计到实验复现的完整操作指南

**版本：0.1.0｜制作日期：2026-11-25｜主模型：307,149 参数｜目标开发设备：RTX 5070 Laptop 8GB / 95W**

> 这是基于你上传的 MultibandEnhancer 编写的**新研究实现**，不是已经验证优于旧模型的成品。主模型源码、训练、断点续训、有参考/无参考评估、原分辨率推理、消融配置、显存测速、检测数据导出和局部特征匹配评估均已提供。没有真实训练数据、原划分清单和下游标注，所以没有生成真实数据集训练权重，也没有新的 PSNR、SSIM、mAP 结果。
>
> 当前已完成 CPU 单元测试和合成数据闭环检查；**没有在你的 GPU 或任何 CUDA 设备上实测**。安装可选依赖后，YOLO 与 NIQE 适配器仍需在你本机做集成验证。详见 `reports/VALIDATION.md`。

## 阅读与执行顺序

第一次运行：第1节 → 第2节 → 第3节 → 第6节 → 第7节 → 第8节。

理解方法：第4—5节。正式实验：第9—13节。出现问题：第14节。需要逐行核对：`docs/ARCHITECTURE.md`、`docs/EXPERIMENT_PROTOCOL.md`。

所有命令均从 **OHRSmall 项目根目录**执行。配置文件中的数据和运行目录相对于当前工作目录；CSV 内的图片相对路径则相对于该 CSV 所在目录。

---

## 1. 本次具体交付了什么

### 1.1 文件入口

```text
OHRSmall/
├── README_中文指南.md            本手册
├── README.md                    简短入口
├── train.py                     训练、样本加权梯度累积、AMP、epoch边界续训
├── evaluate.py                  成对/无参考评估、逐图CSV、诊断字段
├── infer.py                     单图/文件夹推理，默认保留原尺寸
├── ohr/
│   ├── model.py                 OHR-Small，307,149参数
│   ├── wavelet.py               固定正交Haar DWT/IWT，无第三方小波依赖
│   ├── losses.py                新损失与旧损失适配
│   ├── data.py                  显式CSV清单、同步变换
│   ├── metrics.py               PSNR、两种SSIM、ΔE00、固定口径UCIQE、熵
│   ├── runtime.py               检查点、环境、精度、哈希工具
│   ├── legacy_model.py          你上传的旧模型源码，原样保留
│   └── legacy_loss.py           你上传的旧损失源码，原样保留
├── configs/
│   ├── small.yaml               主模型配置
│   ├── legacy.yaml              旧模型重训对照
│   └── ablations/               12种配置 × 3个种子；仅生成，不自动启动
├── tools/
│   ├── check_environment.py     CUDA/架构/实际前反向检查
│   ├── make_manifest.py         按相对路径键配对，拒绝顺序配对
│   ├── split_manifest.py        无官方划分时的分组划分工具
│   ├── audit_manifests.py       数据泄漏/尺寸检查
│   ├── benchmark.py             训练/推理延迟、吞吐、峰值显存
│   ├── make_ablations.py        生成消融配置
│   ├── compare_results.py       逐图配对bootstrap
│   ├── export_yolo.py           同尺寸导出增强检测数据并复制标注
│   ├── detection.py             可选Ultralytics训练/验证适配器
│   ├── keypoints.py             ORB/SIFT已知单应变换匹配评估
│   ├── noise_stress.py          数字RGB外加噪声鲁棒性实验
│   └── make_toy_data.py         软件连通性测试数据，不能当作科研结果
├── docs/                        设计细节、实验协议、参考资料
├── tests/                       单元测试
├── reports/                     本次检查记录，不是论文结果
└── upstream/                    原README、原manifest、五份原记录
```

### 1.2 已实现与没有实现的边界

**已实现：**小波子带可靠性抑制、空间变化的RGB仿射补偿、方向/尺度条件的跨通道残差矩阵、低分辨率系数预测与原分辨率重建、结构/颜色/频带联合监督、独立下游评估流程。

**未实现、也不作效果承诺：**标定意义的真实深度/透射率/后向散射估计，扩散模型，可靠伪标签半监督训练，增强器与YOLO端到端联合训练，SuperPoint权重下载/评估，以及语义关键点/姿态估计。本阶段先验证轻量机制，不同时引入大型教师和任务联合优化。

**不能直接加载旧模型权重到Small。**主干宽度、块结构与输出头均发生变化；这里采用从头训练。旧检查点可通过 `--legacy` 单独评估，不使用 `strict=False` 偷偷丢弃不匹配权重。

---

## 2. 在你的5070 Laptop上配置环境

### 2.1 硬件依据

你给出的 `nvidia-smi` 显示 8151 MiB 总显存、95W功耗上限和驱动617.42。因此按**8GB独立显存**规划，不再按6GB规划。驱动显示的CUDA UMD 13.4不是要求安装CUDA Toolkit 13.4，也不表示当前Python已经有CUDA版PyTorch。

以下固定采用 **PyTorch 2.10.0 + CUDA 13.0轮子**，是为了给出明确、可复现的安装组合，不代表声称它是最新版本。该组合列于PyTorch官方历史安装页；本项目的CPU验证版本也是2.10.0。[R4]

### 2.2 PowerShell安装

先安装64位Python 3.11或3.12。在项目根目录执行：

```powershell
python -m venv .venv
$PY = ".\.venv\Scripts\python.exe"
& $PY -m pip install --upgrade pip
& $PY -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
& $PY -m pip install -r requirements.txt
& $PY -m tools.check_environment --device cuda --output reports\my_environment.json
& $PY -m pytest -q
```

这里直接调用虚拟环境中的Python，不需要修改PowerShell执行策略。后文命令继续使用 `$PY`；打开新终端后先重新设置这一变量。

核心训练不需要 torchvision、PyWavelets、CUDA编译器、Mamba扩展或自定义CUDA算子。使用官方PyTorch轮子运行本项目时，不必仅为本项目额外安装系统CUDA Toolkit。

可选下游工具单独安装，避免先把依赖环境复杂化：

```powershell
& $PY -m pip install torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
& $PY -m pip install -r requirements-optional.txt
& $PY -m pip freeze > reports\environment_lock.txt
& $PY -m tools.check_environment --device cuda --output reports\my_environment_after_optional.json
```

可选依赖可能引入其他包或改变依赖解析结果，因此安装后再次确认 `torch.cuda.is_available()`。不使用NIQE和YOLO时无需安装它们。无OpenCV时，局部特征的两项可选测试会跳过，核心27项仍可运行。

### 2.3 环境检查通过标准

`reports/my_environment.json` 应满足：

- `cuda_available=true`，GPU名称与你的设备一致；
- 实际模型前向与反向检查成功；
- BF16支持情况被实际读取，而非根据显卡名称猜测；
- `parameters=307149`。

如果报 `no kernel image is available`，优先检查是否在正确虚拟环境中、是否安装了正确的CUDA轮子；不要先修改模型。`nvidia-smi`正常不能替代实际张量运算检查。

### 2.4 精度策略

`amp:auto` 在CUDA上优先选择BF16，否则选择FP16；CPU自动采用FP32。FP16使用GradScaler，BF16不做loss scaling。卷积主干可使用AMP，但Haar、能量/噪声统计、指数/对数、逆变换和损失明确保留FP32。梯度累积与梯度裁剪顺序遵循官方AMP说明。[R5]

验证集选权重一律使用FP32，避免因为训练AMP设置不同改变选择口径。正式效果表也优先用FP32；部署精度变化另设表。

---

## 3. 先跑软件自检，不要立即训练五个数据集

```powershell
& $PY -m tools.make_toy_data --output examples\toy --side 64
& $PY train.py --config examples\toy\toy.yaml --device cuda
& $PY evaluate.py --checkpoint examples\toy\run\best.pt --manifest examples\toy\test.csv --output runs\toy_eval --device cuda --geometry native --diagnostics --save-images
```

这是两轮、极小数据的连通性测试，检查读图、前反向、保存、加载和评估。它不模拟真实水下成像，**它的PSNR变化不能写入论文，也不能证明模型有效**。该配置明确标记 `synthetic_smoke_data=true`，评估报告会保留这一标记。

完成后检查：`last.pt`、`best.pt`、`history.csv`、`metadata.json` 和评估的 `per_image.csv` 是否生成。重新跑相同目录会触发防覆盖检查；需要新目录或清理自己的测试目录。

---

## 4. Small的具体设计

### 4.1 命名与定位

**OHR-Small：Optics-inspired Haar Reliability Small。**这是暂定工程名称，不代表已建立论文级新颖性或已经获得最优结果。

保留旧模型的合理核心：低分辨率预测、局部/上下文结合、颜色与结构操作分工。改动集中在：更有表达力但仍紧凑的系数主干，显式方向子带，受噪声代理约束的可靠性，以及完整子带重建。

固定Haar和仿射变换均不是新发明。WF-Diff等已有水下小波方法；本项目要检验的是**轻量预算下的颜色补偿条件与子带可靠性耦合**，不能仅以“使用Haar”为创新。[R1–R3]

### 4.2 主干与张量尺寸

以输入 `B×3×256×256` 为例：

|阶段|算子|输出形状|
|---|---|---|
|相位重排|PixelUnshuffle(4)|B×48×64×64|
|全局颜色条件|RGB均值广播|B×3×64×64|
|输入拼接|两路2x−1归一化后拼接|B×51×64×64|
|Stem|3×3 Conv，51→80|B×80×64×64|
|局部建模|3个残差块，d=1,2,1|B×80×64×64|
|上下文降采样|3×3 Conv，stride=2|B×80×32×32|
|上下文建模|4个残差块，d=1,2,4,1|B×80×32×32|
|全局摘要|GAP→1×1 Conv→SiLU，广播相加|B×80×32×32|
|融合|上下文上采样，与局部拼接；1×1 Conv，160→80|B×80×64×64|
|颜色头|1×1 Conv，80→6|B×6×64×64|
|噪声缩放头|1×1 Conv，80→3|B×3×64×64|
|共享频带头|90→32；DW3×3；32→36，每层调用一次|每尺度B×36×64×64|

残差块为：

`x → DWConv3×3(d) → GroupNorm(8组) → SiLU → PWConv(80→160) → SiLU → PWConv(160→80) → 可学习通道缩放 → +x`。

缩放参数初始化为0.1。没有BatchNorm，因此单图与小微批训练不依赖批统计。

### 4.3 原尺寸执行，但不在原尺寸上运行80通道深主干

主干输入的最长边上限是 `coefficient_side=256`。大图先按比例生成预览图，尺寸取8的倍数，再预测紧凑系数。**小波分解和图像重建仍作用于原尺寸图像。**小于256的输入不会强行放大。

因此，原分辨率增大时主干卷积量基本受上限控制，但DWT、子带系数插值、能量统计、矩阵混合与IWT仍随像素数增加。不能把“主干固定尺寸”说成“整网复杂度与分辨率无关”。当前实现不是分块推理；超大图仍可能显存不足。

### 4.4 Haar分解

三级临界采样、正交Haar分解：

\[
(L_3,\{D_{s,o}\})=\mathcal W(I),\quad s=1,2,3,\ o\in\{LH,HL,HH\}.
\]

RGB的每个子带仍有3个颜色通道。256输入对应128、64、32三个细节分辨率，最终低频为32×32。LL是正交归一化系数，不是直接的RGB均值；三级常量图的LL幅值是原常量的8倍，因此不能把任意图像域偏置不加缩放地加到LL上。

代码采用明确的2×2公式与精确逆式，见 `ohr/wavelet.py`。边界只在右侧和底部反射填充到8的倍数，最后裁回原尺寸。

### 4.5 颜色补偿

\[
\ell_G=\log4\tanh(g),\quad G=\exp(U(\ell_G)),\quad O=U(0.5\tanh(o)).
\]

于是 `G∈[0.25,4]`，偏置在 `[-0.5,0.5]` 内。颜色变换位于完整IWT之后：

\[
Y=G\odot\mathcal W^{-1}(L_3,\{\widetilde D_{s,o}\})+O.
\]

这是受到衰减/附加光启发的**RGB仿射代理**，不是对线性辐射图像的真实透射率、散射系数或场景深度求解。[R1]

### 4.6 可靠性估计

先用第一层HH系数的逐图逐通道MAD构造噪声代理：

\[
\hat\sigma_c=\operatorname{clip}\left(\frac{\operatorname{median}|HH_c-\operatorname{median}(HH_c)|}{0.67448975},0.002,0.10\right).
\]

它不参与梯度，不是“已标定的真实噪声”。纹理、非均匀噪声、相机处理和压缩都会影响它。常数0.67448975对应标准正态绝对偏差的中位数，仅提供近似尺度依据。

网络预测有界的空间变化缩放：

\[
\ell_\sigma=\log4\tanh(n),\qquad N_{s,c}=\left[\hat\sigma_c\exp(U_s(\ell_\sigma))\right]^2.
\]

每个方向子带用3×3局部平方均值估计能量：

\[
E=\operatorname{AvgPool}_{3\times3}(D^2),\qquad S=\max(E-N,0).
\]

共享频带头接收 `F、logG、O、logNoiseScale、尺度标记s/2`，输出矩阵参数和9个方向/通道置信校正。可靠性为：

\[
q=0.1+0.9\,\operatorname{sigmoid}\left[\log(S+10^{-8})-\log(N+10^{-8})+2\tanh(r)\right].
\]

它是**维纳式信噪比启发的权重**，不是经过概率校准的真实细节概率。保留0.1下限，防止一开始把弱纹理彻底清空；下限只是设计参数，须在验证集做敏感性分析。

特别注意：我们没有把 `G²` 仅乘到噪声分母上再声称物理正确。若信号和噪声同时经过同一个固定增益，两者方差都会乘 `G²`，信噪比不会凭空改变。这里通过可学习条件输入表达补偿与可靠性的关系，**不声称增益越大时q必然越小**。

### 4.7 跨通道调制与完整重建

\[
A_{s,o}=\frac{0.5}{3}\tanh(M_{s,o}),\qquad
\widetilde D_{s,o}=(I_3+A_{s,o})\,[q_{s,o}\odot D_{s,o}].
\]

每个方向每个位置是一个3×3 RGB通道矩阵，不是空间3×3卷积核。矩阵每行残差绝对值和不超过0.5。可靠性作用在混合之前，避免先把低可靠性输入通道传播给其他通道。

**没有在IWT之后再加一条原始图像跳连。**否则被抑制的原始高频噪声会重新进入输出。低频系数直接保留，初始化时q为1、矩阵为0、增益为1、偏置为0，从而近似恒等映射。

### 4.8 门控渐进启用

为了不让未学习的噪声代理在第一个批次过度抑制纹理，使用：

\[
q_{eff}=1-\alpha(1-q).
\]

默认第1—3轮 `α=0`，第4—11轮逐步增至1，此后固定1。`reliability_strength`作为buffer保存进检查点，推理不会忘记其值。

默认 `selection_start_epoch=11`，只从完整启用后的轮次选择最佳权重，避免把门控尚未启用的检查点当作“完整模型”。所有正式对照使用同一个选择窗口。短软件测试显式改为1；不要在短消融里悄悄改变窗口后直接比较。

---

## 5. 训练损失：定义和默认权重

\[
\mathcal L=\mathcal L_{pix}+0.2\mathcal L_{ssim}+0.3\mathcal L_{low}
+0.15\mathcal L_{edge}+0.05\mathcal L_{wave}
+0.02\mathcal L_{range}+0.001\mathcal L_{smooth}+0.001\mathcal L_{noise}.
\]

这些是**初始实验设置，不是已经搜索到的最优权重**。第一阶段固定它们，不逐数据集调到测试集最好。

|项|实现|目的与限制|
|---|---|---|
|像素|Charbonnier，`sqrt(e²+1e-6)-1e-3`|基本恢复精度；避免把log-MSE与新监督一次性混为同一改进|
|SSIM|旧代码口径的5×5均匀窗口；对clamp后的输出计算|结构约束；不等同于正式报告的Gaussian11 SSIM|
|低频|8×8平均池化后的Charbonnier|基础色调、缓变亮度|
|边缘|亮度水平/垂直差分双侧误差；权重`0.1+0.9|∇T|/(|∇T|+0.02)`|同时惩罚边缘过弱/过强/反向；不把输入弱边缘直接排除|
|小波|各层细节差先除以`2^(层号)`，再取Charbonnier均值|平衡尺度幅值，约束被抑制的真实细节|
|范围|`relu(-Y)+relu(Y-1)`|减少训练时越界；训练主输出不直接截断|
|平滑|logG与O的各向异性TV|避免系数字段剧烈变化|
|噪声代理先验|logNoiseScale平方均值|防止代理缩放无限偏离MAD；不等于噪声标定监督|

旧损失在 `legacy_loss.py` 原样保留。训练器对旧损失**逐图调用再平均**，让微批大小不改变可信边缘归一化；这与原函数对整个微批共同归一化可能不同。因此本项目中的旧模型训练是**明确协议下的新重训对照**，不是宣称复现历史每一步。

用 `small_legacy_loss` 与 `no_gate_legacy_loss` 先隔离结构变化，再用 `full` 判断新损失的增益。不要把容量、Haar、门控、损失同时变化所得差值全部归到某一个模块。

---

## 6. 准备数据：这是复现最容易出错的地方

### 6.1 不在代码里猜测你的旧划分

原包提供了样本数和清单哈希，但没有原始图像/清单。仅凭711/89等数量不能重建原划分；也不能把新随机划分结果与旧Excel直接排名。

优先使用数据集官方划分，或者你们之前保存的确切清单。对于视频帧、连续拍摄或同一场景，按场景/序列分组，避免近重复泄漏。使用可靠场景元数据，不以“文件名不同”作为独立样本的证据。

### 6.2 CSV格式

```csv
id,input,target,group
scene01_0001,../raw/scene01_0001.png,../reference/scene01_0001.png,scene01
scene02_0001,../raw/scene02_0001.png,../reference/scene02_0001.png,scene02
```

`id`必须唯一。`input`与`target`必须是对应的同尺寸图像。`group`为场景/视频/序列。无参考清单保留`id,input`即可，target允许为空。

Windows也支持绝对路径；推荐正斜杠或正常CSV引号。CSV不是YAML，不要人为把反斜杠写成多次转义。

### 6.3 从现有官方划分文件生成清单

假设原图和参考图具有相同的相对路径键，后缀可以不同：

```powershell
& $PY -m tools.make_manifest --input-dir D:/UIE/UIEB/raw --target-dir D:/UIE/UIEB/reference --ids D:/UIE/splits/train_ids.txt --groups D:/UIE/splits/groups.csv --output data/manifests/train.csv
& $PY -m tools.make_manifest --input-dir D:/UIE/UIEB/raw --target-dir D:/UIE/UIEB/reference --ids D:/UIE/splits/val_ids.txt --groups D:/UIE/splits/groups.csv --output data/manifests/val.csv
& $PY -m tools.make_manifest --input-dir D:/UIE/UIEB/raw --target-dir D:/UIE/UIEB/reference --ids D:/UIE/splits/test_ids.txt --groups D:/UIE/splits/groups.csv --output data/manifests/test.csv
& $PY -m tools.audit_manifests data/manifests/train.csv data/manifests/val.csv data/manifests/test.csv --output reports/data_audit.json
```

ID列表每行是**不带扩展名的相对键**，例如`scene01/0001`；groups.csv为`id,group`。已有CSV可直接使用，不必先转换。

工具会拒绝按文件排序位置配对、缺失参考、重复键和成对尺寸不一致。若原始文件命名规则不同，请显式制作映射CSV，不要靠截掉任意前后缀猜配对。

### 6.4 没有官方划分时

先生成完整pairs.csv并补齐group，再执行：

```powershell
& $PY -m tools.split_manifest --manifest data/manifests/pairs.csv --output-dir data/manifests/new_split --seed 42
```

这是新划分，默认按组80/10/10分配，因此**图像数量不一定正好80/10/10**。`--allow-image-split`只用于无场景信息的预实验，并在输出协议中记录；不能用这个开关掩盖视频帧泄漏。

图像哈希能发现同文件重复，不能自动发现近重复场景。最终仍要人工检查视频来源和参考图生成来源。

### 6.5 首轮不要混合五个数据集

先在一个确定的有参考划分上完成机制筛选。之后做独立数据集重训与跨域迁移。跨域迁移必须使用同一个源模型检查点，不得为目标域挑选最优源权重后又称为“零样本”。

---

## 7. 先测你自己的显存和吞吐

```powershell
& $PY -m tools.benchmark --config configs/small.yaml --device cuda --amp auto --mode train --height 256 --width 256 --batch 8 --microbatch 4 --warmup 10 --steps 50 --output reports/my_train256_m4.json
& $PY -m tools.benchmark --config configs/small.yaml --device cuda --amp auto --mode infer --height 256 --width 256 --batch 1 --microbatch 1 --warmup 20 --steps 100 --output reports/my_infer256.json
& $PY -m tools.benchmark --config configs/small.yaml --device cuda --amp auto --mode infer --height 720 --width 1280 --batch 1 --microbatch 1 --warmup 10 --steps 50 --output reports/my_infer720p.json
```

训练benchmark包含前向、损失、反向、裁剪、优化器更新；使用驻留设备的合成张量，**不包含磁盘读取、验证、保存**。CPU测速结果不能用于预测你的5070 Laptop速度。

输出同时记录 `peak_allocated_mib` 和 `peak_reserved_mib`。它们是PyTorch视角的显存，不包括全部驱动/WDDM上下文，因此也不等同于nvidia-smi进程读数。

### 7.1 8GB起步配置

|项目|建议起点|超显存时如何改|
|---|---|---|
|训练尺寸|256×256|先不改图像协议，减微批|
|有效batch|8|保持8以便比较|
|microbatch|4|4→2→1，训练器自动按样本数累积|
|AMP|auto，预期支持BF16但由程序实测|数值问题先改off做诊断|
|DataLoader workers|0，适合Windows首次运行|稳定后试2，观察读取开销|
|512训练|另一个实验，microbatch=1或2起测|不要直接把它和256结果混为一张表|

这里没有“保证4GB占用”的承诺。参数+梯度+两份FP32 Adam状态的基础存储约4.69MiB，但训练激活、工作区、缓存、指标网络才可能成为显存主项。

### 7.2 如何得到训练成本

模型计算预算可用：`样本数×轮数/实测训练images_per_second`。完整时间优先用训练日志中的实际train_seconds和val_seconds，再计入数据/保存开销。64轮×3种子×12配置并不是“训练一次”；先跑少量机制筛选。

不要依据8GB显存或95W功耗上限直接推断每轮时间。测速应插电、保持相同功耗/散热模式，报告GPU、输入尺寸、精度和batch。

---

## 8. 正式训练与续训

修改 `configs/small.yaml` 中训练/验证CSV路径，保持测试CSV不被训练程序读取。使用legacy或512微调入口时，也要同步核对其CSV路径；生成消融配置会从当前small.yaml继承路径。

```powershell
& $PY train.py --config configs/small.yaml --device cuda
```

每个epoch会记录loss、验证PSNR、学习率、门控强度、平均q、训练时间及GPU峰值显存。保存：

- `last.pt`：模型、优化器、scaler、epoch、最优记录、RNG与清单/源码哈希；
- `best.pt`：第11轮以后验证PSNR最高的检查点；
- `metadata.json`：实际配置、环境、哈希、训练/验证计数；
- `history.csv`：逐轮记录；`summary.json`：完成状态。

### 8.1 有计划地暂停和继续

```powershell
& $PY train.py --config configs/small.yaml --device cuda --stop-after-epoch 20
& $PY train.py --config configs/small.yaml --device cuda --resume runs/small_seed42/last.pt
```

第一次运行的总配置仍是64轮，学习率不改成20轮曲线。暂停发生在epoch边界；意外中断最多损失当前未保存epoch。恢复要求源码、架构、数据、损失和主要日程一致。更改训练目标或总轮次时，用新目录和`--init`明确开启新实验，不冒充严格续训。

```powershell
& $PY train.py --config configs/small_finetune.yaml --init runs/small_seed42/best.pt --run-dir runs/small_finetune --device cuda
```

`small_finetune.yaml`需要你复制并修改原配置；必须保持架构相同。也可使用已提供的`configs/small512_finetune.yaml`：512裁剪训练、512固定验证、32轮、microbatch=1、lr=1e-4、门控立即启用。命令为`train.py --config configs/small512_finetune.yaml --init runs/small_seed42/best.pt --device cuda`。改变分辨率、数据、学习率后属于微调协议，单独报告；原尺寸测试仍另做。

### 8.2 训练过程判断

先检查配对和指标，不急着加模块。平均q接近1并不自动说明没有作用；须看相对no_gate的结果。若q大范围贴近0.1并出现纹理丢失，检查噪声代理、门控下限和warmup。若gain频繁贴近0.25/4，检查颜色范围、配对和系数饱和，而不是直接扩大上界。

loss下降不等于PSNR上升；复合损失各项权重不同。使用验证集选择，最终测试仅执行锁定方案，不逐次用测试结果改参数。

---

## 9. 有参考与无参考评价

### 9.1 有参考主表：固定256、FP32、浮点输出

```powershell
& $PY evaluate.py --checkpoint runs/small_seed42/best.pt --manifest data/manifests/test.csv --output runs/eval_small_test256 --device cuda --geometry resize --side 256 --diagnostics --save-images
```

输出逐图PSNR、MSE、Gaussian11 SSIM、Box5 SSIM、ΔE00，以及辅助无参考量与诊断字段。PSNR先逐图计算再平均，不把全数据MSE先平均再取对数。ΔE00在clamp后RGB转换Lab上逐像素求均值。

`out_of_range_fraction`按RGB元素统计越界比例；`clipped_fraction`按至少一个通道触界的像素统计。两者分母不同，不能直接相减解释。

Gaussian11 SSIM采用 `sigma=1.5, data_range=1, use_sample_covariance=False, channel_axis=-1`。[R6] 旧表没有提供完整指标脚本，因此**不得默认任何一种新SSIM与旧表精确一致**。

### 9.2 PNG口径另测

加 `--quantize` 先把预测量化为8位再算指标。默认浮点评价时，保存的PNG只是可视化，PNG再读取所得指标可能有微小差异。论文注明使用哪种口径；同一表不能混用。

### 9.3 原分辨率表

```powershell
& $PY evaluate.py --checkpoint runs/small_seed42/best.pt --manifest data/manifests/test.csv --output runs/eval_small_native --device cuda --geometry native --diagnostics --save-images
```

这是原尺寸迁移测试，不等同于已完成原尺寸训练。2/4/8像素尺度的含义会随原始图像分辨率与目标大小变化。应另做多分辨率训练/微调实验，不能仅因代码能接收大图就声称尺度泛化已经解决。

### 9.4 无参考数据

```powershell
& $PY -m tools.make_manifest --input-dir D:/UIE/C60 --output data/manifests/c60.csv
& $PY evaluate.py --checkpoint runs/small_seed42/best.pt --manifest data/manifests/c60.csv --unpaired --geometry native --output runs/eval_c60 --device cuda --save-images --diagnostics
```

默认计算固定口径的 `uciqe_lab_unit_v1`、灰度熵和截断比例。这个UCIQE实现明确记录Lab归一化和百分位对比度，**不假设与旧Excel的UCIQE实现相同**。熵也不是越高越好，噪声同样会增大熵。

安装可选依赖后可增加 `--niqe`，调用PyIQA的NIQE。[R7] 首次运行可能下载其指标参数；小图可能不满足NIQE要求。UIQM、URanker和主观评价没有被伪造或替换；若沿用旧研究的这些指标，需取得原实现并在相同输出图像上重算全部方法。

无参考数据不能用于反复挑检查点后仍宣称独立泛化。建议盲评颜色自然性、可见性和伪纹理，并与下游任务表现一起解释。

### 9.5 单图/文件夹推理

```powershell
& $PY infer.py --checkpoint runs/small_seed42/best.pt --input D:/UIE/input.png --output D:/UIE/output.png --device cuda
& $PY infer.py --checkpoint runs/small_seed42/best.pt --input D:/UIE/raw_folder --output D:/UIE/enhanced_folder --device cuda
```

默认保持尺寸。输出文件夹不得位于输入文件夹内部；已存在文件不会静默覆盖。原旧权重需 `--legacy --resize 256`，不能把旧固定预处理推理直接说成原分辨率结果。

---

## 10. 按研究问题做消融，而不是一次跑完所有组合

完整实验表和否证条件见 `docs/EXPERIMENT_PROTOCOL.md`。已有36个配置，仅是12变体×3种子，不会自动启动训练。

第一轮建议顺序：

|顺序|配置|要回答的问题|
|---|---|---|
|1|legacy_retrained_seed42|新划分上的真实旧模型基线|
|2|no_gate_legacy_loss_seed42|新的容量/表示/颜色机制整体表现如何？这一步不能单独归因Haar|
|3|small_legacy_loss_seed42|同容量、同损失下，可靠性是否带来增益？|
|4|full_seed42|在相同主模型上，新损失是否有额外收益？|

修改small.yaml的数据路径或训练预算之后，先重新生成消融配置，避免继续使用旧路径。

```powershell
& $PY -m tools.make_ablations --config configs/small.yaml --output configs/ablations --seeds 42 43 44
& $PY train.py --config configs/ablations/legacy_retrained_seed42.yaml --device cuda
& $PY train.py --config configs/ablations/no_gate_legacy_loss_seed42.yaml --device cuda
& $PY train.py --config configs/ablations/small_legacy_loss_seed42.yaml --device cuda
& $PY train.py --config configs/ablations/full_seed42.yaml --device cuda
```

随后补`legacy_proposed_loss_seed42`，构成“旧/新网络×旧/新损失”的完整交叉对照。只有这样，才能判断改进是否仅靠新损失在旧网络上同样可以实现。

这四次均为64轮同预算。如先改成32轮筛选，所有配置共同修改，不能只给新模型更多训练。有效后再补42、43、44三个种子，以及no_affine、diag_only、no_gain_condition、fixed_noise、no_edge等机制对照。

这些开关保留同一主干与输出头的分配参数预算，区别在实际运算路径，不代表有效函数容量完全相同。diag_only保留对角项并按3倍重标定，令其最大行绝对值和仍为0.5，避免对角对照仅因幅度预算更小而吃亏。`no_gain_condition`只去掉显式logG输入；共享主干仍可能包含颜色退化信息，因此不能把它解读为完全切断所有颜色相关性。

**没有实现同一80通道主干下、仅替换“Haar↔原池化频带”的独立表示对照。**当前原模型对比同时改变容量/表示。若论文要单独声称Haar优于原分解，需要再补这个严格控制实验；不能拿旧115K和新307K的差值替代它。

---

## 11. 下游目标检测：保证标注与图像几何不变

### 11.1 检测数据要求

准备自己的水下检测数据和类别标注：

```text
detection_raw/
  images/train/..., images/val/..., images/test/...
  labels/train/..., labels/val/..., labels/test/...
  data.yaml
```

不要对增强图做256平方缩放后继续使用未经处理的原标注。导出器默认不缩放，也不执行EXIF旋转，保持存储像素坐标与标签一致。若你的标签是在EXIF转正后标注，必须先统一整个检测数据集及标签坐标。

### 11.2 导出增强数据

```powershell
& $PY -m tools.export_yolo --checkpoint runs/small_seed42/best.pt --root D:/det/raw --data-yaml D:/det/raw/data.yaml --output D:/det/enhanced_small --device cuda
```

只更改图像内容，保持高宽与相对路径，复制对应标签并生成data.yaml。输出均为PNG，扩展名改变但标签stem保持一致。存在同stem不同图片后缀会报错；缺失标注数量写入导出协议，必须确认其确实是负样本，而非丢失标签。

### 11.3 协议F：固定检测器

使用同一个**已在水下训练集训练好的本地检测器检查点**，分别评估原图与增强测试集。不要把通用COCO检查点不认识水下类别的问题误判为增强问题。

```powershell
& $PY -m tools.detection --mode val --model D:/det/checkpoints/best.pt --data D:/det/raw/data.yaml --split test --name fixed_raw --device 0 --batch 2
& $PY -m tools.detection --mode val --model D:/det/checkpoints/best.pt --data D:/det/enhanced_small/data.yaml --split test --name fixed_small --device 0 --batch 2
```

同一个imgsz、置信度/IoU协议、图像集合、权重和精度。报告mAP50、mAP50:95、Recall、按类别结果，并核对小目标表现。接口采用官方Ultralytics训练/验证API。[R8]

### 11.4 协议R：分别训练检测器

同样的预训练初始化、训练epoch、输入尺寸、种子、数据划分和超参数，分别在原图和增强图上训练。增强器权重必须在此之前锁定。

```powershell
& $PY -m tools.detection --mode train --model D:/det/init/yolo_n_pretrained.pt --data D:/det/raw/data.yaml --name retrain_raw_s42 --seed 42 --epochs 100 --batch 2 --device 0
& $PY -m tools.detection --mode train --model D:/det/init/yolo_n_pretrained.pt --data D:/det/enhanced_small/data.yaml --name retrain_small_s42 --seed 42 --epochs 100 --batch 2 --device 0
```

然后取各自验证集选择的检测权重，在相应测试集上运行`--mode val --split test`。这不是增强器与检测器联合训练。检测器可能比增强器更占显存，单独测速；8GB上先用轻量检测器和batch=2，必要时降低batch。

---

## 12. 关键点/匹配：不能只统计数量

本包实现的是**局部特征点**的几何重复性和匹配实验，不是带语义的人体/物体关键点检测。

```powershell
& $PY -m tools.keypoints --manifest data/manifests/c60.csv --checkpoint runs/small_seed42/best.pt --detector orb --output runs/keypoints_orb --device cuda --trials 3 --max-side 640
& $PY -m tools.keypoints --manifest data/manifests/c60.csv --checkpoint runs/small_seed42/best.pt --detector sift --output runs/keypoints_sift --device cuda --trials 3 --max-side 640
```

脚本固定随机种子，为每张图构造已知单应变换；同一变换同时用于raw与enhanced比较。重要的是比较 `E(I)` 和 `E(warp(I))`，不是把已经增强的一张图直接warp后比较，否则会绕过增强器的变换一致性问题。

记录：关键点数量、可见区域内一对一空间重复率、比率检验后匹配数、已知几何下正确匹配数/精度、RANSAC内点、估计单应矩阵的角点误差。使用3像素阈值、0.75描述子比率检验，并排除边界/无效区域。[R9]

合成单应变换仅是诊断。真实3D视角、非平面结构、运动模糊和真实水下视频需要独立数据与标定，不能由这个实验代替。Haar临界采样和相位重排都可能有平移敏感性；若出现重复率下降，先查位移响应，再考虑非降采样小波或训练期平移一致性，而不是增加锐化。[R2]

---

## 13. 验证“可靠性”的证据应该是什么

### 13.1 外加数字噪声压力实验

```powershell
& $PY -m tools.noise_stress --manifest data/manifests/test.csv --output data/stress_test --sigmas 0 0.01 0.02 0.04 --seed 42
& $PY evaluate.py --checkpoint runs/small_seed42/best.pt --manifest data/stress_test/sigma_0.0200.csv --output runs/stress_full_002 --geometry resize --side 256 --device cuda --diagnostics
```

对full和no_gate分别测试所有噪声档，观察恢复指标、q和边缘损失趋势。该脚本向原始退化RGB图叠加数字高斯噪声，sigma定义在clipping/PNG量化之前，**不是原始传感器泊松噪声模型，也不代表真实水体退化模拟**。它能检验对附加扰动的响应，不能标定真实噪声方差。

更严谨时，用独立验证集选择阈值，最终测试压力数据只在配置锁定后使用。

### 13.2 配对图像区间

```powershell
& $PY -m tools.compare_results --baseline runs/eval_no_gate/per_image.csv --candidate runs/eval_full/per_image.csv --metric psnr_db --output reports/full_vs_no_gate_psnr.json
```

逐图ID必须完全一致。输出候选减基线的均值与图像级bootstrap区间。ΔE00差值小于0才是更好。图像级区间不替代训练种子方差；同视频帧也不应被当作完全独立样本。正式报告另列3个训练种子的均值、标准差和逐种子结果。

### 13.3 必须允许否证

若full只提高无参考分数，却降低颜色自然性、PSNR和任务精度，不称为整体改善。若no_gain_condition与full无稳定差异，暂不把颜色条件耦合写成关键贡献。若门控主要抹掉弱边缘，优先修正可靠性估计/目标，而不是把它包装成“物理去噪”。

---

## 14. 常见问题排查

|现象|优先检查|行动|
|---|---|---|
|CUDA不可用|当前Python是否为`.venv`、torch是否为CUDA轮子|重新运行check_environment；不要从nvidia-smi单独推断|
|显存不足|是否同时加载NIQE/YOLO，是否误把全数据放GPU|先microbatch 4→2→1；保留有效batch=8；下游独立进程执行|
|Windows DataLoader卡住|多进程/路径/文件读取|workers=0；先完成toy与数据审计|
|loss NaN|输入是否异常、FP16是否溢出|AMP off复现，检查图像/配对；本代码遇非有限数直接报错|
|训练早期没有best.pt|默认从第11轮才选权重|正常；短测试配置要明确改selection_start_epoch|
|旧权重不能加载Small|架构已改变|旧权重用legacy模式；Small从头训练|
|SSIM与Excel不同|窗口、颜色空间、边界、缩放、量化|用相同脚本重算双方，不直接拼接旧表|
|输出过平滑|噪声代理偏大、q太低、弱纹理受损|看诊断字段与局部裁剪，比较no_gate/fixed_noise；仅在验证集调参|
|颜色过强或过曝|gain上界饱和、偏置偏大、参考错配|看gain统计和out_of_range_fraction；检查输入域，不先扩大补偿范围|
|512测试反而下降|频带尺度、训练分辨率与原图不一致|建立单独多分辨率训练/微调协议，保持对照同预算|
|检测变差|标注尺寸/EXIF、颜色域偏移、目标细节被抑制|先固定检测器协议F，再做重训协议R，禁止只报告有利协议|
|关键点更多但匹配更差|伪纹理、Haar移位敏感、过锐化|以正确匹配/重复性为主，数量仅作辅助|

---

## 15. 本次验证的准确表述

可以写：**代码在CPU环境完成29项测试（含2项OpenCV可选测试），通过合成数据训练—保存—加载—评价闭环，epoch边界续训与连续训练参数差异为0。模型参数为307,149；256×256时卷积部分约0.7491 GMAC。**

不能写：已经在5070 Laptop测试；显存一定低于4GB；训练一定只需几分钟；达到某个真实数据集PSNR；提高了真实检测mAP；Haar或物理代理的创新性已经被完整证明。

0.7491 GMAC只统计卷积，按照乘加算2次对应约1.4982 GFLOPs的**卷积部分**，不包括Haar、插值、归一化、激活、统计、逐像素矩阵、IWT和损失。真正部署指标以你设备上完整前向的实测时延/显存为准。

下一步先完成：**环境检查 → toy → 数据审计 → 256显存测速 → 旧模型重训 → 四个主消融 → 锁定配置 → 三种子与下游测试。**

---

## 参考与来源

[R1] Akkaynak & Treibitz, *A Revised Underwater Image Formation Model*, CVPR 2018。水下直接衰减与后向散射的区分；本项目仅借鉴建模启发，不声称实现标定反演。
https://openaccess.thecvf.com/content_cvpr_2018/html/Akkaynak_A_Revised_Underwater_CVPR_2018_paper.html

[R2] PyWavelets官方DWT/IWT与SWT文档。小波方向约定、逆变换、临界采样与平移不变性/冗余权衡。
https://pywavelets.readthedocs.io/en/stable/ref/2d-dwt-and-idwt.html
https://pywavelets.readthedocs.io/en/stable/ref/swt-stationary-wavelet-transform.html

[R3] Zhao et al., *Wavelet-based Fourier Information Interaction with Frequency Diffusion Adjustment for Underwater Image Restoration*, CVPR 2024。用于提醒已有水下小波研究，并非本项目采用扩散模型。
https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_Wavelet-based_Fourier_Information_Interaction_with_Frequency_Diffusion_Adjustment_for_Underwater_CVPR_2024_paper.html

[R4] PyTorch官方历史安装组合，本手册固定使用2.10.0/CUDA13.0，不将其称为最新版本。
https://pytorch.org/get-started/previous-versions/

[R5] PyTorch官方AMP与梯度累积示例。
https://docs.pytorch.org/docs/stable/notes/amp_examples.html

[R6] scikit-image官方SSIM接口与推荐参数。
https://scikit-image.org/docs/stable/api/skimage.metrics.html

[R7] PyIQA作者仓库；可选NIQE调用。
https://github.com/chaofengc/IQA-PyTorch

[R8] Ultralytics官方训练与验证API。适配器需要在本机安装版本上验证。
https://docs.ultralytics.com/modes/train/
https://docs.ultralytics.com/modes/val/

[R9] OpenCV官方特征匹配/单应几何示例。本项目使用ORB/SIFT，不使用需要额外组件的SURF。
https://docs.opencv.org/4.13.0/d7/dff/tutorial_feature_homography.html

附件来源：用户上传的`Multiband-UIE-portable.zip`，重新读取`model.py`、`loss.py`、`README.md`、`manifest.json`和实验记录。精确哈希见`upstream/SOURCE_PROVENANCE.json`。旧Excel不作为这版新模型的实测成绩。
