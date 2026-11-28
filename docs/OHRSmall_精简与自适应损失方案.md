# OHR-Small：从八项固定加权到双目标自适应

## 0. 结论与状态

下一轮不再默认使用八项损失，也不把八项一起交给自动权重模块。建议先仅保留原实现的像素保真（Charbonnier）和结构相似性（Box5 SSIM），采用逐图的输出梯度范数平衡，并设置像素单目标对照。

**这是新的训练候选，不是已验证的性能升级。**本次没有真实水下训练集、当前训练权重或CUDA设备。新损失的14项检查通过；连同原项目测试共43项通过。合成数据的四种配方训练、保存及恢复已执行，连续训练与epoch边界续训的最终参数最大绝对差为0。上述软件检查不证明PSNR、颜色或下游任务提升。

模型结构、307,149个推理参数、Haar变换、推理代码均不改变。新模块没有可训练的损失权重，也没有EMA或其他跨步权重状态。

## 1. 为什么先删约束，而不是先自动加权

原代码 `ohr/losses.py` 的默认目标为：

```
1.0 * pixel + 0.2 * ssim + 0.3 * low + 0.15 * edge
+ 0.05 * wavelet + 0.02 * gamut + 0.001 * smooth
+ 0.001 * noise_prior
```

实际报告说明使用原配方复合损失，但没有提供逐项消融或权重敏感性证据。因此现有记录不能证明八项都必要，也不能证明这些权重最优。

报告中，EUVP-d训练损失由0.08139下降到0.07419，而最佳验证PSNR仍是22.6496 dB、出现在第52轮。这说明继续降低该训练目标没有对应验证提升；它**不能单独证明**多损失是问题原因。

| 原项 | 首轮处理 | 理由与边界 |
|---|---|---|
| pixel | 保留 | 提供与参考图的直接颜色、亮度及像素保真监督。保持原Charbonnier定义，避免同时更换基本目标。 |
| ssim | 保留为唯一辅助候选 | 测试局部结构监督是否在像素目标之外增加价值；仍须与仅pixel比较。 |
| low | 先删除 | 是同一参考的低通投影监督；会改变误差偏好，不是必不可少的新标签。 |
| edge | 先删除 | 是同一参考的梯度监督；不能仅因关注关键点就认定必须加入。 |
| wavelet | 先删除 | Haar模块可以通过最终RGB监督训练，不需要与模块一一对应的专属损失。 |
| gamut | 先删除 | 像素项在未截断输出上计算，越界仍有回拉梯度；这不是对输出范围的硬保证，继续记录越界率。 |
| smooth | 先删除 | 验证已有低分辨率场和有界参数化是否已足够；不声称有界等于平滑。 |
| noise_prior | 先删除 | 噪声量是代理而非标定真值，不默认强迫缩放回到1；继续观察门控分布及边界饱和。 |

“监督重叠”不等于数学上完全等价。特别是当前小波损失采用不同尺度缩放与鲁棒误差，不能用完整正交L2的Parseval等式声称它与像素损失完全相同。

允许的最终结果包括：只有像素项最好。不能为了形式完整而强保留SSIM或任何其他项。

## 2. 保留的两个原始目标

对第b幅图像，设原始网络输出为Y，参考为T，像素元素数为D=3HW。

\[
\ell_{p,b}=\frac1D\sum_i\left(\sqrt{(Y_i-T_i)^2+10^{-6}}-10^{-3}\right).
\]

\[
\ell_{s,b}=1-\operatorname{SSIM}_{\mathrm{Box5}}(\operatorname{clamp}(Y,0,1),T).
\]

像素项使用**未截断**Y；SSIM沿用旧代码的Box5定义，不在本轮同时切换到Gaussian11。正式指标仍使用报告中的Gaussian11 SSIM；训练与评价窗口应分别记录。

此次不同时引入MSE、log-MSE、Lab色差、感知损失、GAN或任务网络。Charbonnier并非严格对应平均PSNR；若后续需要更直接对齐PSNR，必须另开单因素实验，而不是让这次精简与权重比较失去可解释性。

## 3. 自适应机制：逐图输出梯度平衡

定义当前输出图像上的梯度：

\[
g_{p,b}=\nabla_{Y_b}\ell_{p,b},\qquad
 g_{s,b}=\nabla_{Y_b}\ell_{s,b}.
\]

当结构梯度范数大于数值阈值时：

\[
\lambda_b=\operatorname{stopgrad}\left(
\frac{\|g_{p,b}\|_2}{\|g_{s,b}\|_2}
\right),\qquad
\mathcal L=\frac1B\sum_b(\ell_{p,b}+\lambda_b\ell_{s,b}).
\]

若结构梯度范数小于或等于`grad_floor=1e-12`，该图使用λ=0，回退到像素项。阈值只作为FP32的除零/近零保护，不用于表示任务重要性。它仍是需要公开的数值设置，不能声称完全没有超参数。

### 3.1 为什么比固定0.2更容易论证

在非退化情形：

\[
\|\lambda_b g_{s,b}\|_2=\|g_{p,b}\|_2.
\]

所以权重有明确的计算原则：在输出空间中，让两种监督提供相同范数的梯度，而不是根据loss的数值大小猜权重。

结构项乘以任意正数c时，权重相应除以c，其对网络产生的合成梯度不变（数值阈值不触发时）。这解决的是结构损失的单位/比例敏感性，不是证明所有形式的loss都等价。

合成的输出梯度范数满足：

\[
\|g_p+\lambda g_s\|_2\le 2\|g_p\|_2.
\]

所以较大的λ不必然意味着结构梯度失控：必须同时看λ乘结构梯度的范数，而不能只看λ。

### 3.2 为什么必须detach

训练时把λ视为当前步的常数；否则自动微分会继续优化权重生成过程，并引入与上述梯度平衡解释不同的项。代码使用`create_graph=False`和detached权重，不计算高阶梯度。

这是一种动态更新规则；不同迭代的数值总loss不必是同一个固定标量函数的取值。不要依据“加权总loss下降百分比”判断收敛。

### 3.3 与已发表方法的区别

这是受梯度平衡思路启发的轻量实现，不是完整GradNorm：没有GradNorm中的训练速率目标、任务权重优化器或其非对称参数。也不是PCGrad，不投影冲突梯度。

GradNorm参考：Chen et al., ICML 2018，https://proceedings.mlr.press/v80/chen18a.html

### 3.4 必须保留的局限

- “等梯度范数”是公开、可检验的设计原则，并不自动给出最优PSNR/SSIM权衡。
- 平衡发生在输出Y上，不是所有模型参数上。网络Jacobian、梯度累积和AdamW预条件会改变实际更新；不能把输出层性质夸大为参数空间共同下降或泛化保证。
- 梯度方向相反时，两项仍可能相互抵消。记录余弦相似度和负余弦比例，不能把范数接近当成没有冲突。
- 逐图权重会随内容变化，也可能抖动。首轮不增加EMA；只有日志证明需要平滑时，才新增并报告平滑参数。
- 参考图本身的偏差不会因为自适应权重消失，SSIM改善也不保证检测或关键点改善。

PCGrad的冲突梯度背景：Yu et al., NeurIPS 2020，https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html

## 4. 为什么不直接让两个权重自由学习

对于正损失，直接最小化`λp Lp + λs Ls`而不约束λ，可能通过把权重降至0减小目标，而不改善图像。把权重经softmax归一化，也可能使训练偏向更容易减小的一项。

不确定性加权的经典形式为：

\[
\sum_k(e^{-s_k}L_k+s_k),
\]

具体系数随概率模型而变。正则尺度项使它不等同于随意学习正权重；但没有为SSIM建立适当概率模型时，不能将s解释为真实水下噪声或可信度。

它可以成为后续对照，而不是首轮必须再加入的机制。

参考：Kendall et al., CVPR 2018，https://openaccess.thecvf.com/content_cvpr_2018/html/Kendall_Multi-Task_Learning_Using_CVPR_2018_paper.html

## 5. 计算、梯度累积与恢复

额外梯度调用只从loss回到输出图像，不对整套增强网络分别执行两次完整反传；最后合成目标才执行正常的网络反传。没有新增推理网络、参数或推理算子。训练开销不为零，新增loss端反传与统计需要在5070 Laptop实测，不能承诺训练一定更快或显存更少。

`torch.autograd.grad`参考：https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html

权重逐图计算，没有batch统计或跨步EMA。对相同逐图输出与梯度，microbatch分组不会改变权重公式。训练器仍按`当前微批样本数 / 当前有效批样本数`累积；这项性质已用包含不完整末微批的合成测试验证。真实混合精度内核仍可能有舍入差异。

不引入权重状态，也就没有额外的权重优化器需要保存；但网络优化器、随机数和学习率日程仍要按原协议保存。改变损失应创建新实验并用`--init`载入父权重，不是对旧loss运行使用`--resume`。

## 6. 实验只保留四组

| 编号 | 损失 | 目的 |
|---|---|---|
| R0 | 本地原配方 | 同步数续训对照，不能仅引用历史最佳值。 |
| R1 | 原Charbonnier像素项 | 判断结构辅助项是否真的必要。 |
| R2 | 原Charbonnier + 0.2×原Box5 SSIM | 删除六项后，保留旧结构权重作控制。0.2仅来自原实现，不宣称最优。 |
| R3 | 原Charbonnier + 输出梯度自适应SSIM | 与R2只比较权重规则，作为主候选。 |

先在UIEB与EUVP-d做16轮筛选，四组从同一父权重开始，数据、种子、样本顺序、学习率、总步数、架构完全相同。门控开启且固定强度为1，不同时改门控公式。配置生成器默认采用4e-5→1e-5的16轮日程；这是起始预算，不是性能最优结论。

第一轮优胜后才补另一个种子与其它数据集；正式论文的关键对照从头按同预算训练。四组均从完整模型微调只是筛选，不能替代从头的独立贡献证明。

验证集固定使用原PSNR选择规则，并记录SSIM、ΔE00和对应权重。不要把不同权重的最佳指标拼成一行。测试集不用于选择loss。没有消融证据时，不把删除六项或加入自适应宣称为已证实提升。

若R1不劣于R3且结构/下游结果不差，可以最终只用像素损失。若R2好于R3，说明当前自适应原则不适合，不应强留。若精简后发生明确失效，再恢复一项最相关约束，而不是一次恢复全部六项。

## 7. 日志与停止标准

补丁生成的`train_minimal.py`保留原history.csv，额外写`loss_diagnostics.jsonl`，逐epoch记录：

- 未加权pixel、SSIM与实际weighted_ssim；
- λ的均值、整轮最小/最大值；
- 两项输出梯度范数、加权范数比、余弦与负余弦比例；
- 结构梯度近零回退比例；
- 输出越界率。

均值按样本数聚合；min/max为整轮极值。余弦和范数比在无定义样本上记为0，并记录`grad_cosine_valid_fraction`，不要把这些0当成真正无冲突。

另使用模型已有诊断接口观察q分布、颜色增益、噪声缩放与饱和情况。自动加权只调整监督强弱，不能修正不合适的门控或真实物理量不可识别问题。

是否继续训练由验证曲线与未加权分项联合判断，不再用动态加权总loss的固定下降比例当作唯一平台标准。不同配方总loss数值也不可横向比较。

## 8. 补丁安装：不覆盖你的原代码

补丁包含：

```
OHRSmall_minimal_loss_patch/
  prepare_project.py
  ohr/minimal_loss.py
  tests/test_minimal_loss.py
  tools/make_minimal_loss_configs.py
  README_中文.md
  validation.json
  unit_tests.txt
  all_tests.txt
```

先将补丁解压到独立目录。假设原项目在`D:\UIE\OHRSmall`，补丁在`D:\UIE\OHRSmall_minimal_loss_patch`，在原项目根目录运行：

```powershell
$PY = ".\.venv\Scripts\python.exe"

& $PY "D:\UIE\OHRSmall_minimal_loss_patch\prepare_project.py" `
  --project "D:\UIE\OHRSmall" --check-only

& $PY "D:\UIE\OHRSmall_minimal_loss_patch\prepare_project.py" `
  --project "D:\UIE\OHRSmall"

& $PY -m unittest discover -s tests -p test_minimal_loss.py -v
```

脚本从你的**本地train.py和runtime.py**生成`train_minimal.py`及`ohr/runtime_minimal.py`，增加损失分项日志和新配置字段支持。它不改原train.py、runtime.py、losses.py、模型、数据代码、权重或清单。会检查代码锚点；本地修改过大时拒绝执行，而不是静默覆盖。目标文件若已存在且不同，同样拒绝覆盖。

这会保留你本地`ohr/data.py`等模块中的数据适配，例如已有UFO配对处理；本补丁不代替数据协议审计。

### 8.1 生成配置

把下面的base-config改为你实际已经跑通的UIEB配置；不要用不存在的示例清单替代实际数据配置：

```powershell
& $PY -m tools.make_minimal_loss_configs `
  --base-config "configs\YOUR_ACTUAL_UIEB_CONFIG.yaml" `
  --output "configs\loss_minimal\UIEB" `
  --run-root "runs\loss_minimal\UIEB"
```

输出四份YAML。R0保留base-config中的实际loss配方，其余三组替换loss；model/data、seed、batch等保持一致。四组均固定门控强度1并使用同一个新微调日程。

### 8.2 运行

`$PARENT`指向你已选定的同一父检查点；不是四组各挑不同父权重。UIEB可使用报告第76轮权重，EUVP-d可使用第52轮权重，务必读取实际selection文件定位，不按文件名臆测。

```powershell
$PARENT = "D:\UIE\YOUR_ACTUAL_UIEB_BEST.pt"

foreach ($RUN in @("R0_original", "R1_pixel", "R2_fixed_two", "R3_adaptive_two")) {
  & $PY train_minimal.py `
    --config "configs\loss_minimal\UIEB\$RUN.yaml" `
    --init $PARENT --device cuda --amp bf16
  if ($LASTEXITCODE -ne 0) { throw "Training failed: $RUN" }
}
```

这里的路径是明确标注的本地占位符；当前附件不包含你的真实checkpoint与数据路径，不能自动代填。

### 8.3 单独使用新loss

```yaml
loss:
  name: minimal
  mode: adaptive
  grad_floor: 1.0e-12
```

运行入口是`train_minimal.py`，不是原始`train.py`。原运行入口的配置白名单不接受新字段。正式评价仍使用原`evaluate.py`和同一指标协议，因为模型结构与checkpoint模型字段没有改变。

原`tools/benchmark.py`的配置检查器同样不接受新loss字段。推理侧可使用结构相同的原配置；新训练开销看`train_minimal.py`记录的吞吐量与峰值显存。不要用旧训练损失的benchmark结果冒充新损失的成本。

### 8.4 暂停与续训

新损失运行本身可用`--stop-after-epoch`与`--resume`。恢复时保持代码、配置与总日程不变；本补丁没有额外权重状态，但原训练状态仍完整保存。

不要将旧八项训练的last.pt直接作为新损失的resume输入。用`--init`创建新run，并给四个组相同的优化器重置。

## 9. 本次实际验证

环境：PyTorch 2.10.0+cpu；无CUDA设备。

- 新增14项单元测试通过；包括固定二项与原定义一致、旧八项代理保持不变、输出梯度平衡、正缩放结构项后的更新不变、stop-gradient公式核对、梯度范数上界、越界像素回退、精确拟合稳定、微批累积等价、真实OHRSmall的FP32与CPU BF16前反向及输入错误检查。
- 连同原项目测试，共43项通过。
- 在4张训练/2张验证的合成随机图像上，四类配方训练入口均运行成功。
- 自适应目标连续2轮，与训练1轮后按原配置恢复第2轮，最终参数最大绝对差为0。
- `loss_diagnostics.jsonl`成功输出梯度比值、权重与分项。

没有测试RTX 5070 Laptop上的时延、显存、CUDA数值差异或真实水下图像质量。`validation.json`中的任何合成数值均不能作为模型增强指标。

## 10. 来源与研究定位

内部依据：用户提供的`OHRSmall_完整源码.md`中`ohr/losses.py`、`ohr/model.py`和`train.py`；`OHRSmall_实验报告_2026-11-25.md`第1、2、4节；原完整项目压缩包。

外部依据只支持自适应权重与梯度操作的背景，不证明本候选在OHR-Small上更优：

1. Chen et al. GradNorm. ICML 2018. https://proceedings.mlr.press/v80/chen18a.html
2. Kendall et al. Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics. CVPR 2018. https://openaccess.thecvf.com/content_cvpr_2018/html/Kendall_Multi-Task_Learning_Using_CVPR_2018_paper.html
3. Yu et al. Gradient Surgery for Multi-Task Learning. NeurIPS 2020. https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html
4. PyTorch官方`torch.autograd.grad`文档. https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html

这套规则的定位是透明、低成本的训练选择，不应包装成新的水下物理损失或尚未证明的原创理论。论文的方法贡献应继续由模型机制、同协议性能、效率和下游收益支撑。
