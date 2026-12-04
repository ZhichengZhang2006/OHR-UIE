# 五库逐库留一与增强强度校准

每次留出一个完整数据集。训练和权重选择仅使用另外四库。沿用 v1.4 缓存和冻结划分，并排除与留出库任一划分存在相同解码 RGB 输入或参考图的源样本。近重复及同场景图像未作识别。

每折使用 OHR-Small、R3 损失和种子 42。从头训练 64 轮，每轮每源库抽 256 对，按四源验证 PSNR 等权平均选取权重。将同一权重用于三个干预条件，全强度、固定强度、逐图可变强度。原图作为第四个对照。三个条件的骨干预算完全相同。

设原图为 x、骨干输出为 y，输出 x + α(y − x)，α 限于 [0, 1]。输入三通道的均值、标准差，以及预测残差三通道的均值、均方根共 12 项特征，预测每幅图的 α。仅使用四源验证图像拟合，按域等权，最小化相对于原图误差的加权平方误差。固定强度在相同数据上按相同误差目标拟合。部署需要 best.pt 与对应 gate.json，推理调用 ohr.residual_gate.apply，无须目标域标签或参考图。

主要比较逐图强度相对全强度的五域等权 PSNR、最弱域相对原图增益和逐图退化率，并比较固定强度以识别自适应的独立作用。次要指标为 SSIM、CIEDE2000。结果同时报告逐域，不跨折挑选模块。本轮每种方法一个种子。

在仓库根目录执行：

~~~sh
python -m tools.lodo --cache /home/user/ohr_five_domain_v14/run01 --output /home/user/ohr_lodo_v15/run01
python -m tools.lodo_report /home/user/ohr_lodo_v15/run01
~~~

按本轮 256 像素协议推理时，用对应折的权重和强度参数。省略 --gate 可复现全强度输出。

~~~sh
python infer.py --checkpoint run01/UIEB/best.pt --gate run01/UIEB/gate.json --input example.jpg --output enhanced.png --resize 256
~~~
