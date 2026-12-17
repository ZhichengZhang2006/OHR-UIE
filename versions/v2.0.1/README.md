# OHR v2.0.1 · v2.0 五域联合训练归档

本补丁归档基于 21da586 的五域实验，保留 [v2.0.0 网络](../v2.0.0/README.md)。训练采用清洗缓存和逐轮采样核对。[结果与限制](../../reports/v2_joint_20261217/REPORT.md)包含历史 THOP 计数差异。评测入口现在按 PyTorch 参数计数并使用受限权重加载。

| 证据 | 内容 |
|---|---|
| [训练参数](../../reports/v2_joint_20261217/joint/metadata.json) | AdamW、种子 42、160 轮 |
| [权重摘要](../../reports/v2_joint_20261217/joint/summary.json) | best_ema.pt，第 159 轮，原始训练文件 SHA-256 |
| [样本核验](../../reports/v2_joint_20261217/data/verification.json) | 11,073 对训练、1,549 对验证、1,411 对测试 |
| [逐图记录](../../reports/v2_joint_20261217/test.csv) | 五域等权 26.516 dB，42 张低于输入，35 张来自 EUVP-d |

原始权重按摘要保存在实验服务器的 `/home/user/ohr_v2_joint_20261217/joint/best_ema.pt` 和本地 `runs_v2/server_20261217/best_ema.pt`。数据与优化器状态不随 Git 发布。使用已有记录在仓库根目录复算统计。

```bash
python -m tools.compare_v2_joint reports/v2_joint_20261217
```

重新训练需要按 [五域协议](../../docs/Five-Domain.md) 准备归档缓存，再用 [准备脚本](../../tools/prepare_v2_joint.py) 核对数据和索引。[原始启动脚本](../../reports/v2_joint_20261217/launch.sh) 记录了历史路径和设备，须换用新实验目录并先核查设备占用。历史无参考评价只有 U45 与 CH60，这套权重接触过与无参考 EUVP 重合的训练图，不能据此主张三库独立排名。
