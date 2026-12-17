# OHR v2.1.0-rc.1 · 抗噪微调候选

沿用 [v2.0.1](../v2.0.1/README.md) 网络。两组从同一父权重微调 16 轮，共用验证规则，均选第 8 轮 EMA。[配方](../../docs/OHR-v2.1-Plan.md) · [完整报告](../../reports/v21_20261217/REPORT.md) · [SHA-256](../../reports/v21_20261217/test_checkpoints.json) · [数据重叠](../../reports/ohr_nr_overlap.json)

合成噪声下有收益，常规 SSIM 下降，退化率区间跨零。保留 v2.0 作为常规基线。候选权重位于服务器 `/home/user/ohr_v21_20261217/refined/epoch8.pt`，本地副本为 `runs_v2/v21_20261217/best_ema.pt`。数据和权重另存，未包含在 Git 中。旧权重不应用于无参考 EUVP 独立排名。

在仓库根目录复算归档记录。

```bash
python -m tools.compare_v21 reports/v21_20261217 reports/v2_joint_20261217
```

重新微调需要父实验目录下的 data 与 joint/best_ema.pt。确认设备可用后，将 OUT 设为新的空实验目录。

```bash
python -m tools.v2_validation_probe "$PARENT" "$OUT/probe"
python -m ohr_v2.refine "$PARENT" "$OUT" refined
python -m ohr_v2.refine "$PARENT" "$OUT" control
python -m tools.evaluate_v21 "$PARENT" "$OUT"
```
