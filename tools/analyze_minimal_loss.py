"""Report paired differences from completed OHR-Small validation runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.compare_results import read

ROOT = Path("runs/loss_minimal")
OUT = Path("reports/loss_minimal")
METRICS = ("psnr_db", "ssim_gaussian11", "deltae00")
CONTRASTS = (("R0_original", "R1_pixel"), ("R1_pixel", "R2_fixed_two"),
             ("R2_fixed_two", "R3_adaptive_two"), ("R0_original", "R3_adaptive_two"))


def paired(dataset, rng):
    paths = {arm: ROOT / dataset / arm / "validation" / "per_image.csv"
             for contrast in CONTRASTS for arm in contrast}
    records = {arm: read(path) for arm, path in paths.items()}
    expected = set(records["R0_original"])
    if any(set(data) != expected for data in records.values()):
        raise ValueError(f"Validation IDs differ in {dataset}")
    ids = sorted(expected)
    choice = rng.integers(0, len(ids), size=(10000, len(ids)))
    outcomes = {}
    for baseline, candidate in CONTRASTS:
        scores = {}
        for metric in METRICS:
            delta = np.array([float(records[candidate][key][metric]) -
                              float(records[baseline][key][metric]) for key in ids])
            lo, hi = np.quantile(delta[choice].mean(axis=1), (0.025, 0.975))
            scores[metric] = dict(mean=float(delta.mean()), interval=[float(lo), float(hi)],
                                  higher=int((delta > 0).sum()), lower=int((delta < 0).sum()))
        outcomes[f"{candidate[:2]} - {baseline[:2]}"] = scores
    return dict(count=len(ids), metrics=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", default=["UIEB", "EUVP-d"])
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    data = {dataset: paired(dataset, rng) for dataset in args.datasets}
    path = OUT / "paired_contrasts.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# 验证集逐图配对对照", "",
             "表中是候选减对照的均值与 95% 区间。两组在同一验证集上按 PSNR 选权重，再用相同图像配对。"
             "区间来自 10,000 次图像级 bootstrap，反映所选权重在这批验证图像上的差值波动。"
             "独立测试、同场景相关性和种子之间的误差尚未纳入。", "",
             "| 数据集 | 图像数 | 比较 | PSNR（dB） | Gaussian11 SSIM | ΔE00 |",
             "|---|---:|---|---:|---:|---:|"]
    for dataset, outcome in data.items():
        for contrast, values in outcome["metrics"].items():
            cells = [f"{m['mean']:+.5f} [{m['interval'][0]:+.5f}, {m['interval'][1]:+.5f}]"
                     for m in values.values()]
            lines.append(f"| {dataset} | {outcome['count']} | {contrast} | " + " | ".join(cells) + " |")
    (OUT / "PAIRED_CONTRASTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

