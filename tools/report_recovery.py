"""Collect OHR recovery stage results and paired uncertainty in a reproducible report."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ohr.runtime import write_json
from tools.recovery_diagnose import BANDS, protocol

METRICS = ('psnr_db', 'ssim_gaussian11', 'deltae00', 'LL3', 'detail_sse')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_images(path):
    with path.open(encoding='utf-8', newline='') as file:
        rows = {row['id']: row for row in csv.DictReader(file)}
    return {identifier: [*[float(row[m]) for m in METRICS[:-1]],
                         sum(float(row[b]) for b in BANDS[1:])]
            for identifier, row in rows.items()}


def bootstrap(candidate, reference):
    test, control = read_images(candidate), read_images(reference)
    if set(test) != set(control):
        raise ValueError('Paired comparisons require the same IDs')
    ids = sorted(test)
    diff = np.asarray([test[k] for k in ids]) - np.asarray([control[k] for k in ids])
    rng = np.random.default_rng(20261204)
    means = np.concatenate([diff[rng.integers(len(ids), size=(100, len(ids)))].mean(1)
                            for _ in range(100)])
    ci = np.quantile(means, [.025, .975], axis=0)
    return {name: {'mean_delta': float(diff[:, i].mean()), 'ci95': ci[:, i].tolist(),
                   'p10': float(np.quantile(diff[:, i], .10)), 'p90': float(np.quantile(diff[:, i], .90))}
            for i, name in enumerate(METRICS)}


def run_report(home, output):
    result = {'paired_enhancement_split': 'validation', 'confidence_interval_unit': 'paired validation image',
              'bootstrap_draws': 10000, 'selection_uncertainty_included': False}
    phase_a = load_json(home / 'results/phase_a/decision.json')
    result['phase_a'] = phase_a
    report = ['# OHR-Small 恢复表达实验', '',
              '有参考增强表采用 FP32 验证集评估。各训练组的三项指标来自同一个按 PSNR 入选的检查点。', '',
              '## 实验协议', '',
              'UIEB 训练 / 验证 711 / 89 张，EUVP-d 为 4415 / 550 张。采用固定清单、256×256 双线性缩放、'
              '种子 42、BF16 训练、AdamW、有效批次 8、微批次 4、梯度裁剪 5.0。24 轮筛选从同一父权重微调，'
              '统一使用 R3，自第 4 轮起选权重。从头对照统一 64 轮，学习率由 1e-3 余弦衰减至 4e-5，'
              '预热 3 轮，自第 11 轮起选权重。详细设置见实验协议与各组配置。', '',
              '训练在 school-gpu2 的 GPU 0 上进行，使用支持 CUDA BF16 的 HVI 环境。', '',
              '## 父权重复现和门控反事实', '',
              '| 数据集 | α | PSNR dB | SSIM-G11 | ΔE00 | LL3 SSE 占比 |',
              '|---|---:|---:|---:|---:|---:|']
    for dataset, runs in phase_a['results'].items():
        for name, row in runs.items():
            metrics = row['mean']
            report.append(f'| {dataset} | {row["alpha"]} ({name}) | {metrics["psnr_db"]:.4f} | '
                          f'{metrics["ssim_gaussian11"]:.5f} | {metrics["deltae00"]:.4f} | '
                          f'{row["ll_fraction"]:.2%} |')
    report += ['', ('进入低频校正分支。' if phase_a['decision']['route'] == 'low'
                else '进入高频恢复分支。'),
               '同权重 α 反事实只衡量门控强度的敏感性。', '']
    for phase, heading in (('screen', '24 轮微调筛选'), ('scratch', '64 轮从头验证')):
        report += [f'## {heading}', '']
        summary_path = home / 'results' / phase / 'decision.json'
        if not summary_path.is_file():
            jobs = list((home / 'results' / phase).glob('*/*/job.json'))
            if not jobs:
                report += ['本阶段尚未启动。', '']
            else:
                report += ['本阶段尚未完成。已完成及进行中组别记录如下。', '']
                for path in sorted(jobs):
                    progress = load_json(path)
                    hist = path.with_name('history.csv')
                    epochs = max(0, len(hist.read_text(encoding='utf-8').splitlines()) - 1) if hist.is_file() else 0
                    report.append(f'- {progress["dataset"]} {progress["group"]} 已完成 {epochs} 轮。')
                report.append('')
            continue
        stage = load_json(summary_path)
        contrasts = {}
        result[phase] = {'decision': stage['decision'], 'results': stage['results'], 'paired': contrasts}
        for dataset, rows in stage['results'].items():
            report += [f'### {dataset}', '',
                       '| 组别 | 选中轮次 | α / β | PSNR dB | SSIM-G11 | ΔE00 | 相对参照 ΔPSNR | 配对 95% 区间 | 张/s | 峰值 allocated / reserved MiB | 参数 |',
                       '|---|---:|---|---:|---:|---:|---:|---|---:|---|---:|']
            if phase == 'screen':
                control = home / 'results/phase_a' / dataset / 'saved/per_image.csv'
                parent = phase_a['results'][dataset]['saved']
                s = parent['mean']
                report.append(f'| parent | 0 | {parent["alpha"]} / 0 | {s["psnr_db"]:.4f} | '
                              f'{s["ssim_gaussian11"]:.5f} | {s["deltae00"]:.4f} | 0 | — | — | — | 307149 |')
            else:
                baseline = 'S0_R1' if stage['decision']['tested_structure'] is None else 'S0_R3'
                control = home / 'results' / phase / dataset / f'{baseline}_s42/validation/per_image.csv'
            contrasts[dataset] = {}
            for group, row in rows.items():
                label = f'{row["variant"]}_{row["loss"]}_s{row["seed"]}'
                images = home / 'results' / phase / dataset / label / 'validation/per_image.csv'
                contrast = bootstrap(images, control)
                contrasts[dataset][group] = contrast
                m = row['validation']['mean']
                lo, hi = contrast['psnr_db']['ci95']
                report.append(f'| {group} | {row["best_epoch"]} | {row["validation"]["alpha"]:.2f} / '
                              f'{row["validation"]["beta"]:.2f} | {m["psnr_db"]:.4f} | {m["ssim_gaussian11"]:.5f} | '
                              f'{m["deltae00"]:.4f} | {contrast["psnr_db"]["mean_delta"]:+.4f} | '
                              f'[{lo:+.4f}, {hi:+.4f}] | {row["train_images_s"]:.1f} | '
                              f'{row["peak_allocated_mib"]:.0f} / {row["peak_reserved_mib"]:.0f} | {row["parameters"]} |')
            report += ['']
        if phase == 'screen' and stage['route'] == 'low':
            report += ['### 低频校正的目标误差', '',
                       '| 验证集 | L1–S0 PSNR dB | L1 相对父权重 LL3 总 SSE 变化 |',
                       '|---|---:|---:|']
            for dataset, runs in stage['results'].items():
                low, control = (runs[g]['validation'] for g in ('L1', 'S0'))
                difference = low['mean']['psnr_db'] - control['mean']['psnr_db']
                parent_ll = phase_a['results'][dataset]['saved']['band_sse']['LL3']
                ll_change = low['band_sse']['LL3'] / parent_ll - 1
                report.append(f'| {dataset} | {difference:+.4f} | {ll_change:+.2%} |')
            report += ['', '逐图平均 PSNR 先对每张图的误差取对数，LL3 总 SSE 直接累加平方误差。'
                       '两者对大误差样本的权重不同。', '']
        winner = stage['decision'].get('winner')
        if winner:
            report += [f'通过预设标准的首选结构为 {winner}。', '']
        elif phase == 'screen':
            report += ['没有结构达到预设保留标准。继续保留原父权重，并进行原结构 R1/R3 从头对照。', '']
    extra = home / 'results/followup/summary.json'
    if 'scratch' in result and result['scratch']['decision']['tested_structure'] is None:
        report += ['R1 与 R3 使用相同的原结构、种子和优化日程。R3 在 UIEB 的 64 轮预算内取得更高的验证 PSNR，'
                   'EUVP-d 的配对区间跨零。跨种子稳定性仍待验证。', '']
    report += ['## 无参考与下游评估', '']
    if extra.is_file():
        result['followup'] = load_json(extra)
        report += ['| 数据集 | 条件 | UCIQE | 灰度熵 | 像素触界率 | 通道越界率 | ORB 重复性 | 正确匹配数 | RANSAC 内点率 |',
                   '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for dataset, methods in result['followup']['datasets'].items():
            for name, stats in methods.items():
                nr, orb = stats['no_reference_mean'], stats['orb_mean']
                report.append(f'| {dataset} | {name} | {nr["uciqe_lab_unit_v1"]:.4f} | '
                              f'{nr["entropy_gray256"]:.4f} | {nr["clipped_fraction"]:.2%} | '
                              f'{nr["out_of_range_fraction"]:.2%} | {orb["repeatability"]:.4f} | '
                              f'{orb["correct_matches"]:.2f} | {orb["ransac_inlier_rate"]:.4f} |')
        report += ['', 'U45/C60 用于原尺寸推理。ORB 采用人工单应变换视图，'
                   '结果只支持在该变换协议下的局部匹配比较。', '',
                   '### 同卡推理资源', '',
                   '| 模型 | 几何 | 卷积 GMAC | 纯模型 p50 / p95 ms | 张量端到端 p50 / p95 ms | 峰值 allocated / reserved MiB |',
                   '|---|---|---:|---|---|---|']
        for method, measurements in result['followup']['resources'].items():
            for dataset, metrics in measurements.items():
                for name, row in metrics.items():
                    if name == 'id':
                        continue
                    h, w = row['shape']
                    body = ' / '.join(f'{v:.2f}' for v in row['model_ms_p50_p95'])
                    e2e = ' / '.join(f'{v:.2f}' for v in row['tensor_end_to_end_ms_p50_p95'])
                    report.append(f'| {method} | {dataset} {h}×{w} ({name}) | {row["conv_macs"]/1e9:.4f} | '
                                  f'{body} | {e2e} | {row["peak_allocated_mib"]:.0f} / {row["peak_reserved_mib"]:.0f} |')
        report += ['', '批次为 1，使用 FP32，预热后各重复 20 次。张量端到端时延包括主机与显存之间的传输和输出截断。', '']
    else:
        report += ['无参考和 ORB 的同协议评估尚无结果。', '']
    duo = extra.parent / 'duo/summary.json'
    if duo.is_file():
        result['duo'] = load_json(duo)
        report += ['| DUO 条件 | AP50 | AP50:95 | 召回 AR100 | 小目标 AP | 端到端 p50 / p95 毫秒 |',
                   '|---|---:|---:|---:|---:|---|']
        for label, row in result['duo']['methods'].items():
            p50, p95 = row['enhancement_plus_detection_ms_p50_p95']
            report.append(f'| {label} | {row["ap50"]:.4f} | {row["ap_50_95"]:.4f} | '
                          f'{row["recall_at_100"]:.4f} | {row["small_ap"]:.4f} | {p50:.2f} / {p95:.2f} |')
        report += ['', 'DUO 使用同一冻结检测器和 1111 张官方测试图像。检测器包含其原训练时的前置适配器。'
                   '小目标采用 COCO 的原图面积分组。', '']
        methods = result['duo']['methods']
        if {'raw', 'parent', 'L1'}.issubset(methods):
            raw_ap, parent_ap, low_ap = (methods[name]['ap_50_95'] for name in ('raw', 'parent', 'L1'))
            report += [f'冻结检测器在原图、父权重增强和 L1 增强上的 AP50:95 分别为 '
                       f'{raw_ap:.4f}、{parent_ap:.4f}、{low_ap:.4f}。'
                       '原图在该检测协议下得分最高。', '']
    else:
        report += ['冻结 DUO 检测评估尚无结果。', '']
    report += ['## 结果边界', '',
               '区间基于选定检查点的同一验证图像配对重采样。验证集同时用于选权重，区间未纳入选择偏差和跨种子方差。',
               '各相应阶段的原始清单、代码、权重哈希、区域统计、逐轮损失及逐图结果保存在服务器实验目录中。', '']
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'results.json', result)
    (output / 'REPORT.md').write_text('\n'.join(report), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run_report(args.root, args.output)


if __name__ == '__main__':
    main()
