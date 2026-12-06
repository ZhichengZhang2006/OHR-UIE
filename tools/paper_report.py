"""Render the first-seed paper report from the archived run products."""
import argparse
import json
from pathlib import Path

DOMAINS = ('UIEB', 'LSUI', 'EUVP-s', 'EUVP-d', 'UFO')


def read(root, name):
    return json.loads((root/name).read_text(encoding='utf-8'))


def quality(label, epoch, result, reference=False):
    values = result['macro']
    domains = ' | '.join(f"{result['domains'][d]['psnr']:.3f}" for d in DOMAINS)
    diff = (f"{values['delta_psnr']:+.3f} | "
            f"{result['worst_domain']} {result['worst_delta']:+.3f} | "
            f"{values['delta_ssim']:+.4f} | {values['delta_deltae']:+.3f} | "
            f"{values['risk_change_pp']:+.2f}") if reference else '— | — | — | — | —'
    return f"| {label} | {epoch} | {domains} | {values['psnr']:.3f} | {diff} |"


def render(root):
    summary = read(root, 'summary.json')
    decision = summary['decision']
    budget = decision['selected_budget']
    history = read(root, 'F/history.json')
    protocol = read(root, 'protocol.json')
    total = sum(protocol['counts']['val'].values())
    lines = ['# OHR-UIE 五域共享与机制消融 · v1.6.0-rc.1','',
             '复用 v1.4 清洗清单、解码缓存、锚点权重及浮点评价器。主要检查并入训练首批和配对评分。',
             '',
             f"训练提交 `{protocol['commit']}`，seed {protocol['seed']}，"
             f"设备 NVIDIA A100，HVI，BF16，有效 batch 8，R3 损失。冻结验证集 {total:,} 张。",
             '', '## 1. 本轮判断', '',
             (f'长日程候选通过工程准入线。按最小近优预算规则选择 {budget} 轮。'
              if decision['upgrade'] else
              f'三个预算均未通过工程准入线。保留 v1.4，采用 {budget} 轮长日程前缀作匹配消融。'),
             '阶段结论基于已知域验证集与单种子。论文终测和多种子确认另有独立的执行阶段。',
             '', '## 2. 五域验证质量', '',
             '| 组别 | 预算／入选轮次 | UIEB | LSUI | EUVP-s | EUVP-d | UFO-120 | 等权 PSNR | ΔPSNR | 最差域变化 | ΔSSIM | ΔE00 | 退化率变化 pp |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|',
             quality('原图', '—', summary['raw']),
             quality('v1.4 锚点', '64／60', summary['anchor'])]
    for b, result in decision['comparisons'].items():
        lines.append(quality(f'F @{int(b)//64}×', f"{b}／{history['best'][b]['epoch']}", result, True))
    lines.extend(['','Δ 以 v1.4 验证权重为基准。退化指逐图 PSNR 低于原图。',
                  '', '| 固定端点 | F 等权 PSNR | G-blind-q | Q-mean | F 训练张次 | F 更新数 |',
                  '|---|---:|---:|---:|---:|---:|'])
    arms = summary['mechanism']
    controls = {name:read(root,f'{name}/history.json') for name in arms}
    for b in (64,128,256):
        scores = [f"{controls[a]['epochs'][b-1]['macro_psnr']:.3f}" if b == budget else '—'
                  for a in arms]
        lines.append(f"| {b} | {history['epochs'][b-1]['macro_psnr']:.3f} | " +
                     " | ".join(scores) + f" | {b*1280:,} | {b*160:,} |")
    lines.extend(['','## 3. 匹配消融','',
                  '| 对照 | 窗口最佳 PSNR | F − 对照 ΔPSNR [95% 区间] | 非负域数 | 最差域差值 |',
                  '|---|---:|---:|---:|---|'])
    for name, result in arms.items():
        mean, (lo,hi) = result['macro']['delta_psnr'], result['ci_psnr']
        score = result['macro']['psnr'] - mean
        lines.append(f"| {name} | {score:.3f} | {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                     f"{result['nonnegative']}/5 | {result['worst_domain']} {result['worst_delta']:+.4f} |")
    lines.extend(['','分域配对区间与高色偏色差、弱边缘误差、低梯度区误差、退化救回和新受害计数见 summary.json。'
                  '区间按域内图像重采样后等权汇总，反映本次权重的图像级波动。'
                  'G-blind-q 检验显式颜色条件，Q-mean 检验空间选择。',
                  '', '## 4. 成本和结果文件', ''])
    for name, run in [('F',history), *controls.items()]:
        end = len(run['epochs'])
        lines.append(f"- {name} 完成 {end} 轮、{end*1280:,} 张次、{end*160:,} 个更新，"
                     f"训练循环累计 {run['seconds']/3600:.2f} 小时（含训练读取，验证另计）。")
    lines.extend(['', '[机器可读汇总](summary.json) · [运行协议](protocol.json) · [逐图验证指标](validation)'])
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    root = parser.parse_args().run
    (root/'REPORT.md').write_text(render(root), encoding='utf-8')
