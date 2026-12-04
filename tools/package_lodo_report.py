import csv, hashlib, json, shutil
from pathlib import Path
from tools.lodo_report import DOMAINS, METHODS, summarize

root=Path('runs/lodo/run01')
out=Path('reports/lodo')
out.mkdir(parents=True, exist_ok=True)
remote=json.loads((root/'summary.json').read_text())
data=summarize(root)
for d in DOMAINS:
    for key in ('psnr_db','ssim_gaussian11','deltae00'):
        assert abs(data['datasets'][d]['adaptive'][key]-remote['datasets'][d]['adaptive'][key])<1e-8
previous=json.loads(Path('reports/five_domain/results.json').read_text())
for d in DOMAINS:
    where=root/d
    assert hashlib.sha256((where/'best.pt').read_bytes()).hexdigest()==json.loads((where/'ready.json').read_text())['sha256']
    assert len(json.loads((where/'history.json').read_text())['epochs'])==64
    assert abs(data['datasets'][d]['raw']['psnr_db']-previous['datasets'][d]['raw']['mean']['psnr_db'])<.001
    (out/d).mkdir(exist_ok=True)
    for name in ['ready.json','gate.json','history.json','scores.csv']:
        shutil.copy2(where/name,out/d/name)
shutil.copy2(root/'summary.json',out/'summary.json')
lines=['# OHR-Small v1.5.0-rc.1 逐库留一实验','',
       '每行对应一次独立训练。四个源库用于训练和校准，留出库的测试图仅用于最终评估。共 1,411 张、五折、每折 64 轮、一个种子。 [实验协议](../../docs/LODO.md)','',
       '| 留出库 | 原图 PSNR | 骨干全强度 | 固定强度 | 逐图强度 | 逐图减全强度（95% 配对区间） | 原图退化率（全强度 → 逐图） |',
       '|---|---:|---:|---:|---:|---:|---:|']
for d, v in data['datasets'].items():
    diff,lo,hi=v['adaptive_minus_base']
    vals=' | '.join(f"{v[k]['psnr_db']:.3f}" for k in METHODS)
    lines.append(f"| {d} | {vals} | {diff:+.3f} [{lo:+.3f}, {hi:+.3f}] | {v['base']['worse_pct']:.1f}% → {v['adaptive']['worse_pct']:.1f}% |")
lines+=['','| 五库等权 | PSNR ↑ | SSIM ↑ | ΔE00 ↓ | 低于原图 PSNR 的比例 ↓ | 最弱域相对原图增益 ↑ |','|---|---:|---:|---:|---:|---:|']
for k,name in zip(METHODS,['原图','骨干全强度','固定强度','逐图强度']):
    v=data['macro'][k]
    worst=min(data['datasets'][d][k]['gain'] for d in DOMAINS)
    lines.append(f"| {name} | {v['psnr_db']:.3f} | {v['ssim_gaussian11']:.4f} | {v['deltae00']:.3f} | {v['worse_pct']:.2f}% | {worst:+.3f} |")
lines+=['','逐图强度相对两项对照的五库等权 PSNR 差值及 95% 区间如下。']
for k,name in [('base','骨干全强度'),('fixed','固定强度')]:
    mean=data['macro']['adaptive']['psnr_db']-data['macro'][k]['psnr_db']
    lo,hi=data['macro_paired_ci']['adaptive_minus_'+k]
    lines.append(f'\n- 相对{name} {mean:+.3f} dB [{lo:+.3f}, {hi:+.3f}]。')
lines+=['','区间在每个域内按图像配对重采样 10,000 次，再等权汇总。区间仅反映本次权重下的测试图像抽样波动。完整结果含三项指标与每图增强强度。 [汇总数据](summary.json)']
lines.extend(['', '## 强度调节的经验上限', '',
    '以下为事后诊断。仅为估计骨干残差方向可提供的改善空间，使用参考图为每张测试图选取最小像素均方误差的强度。实际推理无法取得这一数值。按原图、全强度和固定强度的逐图 MSE 还原强度与误差的二次函数。',
    '', '| 留出库 | 全强度 PSNR | 理想强度 PSNR | 可改善空间 |', '|---|---:|---:|---:|'])
for d in DOMAINS:
    import numpy as np
    with (root/d/'scores.csv').open() as stream:
        rr=list(csv.DictReader(stream))
    c=json.loads((root/d/'gate.json').read_text())['constant']
    if not 1e-5 < c < 1-1e-5:
        lines.append(f'| {d} | — | — | 固定强度与端点重合 |')
        continue
    m0,m1,mc=[np.array([float(r['mse_01']) for r in rr if r['method']==k]) for k in ('raw','base','fixed')]
    curvature=((1-c)*m0+c*m1-mc)/(c*(1-c))
    slope=m1-m0-curvature
    a=np.clip(-slope/(2*np.maximum(curvature,1e-14)),0,1)
    err=np.minimum(np.minimum(m0,m1),m0+slope*a+curvature*a*a)
    assert (err>0).all()
    best=float((-10*np.log10(err)).mean())
    base=data['datasets'][d]['base']['psnr_db']
    lines.append(f'| {d} | {base:.3f} | {best:.3f} | {best-base:+.3f} |')
(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
