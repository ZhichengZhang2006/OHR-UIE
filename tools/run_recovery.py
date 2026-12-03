"""Route and run matched recovery experiments with auditable queue status."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from ohr.runtime import write_json
from tools.recovery_diagnose import protocol


def execute(home, dataset, group, mode, loss='R3', seed=42, constant_q=False):
    label = f'{group}_{loss}_s{seed}' + ('_constant_q' if constant_q else '')
    folder = home / 'results' / mode / dataset / label
    summary = folder / 'summary.json'
    if summary.is_file():
        return json.loads(summary.read_text(encoding='utf-8'))
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', '-m', 'tools.train_recovery', '--root', str(home),
               '--output', str(folder), '--dataset', dataset, '--variant', group,
               '--mode', mode, '--loss', loss, '--seed', str(seed)]
    if constant_q:
        command.append('--constant-q')
    if (folder / 'last.pt').exists():
        command.append('--resume')
    status = {'dataset': dataset, 'mode': mode, 'group': label, 'status': 'running'}
    write_json(folder / 'job.json', status)
    write_json(home / 'results/current_job.json', status)
    with (folder / 'console.log').open('a', encoding='utf-8') as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if process.returncode:
        status.update(status='failed', returncode=process.returncode)
        write_json(folder / 'job.json', status)
        write_json(home / 'results/current_job.json', status)
        raise RuntimeError(f'{dataset}/{label} failed; see {folder / "console.log"}')
    status['status'] = 'complete'
    write_json(folder / 'job.json', status)
    return json.loads(summary.read_text(encoding='utf-8'))


def rank(diagnostic, results, reference='parent'):
    rule = protocol()['screen']
    by_group = {}
    for group in results['UIEB']:
        data = {}
        for key, variants in results.items():
            scores = variants[group]['validation']['mean']
            parent = (diagnostic['results'][key]['saved']['mean'] if reference == 'parent'
                      else variants[reference]['validation']['mean'])
            data[key] = {metric: scores[metric] - parent[metric]
                         for metric in ('psnr_db', 'ssim_gaussian11', 'deltae00')}
        paired = [vals['psnr_db'] >= 0 and vals['ssim_gaussian11'] >= rule['minimum_ssim_delta']
                  and vals['deltae00'] <= rule['maximum_deltae_increase'] for vals in data.values()]
        eligible = all(paired) and max(d['psnr_db'] for d in data.values()) >= rule['minimum_psnr_gain']
        by_group[group] = {'deltas': data, 'eligible': eligible}
    candidates = [k for k in by_group if k != 'S0' and by_group[k]['eligible']]
    candidates.sort(key=lambda k: (-sum(m['psnr_db'] for m in by_group[k]['deltas'].values()),
                                   results['UIEB'][k]['parameters'], k))
    return {'winner': candidates[0] if candidates else None, 'groups': by_group, 'reference': reference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=('screen', 'scratch'))
    args = parser.parse_args()
    home = args.root.resolve()
    diagnostic = json.loads((home / 'results/phase_a/decision.json').read_text(encoding='utf-8'))
    route = diagnostic['decision']['route']
    if args.phase == 'screen':
        groups = ('S0', 'L1') if route == 'low' else ('S0', 'S1', 'S2', 'S3')
        results = {d: {g: execute(home, d, g, 'screen') for g in groups}
                   for d in protocol()['datasets']}
        decision = rank(diagnostic, results)
    else:
        screen = json.loads((home / 'results/screen/decision.json').read_text(encoding='utf-8'))
        candidate = screen['decision']['winner']
        jobs = [('S0', 'R3'), (candidate, 'R3')] if candidate else [('S0', 'R1'), ('S0', 'R3')]
        results = {d: {f'{g}_{loss}': execute(home, d, g, 'scratch', loss)
                       for g, loss in jobs} for d in protocol()['datasets']}
        decision = {'tested_structure': candidate}
        if candidate:
            remapped = {d: {group[:-3]: r for group, r in rows.items()} for d, rows in results.items()}
            decision.update(rank(diagnostic, remapped, reference='S0'))
        else:
            decision['comparison'] = 'R1 vs R3 on original structure from scratch'
    write_json(home / f'results/{args.phase}/decision.json',
               {'route': route, 'decision': decision, 'results': results})
    write_json(home / 'results/current_job.json', {'status': f'{args.phase}_complete', 'mode': args.phase})
    print(args.phase, decision, flush=True)


if __name__ == '__main__':
    main()
