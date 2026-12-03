"""Frozen Phase A protocol, evaluation and diagnostics for the OHR-Small recovery study."""
from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ohr.data import PairedDataset, read_manifest
from ohr.model import build_model
from ohr.recovery import initialize_from_parent
from ohr.runtime import environment, load_checkpoint, sha256, write_json
from ohr.metrics import paired_metrics
from ohr.wavelet import decompose

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'configs/recovery/protocol.json'
BANDS = ['LL3'] + [f'{b}{i}' for i in (1, 2, 3) for b in ('LH', 'HL', 'HH')]


def protocol():
    return json.loads(PROTOCOL.read_text(encoding='utf-8'))


def relocate_manifest(original, output, data_root):
    source = 'D:/DataSet/UnderWaterDataset/'
    with original.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        for key in ('input', 'target'):
            path = row.get(key)
            if not path:
                continue
            normalized = path.replace('\\', '/')
            if not normalized.casefold().startswith(source.casefold()):
                raise ValueError(f'Unexpected data root in {path}')
            relative = Path(normalized[len(source):])
            if relative.parts[0] == 'C60':
                relative = Path('CH60', *relative.parts[1:])
            if '..' in relative.parts:
                raise ValueError(f'Unexpected path components in {path}')
            row[key] = str(data_root / relative)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)
    read_manifest(output, require_target='target' in fields)


def write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_hashes():
    files = [*sorted((ROOT / 'ohr').glob('*.py')),
             *(ROOT / 'tools' / file for file in ('minimal_loss.py', 'recovery_diagnose.py', 'train_recovery.py')),
             PROTOCOL]
    files = [p for p in files if p.exists()]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}


def error_bands(p, t):
    low, details = decompose(p - t, 3)
    coeff = [low.square().flatten(1).sum(1)]
    coeff.extend(d.square().sum((1, 3, 4)).T for d in details)
    return torch.cat((coeff[0][:, None], *(d.T for d in coeff[1:])), dim=1)


def reference_regions(target):
    luminance = (target * target.new_tensor([.2126, .7152, .0722])[None, :, None, None]).sum(1)
    gx = F.pad((luminance[:, :, 1:] - luminance[:, :, :-1]).abs(), (0, 1))
    gy = F.pad((luminance[:, 1:, :] - luminance[:, :-1, :]).abs(), (0, 0, 0, 1))
    gradient = gx + gy
    lo, hi = torch.quantile(gradient.flatten(1), target.new_tensor([.33, .80]), dim=1)
    flat = gradient <= lo[:, None, None]
    strong = gradient > hi[:, None, None]
    return torch.stack((flat, ~(flat | strong), strong), dim=1).float()


def summarize_spatial(pred, target, raw, aux, gain_limit, offset_limit):
    error = (pred - target).square().mean(1)
    masks = reference_regions(target)
    regional = ((error[:, None] * masks).sum((2, 3)) / masks.sum((2, 3)).clamp_min(1))
    result = {'bands': error_bands(pred, target).cpu().tolist(),
              'regional_mse': regional.cpu().tolist(),
              'regional_pixels': masks.sum((2, 3)).cpu().tolist(),
              'residual_energy': aux['residual_energy'].cpu().tolist(),
              'low_energy': aux['low_energy'].cpu().tolist(),
              'input_hf_sse': error_bands(raw, target)[:, 1:].sum(1).cpu().tolist()}
    for field, bound in (('log_gain', math.log(gain_limit)), ('offset', offset_limit),
                         ('log_noise_scale', math.log(4))):
        f = aux[field].flatten(2)
        result[f'{field}_positive_near_bound'] = (f >= .95 * bound).float().mean(2).cpu().tolist()
        result[f'{field}_negative_near_bound'] = (f <= -.95 * bound).float().mean(2).cpu().tolist()
    for level, q in enumerate(aux['q_fields'], 1):
        # Individual image quantiles, averaged by scale/orientation/RGB across the data.
        flat = q.flatten(3)
        result[f'q{level}_percentiles'] = torch.quantile(
            flat, q.new_tensor([.10, .50, .90]), dim=3).permute(1, 0, 2, 3).cpu().tolist()
        result[f'q{level}_below_015'] = (flat < .15).float().mean(3).cpu().tolist()
        pooled = F.avg_pool2d(masks, 2**level)
        counts = pooled.sum((2, 3))
        regional_q = torch.einsum('bocyx,bryx->broc', q, pooled) / counts[:, :, None, None].clamp_min(1e-8)
        result[f'q{level}_regions'] = regional_q.cpu().tolist()
    return result


def metrics_task(identifier, pred, target):
    result = paired_metrics(pred, target)
    return {'id': identifier, **result}


@torch.inference_mode()
def evaluate(model, loader, output, device, full=True, examples=()):
    output.mkdir(parents=True, exist_ok=True)
    model.eval()
    rows, futures = [], []
    totals, region_count = {}, np.zeros(3)
    examples = set(examples)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in loader:
            raw, target = (batch[key].to(device, non_blocking=True) for key in ('input', 'target'))
            y, aux = model(raw, return_aux=True, spatial=full)
            prediction = y.clamp(0, 1)
            mse = (prediction - target).square().flatten(1).mean(1)
            invalid = ((y < 0) | (y > 1)).float().flatten(1).mean(1)
            if not torch.isfinite(y).all():
                raise FloatingPointError('Nonfinite validation model output')
            if full:
                stats = summarize_spatial(prediction, target, raw, aux, model.config.gain_limit,
                                          model.config.offset_limit)
                regions = np.asarray(stats['regional_pixels']) > 0
                region_count += regions.sum(0)
                batch_numpy = [x.permute(0, 2, 3, 1).cpu().numpy()
                               for x in (raw, prediction, target)]
                for key, items in stats.items():
                    array = np.asarray(items)
                    if key.endswith('_regions'):
                        array = array * regions[:, :, None, None]
                    summed = array.sum(0)
                    totals[key] = totals.get(key, 0) + summed
                for i, identifier in enumerate(batch['id']):
                    futures.append(pool.submit(metrics_task, identifier,
                                               batch_numpy[1][i], batch_numpy[2][i]))
                    if identifier in examples:
                        folder = output / 'examples'
                        folder.mkdir(exist_ok=True)
                        name = ''.join(c if c.isalnum() or c in '._-' else '_' for c in identifier)
                        for kind, array in zip(('input', 'output', 'target'), batch_numpy):
                            Image.fromarray(np.rint(array[i] * 255).astype(np.uint8)).save(
                                folder / f'{name}_{kind}.png')
            values = torch.stack((mse, invalid, *aux['q_mean'].unbind(1)), 1).cpu().tolist()
            for i, (identifier, row) in enumerate(zip(batch['id'], values)):
                error, clip, *gate = row
                record = {'id': identifier, 'psnr_db': -10 * math.log10(error) if error else float('inf'),
                          'out_of_range_fraction': clip, **{f'q{k}': v for k, v in enumerate(gate, 1)}}
                if full:
                    record.update({key: val for key, val in zip(BANDS, stats['bands'][i])})
                    record.update({f'mse_{name}': value if count else None for name, value, count in
                                   zip(('flat', 'medium', 'edge'), stats['regional_mse'][i],
                                       stats['regional_pixels'][i])})
                    record.update(input_hf_sse=stats['input_hf_sse'][i])
                rows.append(record)
    if full:
        for record, future in zip(rows, futures):
            record.update(future.result())
    mean = {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
            for key in rows[0] if key != 'id' and any(r[key] is not None for r in rows)}
    result = {'count': len(rows), 'mean': mean, 'alpha': float(model.reliability_strength),
              'beta': float(getattr(model, 'gate_transition', 0))}
    if full:
        result['band_sse'] = dict(zip(BANDS, totals.pop('bands').tolist()))
        result['ll_fraction'] = result['band_sse']['LL3'] / sum(result['band_sse'].values())
        result['spatial'] = {k: (v / (region_count[:, None, None].clip(1) if k.endswith('_regions')
                                       else len(rows))).tolist() for k, v in totals.items()}
        result['spatial']['regional_valid_images'] = region_count.tolist()
        result['spatial']['orientation_order'] = ['LH', 'HL', 'HH']
        result['spatial']['colour_order'] = ['R', 'G', 'B']
        result['spatial']['regional_order'] = ['flat', 'medium', 'strong_edge']
        result['spatial']['spatial_q_quantiles'] = 'mean per-image quantiles'
    write_rows(output / 'per_image.csv', rows)
    write_json(output / 'summary.json', result)
    return result


def decide(result):
    rule = protocol()['route']
    details = {}
    for dataset, runs in result.items():
        parent = runs['saved']
        parent_hf = sum(parent['band_sse'][b] for b in BANDS[1:])
        best_hf = max(0, *(1 - sum(run['band_sse'][b] for b in BANDS[1:]) / parent_hf
                           for run in runs.values()))
        best_edge = max(0, *(1 - run['mean']['mse_edge'] / parent['mean']['mse_edge']
                             for run in runs.values()))
        details[dataset] = {'ll_fraction': parent['ll_fraction'],
                            'best_hf_relative_improvement': best_hf,
                            'best_edge_relative_improvement': best_edge}
    low = all(d['ll_fraction'] >= rule['ll_sse_fraction'] and
              max(d['best_hf_relative_improvement'], d['best_edge_relative_improvement']) <
              rule['minimum_relative_detail_improvement'] for d in details.values())
    return {'route': 'low' if low else 'detail', 'evidence': details, 'rule': rule}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', default=4, type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    cfg = protocol()
    home = args.root
    studies = {}
    manifest_hashes = {}
    for dataset, frozen in cfg['datasets'].items():
        paths = {}
        for split in ('train', 'val'):
            original = home / 'frozen' / dataset / f'{split}.csv'
            output = home / 'manifests' / dataset / f'{split}.csv'
            relocate_manifest(original, output, args.data_root)
            manifest_hashes[f'{dataset}/{split}'] = [sha256(original), sha256(output)]
            paths[split] = PairedDataset(str(output))
            if len(paths[split]) != frozen['counts'][split]:
                raise ValueError(f'{dataset}/{split} count changed')
        weight = home / 'parents' / f'{dataset}.pt'
        if sha256(weight) != frozen['sha256']:
            raise ValueError(f'{dataset} parent SHA256 does not match')
        model, state = load_checkpoint(weight, device)
        loader = DataLoader(paths['val'], batch_size=4, num_workers=args.workers, pin_memory=True)
        first = paths['val'][0]['input'][None].to(device)
        alpha = float(model.reliability_strength)
        with torch.inference_mode():
            baseline_output = model(first)
            for recovery, soft in (('none', True), ('detail', False), ('detail', True), ('low', False)):
                test = build_model({**state['model_config'], 'name': 'ohr_recovery',
                                    'recovery': recovery, 'soft_gate': soft}).to(device).eval()
                initialize_from_parent(test, state['model'])
                torch.testing.assert_close(test(first), baseline_output, rtol=0, atol=0)
        runs = {}
        modes = [('saved', alpha)] + [(str(a), a) for a in (0., .5, 1.) if a != alpha]
        for name, value in modes:
            model.set_reliability_strength(value)
            runs[name] = evaluate(model, loader, home / 'results/phase_a' / dataset / name, device)
            print(dataset, name, runs[name]['mean'], flush=True)
            if name == 'saved':
                for metric, old in frozen['validation'].items():
                    if abs(runs[name]['mean'][metric] - old) > cfg['reproduction_tolerance'][metric]:
                        raise ValueError(f'Parent reproduction failed for {dataset}: {metric}')
            del runs[name]['spatial']  # Full fields stay in the per-run summary.
        model.set_reliability_strength(alpha)
        studies[dataset] = runs
    decision = decide(studies)
    summary = {'protocol_sha256': sha256(PROTOCOL), 'parents': cfg['datasets'],
               'results': studies, 'decision': decision, 'manifest_hashes': manifest_hashes,
               'source_hashes': source_hashes(), 'environment': environment()}
    write_json(home / 'results/phase_a/decision.json', summary)
    print('Route:', decision, flush=True)


if __name__ == '__main__':
    main()
