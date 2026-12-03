"""Fixed UIEB checkpoints on native U45/C60 and synthetic ORB correspondences."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from ohr.data import PairedDataset, read_rgb, to_tensor
from ohr.metrics import no_reference_metrics
from ohr.runtime import environment, load_checkpoint, sha256, write_json
from ohr.wavelet import decompose
from tools.keypoints import feature_metrics
from tools.recovery_diagnose import write_rows


def native_rows(home, data_root, dataset):
    source = home / 'frozen' / dataset / 'test.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    prefix = 'D:/DataSet/UnderWaterDataset/'
    for row in rows:
        raw = row['input'].replace('\\', '/')
        if not raw.startswith(prefix):
            raise ValueError(f'Unexpected input in frozen manifest: {raw}')
        row['input'] = data_root / raw[len(prefix):]
        if not row['input'].is_file():
            raise FileNotFoundError(row['input'])
    expected = 45 if dataset == 'U45' else 60
    if len({row['id'] for row in rows}) != len(rows) or len(rows) != expected:
        raise ValueError(f'Unexpected unpaired manifest membership: {source}')
    return source, rows


def summary(rows):
    return {key: float(np.mean([row[key] for row in rows if row[key] is not None]))
            for key in rows[0] if key not in ('id', 'height', 'width') and
            any(row[key] is not None for row in rows)}


@torch.inference_mode()
def enhance(model, raw, device):
    return raw if model is None else model(raw[None].to(device))[0].cpu()


def png(y):
    return np.rint(y.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def correspondence(raw, identifier):
    base = Image.fromarray(raw)
    factor = min(1., 640 / max(base.size))
    if factor < 1.:
        base = base.resize((round(base.width * factor), round(base.height * factor)), Image.Resampling.BILINEAR)
    arr = np.array(base)
    h, w = arr.shape[:2]
    key = int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(42 + key)
    H = np.eye(3)
    H[:2] = cv2.getRotationMatrix2D((w/2, h/2), float(rng.uniform(-12, 12)), float(rng.uniform(.9, 1.1)))
    H[0, 2] += rng.uniform(-.04, .04) * w
    H[1, 2] += rng.uniform(-.04, .04) * h
    H[2, :2] = rng.uniform(-.0001, .0001, size=2)
    warp = cv2.warpPerspective(arr, H, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((17, 17), np.uint8))
    return arr, warp, H, valid


def resource_probe():
    cmd = ['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits']
    try:
        return subprocess.check_output(cmd, text=True, timeout=4).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


@torch.inference_mode()
def benchmark(model, x, device, repeats=20):
    conv_macs = 0

    def add_macs(layer, inputs, output):
        nonlocal conv_macs
        kh, kw = layer.kernel_size
        conv_macs += output.numel() * (layer.in_channels // layer.groups) * kh * kw

    torch.cuda.empty_cache()
    gpu_x = x[None].to(device)
    hooks = [layer.register_forward_hook(add_macs) for layer in model.modules() if isinstance(layer, nn.Conv2d)]
    warm = model(gpu_x)
    del warm
    for hook in hooks:
        hook.remove()
    for _ in range(8):
        model(gpu_x)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = resource_probe()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for start, end in zip(starts, ends):
        start.record()
        model(gpu_x)
        end.record()
    torch.cuda.synchronize(device)
    kernel = [start.elapsed_time(end) for start, end in zip(starts, ends)]
    e2e = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = model(x[None].to(device)).clamp(0, 1).cpu()
        torch.cuda.synchronize(device)
        e2e.append((time.perf_counter() - start) * 1000)
    return {'shape': list(x.shape[-2:]), 'batch': 1, 'amp': 'off', 'repeats': repeats,
            'conv_macs': conv_macs, 'model_ms_p50_p95': np.quantile(kernel, [.5, .95]).tolist(),
            'tensor_end_to_end_ms_p50_p95': np.quantile(e2e, [.5, .95]).tolist(),
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20,
            'nvidia_smi_before_after_mib_utilpct': [before, resource_probe()]}


def fixed_paired_examples(home, screen, output, device):
    """Select a small common set by fixed input/reference proxies, independent of model outputs."""
    definitions = {
        'low_light': 'minimum input luminance mean',
        'colour_cast': 'maximum color difference between mean input and reference Lab vectors',
        'weak_edges': 'minimum input-to-reference gradient ratio on strong reference gradients',
        'noise_proxy': 'maximum input first-level HH median absolute deviation in flat reference regions',
    }
    from skimage.color import rgb2lab

    result = {'rules': definitions, 'datasets': {}}
    for dataset, candidates in screen['results'].items():
        data = PairedDataset(str(home / 'manifests' / dataset / 'val.csv'))
        best = {}
        for i in range(len(data)):
            item = data[i]
            x, y = item['input'], item['target']
            weights = x.new_tensor([.2126, .7152, .0722])[:, None, None]
            gray_x, gray_y = (v.mul(weights).sum(0) for v in (x, y))

            def gradient(gray):
                return ((gray[1:, 1:] - gray[1:, :-1]).abs() +
                        (gray[1:, 1:] - gray[:-1, 1:]).abs())

            gx, gy = gradient(gray_x), gradient(gray_y)
            strong = gy > torch.quantile(gy.flatten(), .8)
            edge_ratio = float(gx[strong].mean() / gy[strong].mean()) if strong.any() else float('inf')
            flat = torch.nn.functional.pad(gy, (1, 0, 1, 0), mode='constant')
            flat = torch.nn.functional.avg_pool2d(flat[None, None], 2)[0, 0]
            flat = flat <= torch.quantile(flat.flatten(), .33)
            _, dwt = decompose(x[None])
            high = dwt[0][0, :, 2, flat]
            noise = (high - high.median(dim=1, keepdim=True).values).abs().median(dim=1).values.mean()
            lab_x, lab_y = (rgb2lab(v.permute(1, 2, 0).numpy()).mean((0, 1)) for v in (x, y))
            scores = {'low_light': -float(gray_x.mean()), 'colour_cast': float(np.linalg.norm(lab_x - lab_y)),
                      'weak_edges': -edge_ratio, 'noise_proxy': float(noise)}
            for label, value in scores.items():
                if label not in best or value > best[label][0]:
                    best[label] = (value, i)
        weights = {'parent': home / 'parents' / f'{dataset}.pt'}
        weights.update({name: home / 'results/screen' / dataset / f'{name}_R3_s42/best.pt'
                        for name in candidates})
        models = {label: load_checkpoint(path, device)[0] for label, path in weights.items()}
        result['datasets'][dataset] = {}
        for label, (score, i) in best.items():
            example = data[i]
            result['datasets'][dataset][label] = {'id': example['id'], 'ordering_score': score}
            folder = output / 'paired_cases' / dataset / label
            folder.mkdir(parents=True, exist_ok=True)
            renders = {'input': example['input'], 'target': example['target']}
            renders.update({name: enhance(model, example['input'], device) for name, model in models.items()})
            for name, frame in renders.items():
                Image.fromarray(png(frame)).save(folder / f'{name}.png')
    return result


def run(home, data_root, device):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(device)
    cv2.setNumThreads(2)
    screen = json.loads((home / 'results/screen/decision.json').read_text(encoding='utf-8'))
    all_weights = {'raw': None, 'parent': home / 'parents/UIEB.pt'}
    for group, scores in screen['results']['UIEB'].items():
        if group == 'S0':
            continue
        weight = home / 'results/screen/UIEB' / f'{group}_R3_s42/best.pt'
        if sha256(weight) != scores['best_checkpoint_sha256']:
            raise ValueError(f'{group} checkpoint digest failed')
        all_weights[group] = weight
    audit = {'weights': {name: sha256(weight) if weight else None for name, weight in all_weights.items()},
             'manifest_hashes': {}, 'datasets': {}, 'resources': {}, 'environment': environment(),
             'protocol': {'no_reference_geometry': 'native', 'uciqe': 'UCIQE-LabUnit-v1',
                          'selection': 'UIEB validation PSNR', 'synthetic_orb_views_per_image': 1,
                          'orb_overlap_mask': True, 'ransac_threshold_px': 3, 'feature_cap': 1500}}
    output = home / 'results/followup'
    output.mkdir(parents=True, exist_ok=True)
    models = {name: load_checkpoint(weight, device)[0] if weight else None for name, weight in all_weights.items()}
    for dataset in ('U45', 'C60'):
        path, rows = native_rows(home, data_root, dataset)
        audit['manifest_hashes'][dataset] = sha256(path)
        quality, matching, samples = {}, {}, []
        for i, row in enumerate(rows):
            raw = to_tensor(read_rgb(row['input']))
            samples.append((int(raw.shape[1] * raw.shape[2]), row['id'], row['input']))
            im1, im2, H, valid = correspondence(png(raw), f'{dataset}/{row["id"]}')
            view1, view2 = (to_tensor(Image.fromarray(view)) for view in (im1, im2))
            for label, model in models.items():
                enhanced = enhance(model, raw, device)
                arr = enhanced.permute(1, 2, 0).numpy()
                m = no_reference_metrics(arr)
                m['out_of_range_fraction'] = float(np.mean((arr < 0) | (arr > 1)))
                quality.setdefault(label, []).append({'id': row['id'], **m})
                cv2.setRNGSeed(42 + i)
                a, b = (png(enhance(model, view, device)) for view in (view1, view2))
                stats = feature_metrics(a, b, H, valid)
                stats['ransac_inlier_rate'] = stats['ransac_inliers'] / max(1, stats['ratio_matches'])
                matching.setdefault(label, []).append({'id': row['id'], **stats})
                if i in (0, len(rows)//2, len(rows)-1):
                    folder = output / dataset / 'fixed_examples'
                    folder.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(png(enhanced)).save(folder / f'{i:03d}_{label}.png')
            if (i + 1) % 15 == 0:
                print(dataset, i + 1, '/', len(rows), flush=True)
        representative = sorted(samples)[len(samples)//2]
        image = read_rgb(representative[-1])
        audit['datasets'][dataset] = {}
        for label, model in models.items():
            folder = output / dataset / label
            folder.mkdir(parents=True, exist_ok=True)
            write_rows(folder / 'no_reference.csv', quality[label])
            write_rows(folder / 'orb.csv', matching[label])
            audit['datasets'][dataset][label] = {'no_reference_mean': summary(quality[label]),
                                                   'orb_mean': summary(matching[label]), 'count': len(rows)}
            if model is not None:
                variants = {'native': to_tensor(image)}
                if dataset == 'U45':
                    variants.update({str(n): to_tensor(image.resize((n, n), Image.Resampling.BILINEAR))
                                     for n in (256, 512)})
                audit['resources'].setdefault(label, {})[dataset] = {'id': representative[1], **{
                    name: benchmark(model, value, device) for name, value in variants.items()}}
    audit['paired_cases'] = fixed_paired_examples(home, screen, output, device)
    write_json(output / 'summary.json', audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.root, args.data_root, torch.device(args.device))
