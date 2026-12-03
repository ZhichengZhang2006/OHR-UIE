"""Train OHR-Small recovery variants with frozen data and resumable epoch boundaries."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ohr.data import PairedDataset
from ohr.model import build_model
from ohr.recovery import initialize_from_parent
from ohr.runtime import atomic_save, autocast, environment, load_checkpoint, seed_everything, sha256, write_json
from tools.minimal_loss import EpochDiagnostics, compute_loss
from tools.recovery_diagnose import PROTOCOL, evaluate, protocol, source_hashes, write_rows

VARIANTS = {
    'S0': {},
    'S1': {'soft_gate': True},
    'S2': {'recovery': 'detail'},
    'S3': {'soft_gate': True, 'recovery': 'detail'},
    'L1': {'recovery': 'low'},
    'N0': {},
}


def cosine(base, final, index, count):
    return final + (base - final) * .5 * (1 + math.cos(math.pi * index / max(1, count - 1)))


def checkpoint_rng(device):
    numpy_state = np.random.get_state()
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device),
            'python': random.getstate(),
            'numpy': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:])}


def restore_rng(state, device):
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'], device)
    random.setstate(state['python'])
    name, keys, *remainder = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *remainder))


def model_settings(parent_config, variant, constant_q):
    if constant_q and VARIANTS[variant].get('recovery') != 'detail':
        raise ValueError('Only a detail recovery head accepts a constant-q control')
    if variant in ('S0', 'N0'):
        return parent_config
    return {**parent_config, 'name': 'ohr_recovery', **VARIANTS[variant], 'condition_q': not constant_q}


def optimizer_for(model, tc, scratch):
    if scratch or getattr(model, 'recovery_head', None) is None:
        groups = [{'params': list(model.parameters()), 'name': 'backbone'}]
    else:
        base, head = [], []
        for name, param in model.named_parameters():
            (head if name.startswith('recovery_head.') else base).append(param)
        groups = [{'params': base, 'name': 'backbone'}, {'params': head, 'name': 'head'}]
    return torch.optim.AdamW(groups, lr=tc['base_lr'], weight_decay=tc['weight_decay'])


def set_schedule(model, optimizer, tc, epoch, scratch, no_gate):
    warmup = tc.get('warmup_epochs', 0)
    for group in optimizer.param_groups:
        part = 'head' if group['name'] == 'head' else 'base'
        base, final = tc[f'{part}_lr'], tc[f'{part}_min_lr']
        group['lr'] = (base * epoch / warmup if epoch <= warmup
                       else cosine(base, final, epoch - 1 - warmup, tc['epochs'] - warmup))
    if no_gate:
        alpha = 0.
    elif scratch:
        alpha = min(1., max(0., (epoch - tc['reliability_start']) / tc['reliability_ramp']))
    else:
        alpha = 1.
    model.set_reliability_strength(alpha)
    if hasattr(model, 'gate_transition') and model.config.soft_gate:
        model.set_gate_transition(1. if scratch else min(1., epoch / 4))
    return alpha


def train_epoch(model, optimizer, loader, device, tc, loss_config, max_steps):
    model.train()
    diagnostics = EpochDiagnostics()
    loss_total, seen = torch.zeros((), device=device), 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begin = time.perf_counter()
    for step, batch in enumerate(loader):
        if max_steps and step == max_steps:
            break
        raw, truth = (batch[key].to(device, non_blocking=True) for key in ('input', 'target'))
        batch_size = raw.shape[0]
        optimizer.zero_grad(set_to_none=True)
        for x, target in zip(raw.split(tc['microbatch']), truth.split(tc['microbatch'])):
            with autocast(device, tc['amp']):
                pred, aux = model(x, return_aux=True)
            structure_loss, diag = compute_loss(pred, target, x, aux, loss_config)
            (structure_loss * (len(x) / batch_size)).backward()
            diagnostics.add(diag, len(x), aux, model.config.gain_limit)
            loss_total += structure_loss.detach() * len(x)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc['grad_clip'])
        if not torch.isfinite(norm):
            raise FloatingPointError(f'Invalid gradient at optimizer step {step + 1}')
        optimizer.step()
        seen += batch_size
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - begin
    stats = diagnostics.result()
    train_loss = float(loss_total / seen)
    if not math.isfinite(train_loss):
        raise FloatingPointError('Nonfinite training loss')
    return {'train_loss': train_loss, 'train_samples': seen, 'train_seconds': elapsed,
            'train_images_s': seen / elapsed,
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved(device) / 2**20,
            **stats}


def hashed_paths(home, dataset, diagnostic):
    paths = {split: home / 'manifests' / dataset / f'{split}.csv' for split in ('train', 'val')}
    manifest_hashes = {k: sha256(p) for k, p in paths.items()}
    expected = {k: diagnostic['manifest_hashes'][f'{dataset}/{k}'][1] for k in paths}
    if manifest_hashes != expected:
        raise ValueError('Data lists differ from diagnosed manifests')
    return paths, manifest_hashes


def fixed_examples(home, dataset):
    path = home / 'results/phase_a' / dataset / 'saved/per_image.csv'
    with path.open(encoding='utf-8', newline='') as file:
        parent = list(csv.DictReader(file))
    # Choose difficult examples solely using parent records and fixed rules.
    worst = min(parent, key=lambda row: float(row['psnr_db']))
    largest_colour_error = max(parent, key=lambda row: float(row['deltae00']))
    most_detail_error = max(parent, key=lambda row: sum(float(row[f'{b}1']) for b in ('LH', 'HL', 'HH')))
    flat_error = max((row for row in parent if row['mse_flat']), key=lambda row: float(row['mse_flat']))
    input_hf_error = max(parent, key=lambda row: float(row['input_hf_sse']))
    return {row['id'] for row in (worst, largest_colour_error, most_detail_error, flat_error, input_hf_error)}


def run(args):
    cfg = protocol()
    if args.smoke and args.mode == 'scratch':
        raise ValueError('Use the screen settings for smoke checks')
    diagnostic = json.loads((args.root / 'results/phase_a/decision.json').read_text(encoding='utf-8'))
    if diagnostic['protocol_sha256'] != sha256(PROTOCOL):
        raise ValueError('Phase A used a different frozen protocol')
    paths, hashes = hashed_paths(args.root, args.dataset, diagnostic)
    parent = args.root / 'parents' / f'{args.dataset}.pt'
    parent_hash = sha256(parent)
    if parent_hash != cfg['datasets'][args.dataset]['sha256']:
        raise ValueError('Parent weight hash changed')
    tc = dict(cfg['screen'])
    tc['seed'] = args.seed
    scratch = args.mode == 'scratch'
    if scratch:
        tc.update(cfg['scratch'])
    if args.smoke:
        tc['epochs'], tc['selection_start_epoch'] = 2, 1
    tc['workers'] = args.workers
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 training requires a supported CUDA GPU')
    seed_everything(args.seed)
    ck = torch.load(parent, map_location='cpu', weights_only=True)
    mc = model_settings(ck['model_config'], args.variant, args.constant_q)
    model = build_model(mc).to(device)
    if not scratch:
        if args.variant in ('S0', 'N0'):
            model.load_state_dict(ck['model'], strict=True)
        else:
            initialize_from_parent(model, ck['model'])
    optimizer = optimizer_for(model, tc, scratch)
    loss_config = {'name': 'minimal', 'mode': 'adaptive' if args.loss == 'R3' else 'pixel', 'grad_floor': 1e-12}
    run_folder = args.output
    run_folder.mkdir(parents=True, exist_ok=True)
    state_path = run_folder / 'last.pt'
    if state_path.exists() and not args.resume:
        raise FileExistsError('Run already exists; resume or choose a fresh folder')
    train, val = [PairedDataset(str(paths[key]), side=256, geometry='resize',
                                training=key == 'train', seed=args.seed) for key in ('train', 'val')]
    if args.smoke:
        val.rows = val.rows[:4]
    validation = DataLoader(val, batch_size=4, num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)
    provenance = {'protocol_sha256': sha256(PROTOCOL), 'source_hashes': source_hashes(),
                  'manifest_hashes': hashes, 'parent_sha256': parent_hash if not scratch else None,
                  'model_template_sha256': parent_hash, 'dataset': args.dataset, 'variant': args.variant,
                  'smoke': args.smoke, 'mode': args.mode, 'model_config': mc,
                  'train_config': tc, 'loss_config': loss_config}
    write_json(run_folder / 'configuration.json', {**provenance, 'environment': environment(),
                                                   'parameters': sum(p.numel() for p in model.parameters())})
    best, history = -math.inf, []
    best_epoch = 0
    if args.resume:
        resume = torch.load(state_path, map_location='cpu', weights_only=True)
        if resume['provenance'] != provenance:
            raise ValueError('Resume changed the original source, protocol, data or config')
        model.load_state_dict(resume['model'], strict=True)
        optimizer.load_state_dict(resume['optimizer'])
        restore_rng(resume['rng'], device)
        history = resume['history']
        best, best_epoch = resume['best'], resume['best_epoch']
        if best_epoch == resume['epoch']:
            # Recover a best file missing after interruption between atomic saves.
            atomic_save(resume, run_folder / 'best.pt')
        write_rows(run_folder / 'history.csv', history)
    elif not scratch and not args.smoke:
        if args.variant == 'N0':
            model.set_reliability_strength(0.)
        evaluate(model, validation, run_folder / 'epoch_000', device, full=False)
    head = getattr(model, 'recovery_head', None)
    no_gate = args.variant == 'N0'
    for epoch in range(len(history) + 1, tc['epochs'] + 1):
        train.epoch = epoch - 1
        generator = torch.Generator().manual_seed(args.seed + epoch - 1)
        loader = DataLoader(train, batch_size=tc['batch'], shuffle=True, generator=generator,
                            num_workers=args.workers, pin_memory=True)
        alpha = set_schedule(model, optimizer, tc, epoch, scratch, no_gate)
        training = train_epoch(model, optimizer, loader, device, tc, loss_config, 2 if args.smoke else 0)
        if args.smoke and head is not None and not head.local[-1].weight.detach().count_nonzero():
            raise RuntimeError('Recovery head failed to update during CUDA BF16 smoke training')
        begin = time.perf_counter()
        validation_result = evaluate(model, validation, run_folder / f'epoch_{epoch:03d}',
                                     device, full=False)
        score = validation_result['mean']['psnr_db']
        improved = epoch >= tc['selection_start_epoch'] and score > best
        if improved:
            best, best_epoch = score, epoch
        history.append({'epoch': epoch, 'alpha': alpha, 'beta': validation_result['beta'],
                        'base_lr': optimizer.param_groups[0]['lr'],
                        'head_lr': optimizer.param_groups[1]['lr'] if len(optimizer.param_groups) == 2 else None,
                        'val_psnr_db': score, 'val_seconds': time.perf_counter() - begin, **training})
        state = {'model': model.state_dict(), 'model_config': mc, 'optimizer': optimizer.state_dict(),
                 'rng': checkpoint_rng(device), 'epoch': epoch, 'history': history, 'best': best,
                 'best_epoch': best_epoch, 'provenance': provenance}
        atomic_save(state, state_path)
        if improved:
            atomic_save(state, run_folder / 'best.pt')
        write_rows(run_folder / 'history.csv', history)
        print(f'{args.dataset} {args.variant} {args.loss} {epoch}/{tc["epochs"]}: '
              f'PSNR {score:.4f}, best {best:.4f} @ {best_epoch}, '
              f'{training["train_images_s"]:.1f} img/s, peak {training["peak_allocated_mib"]:.0f} MiB',
              flush=True)
        if args.stop_after and epoch >= args.stop_after:
            return
    weight = run_folder / 'best.pt'
    model, _ = load_checkpoint(weight, device)
    selected = evaluate(model, validation, run_folder / 'validation', device,
                        examples=() if args.smoke else fixed_examples(args.root, args.dataset))
    write_json(run_folder / 'summary.json', {'dataset': args.dataset, 'variant': args.variant,
               'mode': args.mode, 'loss': args.loss, 'seed': args.seed, 'parent_sha256': provenance['parent_sha256'],
               'completed_epochs': tc['epochs'], 'best_epoch': best_epoch, 'parameters': sum(x.numel() for x in model.parameters()),
               'best_checkpoint_sha256': sha256(weight), 'smoke': args.smoke, 'validation': selected,
               'train_images_s': sum(row['train_samples'] for row in history) / sum(row['train_seconds'] for row in history),
               'peak_allocated_mib': max(row['peak_allocated_mib'] for row in history),
               'peak_reserved_mib': max(row['peak_reserved_mib'] for row in history)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dataset', required=True, choices=list(protocol()['datasets']))
    parser.add_argument('--variant', required=True, choices=VARIANTS)
    parser.add_argument('--mode', default='screen', choices=('screen', 'scratch'))
    parser.add_argument('--loss', default='R3', choices=('R1', 'R3'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--constant-q', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
