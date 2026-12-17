"""Training script for OHR-UIE v2.0 (joint, LODO, single, and ablations)."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ohr.losses import ssim_box5_per_image

from .data import (
    ALL_DOMAINS,
    PairedDomainDataset,
    SourceBalancedDataset,
    build_val_loaders,
    get_active_domains,
)
from .losses import OHRv2Loss
from .model import build_ohr_v2


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.copy_(b)


@torch.inference_mode()
def validate_domains(
    model: nn.Module,
    val_loaders: Dict[str, DataLoader],
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    per_domain: Dict[str, Dict[str, float]] = {}
    for domain, loader in val_loaders.items():
        psnrs: List[float] = []
        raw_psnrs: List[float] = []
        ssims: List[float] = []
        degraded = 0
        for raw, target, _, _ in loader:
            raw_d = raw.to(device, non_blocking=True)
            targ_d = target.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                pred = model(raw_d)
            pred_c = pred.float().clamp(0.0, 1.0)
            targ_f = targ_d.float()
            raw_f = raw_d.float()

            mse_p = (pred_c - targ_f).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
            mse_r = (raw_f - targ_f).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
            p_vals = (-10.0 * mse_p.log10()).tolist()
            r_vals = (-10.0 * mse_r.log10()).tolist()
            psnrs.extend(p_vals)
            raw_psnrs.extend(r_vals)
            degraded += sum(1 for pv, rv in zip(p_vals, r_vals) if pv < rv)
            ssims.extend(ssim_box5_per_image(pred_c, targ_f).tolist())

        n = len(psnrs)
        per_domain[domain] = {
            "psnr": float(sum(psnrs) / n),
            "raw_psnr": float(sum(raw_psnrs) / n),
            "ssim_box5": float(sum(ssims) / n),
            "degradation_pct": float(100.0 * degraded / n),
        }

    macro_psnr = float(sum(v["psnr"] for v in per_domain.values()) / len(per_domain))
    macro_ssim = float(sum(v["ssim_box5"] for v in per_domain.values()) / len(per_domain))
    macro_deg = float(sum(v["degradation_pct"] for v in per_domain.values()) / len(per_domain))
    return {
        "macro_psnr": macro_psnr,
        "macro_ssim": macro_ssim,
        "macro_deg_pct": macro_deg,
        "per_domain": per_domain,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OHR-UIE v2.0")
    parser.add_argument("--mode", default="joint", choices=("joint", "lodo", "single"))
    parser.add_argument("--dataset", default=None, choices=ALL_DOMAINS)
    parser.add_argument("--held-out", default=None, choices=ALL_DOMAINS)
    parser.add_argument(
        "--ablation",
        default="full",
        choices=("full", "no_style_debias", "no_gain_noise", "spatial_mean_q", "no_cross_ll", "no_safety_gate"),
    )
    parser.add_argument("--data-root", default="/content/UnderWaterDataset")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--samples-per-domain", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-domain-rand", action="store_true")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0, help="Optional cap for quick smoke tests")
    args = parser.parse_args()
    indexed = (Path(args.data_root) / "joint_index.json").is_file()
    if indexed and args.mode != "joint":
        parser.error("The joint cache has no held-out-domain exclusion. Use joint mode only.")

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    active_domains = get_active_domains(args.mode, args.dataset, args.held_out)
    use_domain_rand = not args.no_domain_rand

    if args.mode == "single":
        train_ds = PairedDomainDataset(
            args.data_root,
            active_domains[0],
            "train",
            side=args.side,
            training=True,
            use_domain_rand=use_domain_rand,
        )
    else:
        train_ds = SourceBalancedDataset(
            args.data_root,
            active_domains,
            side=args.side,
            samples_per_domain=args.samples_per_domain,
            use_domain_rand=use_domain_rand,
            seed=args.seed,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(args.mode == "single"),
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        # Each epoch must see the new schedule set in the parent dataset.
        persistent_workers=False,
    )
    val_loaders = build_val_loaders(
        args.data_root,
        active_domains,
        side=args.side,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_ohr_v2(args.ablation).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    criterion = OHRv2Loss().to(device)
    steps_per_ep = len(train_loader) if args.max_steps_per_epoch <= 0 else min(len(train_loader), args.max_steps_per_epoch)
    total_steps = args.epochs * max(1, steps_per_ep)
    warmup_steps = max(20, int(0.05 * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        min_r = args.min_lr / args.lr
        return min_r + (1.0 - min_r) * cos

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    global_step = 0
    best_psnr = -1e9
    best_epoch = 0
    history = []

    last_path = args.run_dir / "last.pt"
    if last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"]
        global_step = ckpt["global_step"]
        best_psnr = ckpt["best_psnr"]
        best_epoch = ckpt["best_epoch"]
        history = ckpt["history"]
        print(f"Resumed {args.mode}/{args.ablation} from ep {start_epoch}, best={best_psnr:.4f}@{best_epoch}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    meta = {
        "mode": args.mode,
        "dataset": args.dataset,
        "held_out": args.held_out,
        "active_domains": active_domains,
        "ablation": args.ablation,
        "parameters": n_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "samples_per_domain": args.samples_per_domain,
        "use_domain_rand": use_domain_rand,
        "seed": args.seed,
        "arguments": vars(args) | {"run_dir": str(args.run_dir)},
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }
    (args.run_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, args.epochs):
        if isinstance(train_ds, SourceBalancedDataset):
            train_ds.set_epoch(epoch)
        t0 = time.perf_counter()
        model.train()
        running: Dict[str, float] = {}
        steps_ep = 0

        emitted = []
        for step_idx, (raw, target, domains, names) in enumerate(train_loader):
            if args.max_steps_per_epoch > 0 and step_idx >= args.max_steps_per_epoch:
                break
            if indexed:
                emitted.extend(zip(domains, names))
            raw = raw.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                pred, aux = model(raw, return_aux=True)

            loss, stats = criterion(pred, target, aux)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            global_step += 1
            eff_decay = min(args.ema_decay, float(1 + global_step) / float(10 + global_step))
            update_ema(ema_model, model, eff_decay)

            steps_ep += 1
            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v

        train_sec = time.perf_counter() - t0
        if indexed:
            expected = [(active_domains[d], train_ds.datasets[d].pairs[i][0])
                        for d, i in train_ds._schedule[:len(emitted)]]
            if emitted != expected or len(emitted) != steps_per_ep * args.batch_size:
                raise RuntimeError("DataLoader sample IDs differ from the epoch schedule")
            with (args.run_dir / "samples.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps({"epoch": epoch + 1, "samples": emitted}) + "\n")
        avg_stats = {k: v / max(1, steps_ep) for k, v in running.items()}

        should_val = (
            ((epoch + 1) % args.val_every == 0)
            or (epoch + 1 >= args.epochs - 5)
            or (epoch == 0)
        )
        if should_val:
            val_ema = validate_domains(ema_model, val_loaders, device)
            row = {
                "epoch": epoch + 1,
                "step": global_step,
                "lr": optimizer.param_groups[0]["lr"],
                **avg_stats,
                "val_macro_psnr": val_ema["macro_psnr"],
                "val_macro_ssim": val_ema["macro_ssim"],
                "val_macro_deg_pct": val_ema["macro_deg_pct"],
                "train_sec": train_sec,
            }
            for dom, d_stats in val_ema["per_domain"].items():
                row[f"val_{dom}_psnr"] = d_stats["psnr"]
            history.append(row)

            improved = val_ema["macro_psnr"] > best_psnr
            if improved:
                best_psnr = val_ema["macro_psnr"]
                best_epoch = epoch + 1

            payload = {
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "best_psnr": best_psnr,
                "best_epoch": best_epoch,
                "history": history,
                "ablation": args.ablation,
                "mode": args.mode,
                "held_out": args.held_out,
                "dataset": args.dataset,
            }
            for path in ([args.run_dir / "best_ema.pt", last_path] if improved else [last_path]):
                temp = path.with_suffix(".tmp")
                torch.save(payload, temp)
                temp.replace(path)

            with (args.run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)

            print(
                f"[{args.mode}:{args.ablation}] ep {epoch+1}/{args.epochs} loss={avg_stats['loss']:.4f} "
                f"val_macro={val_ema['macro_psnr']:.4f}/{val_ema['macro_ssim']:.4f} "
                f"deg={val_ema['macro_deg_pct']:.2f}% best={best_psnr:.4f}@{best_epoch} ({train_sec:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"[{args.mode}:{args.ablation}] ep {epoch+1}/{args.epochs} loss={avg_stats['loss']:.4f} ({train_sec:.1f}s)",
                flush=True,
            )

    summary = {
        "mode": args.mode,
        "ablation": args.ablation,
        "held_out": args.held_out,
        "dataset": args.dataset,
        "parameters": n_params,
        "epochs": args.epochs,
        "best_macro_psnr": best_psnr,
        "best_epoch": best_epoch,
        "best_ema_sha256": file_sha256(args.run_dir / "best_ema.pt"),
    }
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Training complete:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
