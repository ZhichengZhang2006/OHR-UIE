"""Risk-aware joint fine-tuning of a locked OHR-v2 EMA and a matched continuation."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ALL_DOMAINS, SourceBalancedDataset, build_val_loaders
from .losses import OHRv2Loss
from .model import build_ohr_v2
from .train import file_sha256, seed_all, update_ema


def relative_harm(pred, raw, target):
    """Penalize excess log MSE only on examples made worse than the observation."""
    def log_error(x):
        return (x.float().clamp(0, 1).sub(target).square().mean((1, 2, 3)) + 1e-4).log()

    return (log_error(pred) - log_error(raw)).relu().mean()


def augment(x, target, control):
    """Keep the same geometry in both arms. Draw photometric changes separately."""
    def draw(c=1):
        return torch.rand(len(x), c, 1, 1, device=x.device)

    p = draw()
    if control:
        # Batched equivalent of the original v2 domain randomization.
        cast = (draw(3) * 2 - 1) * x.new_tensor([.26, .20, .20])[None, :, None, None]
        base = (x * cast.exp()).clamp(0, 1)
        std = ((draw() * .022).square() + (draw() * .020).square() * base).sqrt()
        return torch.where(p < .35, (base + torch.randn_like(x) * std).clamp(0, 1), x)

    # 72% original, 25% noisy, 3% close to the training reference.
    # Vary read and shot components independently of the validation noise generator.
    read = (2 + draw() * 15) / 255
    shot = (0.4 + draw() * .8) * read
    noisy = x + torch.randn_like(x) * (read.square() + shot.square() * x).sqrt()
    near = target + (.05 + .25 * draw()) * (x - target)
    return torch.where(p < .25, noisy.clamp(0, 1), torch.where(p < .28, near, x))


@torch.inference_mode()
def validate(model, loaders, device):
    per_domain = {}
    for i, (domain, loader) in enumerate(loaders.items()):
        gen = torch.Generator().manual_seed(42000 + i)
        rows = []
        for x, target, _, _ in loader:
            noise = torch.randn(x.shape, generator=gen) * (10 / 255) * (1 + .64 * x).sqrt()
            noisy = (x + noise).clamp(0, 1).to(device)
            x, target = x.to(device), target.to(device)

            def psnr(y):
                return -10 * (y.clamp(0, 1) - target).square().mean((1, 2, 3)).clamp_min(1e-12).log10()

            rows.append(torch.stack([psnr(x), psnr(model(x)), psnr(model(noisy))], 1).cpu())
        raw, clean, noisy = torch.cat(rows).double().T
        change = clean - raw
        per_domain[domain] = dict(clean=clean.mean().item(), noise=noisy.mean().item(),
                                  risk=100 * (change < 0).double().mean().item(),
                                  tail=change.sort().values[:math.ceil(len(change) / 10)].mean().item())
    result = {k: float(np.mean([row[k] for row in per_domain.values()]))
              for k in ("clean", "noise", "risk", "tail")}
    result["domains"] = per_domain
    return result


def utility(row):
    return row["clean"] + .20 * row["noise"] + .10 * row["tail"] - .05 * row["risk"]


def train(args):
    seed_all(args.seed)
    device = torch.device("cuda")
    root = args.parent
    data = root / "data"
    audit = json.loads((data / "verification.json").read_text())
    if any(audit["exact_rgb_overlap"].values()) or not (data / "joint_index.json").exists():
        raise ValueError("Expected the verified joint index")
    parent = root / "joint/best_ema.pt"
    digest = file_sha256(parent)
    if digest != json.loads((root / "joint/summary.json").read_text())["best_ema_sha256"]:
        raise ValueError("Unexpected parent checkpoint")
    model = build_ohr_v2()
    model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True)["ema_model"])
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    train_set = SourceBalancedDataset(data, ALL_DOMAINS, samples_per_domain=512,
                                      use_domain_rand=False, seed=args.seed)
    loader = DataLoader(train_set, batch_size=16, num_workers=2, pin_memory=True,
                        generator=torch.Generator().manual_seed(args.seed))
    val = build_val_loaders(data, ALL_DOMAINS, num_workers=0)
    loss_fn = OHRv2Loss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=1e-4)
    steps = len(loader) * 16
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=3e-6)
    out = args.output / args.arm
    out.mkdir(parents=True, exist_ok=False)
    control = args.arm == "control"
    meta = dict(arm=args.arm, parent_sha256=digest, seed=args.seed, steps=steps, epochs=16,
                batch=16, samples_per_domain=512, risk_weight=0 if control else .06)
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))
    history = []

    def record(epoch):
        row = validate(ema, val, device)
        row.update(epoch=epoch, score=utility(row))
        history.append(row)
        print(args.arm, {k: v for k, v in row.items() if k != "domains"}, flush=True)
        (out / "validation.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        state = dict(ema_model=ema.state_dict(), epoch=epoch, ablation="full", refinement=meta)
        torch.save(state, out / f"epoch{epoch}.pt")

    record(0)
    for epoch in range(1, 17):
        train_set.set_epoch(epoch)
        emitted, losses = [], []
        for x, target, domains, ids in loader:
            emitted.extend(zip(domains, ids))
            target = target.to(device)
            x = augment(x.to(device), target, control)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, aux = model(x, return_aux=True)
            loss, _ = loss_fn(pred, target, aux)
            if not control:
                loss = loss + meta["risk_weight"] * relative_harm(pred, x, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            update_ema(ema, model, .99)
            losses.append(loss.item())
        expected = [(ALL_DOMAINS[d], train_set.datasets[d].pairs[j][0]) for d, j in train_set._schedule]
        if emitted != expected:
            raise RuntimeError("Sampling mismatch")
        print(args.arm, epoch, "loss", float(np.mean(losses)), flush=True)
        if epoch % 4 == 0:
            record(epoch)
    # Use the same rule on both arms, including the option of retaining v2.
    base = history[0]
    eligible = [row for row in history if row["clean"] >= base["clean"] - .03
                and row["risk"] <= base["risk"] + .1]
    best = max(eligible, key=utility)
    path = out / f"epoch{best['epoch']}.pt"
    (out / "selection.json").write_text(json.dumps(dict(best=best, file=path.name,
                                                        sha256=file_sha256(path)), indent=2))
    print("selected", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=("control", "refined"))
    parser.add_argument("--seed", type=int, default=43)
    train(parser.parse_args())
