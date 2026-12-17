"""Comprehensive evaluation for OHR-UIE v2.0.

Reports:
1. 5-domain FR metrics (PSNR, Gaussian11 SSIM, Box5 SSIM, dE00, Degradation %, Worst-10% dPSNR).
2. Heteroscedastic / AWGN noise stress test on UIEB & EUVP-d (sigma in {0, 5, 10, 15}/255).
3. Physics interpretability stats (corr(log(G_R), q_1_R), alpha_L/alpha_C means & risk contrast).
4. Non-reference transfer on U45 & CH60 (UCIQE-LabUnit-v1, Gray Entropy, UIQM).
5. Efficiency (Params, thop MACs, GPU latency).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import ndimage
import torch
from torch.utils.data import DataLoader

from ohr.metrics import no_reference_metrics, paired_metrics

from .data import ALL_DOMAINS, NonRefDomainDataset, PairedDomainDataset
from .model import build_ohr_v2


def compute_uiqm(pred_hwc: np.ndarray) -> float:
    image = np.clip(pred_hwc, 0.0, 1.0).astype(np.float64) * 255.0
    diffs = [image[..., 0] - image[..., 1], 0.5 * (image[..., 0] + image[..., 1]) - image[..., 2]]
    means, vars_ = [], []
    for v in diffs:
        flat = np.sort(v.ravel())
        trim = int(len(flat) * 0.1)
        sub = flat[trim:-trim] if trim > 0 and 2 * trim < len(flat) else flat
        m = float(sub.mean())
        means.append(m)
        vars_.append(float(np.mean((v - m) ** 2)))
    uicm = -0.0268 * float(np.linalg.norm(means)) + 0.1586 * float(np.sqrt(sum(vars_)))

    h, w = image.shape[:2]
    bh, bw = h // 8, w // 8
    uism = 0.0
    for ch, wt in zip(image.transpose(2, 0, 1), (0.299, 0.587, 0.114)):
        gx = ndimage.sobel(ch, axis=1)
        gy = ndimage.sobel(ch, axis=0)
        edge = np.hypot(gx, gy) * ch
        blocks = edge[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8)
        hi = np.maximum(blocks.max(axis=(1, 3)), 1.0)
        lo = np.maximum(blocks.min(axis=(1, 3)), 1.0)
        valid = hi > lo
        eme = 2.0 * np.where(valid, np.log(hi / lo), 0.0).mean()
        uism += wt * float(eme)

    blocks_rgb = image[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8, 3)
    hi_c = blocks_rgb.max(axis=(1, 3, 4))
    lo_c = blocks_rgb.min(axis=(1, 3, 4))
    ratio = (hi_c - lo_c) / (hi_c + lo_c + 1e-12)
    uiconm = -float(np.where(ratio > 0.0, ratio * np.log(ratio + 1e-12), 0.0).mean())
    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)


def load_ohr_v2_ckpt(ckpt_path: Path, ablation: Optional[str] = None, use_raw: bool = False):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ab = ablation or ckpt.get("ablation", "full")
    model = build_ohr_v2(ab)
    state = ckpt["model"] if (use_raw and "model" in ckpt) else ckpt.get("ema_model", ckpt.get("model", ckpt))
    model.load_state_dict(state, strict=True)
    return model, ab


@torch.inference_mode()
def evaluate_domains(
    model,
    data_root: Path,
    domains: Sequence[str],
    device: torch.device,
    side: int = 256,
    max_images: int = 0,
    per_image_path: Optional[Path] = None,
) -> Dict[str, object]:
    model.eval()
    records = []
    per_domain: Dict[str, Dict[str, float]] = {}

    corr_samples_gr: List[float] = []
    corr_samples_qr: List[float] = []
    alpha_l_means: List[float] = []
    alpha_c_means: List[float] = []
    alpha_l_risk_means: List[float] = []

    for dom in domains:
        ds = PairedDomainDataset(data_root, dom, "test", side=side, training=False)
        loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
        psnrs, raw_psnrs, ssim_g11, ssim_b5, de00s = [], [], [], [], []
        seen = 0
        for raw, target, _, names in loader:
            raw_d = raw.to(device)
            pred, aux = model(raw_d, return_aux=True)
            pred_c = pred.float().clamp(0.0, 1.0)
            pred_np = pred_c.cpu().numpy().transpose(0, 2, 3, 1)
            targ_np = target.numpy().transpose(0, 2, 3, 1)
            raw_np = raw.numpy().transpose(0, 2, 3, 1)

            # Collect physics correlations on level-1 red channel
            g_r = aux["gain_full"][:, 0].flatten().cpu().numpy()
            q1_r = torch.nn.functional.interpolate(
                aux["q_maps"][0].mean(dim=1)[:, 0:1], size=raw.shape[-2:], mode="bilinear", align_corners=False
            )[:, 0].flatten().cpu().numpy()
            step = max(1, len(g_r) // 512)
            corr_samples_gr.extend(np.log(np.clip(g_r[::step], 1e-4, 100.0)).tolist())
            corr_samples_qr.extend(q1_r[::step].tolist())

            al = aux["alpha_l"][:, 0].cpu().numpy()
            ac = aux["alpha_c"][:, 0].cpu().numpy()
            alpha_l_means.append(float(al.mean()))
            alpha_c_means.append(float(ac.mean()))
            raw_gray = raw_d.mean(dim=1).cpu().numpy()
            dark_mask = raw_gray < np.percentile(raw_gray, 20)
            if dark_mask.any():
                alpha_l_risk_means.append(float(al[dark_mask].mean()))

            for name, p_i, t_i, r_i in zip(names, pred_np, targ_np, raw_np):
                m_pred = paired_metrics(p_i, t_i)
                m_raw = paired_metrics(r_i, t_i)
                records.append({"domain": dom, "id": name, **m_pred,
                                **{"raw_" + k: v for k, v in m_raw.items()}})
                psnrs.append(m_pred["psnr_db"])
                raw_psnrs.append(m_raw["psnr_db"])
                ssim_g11.append(m_pred["ssim_gaussian11"])
                ssim_b5.append(m_pred["ssim_box5"])
                de00s.append(m_pred["deltae00"])
                seen += 1
                if max_images > 0 and seen >= max_images:
                    break
            if max_images > 0 and seen >= max_images:
                break

        deltas = np.array(psnrs) - np.array(raw_psnrs)
        worst_k = max(1, int(np.ceil(0.10 * len(deltas))))
        worst10 = float(np.sort(deltas)[:worst_k].mean())
        deg_pct = float(100.0 * np.mean(deltas < 0.0))
        per_domain[dom] = {
            "count": len(psnrs),
            "raw_psnr": float(np.mean(raw_psnrs)),
            "psnr_db": float(np.mean(psnrs)),
            "delta_psnr": float(np.mean(deltas)),
            "ssim_gaussian11": float(np.mean(ssim_g11)),
            "ssim_box5": float(np.mean(ssim_b5)),
            "deltae00": float(np.mean(de00s)),
            "degradation_pct": deg_pct,
            "worst10_delta_psnr": worst10,
        }
        print(
            f"[FR {dom}] PSNR={per_domain[dom]['psnr_db']:.4f} (raw={per_domain[dom]['raw_psnr']:.4f}) "
            f"SSIM_g11={per_domain[dom]['ssim_gaussian11']:.4f} SSIM_b5={per_domain[dom]['ssim_box5']:.4f} "
            f"dE00={per_domain[dom]['deltae00']:.3f} deg={deg_pct:.2f}%",
            flush=True,
        )

    macro = {
        "psnr_db": float(np.mean([v["psnr_db"] for v in per_domain.values()])),
        "ssim_gaussian11": float(np.mean([v["ssim_gaussian11"] for v in per_domain.values()])),
        "ssim_box5": float(np.mean([v["ssim_box5"] for v in per_domain.values()])),
        "deltae00": float(np.mean([v["deltae00"] for v in per_domain.values()])),
        "degradation_pct": float(np.mean([v["degradation_pct"] for v in per_domain.values()])),
    }
    corr_val = float(np.corrcoef(corr_samples_gr, corr_samples_qr)[0, 1]) if len(corr_samples_gr) > 10 else 0.0
    physics = {
        "corr_logG_R_vs_q1_R": corr_val,
        "alpha_l_mean": float(np.mean(alpha_l_means)),
        "alpha_c_mean": float(np.mean(alpha_c_means)),
        "alpha_l_dark20_mean": float(np.mean(alpha_l_risk_means)) if alpha_l_risk_means else float("nan"),
    }
    if per_image_path is not None:
        per_image_path.parent.mkdir(parents=True, exist_ok=True)
        with per_image_path.open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return {"per_domain": per_domain, "macro": macro, "physics": physics}


@torch.inference_mode()
def evaluate_noise_stress(
    model,
    data_root: Path,
    domains: Sequence[str],
    sigmas_255: Sequence[float],
    device: torch.device,
    side: int = 256,
    max_images: int = 0,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    model.eval()
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for dom in domains:
        ds = PairedDomainDataset(data_root, dom, "test", side=side, training=False)
        out[dom] = {}
        for s255 in sigmas_255:
            sigma = float(s255) / 255.0
            psnrs, ssims_g11 = [], []
            limit = len(ds) if max_images <= 0 else min(len(ds), max_images)
            for idx in range(limit):
                raw, target, _, _ = ds[idx]
                if sigma > 0:
                    gen = torch.Generator().manual_seed(10000 + idx)
                    # Heteroscedastic underwater shot + read noise
                    std_map = torch.sqrt(torch.tensor(sigma ** 2) + (0.8 * sigma) ** 2 * raw.clamp(0, 1))
                    noise = torch.randn(raw.shape, generator=gen) * std_map
                    noisy = (raw + noise).clamp(0.0, 1.0)
                else:
                    noisy = raw
                pred = model(noisy.unsqueeze(0).to(device)).float().clamp(0.0, 1.0)[0].cpu().numpy().transpose(1, 2, 0)
                m = paired_metrics(pred, target.numpy().transpose(1, 2, 0))
                psnrs.append(m["psnr_db"])
                ssims_g11.append(m["ssim_gaussian11"])
            out[dom][f"sigma_{int(s255)}"] = {
                "psnr_db": float(np.mean(psnrs)),
                "ssim_gaussian11": float(np.mean(ssims_g11)),
            }
            print(f"[NoiseStress {dom} sigma={s255}] PSNR={np.mean(psnrs):.4f} SSIM_g11={np.mean(ssims_g11):.4f}", flush=True)
    return out


@torch.inference_mode()
def evaluate_nr(model, data_root: Path, device: torch.device, max_images: int = 0) -> Dict[str, Dict[str, float]]:
    model.eval()
    results = {}
    for ds_name in ("U45", "CH60"):
        ds = NonRefDomainDataset(data_root, ds_name, side=256, resize_square=True)
        limit = len(ds) if max_images <= 0 else min(len(ds), max_images)
        uciqes, ents, uiqms, clips = [], [], [], []
        for idx in range(limit):
            raw, _ = ds[idx]
            pred = model(raw.unsqueeze(0).to(device)).float().clamp(0.0, 1.0)[0].cpu().numpy().transpose(1, 2, 0)
            nr = no_reference_metrics(pred)
            uciqes.append(nr["uciqe_lab_unit_v1"])
            ents.append(nr["entropy_gray256"])
            clips.append(nr["clipped_fraction"])
            uiqms.append(compute_uiqm(pred))
        results[ds_name] = {
            "count": limit,
            "uciqe": float(np.mean(uciqes)),
            "entropy": float(np.mean(ents)),
            "uiqm": float(np.mean(uiqms)),
            "clipped_fraction": float(np.mean(clips)),
        }
        print(f"[NR {ds_name}] UCIQE={results[ds_name]['uciqe']:.4f} Entropy={results[ds_name]['entropy']:.4f} UIQM={results[ds_name]['uiqm']:.4f}", flush=True)
    return results


@torch.inference_mode()
def benchmark_efficiency(model, device: torch.device) -> Dict[str, float]:
    from thop import profile

    model.eval()
    dummy = torch.randn(1, 3, 256, 256, device=device)
    # Some THOP versions omit affine parameters of normalization layers.
    params = sum(p.numel() for p in model.parameters())
    macs, _ = profile(model, inputs=(dummy,), verbose=False)
    for _ in range(15):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(60):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model(dummy)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        p50_ms = float(np.median(times))
    else:
        t0 = time.perf_counter()
        _ = model(dummy)
        p50_ms = float((time.perf_counter() - t0) * 1000.0)

    return {
        "params": int(params),
        "params_M": float(params / 1e6),
        "macs_G": float(macs / 1e9),
        "latency_p50_ms": p50_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OHR-UIE v2.0")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/content/UnderWaterDataset"))
    parser.add_argument("--domains", nargs="+", default=list(ALL_DOMAINS))
    parser.add_argument("--stress-domains", nargs="+", default=["UIEB", "EUVP-d"])
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--skip-nr", action="store_true")
    parser.add_argument("--ablation", default=None)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ab = load_ohr_v2_ckpt(args.ckpt, ablation=args.ablation)
    model = model.to(device)

    eff = benchmark_efficiency(model, device)
    fr = evaluate_domains(model, args.data_root, args.domains, device, max_images=args.max_images,
                          per_image_path=args.out.with_suffix(".csv"))
    stress = (
        {}
        if args.skip_stress
        else evaluate_noise_stress(model, args.data_root, args.stress_domains, (0, 5, 10, 15), device, max_images=args.max_images)
    )
    nr = {} if args.skip_nr else evaluate_nr(model, args.data_root, device, max_images=args.max_images)

    payload = {
        "ablation": ab,
        "efficiency": eff,
        "full_reference": fr["per_domain"],
        "macro": fr["macro"],
        "physics": fr["physics"],
        "noise_stress": stress,
        "non_reference": nr,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")

    lines = [
        f"# OHR-UIE v2.0 Evaluation ({ab})",
        "",
        f"- Params: {eff['params_M']:.4f}M ({eff['params']:,}) | MACs: {eff['macs_G']:.4f}G | Latency p50: {eff['latency_p50_ms']:.3f}ms",
        f"- Macro PSNR: {fr['macro']['psnr_db']:.4f} dB | SSIM(G11): {fr['macro']['ssim_gaussian11']:.4f} | dE00: {fr['macro']['deltae00']:.3f} | Degradation: {fr['macro']['degradation_pct']:.2f}%",
        f"- Physics: corr(logG_R, q1_R) = {fr['physics']['corr_logG_R_vs_q1_R']:.4f} | alpha_L = {fr['physics']['alpha_l_mean']:.4f} | alpha_C = {fr['physics']['alpha_c_mean']:.4f}",
        "",
        "| Domain | Count | Raw PSNR | PSNR | dPSNR | SSIM(G11) | SSIM(Box5) | dE00 | Deg(%) | Worst10% dPSNR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom, d in fr["per_domain"].items():
        lines.append(
            f"| {dom} | {d['count']} | {d['raw_psnr']:.4f} | {d['psnr_db']:.4f} | {d['delta_psnr']:+.4f} | "
            f"{d['ssim_gaussian11']:.4f} | {d['ssim_box5']:.4f} | {d['deltae00']:.3f} | {d['degradation_pct']:.2f}% | {d['worst10_delta_psnr']:+.4f} |"
        )
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
