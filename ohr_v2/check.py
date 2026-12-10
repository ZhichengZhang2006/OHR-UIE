"""Self-check for OHR-UIE v2.0: ablations, multi-res shapes, gradients, and complexity."""

from __future__ import annotations

import torch

from .losses import OHRv2Loss
from .model import build_ohr_v2


ABLATIONS = (
    "full",
    "no_style_debias",
    "no_gain_noise",
    "spatial_mean_q",
    "no_cross_ll",
    "no_safety_gate",
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running OHR-v2.0 check on {device}")
    loss_fn = OHRv2Loss().to(device)

    for ablation in ABLATIONS:
        model = build_ohr_v2(ablation).to(device)
        params = sum(p.numel() for p in model.parameters())
        assert 250_000 <= params <= 380_000, f"{ablation} params out of [0.25M, 0.38M]: {params}"

        for shape in [(2, 3, 256, 256), (1, 3, 240, 320), (1, 3, 256, 341)]:
            x = torch.rand(shape, device=device)
            with torch.no_grad():
                y, aux = model(x, return_aux=True)
            assert y.shape == x.shape, f"Shape mismatch {y.shape} vs {x.shape}"
            assert torch.isfinite(y).all(), f"Non-finite output for {ablation} {shape}"

        # Gradient connectivity check
        model.train()
        x = torch.rand(2, 3, 256, 256, device=device)
        t = torch.rand(2, 3, 256, 256, device=device)
        y, aux = model(x, return_aux=True)
        loss, _ = loss_fn(y, t, aux)
        loss.backward()

        missing = []
        for name, p in model.named_parameters():
            if not model.config.use_cross_ll and name.startswith("cross_ll_head"):
                continue
            if not model.config.use_safety_gate and name.startswith("safety_gate"):
                continue
            if p.grad is None:
                missing.append(name)
        assert not missing, f"{ablation} missing gradients: {missing}"

        extra = ""
        if ablation == "full":
            try:
                from thop import profile

                model.eval()
                dummy = torch.randn(1, 3, 256, 256, device=device)
                macs, thop_p = profile(model, inputs=(dummy,), verbose=False)
                assert macs / 1e9 < 1.2, f"MACs exceed 1.2G: {macs/1e9:.3f}G"
                extra = f", thop={thop_p/1e6:.4f}M, MACs={macs/1e9:.4f}G"
            except ImportError:
                pass
            if device.type == "cuda":
                dummy = torch.randn(1, 3, 256, 256, device=device)
                with torch.no_grad():
                    for _ in range(15):
                        _ = model(dummy)
                    torch.cuda.synchronize()
                    times = []
                    for _ in range(50):
                        s = torch.cuda.Event(enable_timing=True)
                        e = torch.cuda.Event(enable_timing=True)
                        s.record()
                        _ = model(dummy)
                        e.record()
                        torch.cuda.synchronize()
                        times.append(s.elapsed_time(e))
                extra += f", p50={sorted(times)[len(times)//2]:.3f}ms"

        print(f"[PASS] {ablation:16s}: params={params:,} ({params/1e6:.4f}M){extra}")

    # 1-step optimization drop check
    model = build_ohr_v2("full").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    x = torch.rand(4, 3, 256, 256, device=device)
    t = (x * 0.8 + 0.1).clamp(0, 1)
    y0, aux0 = model(x, return_aux=True)
    l0, _ = loss_fn(y0, t, aux0)
    opt.zero_grad()
    l0.backward()
    opt.step()
    with torch.no_grad():
        y1, aux1 = model(x, return_aux=True)
        l1, _ = loss_fn(y1, t, aux1)
    assert float(l1) < float(l0), f"1-step loss did not decrease: {float(l0):.4f} -> {float(l1):.4f}"
    print(f"[PASS] 1-step loss drop: {float(l0):.4f} -> {float(l1):.4f}")


if __name__ == "__main__":
    main()
