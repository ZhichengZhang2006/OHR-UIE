"""Post hoc, fixed-EMA interventions on validation images only. No fitting."""
import csv
import json
from pathlib import Path
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from ohr_v2.data import ALL_DOMAINS, PairedDomainDataset
from ohr_v2.model import build_ohr_v2


@torch.inference_mode()
def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda")
    model = build_ohr_v2()
    ckpt = torch.load(root / "joint/best_ema.pt", map_location="cpu", weights_only=True)
    assert ckpt["epoch"] == ckpt["best_epoch"] == 159
    model.load_state_dict(ckpt["ema_model"], strict=True)
    model.eval().to(device)
    gate_input = {}

    def capture(module, args):
        gate_input["pre"] = args[1]

    model.safety_gate.register_forward_pre_hook(capture)
    rows = []
    for d in ALL_DOMAINS:
        ds = PairedDomainDataset(root / "data", d, "val")
        gen = torch.Generator().manual_seed(42000 + ALL_DOMAINS.index(d))
        for x, target, _, ids in DataLoader(ds, batch_size=16, num_workers=0):
            noise = torch.randn(x.shape, generator=gen) * (10/255) * (1 + .64 * x).sqrt()
            noisy = (x + noise).clamp(0, 1).to(device)
            x, target = x.to(device), target.to(device)
            def score(y):
                return -10 * (y.clamp(0, 1)-target).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
            full, aux = model(x, return_aux=True)
            pre = gate_input["pre"]
            dl = ((pre-x)*x.new_tensor([.2126, .7152, .0722])[None, :, None, None]).sum(1, keepdim=True)
            dc = pre-x-dl
            al, ac = aux["alpha_l"], aux["alpha_c"]
            torch.testing.assert_close(full, x + al*dl + ac*dc, atol=2e-6, rtol=1e-5)
            scores = dict(raw=score(x), full=score(full), bypass=score(pre),
                          mean_gate=score(x+al.mean((2,3),keepdim=True)*dl+ac.mean((2,3),keepdim=True)*dc),
                          shifted_gate=score(x+al.roll((128,128),(2,3))*dl+ac.roll((128,128),(2,3))*dc),
                          full_noise=score(model(noisy)))
            model.config.use_analytic_gain_noise = False
            scores["no_analytic"] = score(model(x))
            scores["no_analytic_noise"] = score(model(noisy))
            model.config.use_analytic_gain_noise = True
            for name, v in zip(ids, torch.stack(list(scores.values()),1).cpu().tolist()):
                rows.append(dict(domain=d, id=name, **dict(zip(scores, v))))
        print(d, len(ds), flush=True)

    assert len(rows) == len({(r["domain"], r["id"]) for r in rows}) == 1549
    with (out/"probe.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rng = np.random.default_rng(42)
    summary = {}
    draws = []
    for d in ALL_DOMAINS:
        a = {k:np.array([r[k] for r in rows if r["domain"] == d]) for k in scores}
        summary[d] = {k:dict(psnr=v.mean(), below_input_pct=100*(v<a["raw"]).mean())
                      for k,v in a.items() if not k.endswith("_noise")}
        for k in ("full_noise", "no_analytic_noise"):
            summary[d][k] = dict(psnr=a[k].mean())
        n = len(a["raw"])
        idx = rng.integers(n, size=(10000, n))
        draws.append({})
        for k in ("bypass", "mean_gate", "shifted_gate", "no_analytic", "no_analytic_noise"):
            y = a["full_noise" if k.endswith("_noise") else "full"]
            draws[-1][k] = (y-a[k])[idx].mean(1)
            if not k.endswith("_noise"):
                delta = (y<a["raw"]).astype(float) - (a[k]<a["raw"])
                draws[-1][k+"_risk_pp"] = 100*delta[idx].mean(1)
    macro = {k: {m: np.mean([summary[d][k][m] for d in ALL_DOMAINS]) for m in item}
             for k,item in summary[ALL_DOMAINS[0]].items()}
    cis = {k:np.percentile(np.mean([v[k] for v in draws],0),[2.5,97.5]).tolist() for k in draws[0]}
    report = dict(epoch=159,split="val",images=len(rows),precision="fp32",macro=macro,
                  full_minus_intervention_ci95=cis, domains=summary)
    (out/"probe.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(macro),json.dumps(cis))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.root,args.out)
