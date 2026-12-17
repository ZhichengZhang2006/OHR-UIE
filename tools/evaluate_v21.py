"""Compare the selected refinement with v2.0 and an equal-step continuation."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ohr_v2.data import ALL_DOMAINS, PairedDomainDataset
from ohr_v2.evaluate import (evaluate_domains, evaluate_noise_stress, evaluate_nr,
                             load_ohr_v2_ckpt)
from ohr_v2.train import file_sha256


@torch.inference_mode()
def stress(models, data, root, device):
    """Matched inputs across models. Same noise draw for each stress strength."""
    with (root / "stress.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["domain", "id", "condition", *models])
        for i, domain in enumerate(ALL_DOMAINS):
            ds = PairedDomainDataset(data, domain, "test")
            for start, (raw, target, _, ids) in enumerate(DataLoader(ds, batch_size=8)):
                idx = start * 8
                noise = torch.stack([
                    torch.randn(x.shape, generator=torch.Generator().manual_seed(10000 + idx + j))
                    for j, x in enumerate(raw)
                ])
                awgn = torch.randn(raw.shape, generator=torch.Generator().manual_seed(90000 + i*1000 + idx))
                target = target.to(device)
                for name, std in [("sigma5", 5), ("sigma10", 10), ("sigma15", 15), ("awgn10", 10)]:
                    s = std / 255
                    corruption = (awgn * s if name == "awgn10" else
                                  noise * (s**2 + (.8*s)**2 * raw).sqrt())
                    x = (raw + corruption).clamp(0, 1).to(device)
                    values = []
                    for model in models.values():
                        err = (model(x).clamp(0, 1) - target).double().square().mean((1, 2, 3))
                        values.append(-10 * err.log10())
                    for image_id, scores in zip(ids, torch.stack(values, dim=1).cpu().tolist()):
                        writer.writerow([domain, image_id, name, *scores])
            print("stress", domain, len(ds), flush=True)


def run(parent, root):
    data = parent / "data"
    device = torch.device("cuda")
    selection = json.loads((root / "refined/selection.json").read_text())
    control = json.loads((root / "control/selection.json").read_text())
    epoch = selection["best"]["epoch"]
    if epoch == 0:
        raise RuntimeError("No refinement passed the validation rule")
    paths = {"v20": parent / "joint/best_ema.pt", "refined": root / "refined" / selection["file"],
             "control": root / "control" / f"epoch{epoch}.pt"}
    if control["best"]["epoch"] not in (0, epoch):
        paths["control_selected"] = root / "control" / control["file"]
    digests = {k: file_sha256(v) for k, v in paths.items()}
    if digests["refined"] != selection["sha256"]:
        raise ValueError("Refined checkpoint differs from validation selection")
    for name in ("control", "refined"):
        protocol = json.loads((root / name / "protocol.json").read_text())
        if protocol["parent_sha256"] != digests["v20"]:
            raise ValueError("Different parent")
    (root / "test_checkpoints.json").write_text(json.dumps(digests, indent=2))
    models = {name: load_ohr_v2_ckpt(path)[0].to(device).eval() for name, path in paths.items()}
    for name, model in models.items():
        if name == "v20":
            continue
        print("Scoring", name, paths[name], flush=True)
        result = evaluate_domains(model, data, ALL_DOMAINS, device, per_image_path=root/f"{name}.csv")
        if name == "refined":
            result["non_reference"] = evaluate_nr(model, data, device)
        (root/f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    stress(models, data, root, device)
    result = evaluate_noise_stress(models["refined"], data, ["UIEB", "EUVP-d"], [0, 5, 10, 15], device)
    (root / "noise_stress.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.parent, args.root)
