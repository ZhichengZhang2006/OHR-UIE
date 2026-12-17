"""Paired analysis of OHR v2.1, the equal-step control and the v2.0 parent."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def table(path, keys):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    keyed = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != len(keyed):
        raise ValueError(f"Duplicate identifiers in {path}")
    return keyed


def summarize(folder, parent):
    clean = {"v20": table(parent / "test.csv", ("domain", "id"))}
    for k in ("refined", "control", "control_selected"):
        path = folder / f"{k}.csv"
        if k != "control_selected" or path.exists():
            clean[k] = table(path, ("domain", "id"))
    stress = table(folder / "stress.csv", ("domain", "id", "condition"))
    ids = clean["v20"].keys()
    conditions = ["sigma5", "sigma10", "sigma15", "awgn10"]
    if len(ids) != 1411 or any(v.keys() != ids for v in clean.values()):
        raise ValueError("Expected matching 1,411 image IDs")
    if stress.keys() != {(*i, c) for i in ids for c in conditions}:
        raise ValueError("Missing or unexpected stress outputs")
    domains = sorted({d for d, _ in ids})
    rng = np.random.default_rng(42)
    names = ["psnr", "ssim", "deltae00", "risk_pct", *conditions, "tail"]
    results = {}
    draws = {k: [] for k in clean}
    values = {k: [] for k in clean}
    for d in domains:
        keys = sorted(i for i in ids if i[0] == d)
        n = len(keys)
        worst = int(np.ceil(n / 10))
        raw = np.array([float(clean["v20"][i]["raw_psnr_db"]) for i in keys])
        idx = rng.integers(n, size=(10000, n), dtype=np.int32)
        result = {"n": n}
        risk = {}
        for key, data in clean.items():
            np.testing.assert_allclose([float(data[i]["raw_psnr_db"]) for i in keys], raw, atol=1e-5)
            scores = np.array([[float(data[i][k]) for k in ("psnr_db", "ssim_gaussian11", "deltae00")]
                               for i in keys])
            noisy = np.array([[float(stress[(*i, c)][key]) for c in conditions] for i in keys])
            change = scores[:, 0] - raw
            risk[key] = change < 0
            matrix = np.column_stack([scores, 100. * risk[key], noisy])
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite values in {d} {key}")
            tail = np.sort(change)[:worst].mean()
            row = np.append(matrix.mean(0), tail)
            values[key].append(row)
            draws[key].append(np.column_stack(
                [v[idx].mean(1) for v in matrix.T] +
                [np.partition(change[idx], worst-1, axis=1)[:, :worst].mean(1)]))
            result[key] = dict(zip(names, row.tolist()), harmed=int(risk[key].sum()))
        result["rescued"] = int((risk["v20"] & ~risk["refined"]).sum())
        result["newly_harmed"] = int((~risk["v20"] & risk["refined"]).sum())
        results[d] = result
    means = {k: np.mean(v, axis=0) for k, v in values.items()}
    macro = {k: dict(zip(names, row.tolist())) for k, row in means.items()}
    diffs = {}
    for key in means:
        if key == "refined":
            continue
        diff = means["refined"] - means[key]
        boot = np.mean(draws["refined"], axis=0) - np.mean(draws[key], axis=0)
        intervals = np.percentile(boot, [2.5, 97.5], axis=0).T
        diffs[key] = {k: [float(v), *ci.tolist()] for k, v, ci in zip(names, diff, intervals)}
    summary = dict(macro=macro, refined_minus_reference_estimate_ci95=diffs,
                   domains=results, bootstrap_draws=10000, seed=42)
    (folder / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(macro, indent=2), json.dumps(diffs, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    summarize(args.folder, args.parent)
