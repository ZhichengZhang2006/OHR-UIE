"""Check the full 160-epoch v2 joint run and compare with the locked v1.6 test."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read_table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def keyed(path):
    rows = read_table(path)
    result = {(r["domain"], r["id"]): r for r in rows}
    if len(result) != 1411 or len(rows) != len(result):
        raise ValueError(f"Incomplete or duplicate test records in {path}")
    return result


def coverage(root, dest):
    data = json.loads((root / "data/joint_index.json").read_text())
    eligible = {d: {i for i, _ in rows} for d, rows in data["splits"]["train"].items()}
    used = {d: set() for d in eligible}
    last = {}
    with (root / "joint/samples.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            last[row["epoch"]] = row["samples"]
    if sorted(last) != list(range(1, 161)):
        raise ValueError("Missing sampling records")
    for samples in last.values():
        if Counter(d for d, _ in samples) != {d: 1024 for d in eligible}:
            raise ValueError("Unexpected per-epoch sampling counts")
        for domain, name in samples:
            used[domain].add(name)
    if used != eligible:
        raise ValueError("Incomplete training coverage")
    result = dict(epochs=len(last), per_domain_exposures=160*1024,
                  unique_training_pairs={d: len(s) for d, s in used.items()})
    dest.write_text(json.dumps(result, indent=2))


def compare(folder):
    baseline = keyed(folder / "v16_locked_test.csv")
    trial = keyed(folder / "test.csv")
    test = json.loads((folder / "test.json").read_text())
    if trial.keys() != baseline.keys():
        raise ValueError("Test identifiers do not match")
    rng = np.random.default_rng(42)
    domains = {}
    draws = []
    metrics = ["psnr_db", "ssim_gaussian11", "deltae00", "degradation_pct"]
    values = []
    for d, expected in test["full_reference"].items():
        ids = sorted(k for k in trial if k[0] == d)
        if len(ids) != expected["count"]:
            raise ValueError(d)
        raw = np.array([float(trial[k]["raw_psnr_db"]) for k in ids])
        def matrix(records):
            v = np.array([[float(records[k][name]) for name in metrics[:3]] for k in ids])
            return np.column_stack([v, 100.0 * (v[:, 0] < raw)])
        old, new = matrix(baseline), matrix(trial)
        np.testing.assert_allclose(new.mean(0), [expected[m] for m in metrics], atol=1e-8)
        delta = new - old
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite paired score")
        idx = rng.integers(0, len(ids), (10000, len(ids)))
        draws.append(np.column_stack([delta[:, j][idx].mean(1) for j in range(4)]))
        values.append(np.stack([old.mean(0), new.mean(0), delta.mean(0)]))
        domains[d] = {
            "n": len(ids), "mean_difference": dict(zip(metrics, delta.mean(0).tolist())),
            "psnr_ci95": np.percentile(draws[-1][:, 0], [2.5, 97.5]).tolist(),
            "improved_vs_v16": int((delta[:, 0] > 0).sum()),
            "below_raw_v2": int((new[:, 3] > 0).sum()),
            "newly_below_raw": int((delta[:, 3] > 0).sum()),
            "rescued": int((delta[:, 3] < 0).sum()),
        }
    macro = np.mean(values, axis=0)
    np.testing.assert_allclose(macro[1], [test["macro"][m] for m in metrics], atol=1e-8)
    ci = np.percentile(np.mean(draws, axis=0), [2.5, 97.5], axis=0).T
    summary = {k: dict(zip(metrics, row.tolist())) for k, row in zip(
        ["v16", "v2", "v2_minus_v16", "paired_image_ci95"], [*macro, ci])}
    result = dict(domains=domains, macro=summary, bootstrap_draws=10000, seed=42)
    (folder / "comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--run-root", type=Path, help="Also verify training sample logs on the server")
    args = p.parse_args()
    if args.run_root:
        coverage(args.run_root, args.folder / "coverage.json")
    compare(args.folder)
