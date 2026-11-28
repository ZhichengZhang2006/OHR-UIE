"""Run the 16-epoch, two-dataset OHR-Small loss screening matrix."""
import argparse
import csv
import json
import msvcrt
import os
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import median

import yaml

from ohr.runtime import sha256

DATASETS = ("UIEB", "EUVP-d")
RECIPES = {
    "R0_original": None,
    "R1_pixel": {"name": "minimal", "mode": "pixel"},
    "R2_fixed_two": {"name": "minimal", "mode": "fixed", "ssim": 0.2},
    "R3_adaptive_two": {"name": "minimal", "mode": "adaptive", "grad_floor": 1e-12},
}
CONFIG = Path("configs/loss_minimal")
RUNS = Path("runs/loss_minimal")
OUT = Path("reports/loss_minimal")
EPOCHS = 16
WATCH = OUT / "status.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.15)


def status(stage, completed, dataset=None, arm=None):
    publish(WATCH, dict(pid=os.getpid(), stage=stage, completed=completed,
                        count=len(DATASETS)*len(RECIPES), dataset=dataset, arm=arm,
                        epochs=EPOCHS, updated=datetime.now().astimezone().isoformat()))


def setup():
    prepared = {}
    for dataset in DATASETS:
        base = yaml.safe_load((Path("configs/local") / f"{dataset}_initial.yaml").read_text(encoding="utf-8"))
        selection = read_json(Path("runs/train") / dataset / "selection.json")
        parent = Path(selection["selection"]) / "best.pt"
        parent_hash = sha256(parent)
        if parent_hash != selection["checkpoint_sha256"]:
            raise ValueError(f"{dataset} parent checkpoint hash differs from selection")
        base["train"].update(epochs=EPOCHS, lr=4e-5, min_lr=1e-5, warmup_epochs=0,
                             reliability_start=0, reliability_ramp=1, selection_start_epoch=1, amp="bf16")
        configs = {}
        for arm, loss in RECIPES.items():
            derived = deepcopy(base)
            if loss is not None:
                derived["loss"] = loss
            derived["run_dir"] = (RUNS / dataset / arm).as_posix()
            config = CONFIG / dataset / f"{arm}.yaml"
            config.parent.mkdir(parents=True, exist_ok=True)
            if config.exists():
                if derived != yaml.safe_load(config.read_text(encoding="utf-8")):
                    raise ValueError(f"Existing controlled configuration differs: {config}")
            else:
                config.write_text(yaml.safe_dump(derived, sort_keys=False), encoding="utf-8")
            configs[arm] = config.as_posix()
        prepared[dataset] = dict(checkpoint=parent.as_posix(), checkpoint_sha256=parent_hash,
                                 manifests={key: base["data"][f"{key}_manifest"] for key in ("train", "val")},
                                 manifest_hashes={key: sha256(base["data"][f"{key}_manifest"])
                                                  for key in ("train", "val")},
                                 configs=configs)
    publish(OUT / "protocol.json", dict(epochs=EPOCHS, datasets=prepared, selection="validation PSNR"))
    return prepared


def call(log, *arguments):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{datetime.now().isoformat()}  {subprocess.list2cmdline(list(map(str, arguments)))}\n")
        stream.flush()
        proc = subprocess.Popen([sys.executable, "-u", *map(str, arguments)], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            stream.write(line)
            stream.flush()
            print(line, end="", flush=True)
        if proc.wait():
            raise RuntimeError(f"Process exited {proc.returncode}: {log}")


def score(directory, checkpoint, manifest):
    validation = directory / "validation"
    summary = validation / "summary.json"
    if not summary.exists():
        call(directory / "validation.log", "evaluate.py", "--checkpoint", checkpoint,
             "--manifest", manifest, "--output", validation, "--device", "cuda",
             "--amp", "off", "--geometry", "resize", "--side", "256", "--diagnostics")
    result = read_json(summary)
    if (result["checkpoint_sha256"] != sha256(checkpoint) or result["manifest_sha256"] != sha256(manifest)
            or result["checkpoint_is_smoke_test"]):
        raise ValueError(f"Validation result provenance mismatch: {directory}")
    return result


def train(dataset, arm, info):
    run = RUNS / dataset / arm
    run.mkdir(parents=True, exist_ok=True)
    summary = run / "summary.json"
    if not summary.is_file() or read_json(summary)["completed_epochs"] < EPOCHS:
        last = run / "last.pt"
        init = ["--resume", last] if last.exists() else ["--init", info["checkpoint"]]
        call(run / "train.log", "train_minimal.py", "--config", info["configs"][arm], "--device", "cuda", *init)
    result = read_json(summary)
    meta = read_json(run / "metadata.json")
    with (run / "history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    diagnostic = [json.loads(line) for line in (run / "loss_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()]
    if (result["completed_epochs"] != EPOCHS or result["smoke_test"]
            or [int(row["epoch"]) for row in history] != list(range(1, EPOCHS+1))
            or [row["epoch"] for row in diagnostic] != list(range(1, EPOCHS+1))
            or any(row["samples"] != meta["train_count"] for row in diagnostic)
            or any(float(row["reliability_strength"]) != 1 for row in history)
            or meta["parent_sha256"] != info["checkpoint_sha256"]
            or meta["manifest_hashes"] != {f"{key}_manifest": h for key,h in info["manifest_hashes"].items()}):
        raise ValueError(f"Incomplete or incomparable run: {run}")
    result.update(median_train_images_s=median(float(row["train_images_s"]) for row in history),
                  peak_reserved_mib=max(float(row["peak_reserved_mib"]) for row in history),
                  train_count=meta["train_count"], validation_count=meta["validation_count"],
                  parent_sha256=meta["parent_sha256"], last_diagnostics=diagnostic[-1])
    return run, result


def report(results):
    publish(OUT / "results.json", results)
    lines = ["# OHR-Small 损失精简筛选", "",
             "两套数据各四组，种子 42。每组从该数据集同一父权重开始，以 4e-5 至 1e-5 的余弦日程微调 16 轮。"
             "验证表使用每组最高验证 PSNR 对应的同一权重。SSIM 使用 Gaussian11。", "",
             "| 数据集 | 组别 | 选中轮次 | PSNR（dB） | SSIM | ΔE00 | 训练张/秒 | 峰值保留显存（MiB） |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, arms in results.items():
        for arm, record in arms.items():
            score = record["validation"]["mean"]
            lines.append(f"| {dataset} | {arm} | {record.get('best_epoch', '父权重')} | {score['psnr_db']:.4f} | "
                         f"{score['ssim_gaussian11']:.5f} | {score['deltae00']:.4f} | "
                         f"{record.get('median_train_images_s', float('nan')):.1f} | "
                         f"{record.get('peak_reserved_mib', float('nan')):.0f} |")
    lines.extend(["", "## 配方对照", "",
                  "| 数据集 | R1 − R0 PSNR | R2 − R1 PSNR | R3 − R2 PSNR | R3 − R2 SSIM | R3 − R2 ΔE00 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for dataset, arms in results.items():
        if not all(arm in arms for arm in RECIPES):
            continue
        r0, r1, r2, r3 = [arms[arm]["validation"]["mean"] for arm in RECIPES]
        lines.append(f"| {dataset} | {r1['psnr_db']-r0['psnr_db']:+.4f} | "
                     f"{r2['psnr_db']-r1['psnr_db']:+.4f} | {r3['psnr_db']-r2['psnr_db']:+.4f} | "
                     f"{r3['ssim_gaussian11']-r2['ssim_gaussian11']:+.5f} | {r3['deltae00']-r2['deltae00']:+.4f} |")
    lines.extend(["", "逐轮诊断与最佳权重位于各运行目录。范数比和余弦在无定义样本上记 0，配合有效样本比例读取。"
                    "这是同父权重、单种子验证筛选，从头训练、多种子、独立测试和下游表现仍待验证。", ""])
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(prepared):
    completed, results = [], {}
    for dataset, info in prepared.items():
        results[dataset] = {}
        for arm in RECIPES:
            status("training", completed, dataset, arm)
            run, metrics = train(dataset, arm, info)
            status("validating", completed, dataset, arm)
            metrics["validation"] = score(run, run / "best.pt", info["manifests"]["val"])
            if abs(metrics["validation"]["mean"]["psnr_db"] - metrics["best_validation_psnr_db"]) > 0.002:
                raise ValueError(f"Best training PSNR did not reproduce for {dataset}/{arm}")
            results[dataset][arm] = metrics
            completed.append(f"{dataset}/{arm}")
            report(results)
        parent_dir = RUNS / dataset / "parent"
        parent_dir.mkdir(parents=True, exist_ok=True)
        status("validating", completed, dataset, "parent")
        results[dataset]["parent"] = {"validation": score(parent_dir, info["checkpoint"], info["manifests"]["val"])}
        report(results)
    status("complete", completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        setup()
        return
    with (OUT / "runner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Loss screening is already running.")
        try:
            run(setup())
        except Exception:
            previous = read_json(WATCH) if WATCH.exists() else {}
            status("failed", previous.get("completed", []), previous.get("dataset"), previous.get("arm"))
            raise


if __name__ == "__main__":
    main()

