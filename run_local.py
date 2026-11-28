"""Run all locally requested OHR-Small experiments sequentially on one GPU."""
import csv
import hashlib
import json
import math
import msvcrt
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

PAIRED = ("UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d")
RUNS = Path("runs")
REPORTS = Path("reports")
CONFIGS = Path("configs/local")
BASE_EPOCHS = 64
EXTENSION_EPOCHS = 16
WINDOW = 8
IMPROVEMENT = 0.005
HARD_LIMIT = 128


def put_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for _ in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            time.sleep(0.25)
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    if sys.version_info >= (3, 11):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def status(name, phase, detail=None):
    path = REPORTS / "status.json"
    current = read_json(path) if path.exists() else {}
    current[name] = dict(phase=phase, detail=detail, updated=datetime.now().astimezone().isoformat())
    put_json(path, current)
    print(f"{name}: {phase} {detail or ''}", flush=True)


def child(log, *args):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{datetime.now().astimezone().isoformat()}  {subprocess.list2cmdline(list(map(str, args)))}\n")
        stream.flush()
        result = subprocess.run([sys.executable, "-u", *map(str, args)], stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-10:])
        raise RuntimeError(f"Exit {result.returncode}: {log}\n{tail}")


def wait_for_audit(name, timeout=900):
    audit = Path("manifests") / name / "audit.json"
    deadline = time.monotonic() + timeout
    while not audit.is_file() and time.monotonic() < deadline:
        time.sleep(5)
    return read_json(audit)


def schedule(dataset, total_epochs, previous=None):
    phase = "initial" if previous is None else f"extend_to_{total_epochs:03d}"
    run = RUNS / "train" / dataset / phase
    run.mkdir(parents=True, exist_ok=True)
    config_path = CONFIGS / f"{dataset}_{phase}.yaml"
    config = yaml.safe_load(Path("configs/small.yaml").read_text(encoding="utf-8"))
    config["data"].update(train_manifest=f"manifests/{dataset}/train.csv",
                          val_manifest=f"manifests/{dataset}/val.csv")
    config["run_dir"] = run.as_posix()
    epochs = BASE_EPOCHS if previous is None else EXTENSION_EPOCHS
    config["train"]["epochs"] = epochs
    if previous is not None:
        config["train"].update(lr=8e-5, min_lr=4e-5, warmup_epochs=0,
                               reliability_start=0, reliability_ramp=1, selection_start_epoch=1)
    if config_path.exists():
        if yaml.safe_load(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Config changed since run creation: {config_path}")
    else:
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    summary_path = run / "summary.json"
    finished = summary_path.is_file() and read_json(summary_path)["completed_epochs"] == epochs
    if not finished:
        args = ["train.py", "--config", config_path, "--device", "cuda"]
        if (run / "last.pt").exists():
            args += ["--resume", run / "last.pt"]
        elif previous is not None:
            args += ["--init", previous / "last.pt"]
        status(dataset, "training", dict(phase=phase, total_budget=total_epochs, run=str(run)))
        child(run / "train.log", *args)
    summary = read_json(summary_path)
    history = csv_rows(run / "history.csv")
    if ([int(row["epoch"]) for row in history] != list(range(1, epochs + 1))
            or summary.get("smoke_test") or not (run / "best.pt").exists()):
        raise ValueError(f"Incomplete formal run {run}")
    return run, summary, history


def convergence(history):
    recent = [float(row["train_loss"]) for row in history[-2 * WINDOW:]]
    if not all(math.isfinite(loss) for loss in recent):
        raise ValueError("Nonfinite training loss")
    previous, latest = statistics.median(recent[:WINDOW]), statistics.median(recent[WINDOW:])
    relative = (previous - latest) / max(abs(previous), 1e-12)
    return dict(previous_median=previous, latest_median=latest,
                relative_decrease=relative, plateau=relative < IMPROVEMENT)


def evaluate(dataset, checkpoint, unpaired=False):
    wait_for_audit(dataset)
    directory = RUNS / "test" / dataset
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "summary.json"
    manifest = Path(f"manifests/{dataset}/test.csv")
    digest = sha256(checkpoint)
    geometry = "native" if unpaired else "resize"
    if summary_path.exists():
        result = read_json(summary_path)
        if (result["checkpoint_sha256"] == digest and result["manifest_sha256"] == sha256(manifest)
                and result["protocol"]["geometry"] == geometry
                and result["protocol"]["unpaired"] == unpaired
                and not result["checkpoint_is_smoke_test"]):
            return result
        raise ValueError(f"Existing evaluation protocol or checkpoint differs: {summary_path}")
    status(dataset, "evaluating", dict(checkpoint=str(checkpoint), geometry=geometry))
    args = ["evaluate.py", "--checkpoint", checkpoint, "--manifest", manifest, "--output", directory,
            "--device", "cuda", "--amp", "off", "--geometry", geometry, "--side", "256",
            "--diagnostics", "--save-images"]
    if unpaired:
        args.append("--unpaired")
    child(directory / "evaluate.log", *args)
    return read_json(summary_path)


def train_then_evaluate(dataset):
    audit = wait_for_audit(dataset)
    phases = []
    previous_run = None
    epochs = BASE_EPOCHS
    while True:
        run, summary, history = schedule(dataset, epochs, previous_run)
        decision = convergence(history)
        phases.append(dict(run=run.as_posix(), epochs=len(history), validation=summary,
                           decision=decision, initialized_from=previous_run.as_posix() if previous_run else None))
        if decision["plateau"] or epochs >= HARD_LIMIT:
            break
        previous_run = run
        epochs += EXTENSION_EPOCHS
    selection = max(phases, key=lambda phase: phase["validation"]["best_validation_psnr_db"])
    checkpoint = Path(selection["run"]) / "best.pt"
    evidence = dict(dataset=dataset, counts=audit["counts"], training_epochs=epochs,
                    selection=selection["run"], checkpoint_sha256=sha256(checkpoint), phases=phases,
                    converged_by_configured_loss_rule=decision["plateau"])
    put_json(RUNS / "train" / dataset / "selection.json", evidence)
    score = evaluate(dataset, checkpoint)
    evidence.update(score=score)
    status(dataset, "completed", dict(epochs=epochs, test_count=score["count"], checkpoint=str(checkpoint)))
    return checkpoint, evidence


def update_results(results):
    put_json(REPORTS / "results.json", results)
    paired = ["| 数据集 | 训练轮数 | 测试图像 | PSNR | SSIM | ΔE00 |",
              "|---|---:|---:|---:|---:|---:|"]
    unpaired = ["| 数据集 | 测试图像 | UCIQE-LabUnit-v1 | 灰度熵 |",
                "|---|---:|---:|---:|"]
    for name, entry in results.items():
        if "score" not in entry:
            if "error" in entry:
                continue
            scores = entry["mean"]
            unpaired.append(f"| {name} | {entry['count']} | {scores['uciqe_lab_unit_v1']:.4f} "
                            f"| {scores['entropy_gray256']:.4f} |")
        else:
            scores = entry["score"]["mean"]
            paired.append(f"| {name} | {entry['training_epochs']} | {entry['score']['count']} | "
                          f"{scores['psnr_db']:.4f} | {scores['ssim_gaussian11']:.4f} | {scores['deltae00']:.4f} |")
    lines = ["# OHR-Small 本机实验结果", "",
             "表格随正式评分完成更新。完整运行状态见 status.json。", "",
             "## 有参考测试", "", *paired, "", "## 无参考测试", "", *unpaired, "",
             "有参考测试使用 256×256 浮点评估。无参考测试保留原图尺寸，使用 UIEB 验证选出的同一权重。"]
    (REPORTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    results = {}
    CONFIGS.mkdir(parents=True, exist_ok=True)
    for name in (*PAIRED, "U45", "C60"):
        status(name, "pending")
    for dataset in PAIRED:
        try:
            checkpoint, results[dataset] = train_then_evaluate(dataset)
            update_results(results)
        except (ValueError, RuntimeError, OSError) as error:
            results[dataset] = dict(error=str(error))
            status(dataset, "error", str(error))
            update_results(results)
            continue
        if dataset == "UIEB":
            for target in ("U45", "C60"):
                try:
                    results[target] = evaluate(target, checkpoint, unpaired=True)
                    status(target, "completed", dict(count=results[target]["count"], checkpoint=str(checkpoint)))
                except (ValueError, RuntimeError, OSError) as error:
                    results[target] = dict(error=str(error))
                    status(target, "error", str(error))
                update_results(results)
    complete = set(results) == {*PAIRED, "U45", "C60"} and not any("error" in row for row in results.values())
    status("suite", "completed" if complete else "incomplete")
    return 0 if complete else 1


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    with (REPORTS / "runner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("The local experiment suite is already running.")
        put_json(REPORTS / "runner.json", dict(pid=os.getpid(), executable=sys.executable))
        raise SystemExit(run())


if __name__ == "__main__":
    main()

