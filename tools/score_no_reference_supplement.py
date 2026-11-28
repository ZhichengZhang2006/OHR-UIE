"""Score U45 and C60 saved RGB images against the same unenhanced inputs."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import pyiqa
import scipy
import torch
from PIL import Image
from pyiqa.archs.arch_util import clean_state_dict
from pyiqa.archs.uranker_arch import URanker
from scipy.ndimage import sobel

from ohr.data import read_manifest, read_rgb

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "metric_assets"
REPORTS = REPO / "reports"
NIQE_HASH = "fa2aa4d12dd9595c3fb6bf8b4e1a15c79d5d1469238d0901c88dead195be578d"
URANKER_HASH = "cd222f7d50e912a8a5c36058a5d584e548c779f2f4b402e151b99f3ae4f35b4a"
SIZE = (256, 256)
METRICS = ("uiqm", "niqe", "uranker")


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def trimmed_stats(values):
    ascending = np.sort(values, axis=None)
    count = len(ascending)
    left, right = math.ceil(count * 0.1), math.floor(count * 0.1)
    mean = ascending[left + 1:count - right].sum(dtype=np.float64) / (count - left - right)
    return mean, np.mean((ascending.astype(np.float64) - mean) ** 2)


def reduce_blocks(values):
    height, width = values.shape[:2]
    rows, cols = height // 10, width // 10
    cropped = values[:rows * 10, :cols * 10]
    channels = values.shape[2:] or (1,)
    blocks = cropped.reshape(rows, 10, cols, 10, *channels)
    return blocks.min(axis=(1, 3, 4)), blocks.max(axis=(1, 3, 4))


def edge_contrast(channel):
    edge = np.hypot(sobel(channel, axis=0), sobel(channel, axis=1))
    peak = edge.max()
    if peak == 0:
        return 0.0
    low, high = reduce_blocks(channel * (edge * (255.0 / peak)))
    valid = low > 0
    return 2.0 * np.log(high[valid] / low[valid]).sum(dtype=np.float64) / low.size


def uiqm(rgb):
    """FUnIE-GAN UIQM convention, with integer 10px block counts and zero-edge guard."""
    image = rgb.astype(np.float32)
    red, green, blue = image.transpose(2, 0, 1)
    rg_mean, rg_var = trimmed_stats(red - green)
    yb_mean, yb_var = trimmed_stats((red + green) / 2 - blue)
    uicm = -0.0268 * math.hypot(rg_mean, yb_mean) + 0.1586 * math.sqrt(rg_var + yb_var)
    uism = sum(weight * edge_contrast(channel)
               for weight, channel in zip((0.299, 0.587, 0.144), (red, green, blue)))
    low, high = reduce_blocks(image)
    valid = high > low
    ratio = (high[valid] - low[valid]) / (high[valid] + low[valid])
    uiconm = -(ratio * np.log(ratio)).sum(dtype=np.float64) / low.size
    return 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm


def checked_asset(name, expected):
    path = ASSETS / name
    if sha256(path) != expected:
        raise ValueError(f"Unexpected metric asset checksum: {path}")
    return path


def evaluate_image(image, niqe, ranker, rank_device):
    rgb = np.asarray(image.resize(SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)
    tensor = torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1)[None] / 255.0
    with torch.inference_mode():
        values = dict(uiqm=float(uiqm(rgb)), niqe=float(niqe(tensor).item()),
                      uranker=float(ranker(tensor.to(rank_device)).item()))
    if not all(map(math.isfinite, values.values())):
        raise ValueError(f"Nonfinite scores {values}")
    return values


def collect(name, expected_count, niqe, ranker, rank_device):
    manifest = REPO / "manifests" / name / "test.csv"
    output = REPO / "runs" / "test" / name
    previous = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if previous["manifest_sha256"] != sha256(manifest):
        raise ValueError(f"Manifest differs from saved evaluation: {name}")
    checkpoint = REPO / previous["protocol"]["checkpoint"]
    if previous["checkpoint_sha256"] != sha256(checkpoint) or previous["checkpoint_is_smoke_test"]:
        raise ValueError(f"Invalid linked UIEB checkpoint: {name}")
    with (output / "per_image.csv").open(encoding="utf-8", newline="") as stream:
        recorded = list(csv.DictReader(stream))
    manifest_rows = read_manifest(manifest, require_target=False)
    if ([item["id"] for item in recorded] != [item["id"] for item in manifest_rows]
            or len(recorded) != expected_count):
        raise ValueError(f"Unequal manifests for {name}")
    scored = []
    for pos, (source, saved) in enumerate(zip(manifest_rows, recorded), 1):
        raw_path = Path(source["input"])
        enhanced_path = output / saved["saved_image"]
        raw, enhanced = read_rgb(raw_path), read_rgb(enhanced_path)
        if raw.size != enhanced.size:
            raise ValueError(f"Different original and enhanced image sizes: {name}/{source['id']}")
        before = evaluate_image(raw, niqe, ranker, rank_device)
        after = evaluate_image(enhanced, niqe, ranker, rank_device)
        row = dict(dataset=name, id=source["id"], input_bytes_sha256=sha256(raw_path),
                   enhanced_png_sha256=sha256(enhanced_path))
        for metric in METRICS:
            row.update({f"{metric}_raw": before[metric], f"{metric}_enhanced": after[metric],
                        f"{metric}_delta": after[metric] - before[metric]})
        scored.append(row)
        if pos % 15 == 0 or pos == expected_count:
            print(f"{name}: {pos}/{expected_count} matched pairs", flush=True)
    return scored, previous["checkpoint_sha256"]


def dataset_means(rows, rng):
    means = {}
    index = rng.integers(0, len(rows), size=(10000, len(rows)))
    for metric in METRICS:
        delta = np.array([row[f"{metric}_delta"] for row in rows])
        means[metric] = dict(raw=fmean(row[f"{metric}_raw"] for row in rows),
                             enhanced=fmean(row[f"{metric}_enhanced"] for row in rows),
                             delta=float(delta.mean()),
                             paired_interval_95=np.quantile(delta[index].mean(axis=1), [0.025, 0.975]).tolist())
    return dict(count=len(rows), mean=means)


def main():
    torch.set_num_threads(2)
    niqe_path = checked_asset("niqe_modelparameters.mat", NIQE_HASH)
    ranker_path = checked_asset("URanker_ckpt.pth", URANKER_HASH)
    rank_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    niqe = pyiqa.create_metric("niqe", device="cpu", pretrained_model_path=str(niqe_path))
    ranker = URanker(pretrained=False)
    state = torch.load(ranker_path, map_location="cpu", weights_only=True)["net"]
    ranker.load_state_dict(clean_state_dict(state), strict=True)
    ranker.eval().to(rank_device)
    rng = np.random.default_rng(42)
    datasets = {}
    all_rows = []
    checkpoints = set()
    for name, count in (("U45", 45), ("C60", 60)):
        rows, checkpoint = collect(name, count, niqe, ranker, rank_device)
        datasets[name] = dataset_means(rows, rng)
        all_rows.extend(rows)
        checkpoints.add(checkpoint)
    uieb = json.loads((REPO / "runs/test/UIEB/summary.json").read_text(encoding="utf-8"))
    if checkpoints != {uieb["checkpoint_sha256"]}:
        raise ValueError("U45, C60, and UIEB used different enhancement weights")
    with (REPORTS / "no_reference_supplement_per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    provenance = dict(size=list(SIZE), resampling="Pillow bilinear RGB8", inputs="original images and saved enhanced PNGs",
                      uiqm_variant="FUnIE-GAN 10px-block convention; vectorized float statistics",
                      niqe_weight_sha256=NIQE_HASH, uranker_weight_sha256=URANKER_HASH,
                      uieb_enhancer_checkpoint_sha256=next(iter(checkpoints)),
                      pyiqa_version=pyiqa.__version__, torch_version=str(torch.__version__),
                      numpy_version=np.__version__, scipy_version=scipy.__version__,
                      uranker_device=str(rank_device), niqe_device="cpu")
    result = dict(protocol=provenance, datasets=datasets)
    with (REPORTS / "no_reference_supplement.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

