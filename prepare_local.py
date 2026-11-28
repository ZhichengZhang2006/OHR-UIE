"""Build explicit manifests from the locally supplied splits and audit exact RGB overlap."""
import argparse
import csv
import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

PAIRED = ("UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d")
UNPAIRED = {"U45": ("U45",), "C60": ("C60", "CH60")}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def index(folder):
    paths = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.relative_to(folder).with_suffix("").as_posix()
            if key in paths:
                raise ValueError(f"Duplicate relative stem in {folder}: {key}")
            paths[key] = path
    if not paths:
        raise FileNotFoundError(f"No images in {folder}")
    return paths


def signature(path):
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = image.size
        digest = hashlib.sha256(struct.pack(">II", width, height))
        digest.update(image.tobytes())
        return image.size, digest.hexdigest()


def inspect(pair):
    key, raw, target = pair
    size, raw_hash = signature(raw)
    if target is None:
        return dict(id=key, input=raw.as_posix(), target="", raw_hash=raw_hash)
    target_size, target_hash = signature(target)
    row = dict(id=key, input=raw.as_posix(), target=target.as_posix(),
               raw_hash=raw_hash, target_hash=target_hash)
    if size != target_size:
        row["size_mismatch"] = [size, target_size]
    return row


def manifest(file, rows):
    if not rows:
        raise ValueError(f"Empty audited split: {file}")
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ("id", "input", "target", "source_input", "source_target"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare_ufo_cache(out, split, row):
    """Resize the original low-resolution input and high-resolution target independently."""
    for key in ("input", "target"):
        source = Path(row[key])
        destination = out / "prepared" / "UFO" / split / key / (row["id"] + ".png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.resize((256, 256), Image.Resampling.BILINEAR).save(destination, compress_level=1)
        row["source_" + key] = row[key]
        row[key] = destination.resolve().as_posix()


def prepare(root, dataset, out):
    path = out / dataset
    path.mkdir(parents=True, exist_ok=True)
    paired = dataset in PAIRED
    if paired:
        folder = root / dataset
    else:
        folder = next((root / alias for alias in UNPAIRED[dataset]
                       if (root / alias / "test").is_dir()), root / dataset)
    audit = dict(dataset=dataset, source=folder.as_posix(), counts={}, removed=[],
                 matching="identical relative filename stem; size after EXIF normalization",
                 overlap="exact decoded RGB input or target across splits; priority test > val > train",
                 limitations="Local folder splits. Scene/video provenance and near-duplicates are unverified.")
    retained = {}
    higher_raw, higher_target, higher_ids = {}, {}, {}
    for split in ("test", "val", "train") if paired else ("test",):
        raw = index(folder / split / "input" if paired else folder / "test")
        target = index(folder / split / "GT") if paired else {}
        if paired and raw.keys() != target.keys():
            raise ValueError(f"{dataset}/{split} unpaired stems: "
                             f"input_only={sorted(raw.keys() - target.keys())[:20]}, "
                             f"reference_only={sorted(target.keys() - raw.keys())[:20]}")
        with ThreadPoolExecutor(max_workers=4) as workers:
            rows = list(workers.map(inspect, ((key, raw[key], target.get(key)) for key in raw)))
        clean = []
        for row in rows:
            matches = [label for label, previous in (
                ("input_rgb", higher_raw.get(row["raw_hash"])),
                ("target_rgb", higher_target.get(row.get("target_hash"))),
                ("id", higher_ids.get(row["id"]))) if previous]
            mismatch = row.get("size_mismatch")
            expected_ufo = dataset == "UFO" and mismatch == [(320, 240), (640, 480)]
            if matches or (mismatch and not expected_ufo):
                audit["removed"].append(dict(split=split, id=row["id"], reasons=matches,
                                            size_mismatch=row.get("size_mismatch")))
            else:
                clean.append(row)
        for row in clean:
            higher_raw[row["raw_hash"]] = split
            higher_ids[row["id"]] = split
            if "target_hash" in row:
                higher_target[row["target_hash"]] = split
        retained[split] = clean
        audit["counts"][split] = dict(original=len(rows), retained=len(clean),
                                      unique_inputs=len({r["raw_hash"] for r in clean}))
    if any(not rows for rows in retained.values()):
        (path / "audit_blocked.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        raise ValueError(f"{dataset} has an empty audited split; see {path / 'audit_blocked.json'}")
    for split, rows in retained.items():
        if dataset == "UFO":
            audit["geometry"] = "Aligned LR 320x240 and HR 640x480 independently resized to 256x256 with Pillow bilinear and saved as lossless PNG. Audit uses original RGB."
            for row in rows:
                prepare_ufo_cache(out, split, row)
        manifest(path / f"{split}.csv", rows)
    temporary = path / "audit.tmp"
    temporary.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path / "audit.json")
    print(f"{dataset}: {audit['counts']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("D:/DataSet/UnderWaterDataset"))
    parser.add_argument("--output", type=Path, default=Path("manifests"))
    parser.add_argument("datasets", nargs="*", choices=(*PAIRED, *UNPAIRED))
    args = parser.parse_args()
    for name in args.datasets or (*PAIRED, *UNPAIRED):
        prepare(args.data_root.resolve(), name, args.output)


if __name__ == "__main__":
    main()

