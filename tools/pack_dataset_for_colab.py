"""Pack UnderWaterDataset resized to 256x256 for fast Colab / Drive upload.

- train: JPEG quality=96, subsampling=0 (compact & fast upload)
- val / test / NR test: lossless PNG (zero evaluation quantization shift)
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import zipfile

from PIL import Image, ImageOps


FR_DATASETS = ("UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d")
NR_DATASETS = ("CH60", "U45")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def _resize_and_write(
    zf: zipfile.ZipFile,
    src: Path,
    arcname: str,
    side: int,
    lossless: bool,
    jpeg_quality: int,
) -> None:
    with Image.open(src) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        if rgb.size != (side, side):
            rgb = rgb.resize((side, side), Image.Resampling.BILINEAR)
        buf = BytesIO()
        if lossless:
            rgb.save(buf, format="PNG")
        else:
            rgb.save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
        zf.writestr(arcname, buf.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack compact 256x256 dataset zip for Colab")
    parser.add_argument("--src", type=Path, default=Path(r"D:\DataSet\UnderWaterDataset"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"C:\Users\Zhingcheng Zhang\Desktop\OHR\datasets_packed\UnderWaterDataset_256.zip"),
    )
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--quality", type=int, default=96)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_STORED) as zf:
        for ds in FR_DATASETS:
            for split in ("train", "val", "test"):
                lossless = split != "train"
                ext = ".png" if lossless else ".jpg"
                for sub in ("input", "GT"):
                    folder = args.src / ds / split / sub
                    for p in sorted(folder.iterdir()):
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                            arc = f"UnderWaterDataset/{ds}/{split}/{sub}/{p.stem}{ext}"
                            _resize_and_write(zf, p, arc, args.side, lossless, args.quality)
                            count += 1
            print(f"Packed {ds} (total images so far: {count})", flush=True)

        for ds in NR_DATASETS:
            folder = args.src / ds / "test"
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    arc = f"UnderWaterDataset/{ds}/test/{p.stem}.png"
                    _resize_and_write(zf, p, arc, args.side, True, args.quality)
                    count += 1
            print(f"Packed {ds} (total images so far: {count})", flush=True)

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Done: {args.out} ({count} images, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
