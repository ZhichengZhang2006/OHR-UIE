"""Check the three local unpaired sets against the exact archived OHR joint index."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(data, archive, index):
    records = json.loads(archive.read_bytes())["rows"]
    joint = json.loads(index.read_bytes())
    by_hash = defaultdict(list)
    seen = set()
    for split, domains in joint["splits"].items():
        for domain, items in domains.items():
            if len(items) != joint["counts"][split][domain]:
                raise ValueError(f"Inconsistent count for {split}/{domain}")
            for name, i in items:
                r = records[i]
                if i in seen or not r["keep"] or (r["split"], r["domain"], r["id"]) != (split, domain, name):
                    raise ValueError(f"Archive and joint index disagree at row {i}")
                seen.add(i)
                if len(r["hashes"]) != 2:
                    raise ValueError(f"Expected input and target hashes at row {i}")
                for role, h in zip(("input", "target"), r["hashes"]):
                    by_hash[h].append(dict(split=split, domain=domain, id=name, role=role))
    if seen != {i for i, r in enumerate(records) if r["keep"]}:
        raise ValueError("Index does not exactly cover the retained archive")
    results = {}
    nr_hashes = defaultdict(list)
    for domain in ("CH60", "EUVP", "U45"):
        files = sorted(p for p in (data / domain / "test").iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"))
        if not files:
            raise ValueError(f"Empty data for {domain}")
        matches, manifest = {}, []
        for path in files:
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                h = digest(rgb.resize((256, 256), Image.Resampling.BILINEAR).tobytes())
            manifest.append([path.name, h])
            nr_hashes[h].append(f"{domain}/{path.name}")
            if h in by_hash:
                matches[path.name] = by_hash[h]
        counts = {s: sum(any(m["split"] == s for m in hits) for hits in matches.values())
                  for s in joint["splits"]}
        results[domain] = dict(total=len(files), overlap_by_split=counts,
                               overlap_any=len(matches), unmatched=len(files)-len(matches),
                               manifest_sha256=digest(json.dumps(manifest).encode()), matches=matches)
    return dict(method="SHA-256 of EXIF-normalized RGB after bilinear resize to 256x256, both paired roles",
                limitation="Exact matches only. Near duplicates and adjacent frames may remain.",
                joint_index_sha256=digest(index.read_bytes()), paired_rows=len(seen),
                within_nr_duplicates=[v for v in nr_hashes.values() if len(v) > 1], datasets=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "archive", "index", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.data, args.archive, args.index)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, row in result["datasets"].items():
        print(name, row["total"], row["overlap_by_split"], "unmatched", row["unmatched"])
    print("Within NR duplicate groups", len(result["within_nr_duplicates"]))
