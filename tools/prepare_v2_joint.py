"""Build a verified v2 joint-training index over the archived 256px v1.4 RGB cache."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(archive, protocol, source, dest):
    audit = json.loads((archive / "audit.json").read_text())
    reference = json.loads(protocol.read_text())
    if audit["manifest_hashes"] != reference["archive_manifests"]:
        raise ValueError("Archived manifests differ from the v1.6 protocol")
    path = (archive / "images.npy").resolve()
    cache = np.load(path, mmap_mode="r")
    rows = audit["rows"]
    if cache.shape != (len(rows), 2, 256, 256, 3) or cache.dtype != np.uint8:
        raise ValueError("Unexpected cache dimensions or dtype")
    expected = dict(reference["counts"], test={"UIEB": 89, "LSUI": 428, "UFO": 120,
                                              "EUVP-s": 219, "EUVP-d": 555})
    splits = {s: {d: [] for d in counts} for s, counts in expected.items()}
    seen = {s: set() for s in splits}
    for i, r in enumerate(rows):
        if not r["keep"]:
            continue
        s, d = r["split"], r["domain"]
        digests = [hashlib.sha256(x).hexdigest() for x in cache[i]]
        if digests != r["hashes"]:
            raise ValueError(f"Cache mismatch at index {i}")
        seen[s].update(digests)
        splits[s][d].append([r["id"], i])
    for s, domains in splits.items():
        for d, items in domains.items():
            if len(items) != expected[s][d] or len(set(x[0] for x in items)) != len(items):
                raise ValueError(f"Invalid IDs/count in {d} {s}")
            items.sort()
    intersections = {f"{s}_{t}": len(seen[s] & seen[t])
                     for s, t in (("train", "val"), ("train", "test"), ("val", "test"))}
    if any(intersections.values()):
        raise ValueError(intersections)
    dest.mkdir(exist_ok=True, parents=True)
    for d in ("U45", "CH60"):
        link = dest / d
        target = (source / d).resolve(strict=True)
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
        elif link.resolve() != target:
            raise ValueError(link)
    summary = dict(cache=str(path), counts=expected, exact_rgb_overlap=intersections)
    (dest / "joint_index.json").write_text(json.dumps(dict(summary, splits=splits)))
    (dest / "verification.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("protocol", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    prepare(args.archive, args.protocol, args.source, args.dest)
