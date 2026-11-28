"""Explicit CSV manifests; paired transforms, no automatic test split guessing."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}


def read_manifest(path: str | Path, require_target: bool = True) -> list[dict]:
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    required = {'id','input'} | ({'target'} if require_target else set())
    if not required.issubset(rows[0]):
        raise ValueError(f'Manifest requires columns {sorted(required)}.')
    ids = set()
    for row in rows:
        if not row['id'] or row['id'] in ids:
            raise ValueError(f'Duplicate/empty id: {row.get("id")}')
        ids.add(row['id'])
        for key in ('input','target'):
            if row.get(key):
                q = Path(row[key]); q = q if q.is_absolute() else path.parent/q
                if not q.is_file():
                    raise FileNotFoundError(q)
                row[key] = str(q.resolve())
            elif key == 'target' and require_target:
                raise ValueError(f'Missing target for {row["id"]}')
    return rows


def read_rgb(path: str | Path, exif: bool = True) -> Image.Image:
    with Image.open(path) as image:
        return (ImageOps.exif_transpose(image) if exif else image).convert('RGB')


def to_tensor(image: Image.Image) -> torch.Tensor:
    a = np.array(image,dtype=np.float32,copy=True)/255.0
    return torch.from_numpy(a).permute(2,0,1).contiguous()


class PairedDataset(Dataset):
    def __init__(self, manifest: str, side: int = 256, geometry: str = 'resize',
                 training: bool = False, seed: int = 42):
        self.rows = read_manifest(manifest,True)
        if geometry not in ('resize','crop','native') or side < 16:
            raise ValueError('Invalid geometry or side (<16).')
        if geometry == 'native' and training:
            raise ValueError('Use fixed crop/resize for training batches.')
        self.side, self.geometry = side, geometry
        self.training, self.seed, self.epoch = training, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        raw, target = read_rgb(row['input']), read_rgb(row['target'])
        if raw.size != target.size:
            raise ValueError(f'Paired geometry mismatch for {row["id"]}: {raw.size} != {target.size}')
        rng = np.random.default_rng(self.seed+self.epoch*1000003+index)
        if self.geometry == 'resize':
            raw, target = [v.resize((self.side,self.side),Image.Resampling.BILINEAR) for v in (raw,target)]
        elif self.geometry == 'crop':
            w,h = raw.size
            factor = max(1.0,self.side/min(w,h))
            size = (max(self.side,round(w*factor)),max(self.side,round(h*factor)))
            raw,target = [v.resize(size,Image.Resampling.BILINEAR) for v in (raw,target)]
            w,h = size
            left = int(rng.integers(w-self.side+1)) if self.training else (w-self.side)//2
            top = int(rng.integers(h-self.side+1)) if self.training else (h-self.side)//2
            box = (left,top,left+self.side,top+self.side)
            raw,target = raw.crop(box),target.crop(box)
        if self.training and rng.random() < 0.5:
            raw,target = ImageOps.mirror(raw),ImageOps.mirror(target)
        return {'input':to_tensor(raw),'target':to_tensor(target),'id':row['id']}

