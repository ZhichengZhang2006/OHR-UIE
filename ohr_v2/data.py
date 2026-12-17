"""Datasets and source-balanced samplers for OHR-UIE v2.0."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


ALL_DOMAINS: Tuple[str, ...] = ("UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def _list_images(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def apply_domain_randomization(inp: torch.Tensor) -> torch.Tensor:
    """Mild underwater color-attenuation jitter + heteroscedastic Poisson-Gaussian noise."""
    # Mild channel attenuation / cast jitter
    log_att = torch.empty(3, 1, 1).uniform_(-0.20, 0.20)
    # Slight bias toward stronger red variability as in underwater optics
    log_att[0] *= 1.3
    out = (inp * log_att.exp()).clamp(0.0, 1.0)
    # Heteroscedastic signal-dependent + read noise
    sig_read = random.uniform(0.0, 0.022)
    sig_shot = random.uniform(0.0, 0.020)
    noise_std = torch.sqrt(torch.tensor(sig_read ** 2) + (sig_shot ** 2) * out.clamp(0.0, 1.0))
    out = (out + torch.randn_like(out) * noise_std).clamp(0.0, 1.0)
    return out


class PairedDomainDataset(Dataset):
    """Single-domain paired dataset reading <root>/<dataset>/<split>/{input,GT}."""

    def __init__(
        self,
        root: str | Path,
        dataset: str,
        split: str,
        side: int = 256,
        training: bool = False,
        use_domain_rand: bool = False,
        domain_rand_prob: float = 0.35,
    ):
        super().__init__()
        self.dataset = dataset
        self.split = split
        self.side = side
        self.training = training
        self.use_domain_rand = use_domain_rand
        self.domain_rand_prob = domain_rand_prob

        self.cache = None
        index = Path(root) / "joint_index.json"
        if index.is_file():
            if side != 256:
                raise ValueError("The audited RGB cache is fixed at 256 pixels")
            manifest = json.loads(index.read_text())
            self.cache = np.load(manifest["cache"], mmap_mode="r")
            self.pairs = manifest["splits"][split][dataset]
            return
        split_dir = Path(root) / dataset / split
        in_paths = _list_images(split_dir / "input")
        gt_paths = _list_images(split_dir / "GT")
        if not in_paths or len(in_paths) != len(gt_paths):
            raise RuntimeError(f"Invalid split {split_dir}: input={len(in_paths)}, GT={len(gt_paths)}")
        for ip, gp in zip(in_paths, gt_paths):
            if ip.stem != gp.stem:
                raise RuntimeError(f"Mismatched stem in {split_dir}: {ip.name} vs {gp.name}")
        self.pairs: List[Tuple[Path, Path]] = list(zip(in_paths, gt_paths))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        if self.cache is not None:
            name, row = self.pairs[idx]
            inp, tar = (Image.fromarray(a) for a in self.cache[row])
        else:
            ip, gp = self.pairs[idx]
            name = ip.name
            with Image.open(ip) as im_in:
                inp = ImageOps.exif_transpose(im_in).convert("RGB")
            with Image.open(gp) as im_gt:
                tar = ImageOps.exif_transpose(im_gt).convert("RGB")

        if inp.size != (self.side, self.side):
            inp = inp.resize((self.side, self.side), Image.Resampling.BILINEAR)
        if tar.size != (self.side, self.side):
            tar = tar.resize((self.side, self.side), Image.Resampling.BILINEAR)

        if self.training:
            if random.random() < 0.5:
                inp = ImageOps.mirror(inp)
                tar = ImageOps.mirror(tar)
            if random.random() < 0.5:
                inp = ImageOps.flip(inp)
                tar = ImageOps.flip(tar)
            k = random.randint(0, 3)
            if k > 0:
                ang = 90 * k
                inp = inp.rotate(ang)
                tar = tar.rotate(ang)

        inp_t = TF.to_tensor(inp)
        tar_t = TF.to_tensor(tar)
        if self.training and self.use_domain_rand and random.random() < self.domain_rand_prob:
            inp_t = apply_domain_randomization(inp_t)
        return inp_t, tar_t, self.dataset, name


class SourceBalancedDataset(Dataset):
    """Equal-weight multi-domain training dataset across active source domains."""

    def __init__(
        self,
        root: str | Path,
        domains: Sequence[str],
        side: int = 256,
        samples_per_domain: int = 1024,
        use_domain_rand: bool = True,
        domain_rand_prob: float = 0.35,
        seed: int = 42,
    ):
        super().__init__()
        self.datasets = [
            PairedDomainDataset(
                root,
                d,
                "train",
                side=side,
                training=True,
                use_domain_rand=use_domain_rand,
                domain_rand_prob=domain_rand_prob,
            )
            for d in domains
        ]
        self.domains = list(domains)
        self.samples_per_domain = samples_per_domain
        self.seed = seed
        self.epoch = 0
        self._schedule: List[Tuple[int, int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        rng = np.random.default_rng(self.seed + epoch * 10007)
        per_dom = []
        for d_idx, ds in enumerate(self.datasets):
            n = len(ds)
            reps = (self.samples_per_domain + n - 1) // n
            pool = np.concatenate([rng.permutation(n) for _ in range(reps)])[: self.samples_per_domain]
            per_dom.append([(d_idx, int(i)) for i in pool])
        # Interleave across domains so every mini-batch is domain-balanced
        interleaved: List[Tuple[int, int]] = []
        for k in range(self.samples_per_domain):
            order = rng.permutation(len(self.datasets))
            for d_idx in order:
                interleaved.append(per_dom[int(d_idx)][k])
        self._schedule = interleaved

    def __len__(self) -> int:
        return len(self._schedule)

    def __getitem__(self, idx: int):
        d_idx, sample_idx = self._schedule[idx]
        return self.datasets[d_idx][sample_idx]


class NonRefDomainDataset(Dataset):
    """Non-reference dataset reading <root>/<dataset>/test (CH60, U45)."""

    def __init__(self, root: str | Path, dataset: str, side: int = 256, resize_square: bool = True):
        super().__init__()
        test_dir = Path(root) / dataset / "test"
        self.paths = _list_images(test_dir)
        if not self.paths:
            raise RuntimeError(f"No images found in {test_dir}")
        self.side = side
        self.resize_square = resize_square

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        path = self.paths[idx]
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        if self.resize_square:
            img = img.resize((self.side, self.side), Image.Resampling.BILINEAR)
        else:
            w, h = img.size
            if w < h:
                nw, nh = self.side, int(h * self.side / w)
            else:
                nh, nw = self.side, int(w * self.side / h)
            img = img.resize((nw, nh), Image.Resampling.BILINEAR)
        return TF.to_tensor(img), path.name


def get_active_domains(mode: str, dataset: Optional[str] = None, held_out: Optional[str] = None) -> List[str]:
    if mode == "joint":
        return list(ALL_DOMAINS)
    if mode == "lodo":
        if held_out not in ALL_DOMAINS:
            raise ValueError(f"--held-out must be one of {ALL_DOMAINS}, got {held_out}")
        return [d for d in ALL_DOMAINS if d != held_out]
    if mode == "single":
        if dataset not in ALL_DOMAINS:
            raise ValueError(f"--dataset must be one of {ALL_DOMAINS}, got {dataset}")
        return [dataset]
    raise ValueError(f"Unknown mode: {mode}")


def build_val_loaders(
    data_root: str | Path,
    domains: Sequence[str],
    side: int = 256,
    batch_size: int = 16,
    num_workers: int = 2,
) -> Dict[str, DataLoader]:
    loaders = {}
    for d in domains:
        ds = PairedDomainDataset(data_root, d, "val", side=side, training=False)
        loaders[d] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=max(0, num_workers // 2),
            pin_memory=True,
        )
    return loaders
