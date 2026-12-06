"""Image loading, preprocessing, augmentation and sampling.

Preprocessing, the same for train, validation and test:
1. read the 8-bit greyscale PNG (912 x 1520, width x height);
2. flip it so the breast is always on the left. The side is decided from the pixels
   (the brighter side holds the breast); the image audit checks this rule against the
   laterality tag, and the two agree on all 20,000 images;
3. resize to the model input size with area interpolation;
4. scale to 0-1, copy the grey channel to 3 channels and normalise with ImageNet
   statistics (step 4 runs on the GPU, see `to_model_input`).

Augmentation, training only: small rotation, scaling and shift, plus gamma and gain
changes. No flips after step 2, no contrast enhancement and no denoising. Two side effects
were not measured: rotation and shift can push the edge of the breast out of the frame, and a
gain above 1 saturates the brightest pixels (at gain 1.1 and gamma 1, every value above about
232), where calcifications are.

Sampling, training only: images are drawn so that a fixed share is positive
(`positive_fraction`). Validation and test are never resampled.
"""
from __future__ import annotations

import pathlib

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_gray(path: str | pathlib.Path) -> np.ndarray:
    """Read a PNG as an 8-bit greyscale array (works with any characters in the path)."""
    a = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise OSError(f"cannot read image: {path}")
    return a


def breast_is_on_left(a: np.ndarray) -> bool:
    """The breast is brighter than the background, so the brighter outer third holds it.

    No fixed grey level is used, because some scanners give a grey background (level 24-84).
    scripts/audit_images.py uses this same function and compares it with the laterality tag."""
    third = a.shape[1] // 3
    return bool(a[:, :third].mean() > a[:, -third:].mean())


def preprocess(a: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Steps 2 and 3: orientation, then resize. Returns uint8 (H, W)."""
    if not breast_is_on_left(a):
        a = a[:, ::-1]
    h, w = size_hw
    return cv2.resize(np.ascontiguousarray(a), (w, h), interpolation=cv2.INTER_AREA)


def augment(a: np.ndarray, rng: np.random.Generator, aug: dict) -> np.ndarray:
    """Random small rotation / scale / shift, then gamma and gain. uint8 in, uint8 out."""
    h, w = a.shape
    angle = rng.uniform(-aug["rotate_deg"], aug["rotate_deg"])
    scale = 1.0 + rng.uniform(-aug["scale"], aug["scale"])
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[0, 2] += rng.uniform(-aug["shift"], aug["shift"]) * w
    m[1, 2] += rng.uniform(-aug["shift"], aug["shift"]) * h
    a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    gamma = float(np.exp(rng.uniform(-aug["gamma"], aug["gamma"])))
    gain = 1.0 + rng.uniform(-aug["gain"], aug["gain"])
    lut = np.clip(255.0 * gain * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)   # keeps black at 0
    return cv2.LUT(a, lut)


class MammoDataset(Dataset):
    """Returns (uint8 image tensor 1 x H x W, label, row index)."""

    def __init__(self, table: pd.DataFrame, root: str | pathlib.Path, size_hw: tuple[int, int],
                 aug: dict | None = None):
        self.paths = [str(pathlib.Path(root) / p) for p in table["rel_path"]]
        self.labels = table["label"].to_numpy(dtype=np.float32)
        self.size_hw = tuple(size_hw)
        self.aug = aug                     # None = no augmentation (validation, test)
        self._rng = None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        a = preprocess(read_gray(self.paths[i]), self.size_hw)
        if self.aug is not None:
            if self._rng is None:          # one generator per worker, seeded by PyTorch
                info = torch.utils.data.get_worker_info()
                self._rng = np.random.default_rng(info.seed if info else int(torch.initial_seed()))
            a = augment(a, self._rng, self.aug)
        return torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0), self.labels[i], i


def to_model_input(x: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Step 4 on the GPU: uint8 (B, 1, H, W) -> normalised float (B, 3, H, W)."""
    x = x.to(device, non_blocking=True).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x.expand(-1, 3, -1, -1) - mean) / std).contiguous(memory_format=torch.channels_last)


def positive_fraction_sampler(labels: np.ndarray, positive_fraction: float, seed: int) -> WeightedRandomSampler:
    """Draw len(labels) images per epoch, with replacement, so that the expected share of
    positives is `positive_fraction`. Defined as a share, so it does not depend on batch size."""
    pos = labels == 1
    w = np.where(pos, positive_fraction / pos.sum(), (1.0 - positive_fraction) / (~pos).sum())
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(labels), replacement=True, generator=g)


def _worker_init(_):
    cv2.setNumThreads(0)                   # one thread per worker; the workers are the parallelism


def make_loader(table: pd.DataFrame, root, size_hw, batch_size: int, workers: int, *,
                aug: dict | None = None, positive_fraction: float | None = None, seed: int = 0) -> DataLoader:
    """Training loader if `positive_fraction` is given (resampled, augmented, incomplete last
    batch dropped); otherwise a plain in-order loader for validation and test."""
    ds = MammoDataset(table, root, size_hw, aug=aug)
    train = positive_fraction is not None
    sampler = positive_fraction_sampler(ds.labels, positive_fraction, seed) if train else None
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False, drop_last=train,
                      num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
                      worker_init_fn=_worker_init if workers > 0 else None)
