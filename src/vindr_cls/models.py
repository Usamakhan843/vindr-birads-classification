"""Model factory: ConvNeXt and Swin Transformer V2 from timm, one output (logit of 'positive').

Both families accept the 1280 x 768 (height x width) input:
- ConvNeXt is convolutional with global pooling, so any size works;
- Swin V2 must be told the input size when it is built (`img_size`); the pretrained
  weights still load, because its position bias is computed, not stored per position.
"""
from __future__ import annotations

import timm
import torch


def build_model(name: str, img_size_hw: tuple[int, int], pretrained: bool = True, drop_path_rate: float = 0.1) -> torch.nn.Module:
    kw = dict(pretrained=pretrained, num_classes=1, drop_path_rate=drop_path_rate)
    if name.startswith("swin"):
        kw["img_size"] = tuple(img_size_hw)
    return timm.create_model(name, **kw)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
