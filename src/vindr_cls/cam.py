"""Grad-CAM for both models, and the radiologists' boxes in model-input coordinates.

Grad-CAM asks: which regions of the last feature map pushed the 'positive' score up?
1. run the image through the network and keep the last feature map (40 x 24 cells for a
   1280 x 768 input; one cell covers 32 x 32 pixels);
2. take the gradient of the score with respect to that map;
3. weight every channel by its average gradient, add the channels up, keep the positive part;
4. enlarge the 40 x 24 map to the image size and scale it to 0-1.

timm gives both networks the same two calls (`forward_features`, `forward_head`), so one
function serves ConvNeXt and Swin V2. Swin V2 returns the map with channels last.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def grad_cam(model: torch.nn.Module, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """x: normalised input (B, 3, H, W). Returns (maps (B, H, W) in 0-1, logits (B,))."""
    model.eval()
    with torch.enable_grad():
        model.zero_grad(set_to_none=True)
        feats = model.forward_features(x)
        feats.retain_grad()
        logit = model.forward_head(feats).squeeze(1)
        logit.sum().backward()
    a, g = feats.detach().float(), feats.grad.detach().float()
    if a.shape[1] != model.num_features:               # Swin V2: (B, h, w, C) -> (B, C, h, w)
        a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return cam.cpu().numpy(), logit.detach().float().cpu().numpy()


def load_boxes(label_csv: str) -> pd.DataFrame:
    """Finding boxes in the 912 x 1520 PNG frame, one row per box."""
    cols = ["image_id", "finding_categories", "resized_xmin", "resized_ymin", "resized_xmax", "resized_ymax"]
    b = pd.read_csv(label_csv, usecols=cols).dropna(subset=["resized_xmin"])
    return b


def boxes_in_input(rows: pd.DataFrame, flipped: bool, size_hw: tuple[int, int], png_wh=(912, 1520)) -> list[tuple]:
    """Move boxes from the PNG frame to the model-input frame: same flip, same resize.

    A box with no area is left out. The label file has 12 such rows: their bottom edge lies
    above their top edge (scripts/audit_labels.py counts them). The caller reports how many
    boxes were left out, so nothing is dropped silently."""
    w0, h0 = png_wh
    h, w = size_hw
    out = []
    for r in rows.itertuples():
        x1, x2 = np.clip([r.resized_xmin, r.resized_xmax], 0, w0)
        y1, y2 = np.clip([r.resized_ymin, r.resized_ymax], 0, h0)
        if flipped:
            x1, x2 = w0 - x2, w0 - x1
        if x2 > x1 and y2 > y1:
            out.append((x1 * w / w0, y1 * h / h0, x2 * w / w0, y2 * h / h0))
    return out


def pointing(cam: np.ndarray, boxes: list[tuple], tolerance: int = 16) -> dict:
    """Does the hottest point fall inside a marked finding (within half a feature-map cell)?
    Also: how much of the heat lies inside the boxes, against the area the boxes cover.

    A map can be empty (zero everywhere) when no region pushed the score up. It then has no
    hottest point: it counts as a miss and is flagged, so the report can say how many there were."""
    h, w = cam.shape
    empty = bool(cam.max() <= 0)
    y, x = np.unravel_index(int(cam.argmax()), cam.shape)
    hit = not empty and any(x1 - tolerance <= x <= x2 + tolerance and y1 - tolerance <= y <= y2 + tolerance
                            for x1, y1, x2, y2 in boxes)
    mask = np.zeros_like(cam, dtype=bool)
    for x1, y1, x2, y2 in boxes:
        mask[int(max(0, y1)):int(min(h, np.ceil(y2))), int(max(0, x1)):int(min(w, np.ceil(x2)))] = True
    return {"hit": bool(hit), "empty_map": empty, "heat_in_boxes": float(cam[mask].sum() / max(cam.sum(), 1e-8)),
            "box_area": float(mask.mean())}
