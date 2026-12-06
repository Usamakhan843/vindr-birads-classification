"""Score one set of images with a trained model.

Loads <run>/best.pt (the epoch chosen on validation), applies the same preprocessing as in
training without augmentation, and writes <run>/<set>_predictions.csv.

Validation and test scores both come from this script, so every model is scored the same
way. (train.py keeps its own copy, val_predictions_training.csv, as a record.)

The test set is scored only when --set test is given.

Usage:
    python scripts/predict.py --run outputs/runs/swinv2_tiny --data_root <data_root> --set test
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from vindr_cls.data import make_loader, to_model_input  # noqa: E402
from vindr_cls.models import build_model  # noqa: E402


def load_trained(run: pathlib.Path, device: torch.device):
    """Rebuild the network from the settings stored in best.pt and load its weights."""
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=True)   # safe mode: tensors and plain values only
    cfg = ckpt["config"]
    size = (cfg["img_height"], cfg["img_width"])
    model = build_model(cfg["model"], size, pretrained=False, drop_path_rate=0.0)
    model.load_state_dict(ckpt["model"])
    return model.to(device, memory_format=torch.channels_last).eval(), cfg, size, ckpt


@torch.no_grad()
def predict_logits(model, loader, device, amp: bool) -> np.ndarray:
    out = []
    for x, _, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out.append(model(to_model_input(x, device)).float().squeeze(1).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder that contains best.pt")
    ap.add_argument("--data_root", required=True, help="folder that contains images_png/")
    ap.add_argument("--set", default="val", choices=["train", "val", "test"])
    ap.add_argument("--splits", default="data/processed/splits.csv")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    run = pathlib.Path(args.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, size, ckpt = load_trained(run, device)
    t = pd.read_csv(args.splits)
    t = t[t["set"] == args.set]
    loader = make_loader(t, args.data_root, size, args.batch_size, args.workers)
    logit = predict_logits(model, loader, device, amp=bool(cfg["amp"]) and device.type == "cuda")

    pred = t[["patient_id", "image_id", "breast_id", "birads", "label"]].copy()
    pred["logit"] = logit
    pred["prob"] = 1.0 / (1.0 + np.exp(-logit))
    out = run / f"{args.set}_predictions.csv"
    pred.to_csv(out, index=False)
    print(f"{cfg['name']} (epoch {ckpt['epoch']}): scored {len(pred)} {args.set} images -> {out}")


if __name__ == "__main__":
    main()
