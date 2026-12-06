"""Baseline: the ImageNet network used off the shelf, with only a new last layer trained.

Every layer keeps its ImageNet weights and is never updated. The last layer (1,000 ImageNet
classes) is replaced by a layer with one output, and only this layer is trained on our
training images. The fine-tuned models start from the same weights and train every layer, so
the difference between the two is what fine-tuning adds.

The frozen layers never change, so an image always gives the same 768 numbers at the input of
the last layer. The script therefore
1. runs every image once through the frozen network and stores those 768 numbers;
2. trains the new last layer on the stored numbers of the training images. One linear layer
   with a sigmoid is logistic regression: the problem has a single best solution, so there is
   no learning rate and no number of epochs to tune;
3. chooses the strength of the weight penalty by validation ROC-AUC (the fine-tuned models
   choose their best epoch the same way);
4. writes validation scores, and test scores only with --score_test.

Same images, preprocessing and input size as the fine-tuned models. Same handling of class
imbalance: class weights give the positive images 25 % of the total weight (`positive_fraction`).
No augmentation.

Writes to <out_dir>/<name>_frozen/:
    features_<set>.npy     the 768 numbers per image (kept, so a second run is fast)
    features_<set>.json    which images those rows are (network, input size, count and a
                           SHA-256 of the ordered image IDs); a cache is reused only if this
                           matches the current split file exactly
    last_layer.npz         weights and bias of the trained last layer
    last_layer.json        the network and the train and validation images it was trained on;
                           the layer is reused only if these match (else pass --refit)
    val_predictions.csv    same columns as scripts/predict.py writes
    test_predictions.csv   only with --score_test
    run.json               settings, the penalty tried and chosen, versions

The cache check cannot see a change to the preprocessing code (src/vindr_cls/data.py): after
such a change, delete the features_* files.

Usage:
    python scripts/frozen_baseline.py --config configs/swinv2_tiny.yaml --data_root <data_root>
    python scripts/frozen_baseline.py --config configs/swinv2_tiny.yaml --data_root <data_root> --score_test
"""
import argparse
import hashlib
import json
import pathlib
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from train import load_config  # noqa: E402  (same folder)
from vindr_cls.data import make_loader, to_model_input  # noqa: E402
from vindr_cls.models import build_model  # noqa: E402

PENALTIES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]     # C of logistic regression: small = strong penalty


def ids_key(ids) -> str:
    """SHA-256 of an ordered list of image IDs."""
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def cache_record(cfg: dict, table: pd.DataFrame) -> dict:
    """What a features file must hold to be reused: same network, input size and images, in order."""
    return {"model": cfg["model"], "height": cfg["img_height"], "width": cfg["img_width"],
            "images": len(table), "image_ids_sha256": ids_key(table["image_id"])}


def layer_record(cfg: dict, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    """What the trained last layer must have been trained on to be reused."""
    return {"model": cfg["model"], "height": cfg["img_height"], "width": cfg["img_width"],
            "train_image_ids_sha256": ids_key(train["image_id"]), "val_image_ids_sha256": ids_key(val["image_id"]),
            "positive_fraction": cfg["positive_fraction"]}


@torch.no_grad()
def extract(model, loader, device, amp: bool) -> np.ndarray:
    """The input of the last layer (after pooling) for every image of a loader, in order."""
    out = []
    for x, _, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            f = model.forward_head(model.forward_features(to_model_input(x, device)), pre_logits=True)
        out.append(f.float().cpu())
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="model file in configs/ (the same file the fine-tuned run used)")
    ap.add_argument("--data_root", required=True, help="folder that contains images_png/")
    ap.add_argument("--splits", default="data/processed/splits.csv")
    ap.add_argument("--out_dir", default="outputs/runs")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--score_test", action="store_true", help="also score the test set with the trained last layer")
    ap.add_argument("--limit", type=int, default=0, help="quick test only: use the first N images of every set (use another --out_dir)")
    ap.add_argument("--refit", action="store_true", help="train the last layer again even if last_layer.npz exists")
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = cfg["name"] + "_frozen"
    out = pathlib.Path(args.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    size = (cfg["img_height"], cfg["img_width"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["amp"]) and device.type == "cuda"
    t = pd.read_csv(args.splits)
    model = None

    def table_of(set_name: str) -> pd.DataFrame:
        table = t[t["set"] == set_name]
        if args.limit:
            table = pd.concat([table[table.label == 1].head(args.limit // 4), table[table.label == 0].head(args.limit)])
        return table

    def features(set_name: str) -> tuple[np.ndarray, pd.DataFrame]:
        nonlocal model
        table = table_of(set_name)
        path, rec_path = out / f"features_{set_name}.npy", out / f"features_{set_name}.json"
        want = cache_record(cfg, table)
        if path.exists():
            have = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else None
            if have == want and len(np.load(path, mmap_mode="r")) == len(table):
                return np.load(path), table
            print(f"{name}: {path.name} does not hold the current {set_name} images "
                  f"({'no ' + rec_path.name if have is None else 'different images or settings'}); extracting again", flush=True)
        if model is None:            # ImageNet weights, new last layer unused: only the layers before it run
            model = build_model(cfg["model"], size, pretrained=True, drop_path_rate=0.0)
            model = model.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
        t0 = time.time()
        x = extract(model, make_loader(table, args.data_root, size, args.batch_size, args.workers), device, amp)
        np.save(path, x)
        rec_path.write_text(json.dumps(want, indent=2), encoding="utf-8")
        print(f"{name}: {len(table)} {set_name} images -> {x.shape[1]} numbers each, {time.time() - t0:.0f} s", flush=True)
        return x, table

    layer_file, layer_rec = out / "last_layer.npz", out / "last_layer.json"
    want_layer = layer_record(cfg, table_of("train"), table_of("val"))
    if layer_file.exists() and not args.refit:
        have = json.loads(layer_rec.read_text(encoding="utf-8")) if layer_rec.exists() else None
        if have is None or {k: have.get(k) for k in want_layer} != want_layer:
            sys.exit(f"{name}: {layer_file} exists but was not trained on the current train and validation images and settings "
                     f"({'no ' + layer_rec.name if have is None else 'they differ'}). Pass --refit to train it again.")
    if not layer_file.exists() or args.refit:
        xtr, ttr = features("train")
        xva, tva = features("val")
        ytr, yva = ttr.label.to_numpy().astype(int), tva.label.to_numpy().astype(int)
        mean, std = xtr.mean(0), xtr.std(0) + 1e-6             # put the 768 numbers on one scale (training images only)
        ztr, zva = (xtr - mean) / std, (xva - mean) / std
        share, target = ytr.mean(), cfg["positive_fraction"]
        weights = {1: target / share, 0: (1 - target) / (1 - share)}   # positives carry 25 % of the total weight
        tried, best = [], None
        for c in PENALTIES:
            lr = LogisticRegression(C=c, class_weight=weights, solver="lbfgs", max_iter=5000).fit(ztr, ytr)
            auc = float(roc_auc_score(yva, lr.decision_function(zva)))
            tried.append({"C": c, "val_roc_auc": round(auc, 5), "train_roc_auc": round(float(roc_auc_score(ytr, lr.decision_function(ztr))), 5),
                          "val_pr_auc": round(float(average_precision_score(yva, lr.decision_function(zva))), 5)})
            print(f"  penalty C = {c:g}: validation ROC-AUC {auc:.4f} (training {tried[-1]['train_roc_auc']:.4f})", flush=True)
            if best is None or auc > best[0] + 1e-6:           # a tie keeps the stronger penalty
                best = (auc, c, lr)
        auc, c, lr = best
        w = lr.coef_[0] / std                                  # fold the scaling into the layer: logit = w . x + b
        b = float(lr.intercept_[0] - (lr.coef_[0] * mean / std).sum())
        np.savez(layer_file, weight=w.astype(np.float64), bias=b)
        layer_rec.write_text(json.dumps({**want_layer, "chosen_C": c}, indent=2), encoding="utf-8")
        pred = tva[["patient_id", "image_id", "breast_id", "birads", "label"]].copy()
        pred["logit"] = xva.astype(np.float64) @ w + b
        pred["prob"] = 1.0 / (1.0 + np.exp(-pred["logit"]))
        pred.to_csv(out / "val_predictions.csv", index=False)
        run = {"baseline_of": cfg["name"], "model": cfg["model"], "trained": "last layer only; all other layers keep their ImageNet weights",
               "input": {"height": size[0], "width": size[1]}, "features_per_image": int(xtr.shape[1]),
               "class_weights": {str(k): round(float(v), 4) for k, v in weights.items()}, "penalties_tried": tried,
               "chosen_C": c, "val_roc_auc": auc,
               "data": {"train_images": len(ttr), "train_positive": int(ytr.sum()), "val_images": len(tva), "val_positive": int(yva.sum())},
               "machine": {"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "platform": platform.platform()},
               "versions": {"python": platform.python_version(), "torch": torch.__version__, "timm": __import__("timm").__version__,
                            "sklearn": __import__("sklearn").__version__, "numpy": np.__version__}}
        (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        print(f"{name}: last layer trained on {len(ttr)} images; chosen C = {c:g}; validation ROC-AUC {auc:.4f}")
    else:
        print(f"{name}: last layer already trained ({layer_file}); not fitted again")

    if args.score_test:              # the layer and its penalty are fixed before the test images are read
        layer = np.load(layer_file)
        xte, tte = features("test")
        pred = tte[["patient_id", "image_id", "breast_id", "birads", "label"]].copy()
        pred["logit"] = xte.astype(np.float64) @ layer["weight"] + float(layer["bias"])
        pred["prob"] = 1.0 / (1.0 + np.exp(-pred["logit"]))
        pred.to_csv(out / "test_predictions.csv", index=False)
        print(f"{name}: scored {len(pred)} test images -> {out / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
