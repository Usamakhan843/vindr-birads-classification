"""Train one model (ConvNeXt or Swin V2) and pick the best epoch on the validation set.

Design settings come from configs/recipe.yaml plus the model file. Machine settings
(images per step, workers, data folder) are command-line options and do not change the
experiment: the number of images behind each weight update is fixed by `effective_batch`.

Only the train and validation rows of the split file are read. The test set is not touched here.

Writes to <out_dir>/<name>/:
    log.csv               one row per epoch (losses, validation ROC-AUC and PR-AUC, time)
    last.pt               full state after every epoch, used by --resume
    best.pt               weights of the epoch with the best validation ROC-AUC
    val_predictions_training.csv
                          validation scores of that epoch as seen during training (a record only;
                          thresholds and calibration use val_predictions.csv from scripts/predict.py)
    run.json             settings, software versions, hardware and timings

Usage:
    python scripts/train.py --config configs/convnext_tiny.yaml --data_root <data_root> --batch_size <n>
    python scripts/train.py --config configs/convnext_tiny.yaml --data_root <data_root> --batch_size <n> --resume

Resuming (--resume) restores the weights, the optimiser, the loss scaler, the log, the best
score so far and the early-stopping counter from last.pt, and the learning-rate schedule
continues where it stopped. It is not an exact replay: the random streams are not saved, so
the sampler is reseeded with seed + 1000 x (epochs done) and a resumed run sees different
batches and augmentations from then on than an uninterrupted run would. The script refuses
to resume if the settings or the train/validation images differ from those saved in last.pt,
and refuses to start afresh in a folder that already holds a run (use --overwrite for that).

Gradient accumulation: the loss of every step is divided by the number of steps in its
update, so each update averages its images. The last update of an epoch can have fewer steps
(when accumulated steps do not divide the steps per epoch); it is divided by its own size.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from vindr_cls.data import make_loader, to_model_input  # noqa: E402
from vindr_cls.models import build_model, count_parameters  # noqa: E402


def load_config(path: str) -> dict:
    """Shared recipe first, then the model file on top."""
    p = pathlib.Path(path)
    cfg = yaml.safe_load((p.parent / "recipe.yaml").read_text(encoding="utf-8"))
    cfg.update(yaml.safe_load(p.read_text(encoding="utf-8")))
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(update: int, total: int, warmup: int, base: float, min_lr: float) -> float:
    """Linear warm-up, then cosine decay to min_lr."""
    if update < warmup:
        return base * (update + 1) / warmup
    p = (update - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * min(1.0, p)))


def subsample(t: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Small subset for a quick test; keeps both classes."""
    pos = t[t["label"] == 1].sample(n=max(2, n // 4), random_state=seed)
    neg = t[t["label"] == 0].sample(n=n - len(pos), random_state=seed)
    return pd.concat([pos, neg])


@torch.no_grad()
def predict(model, loader, device, amp: bool):
    """Scores for every image of a loader, in order. Returns (logits, labels, mean loss)."""
    model.eval()
    logits, labels = [], []
    for x, y, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(to_model_input(x, device))
        logits.append(out.float().squeeze(1).cpu())
        labels.append(y)
    logits, labels = torch.cat(logits), torch.cat(labels)
    return logits.numpy(), labels.numpy(), F.binary_cross_entropy_with_logits(logits, labels).item()


def save_atomic(obj, path: pathlib.Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="model file in configs/ (recipe.yaml is read from the same folder)")
    ap.add_argument("--data_root", required=True, help="folder that contains images_png/")
    ap.add_argument("--splits", default="data/processed/splits.csv")
    ap.add_argument("--out_dir", default="outputs/runs")
    ap.add_argument("--batch_size", type=int, default=4, help="images per step (machine setting); must divide effective_batch")
    ap.add_argument("--eval_batch_size", type=int, default=0, help="0 = twice the training batch size")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="continue from last.pt if it exists")
    ap.add_argument("--overwrite", action="store_true", help="start afresh even if the run folder already holds a run")
    ap.add_argument("--time_budget_hours", type=float, default=0, help="stop cleanly before this many hours (0 = no limit)")
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--limit_train", type=int, default=0, help="quick test only: use N training images")
    ap.add_argument("--limit_val", type=int, default=0, help="quick test only: use N validation images")
    ap.add_argument("--epochs", type=int, default=0, help="quick test only: override the number of epochs")
    ap.add_argument("--no_pretrained", action="store_true", help="quick test only: random weights, no download")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if cfg["effective_batch"] % args.batch_size:
        sys.exit(f"--batch_size must divide effective_batch ({cfg['effective_batch']})")
    accum = cfg["effective_batch"] // args.batch_size
    out = pathlib.Path(args.out_dir) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["amp"]) and device.type == "cuda"
    seed_everything(cfg["seed"])
    torch.backends.cudnn.benchmark = True

    t = pd.read_csv(args.splits)
    train_t, val_t = t[t["set"] == "train"], t[t["set"] == "val"]
    if args.limit_train:
        train_t = subsample(train_t, args.limit_train, cfg["seed"])
    if args.limit_val:
        val_t = subsample(val_t, args.limit_val, cfg["seed"])
    size = (cfg["img_height"], cfg["img_width"])
    # identifies the exact train and validation images, so a resume cannot silently switch data
    data_key = hashlib.sha256((",".join(train_t["image_id"]) + "|" + ",".join(val_t["image_id"])).encode()).hexdigest()

    last = out / "last.pt"
    earlier = [f.name for f in (out / "best.pt", out / "run.json", out / "log.csv") if f.exists()]
    if args.resume and not last.exists() and earlier:
        sys.exit(f"--resume: {last} is missing, but {out} already holds {', '.join(earlier)}. Starting afresh "
                 "would replace them. Put last.pt back, use another --out_dir, or pass --overwrite without --resume.")
    if not args.resume and (last.exists() or earlier) and not args.overwrite:
        sys.exit(f"{out} already holds a run ({', '.join(([last.name] if last.exists() else []) + earlier)}). "
                 "Use --resume to continue it, another --out_dir for a new run, or --overwrite to replace it.")
    state = torch.load(last, map_location="cpu", weights_only=False) if args.resume and last.exists() else None
    if state:
        changed = sorted(k for k in set(cfg) | set(state["config"]) if cfg.get(k) != state["config"].get(k))
        if changed:
            sys.exit(f"--resume: these settings differ from the ones saved in {last}: {', '.join(changed)}")
        if state.get("data_key", data_key) != data_key:
            sys.exit(f"--resume: the train or validation images differ from the ones saved in {last}")
    start_epoch = state["epoch"] if state else 0
    history = state["history"] if state else []
    best_auc = state["best_auc"] if state else -1.0
    best_epoch = state["best_epoch"] if state else 0
    seconds_before = state["seconds"] if state else 0.0
    # A run that already stopped (early stop, or all epochs done) must not train further:
    # one more epoch could replace best.pt after the stopping rule had closed the run.
    if state and (state["bad_epochs"] >= cfg["patience"] or start_epoch >= cfg["epochs"]):
        print(f"{cfg['name']} is already finished ({start_epoch} epochs run, best epoch {best_epoch}); nothing to resume")
        return

    train_loader = make_loader(train_t, args.data_root, size, args.batch_size, args.workers, aug=cfg["augment"],
                               positive_fraction=cfg["positive_fraction"], seed=cfg["seed"] + 1000 * start_epoch)
    val_loader = make_loader(val_t, args.data_root, size, args.eval_batch_size or 2 * args.batch_size, args.workers)

    # ImageNet weights are only needed for a fresh start; a resumed run loads its own weights.
    model = build_model(cfg["model"], size, pretrained=state is None and not args.no_pretrained,
                        drop_path_rate=cfg["drop_path_rate"])
    model.to(device, memory_format=torch.channels_last)
    from timm.optim import create_optimizer_v2
    optimizer = create_optimizer_v2(model, opt="adamw", lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])

    n_batches = len(train_loader)
    updates_per_epoch = math.ceil(n_batches / accum)
    full_steps = n_batches // accum * accum          # steps that belong to complete updates
    tail_steps = n_batches - full_steps              # steps in the last, shorter update (0 if none)
    total_updates = cfg["epochs"] * updates_per_epoch
    warmup = int(cfg["warmup_epochs"] * updates_per_epoch)
    update = start_epoch * updates_per_epoch

    run = {
        "resumed_from_epoch": start_epoch if state else None,
        "config": cfg, "machine": {"batch_size": args.batch_size, "accumulated_steps": accum, "workers": args.workers,
                                   "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                                   "platform": platform.platform()},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "timm": __import__("timm").__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "data": {"train_images": len(train_t), "train_positive": int((train_t["label"] == 1).sum()),
                 "val_images": len(val_t), "val_positive": int((val_t["label"] == 1).sum())},
        "parameters": count_parameters(model),
    }
    print(f"{cfg['name']}: {run['parameters'] / 1e6:.1f} M parameters on {run['machine']['gpu']}")
    print(f"train {len(train_t)} images ({run['data']['train_positive']} positive), val {len(val_t)} "
          f"({run['data']['val_positive']} positive), input {size[1]} x {size[0]} (width x height)")
    print(f"{args.batch_size} images per step x {accum} steps = {cfg['effective_batch']} images per update; "
          f"{updates_per_epoch} updates per epoch; starting at epoch {start_epoch + 1} of {cfg['epochs']}", flush=True)

    t_start = time.time()
    bad_epochs = state["bad_epochs"] if state else 0
    stop_reason = "all epochs done"
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0, loss_sum, seen, lr = time.time(), 0.0, 0, cfg["lr"]
        optimizer.zero_grad(set_to_none=True)
        for i, (x, y, _) in enumerate(train_loader):
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logit = model(to_model_input(x, device))
            loss = F.binary_cross_entropy_with_logits(logit.float().squeeze(1), y)
            if not torch.isfinite(loss):
                sys.exit(f"loss is not finite at epoch {epoch + 1}, step {i + 1}; stopping")
            scaler.scale(loss / (accum if i < full_steps else tail_steps)).backward()
            if (i + 1) % accum == 0 or i + 1 == n_batches:
                lr = lr_at(update, total_updates, warmup, cfg["lr"], cfg["min_lr"])
                for g in optimizer.param_groups:
                    g["lr"] = lr
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                update += 1
            loss_sum += loss.item() * len(y)
            seen += len(y)
            if (i + 1) % args.log_every == 0:
                rate = seen / (time.time() - t0)
                print(f"  epoch {epoch + 1} step {i + 1}/{n_batches}  loss {loss_sum / seen:.4f}  lr {lr:.2e}  "
                      f"{rate:.1f} img/s  about {(n_batches * args.batch_size - seen) / rate / 60:.0f} min left in epoch", flush=True)
        train_seconds = time.time() - t0

        val_logit, val_y, val_loss = predict(model, val_loader, device, amp)
        auc = float(roc_auc_score(val_y, val_logit))
        pr_auc = float(average_precision_score(val_y, val_logit))
        epoch_seconds = time.time() - t0
        history.append({"epoch": epoch + 1, "train_loss": round(loss_sum / seen, 5), "val_loss": round(val_loss, 5),
                        "val_roc_auc": round(auc, 5), "val_pr_auc": round(pr_auc, 5), "lr": lr,
                        "train_img_per_s": round(seen / train_seconds, 2), "epoch_minutes": round(epoch_seconds / 60, 2)})
        pd.DataFrame(history).to_csv(out / "log.csv", index=False)

        improved = auc > best_auc + 1e-6
        if improved:
            best_auc, best_epoch, bad_epochs = auc, epoch + 1, 0
            save_atomic({"model": model.state_dict(), "config": cfg, "epoch": epoch + 1, "val_roc_auc": auc}, out / "best.pt")
            pred = val_t[["patient_id", "image_id", "breast_id", "birads", "label"]].copy()
            pred["logit"] = val_logit
            pred["prob"] = 1.0 / (1.0 + np.exp(-val_logit))
            pred.to_csv(out / "val_predictions_training.csv", index=False)
        else:
            bad_epochs += 1
        seconds = seconds_before + time.time() - t_start
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "epoch": epoch + 1, "history": history, "best_auc": best_auc, "best_epoch": best_epoch,
                     "bad_epochs": bad_epochs, "seconds": seconds, "config": cfg, "data_key": data_key}, last)
        print(f"epoch {epoch + 1}/{cfg['epochs']}: train loss {loss_sum / seen:.4f}, val loss {val_loss:.4f}, "
              f"val ROC-AUC {auc:.4f}{' (best so far)' if improved else ''}, PR-AUC {pr_auc:.4f}, "
              f"{epoch_seconds / 60:.1f} min", flush=True)

        if bad_epochs >= cfg["patience"]:
            stop_reason = f"early stop: no improvement for {cfg['patience']} epochs"
            break
        if args.time_budget_hours and epoch + 1 < cfg["epochs"]:
            if (time.time() - t_start + 1.1 * epoch_seconds) / 3600 > args.time_budget_hours:
                stop_reason = "time budget reached; run again with --resume to continue"
                break

    run.update({"best_epoch": best_epoch, "best_val_roc_auc": best_auc, "epochs_run": len(history),
                "stop_reason": stop_reason, "hours": round((seconds_before + time.time() - t_start) / 3600, 2)})
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"\n{stop_reason}. Best validation ROC-AUC {best_auc:.4f} at epoch {best_epoch}. Files in {out}")


if __name__ == "__main__":
    main()
