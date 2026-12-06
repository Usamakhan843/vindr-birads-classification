"""Grad-CAM heat maps for one trained model: example panels, and a check of the heat maps
against the radiologists' boxes.

The boxes are never a model input. They are used here, after training, to see whether the
model looks at the marked findings.

Run scripts/evaluate.py on the same set first: this script takes the calibrated scores and the
threshold fixed on validation from there.

Writes to <out>/<eval_set>/<model>/:
    examples_true_positive.png    positives the model flagged, most confident first
    examples_false_negative.png   positives the model missed, least confident first
    examples_false_positive.png   negatives the model flagged, most confident first
    pointing.json                 does the hottest point fall inside a marked finding?

Usage:
    python scripts/gradcam.py --run outputs/runs/swinv2_tiny --data_root <data_root> --eval_set test
"""
import argparse
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from predict import load_trained  # noqa: E402  (same folder)
from vindr_cls.cam import boxes_in_input, grad_cam, load_boxes, pointing  # noqa: E402
from vindr_cls.data import breast_is_on_left, preprocess, read_gray, to_model_input  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--eval_set", default="val", choices=["val", "test"])
    ap.add_argument("--eval_dir", default="outputs/eval")
    ap.add_argument("--splits", default="data/processed/splits.csv")
    ap.add_argument("--labels", default="data/labels/vindr_detection_v1_folds.csv")
    ap.add_argument("--out", default="outputs/gradcam")
    ap.add_argument("--n", type=int, default=6, help="examples per panel")
    args = ap.parse_args()

    run = pathlib.Path(args.run)
    name = run.name
    out = pathlib.Path(args.out) / args.eval_set / name
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, size, _ = load_trained(run, device)

    ev = pathlib.Path(args.eval_dir) / args.eval_set
    t = json.loads((ev / "thresholds.json").read_text(encoding="utf-8"))[name]["threshold_primary"]
    # round_trip: read the scores exactly as written. Several images share the threshold score
    # (half-precision scores repeat), and the default reader can be off in the last digit.
    s = pd.read_csv(ev / "scores.csv", float_precision="round_trip").rename(columns={name: "p"})
    s = s.merge(pd.read_csv(args.splits)[["image_id", "rel_path", "laterality", "view"]], on="image_id")
    boxes = {k: g for k, g in load_boxes(args.labels).groupby("image_id")}
    s["has_box"] = s["image_id"].isin(boxes)

    def run_one(row):
        raw = read_gray(pathlib.Path(args.data_root) / row.rel_path)
        flipped = not breast_is_on_left(raw)
        a = preprocess(raw, size)
        x = to_model_input(torch.from_numpy(np.ascontiguousarray(a))[None, None], device)
        cam, _ = grad_cam(model, x)
        bx = boxes_in_input(boxes[row.image_id], flipped, size) if row.image_id in boxes else []
        return a, cam[0], bx

    def panel(rows: pd.DataFrame, title: str, path: pathlib.Path) -> None:
        if rows.empty:
            return
        n = len(rows)
        fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 7.6), squeeze=False)
        for j, row in enumerate(rows.itertuples()):
            a, cam, bx = run_one(row)
            for i in (0, 1):
                ax = axes[i, j]
                ax.imshow(a, cmap="gray", vmin=0, vmax=255)
                if i == 1:
                    ax.imshow(cam, cmap="jet", alpha=0.45 * (cam > 0.15), vmin=0, vmax=1)
                for x1, y1, x2, y2 in bx:
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=1.2))
                ax.axis("off")
            axes[0, j].set_title(f"BI-RADS {row.birads}, {row.laterality}-{row.view}\nscore {row.p:.2f}", fontsize=8)
        fig.suptitle(f"{name}: {title} (green = radiologists' boxes; threshold {t:.3f})", fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)

    pos, neg = s[s.label == 1], s[s.label == 0]
    panel(pos[(pos.p >= t) & pos.has_box].nlargest(args.n, "p"), "true positives, most confident", out / "examples_true_positive.png")
    panel(pos[(pos.p < t) & pos.has_box].nsmallest(args.n, "p"), "false negatives, least confident", out / "examples_false_negative.png")
    panel(neg[neg.p >= t].nlargest(args.n, "p"), "false positives, most confident", out / "examples_false_positive.png")

    # Pointing check on every positive image that has at least one box.
    rows, boxes_left_out, images_left_out = [], 0, 0
    for row in pos[pos.has_box].itertuples():
        _, cam, bx = run_one(row)
        boxes_left_out += len(boxes[row.image_id]) - len(bx)      # boxes with no area in the label file
        if bx:
            rows.append({"image_id": row.image_id, "flagged": bool(row.p >= t), **pointing(cam, bx)})
        else:
            images_left_out += 1
    r = pd.DataFrame(rows)

    def summ(d: pd.DataFrame) -> dict:
        return {"images": len(d), "hottest_point_in_a_box": round(float(d.hit.mean()), 3) if len(d) else None,
                "empty_heat_maps_counted_as_misses": int(d.empty_map.sum()),
                "mean_share_of_heat_in_boxes": round(float(d.heat_in_boxes.mean()), 3) if len(d) else None,
                "mean_share_of_image_covered_by_boxes": round(float(d.box_area.mean()), 3) if len(d) else None}

    res = {"model": name, "eval_set": args.eval_set, "threshold": t,
           "positive_images_with_a_box_in_the_label_file": int(pos.has_box.sum()),
           "images_left_out_no_usable_box": images_left_out, "boxes_left_out_no_area": boxes_left_out,
           "all_positive_images_with_a_box": summ(r), "flagged_by_the_model": summ(r[r.flagged]), "missed_by_the_model": summ(r[~r.flagged])}
    (out / "pointing.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    r.to_csv(out / "pointing_per_image.csv", index=False)
    print(json.dumps(res, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
