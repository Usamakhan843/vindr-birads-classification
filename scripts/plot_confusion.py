"""Draw the confusion-matrix figures of the technical report.

    confusion_single_test.png    each network, frozen baseline against fine-tuned, primary threshold
    confusion_ensemble_test.png  the ensemble at the primary and the Youden threshold

Every count is read from the evaluation file, never typed in:
    outputs/eval/test/metrics.json   (written by scripts/evaluate.py)

Usage:
    python scripts/plot_confusion.py [--metrics outputs/eval/test/metrics.json] [--out_dir docs/figures]

The figures hold counts only (no image IDs or pictures), so they may be shared.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# One-hue sequential ramp (light to dark blue); shading is the share of the true-class row.
RAMP = LinearSegmentedColormap.from_list("blue", ["#eef5fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
INK = "#191919"
INK2 = "#666666"


def draw(ax, cm, title):
    """cm: dict with tp, fp, fn, tn. Rows: true class; columns: predicted class."""
    grid = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    for r, row in enumerate(grid):
        total = sum(row)
        for c, v in enumerate(row):
            share = v / total
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=RAMP(share), edgecolor="white", linewidth=2))
            ax.text(c + 0.5, r + 0.5, f"{v:,}\n{100 * share:.1f} %", ha="center", va="center", fontsize=10,
                    color="white" if share > 0.55 else INK)
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5], ["Negative", "Positive"])
    ax.set_yticks([0.5, 1.5], ["Negative", "Positive"])
    ax.set_xlabel("Predicted class", color=INK)
    ax.set_ylabel("True class", color=INK)
    ax.tick_params(length=0, labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10, color=INK, pad=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default="outputs/eval/test/metrics.json")
    ap.add_argument("--out_dir", default="docs/figures")
    args = ap.parse_args()
    res = json.loads(Path(args.metrics).read_text(encoding="utf-8"))["results"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5})

    # Each network: frozen baseline against fine-tuned, primary threshold
    nets = [("convnext_tiny", "ConvNeXt Tiny"), ("swinv2_tiny", "Swin V2 Tiny")]
    fig, axs = plt.subplots(2, 2, figsize=(8.2, 8.0))
    for i, (key, name) in enumerate(nets):
        draw(axs[i, 0], res[f"{key}_frozen"]["primary"], f"{name}, baseline (frozen)")
        draw(axs[i, 1], res[key]["primary"], f"{name}, fine-tuned")
    fig.tight_layout(h_pad=3.0, w_pad=3.0)
    fig.savefig(out / "confusion_single_test.png", dpi=200, facecolor="white")
    plt.close(fig)

    # Ensemble on its own: primary and Youden threshold
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 4.2))
    draw(axs[0], res["ensemble"]["primary"], "Ensemble, primary threshold")
    draw(axs[1], res["ensemble"]["youden"], "Ensemble, Youden threshold")
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out / "confusion_ensemble_test.png", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"wrote {out / 'confusion_single_test.png'} and {out / 'confusion_ensemble_test.png'}")


if __name__ == "__main__":
    main()
