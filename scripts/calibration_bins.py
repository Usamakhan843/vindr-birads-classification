"""Count the images in each probability bin of the reliability plot.

The reliability plot (calibration.png, written by evaluate.py) shows the share of positive
images in 10 equal-width probability bins, but not how many images each bin holds. This
script counts them from the calibrated probabilities in scores.csv, with the same bins as
the expected calibration error (vindr_cls.metrics.ece). Nothing is re-scored or re-fitted.

Writes <eval_dir>/calibration_bins.md (counts only, no image IDs).

Usage:
    python scripts/calibration_bins.py [--eval_dir outputs/eval/test]
"""
import argparse
import pathlib

import numpy as np
import pandas as pd

MODELS = ["convnext_tiny_frozen", "swinv2_tiny_frozen", "convnext_tiny", "swinv2_tiny", "ensemble"]


def bin_index(p: np.ndarray, bins: int = 10) -> np.ndarray:
    edges = np.linspace(0, 1, bins + 1)
    return np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in r) + " |" for r in rows]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", default="outputs/eval/test")
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()

    eval_dir = pathlib.Path(args.eval_dir)
    scores = pd.read_csv(eval_dir / "scores.csv")
    models = [m for m in MODELS if m in scores.columns]
    y = scores["label"].to_numpy()
    which = {m: bin_index(scores[m].to_numpy(), args.bins) for m in models}
    edges = np.linspace(0, 1, args.bins + 1)
    labels = [f"{edges[b]:.1f}-{edges[b + 1]:.1f}" for b in range(args.bins)]

    images = [[labels[b]] + [int((which[m] == b).sum()) for m in models] for b in range(args.bins)]
    images.append(["0.5 or more"] + [int((scores[m] >= 0.5).sum()) for m in models])
    images.append(["total"] + [len(scores)] * len(models))
    positives = [[labels[b]] + [int(y[which[m] == b].sum()) for m in models] for b in range(args.bins)]
    positives.append(["0.5 or more"] + [int(y[scores[m].to_numpy() >= 0.5].sum()) for m in models])

    out = [f"# Images per probability bin, {scores.shape[0]:,} images in `{eval_dir.as_posix()}`", "",
           "Written by `scripts/calibration_bins.py` from the calibrated probabilities in `scores.csv`. "
           f"{args.bins} bins of equal width, the same as for the expected calibration error. "
           "A bin holds the probabilities from its lower edge up to, but not including, its upper edge "
           "(the last bin includes 1.0).", "",
           "## Images", ""] + table(["Probability"] + models, images) + [
           "", "## Positive images", ""] + table(["Probability"] + models, positives) + [""]
    path = eval_dir / "calibration_bins.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
