"""Draw Figure 1 of the technical report: BI-RADS category per image.

Every number is read from the label audit, never typed in:
    outputs/audit/labels_report.md   (written by scripts/audit_labels.py)

Usage:
    python scripts/plot_audit.py [--audit_dir outputs/audit] [--out docs/figures/birads_distribution.png]

The figure holds counts only (no image IDs, labels per image or pictures), so it may be shared.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

NEG = "#257de0"  # negative class (BI-RADS 1-2)
POS = "#f47230"  # positive class (BI-RADS 3-5)
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"


def read_table(path, heading):
    """Rows of the first markdown table under '## heading', as dicts of strings."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == f"## {heading}")
    i = next(j for j in range(start + 1, len(lines)) if lines[j].startswith("|"))
    cells = lambda l: [c.strip() for c in l.strip().strip("|").split("|")]
    head, rows = cells(lines[i]), []
    for l in lines[i + 2:]:
        if not l.startswith("|"):
            break
        rows.append(dict(zip(head, cells(l))))
    return rows


def num(s):
    return float(s.replace(",", "").replace("%", "").strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit_dir", default="outputs/audit")
    ap.add_argument("--out", default="docs/figures/birads_distribution.png")
    args = ap.parse_args()
    labels = Path(args.audit_dir) / "labels_report.md"

    birads = {int(r["birads"]): int(num(r["images"])) for r in read_table(labels, "BI-RADS distribution")}
    split = {r["split_official"]: r for r in read_table(labels, "Target by official split")}
    total, positives = num(split["All"]["All"]), num(split["All"]["1.0"])

    plt.rcParams.update({"font.size": 9.5, "axes.labelcolor": INK, "text.color": INK})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    cats = sorted(birads)
    bars = ax.bar([str(k) for k in cats], [birads[k] for k in cats], width=0.6,
                  color=[NEG if k <= 2 else POS for k in cats])
    for bar, k in zip(bars, cats):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.008, f"{birads[k]:,}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xlabel("BI-RADS category")
    ax.set_ylabel("Images")
    ax.set_ylim(0, max(birads.values()) * 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(handles=[Patch(color=NEG, label="Negative (BI-RADS 1–2)"), Patch(color=POS, label="Positive (BI-RADS 3–5)")],
              frameon=False, loc="upper right")
    ax.text(0.98, 0.70, f"{positives:,.0f} of {total:,.0f} positive ({100 * positives / total:.1f} %)\nNo BI-RADS 0",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
