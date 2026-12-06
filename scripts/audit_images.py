"""Audit the PNG images: presence, readability, size, bit depth, intensity, orientation,
duplicates, and visual contact sheets of risky groups.

Run after the images of the Kaggle PNG release are available.

Writes:
    outputs/audit/image_stats.csv       one row per image
    outputs/audit/images_report.md      summary
    outputs/audit/sheet_*.png           contact sheets for visual checks

Usage:
    python scripts/audit_images.py --root <data_root>
    python scripts/audit_images.py --root <data_root> --limit 500   # quick test
"""
import argparse
import hashlib
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from vindr_cls.data import breast_is_on_left  # noqa: E402  (the rule the pipeline flips by)

EXPECTED_SIZE = (912, 1520)  # (width, height) of the Kaggle release


def ahash(a: np.ndarray, n: int = 16) -> str:
    """Average hash: 16x16 thumbnail thresholded at its mean (near-duplicate check)."""
    small = np.asarray(Image.fromarray(a).resize((n, n), Image.BILINEAR), dtype=np.float32)
    bits = (small > small.mean()).flatten()
    return np.packbits(bits).tobytes().hex()


def inspect(path: str) -> dict:
    p = pathlib.Path(path)
    r = {"path": path, "exists": p.exists()}
    if not r["exists"]:
        return r
    raw = p.read_bytes()
    r["md5"] = hashlib.md5(raw).hexdigest()
    try:
        im = Image.open(p)
        r["mode"], (r["w"], r["h"]) = im.mode, im.size
        a = np.asarray(im)
        if a.ndim == 3:
            a = a[..., 0]
    except Exception as e:  # unreadable or truncated file
        r["error"] = repr(e)
        return r
    a = a.astype(np.float32) if a.dtype != np.uint8 else a
    r["dtype"] = str(a.dtype)
    r["min"], r["max"], r["mean"] = float(a.min()), float(a.max()), float(a.mean())
    r["zero_frac"] = float((a == 0).mean())
    r["tissue_frac"] = float((a > 20).mean())
    # Which side holds the breast, by the same pixel rule the pipeline flips by.
    r["breast_side"] = "left" if breast_is_on_left(a) else "right"
    r["edge_level"] = float(min(np.median(a[:, :8]), np.median(a[:, -8:])))   # grey level of the background edge
    # Saturated pixels can come from markers, clips or burned-in text.
    r["sat_frac"] = float((a >= 250).mean())
    r["ahash"] = ahash(a.astype(np.uint8) if a.dtype != np.uint8 else a)
    return r


def contact_sheet(table: pd.DataFrame, root: pathlib.Path, title: str, out: pathlib.Path, n: int = 12) -> None:
    sub = table.head(n)
    if sub.empty:
        return
    cols = 6
    rows = int(np.ceil(len(sub) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 3.4))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), sub.iterrows()):
        ax.imshow(Image.open(root / r.rel_path), cmap="gray")
        ax.set_title(f"{r.laterality}-{r.view} BR{r.birads}\n{r.size_group}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains images_png/")
    ap.add_argument("--table", default="data/processed/image_table.csv")
    ap.add_argument("--out", default="outputs/audit")
    ap.add_argument("--limit", type=int, default=0, help="audit only the first N images (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    root, out = pathlib.Path(args.root), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t = pd.read_csv(args.table)
    if args.limit:
        t = t.sample(n=min(args.limit, len(t)), random_state=0)
    paths = [str(root / p) for p in t.rel_path]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        stats = pd.DataFrame(list(ex.map(inspect, paths, chunksize=64)))
    stats["rel_path"] = t.rel_path.values
    s = t.merge(stats.drop(columns="path"), on="rel_path", how="left")
    s.to_csv(out / "image_stats.csv", index=False)

    ok = s[s.exists & s.get("error", pd.Series(index=s.index, dtype=object)).isna()]
    L = ["# Image audit\n", f"- Images in label table checked: {len(s)}",
         f"- Missing files: {int((~s.exists).sum())}",
         f"- Unreadable files: {int(s.get('error', pd.Series(dtype=object)).notna().sum())}",
         f"- Modes: {ok['mode'].value_counts().to_dict()}",
         f"- Sizes (w x h): {(ok.w.astype(int).astype(str) + 'x' + ok.h.astype(int).astype(str)).value_counts().head(5).to_dict()}",
         f"- Not {EXPECTED_SIZE[0]}x{EXPECTED_SIZE[1]}: {int(((ok.w != EXPECTED_SIZE[0]) | (ok.h != EXPECTED_SIZE[1])).sum())}"]
    dup_md5 = ok[ok.duplicated("md5", keep=False)]
    dup_hash = ok[ok.duplicated("ahash", keep=False)]
    cross = dup_hash.groupby("ahash").patient_id.nunique()
    L += [f"- Exact duplicate files: {len(dup_md5)}",
          f"- Near-duplicate groups (same 16x16 hash): {dup_hash.ahash.nunique()}, "
          f"of which span >1 patient (possible leakage): {int((cross > 1).sum())}"]
    side = pd.crosstab(ok.laterality, ok.breast_side)
    disagree = int(((ok.laterality == "L") != (ok.breast_side == "left")).sum())
    L += ["\n## Breast side in the image by laterality tag\n", side.to_string(),
          f"\nImages where the pixel rule and the laterality tag disagree: {disagree}. The pipeline flips by the pixel "
          "rule (the brighter side holds the breast); the tag is the independent check.",
          f"Images with a grey, not black, background (edge level above 20): {int((ok.edge_level > 20).sum())}. "
          "A rule with a fixed grey level fails on these."]
    L += ["\n## Intensity by acquisition group (8-bit)\n",
          ok.groupby("size_group")[["mean", "max", "zero_frac", "tissue_frac", "sat_frac"]].median().round(3).to_string()]
    L += ["\n## Saturated-pixel fraction by artefact flag (median)\n",
          ok.groupby("any_artefact")["sat_frac"].median().round(4).to_string()]
    (out / "images_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    # Contact sheets for visual inspection
    groups = {
        "positives": ok[ok.label == 1].sample(frac=1, random_state=1),
        "negatives": ok[ok.label == 0].sample(frac=1, random_state=1),
        "skin_marker": ok[ok["skin_marker"] == 1],
        "scar": ok[ok["scar"] == 1],
        "clip": ok[ok["clip"] == 1],  # bracket access: DataFrame.clip is a method
        "size_3580": ok[ok.orig_h == 3580].sample(frac=1, random_state=1),
        "highest_saturation": ok.sort_values("sat_frac", ascending=False),
    }
    for name, g in groups.items():
        contact_sheet(g, root, f"{name} ({len(g)} images)", out / f"sheet_{name}.png")
    print(f"\nwrote {out}/images_report.md, image_stats.csv and sheet_*.png")


if __name__ == "__main__":
    main()
