"""Evaluate trained models, and their ensemble, on one set of images.

Everything that is chosen is chosen on VALIDATION scores and then applied unchanged:
- calibration (two numbers per model, see vindr_cls.metrics.platt_fit);
- the decision thresholds (primary: sensitivity >= 0.90 on validation; secondary: Youden);
- the ensemble = plain mean of the calibrated probabilities (no weights to tune).

Needs, in every run folder: val_predictions.csv and <eval_set>_predictions.csv, both
written by predict.py (so all models are scored the same way).

Baselines (--baselines, written by frozen_baseline.py) get the same treatment: calibration
and thresholds from validation, then the same tables. They are never part of the ensemble,
and each one is compared with the fine-tuned model of the same network.

Writes to <out>/<eval_set>/:
    summary.md       tables for the report
    metrics.json     every number, machine-readable (strict JSON: a number that cannot be
                     computed, such as the ROC-AUC of a group with one class only, is null)
    thresholds.json  calibration and thresholds fixed on validation
    scores.csv       calibrated probability of every model for every image
    roc.png, pr.png, calibration.png, confusion.png

Usage:
    python scripts/evaluate.py --runs outputs/runs/convnext_tiny outputs/runs/swinv2_tiny --eval_set test
    python scripts/evaluate.py --runs outputs/runs/convnext_tiny outputs/runs/swinv2_tiny \
        --baselines outputs/runs/convnext_tiny_frozen outputs/runs/swinv2_tiny_frozen --eval_set test

Sensitivity analysis (--exclude_val_patients): drop the images of the given patients from the
validation scores before calibration and thresholds are fitted, then score the chosen set as
usual. Use a separate --out folder; this does not replace the main evaluation.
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
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from vindr_cls import metrics as M  # noqa: E402
from vindr_cls.aggregate import aggregate  # noqa: E402

RATES = ["sensitivity", "specificity", "precision", "npv", "f1"]


def fmt(v: float, ci=None, d: int = 3) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:.{d}f}" + (f" ({ci[0]:.{d}f}–{ci[1]:.{d}f})" if ci else "")


def strict(o):
    """NaN and infinity become None (null in JSON), so the file is valid JSON for any reader."""
    if isinstance(o, dict):
        return {k: strict(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [strict(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def dump(obj) -> str:
    return json.dumps(strict(obj), indent=2, allow_nan=False)


def md_table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folders, one per model")
    ap.add_argument("--baselines", nargs="*", default=[], help="run folders of baselines: same tables, never in the ensemble")
    ap.add_argument("--eval_set", default="val", choices=["val", "test"])
    ap.add_argument("--splits", default="data/processed/splits.csv")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--target_sensitivity", type=float, default=0.90)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude_val_patients", nargs="*", default=[],
                    help="sensitivity analysis: patient IDs whose validation images are left out of calibration and thresholds")
    args = ap.parse_args()
    excluded = set(args.exclude_val_patients)
    out = pathlib.Path(args.out) / args.eval_set
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ scores, calibrated on validation
    fixed, val_p, ev_p, ev_raw = {}, {}, {}, {}
    val = ev = None
    base_names = [pathlib.Path(r).name for r in args.baselines]
    for run in map(pathlib.Path, [*args.baselines, *args.runs]):       # baselines first, so the tables read top to bottom
        name = run.name
        v = pd.read_csv(run / "val_predictions.csv")
        e = pd.read_csv(run / f"{args.eval_set}_predictions.csv")
        if excluded:
            assert excluded <= set(v.patient_id), "--exclude_val_patients: some IDs are not in the validation set"
            v = v[~v.patient_id.isin(excluded)].reset_index(drop=True)
            if args.eval_set == "val":
                e = e[~e.patient_id.isin(excluded)].reset_index(drop=True)
        if val is None:
            val, ev = v, e
        assert (v.image_id.values == val.image_id.values).all() and (e.image_id.values == ev.image_id.values).all(), \
            f"{name}: images differ from the first run"
        a, b = M.platt_fit(v.logit.to_numpy(), v.label.to_numpy())
        fixed[name] = {"calibration_a": a, "calibration_b": b}
        val_p[name] = M.platt_apply(v.logit.to_numpy(), a, b)
        ev_p[name] = M.platt_apply(e.logit.to_numpy(), a, b)
        ev_raw[name] = M.sigmoid(e.logit.to_numpy())
    singles = list(val_p)                                              # every single network, baselines included
    models = [n for n in singles if n not in base_names]               # the fine-tuned models: only these are averaged
    if len(models) > 1:
        val_p["ensemble"] = np.mean([val_p[m] for m in models], axis=0)
        ev_p["ensemble"] = np.mean([ev_p[m] for m in models], axis=0)
        fixed["ensemble"] = {"rule": "mean of the calibrated probabilities of " + " and ".join(models)}
    names = list(val_p)

    yv, y = val.label.to_numpy().astype(int), ev.label.to_numpy().astype(int)
    n_excluded = len(pd.read_csv(pathlib.Path(args.runs[0]) / "val_predictions.csv")) - len(val)
    for n in names:
        fixed[n]["threshold_primary"] = M.threshold_for_sensitivity(yv, val_p[n], args.target_sensitivity)
        fixed[n]["threshold_youden"] = M.threshold_youden(yv, val_p[n])
    (out / "thresholds.json").write_text(dump(fixed), encoding="utf-8")

    # ------------------------------------------------ point estimates
    res = {}
    for n in names:
        r = M.ranking(y, ev_p[n])
        r["primary"] = M.confusion(y, ev_p[n], fixed[n]["threshold_primary"])
        r["youden"] = M.confusion(y, ev_p[n], fixed[n]["threshold_youden"])
        r["ece"], r["brier"] = M.ece(y, ev_p[n]), M.brier(y, ev_p[n])
        if n in ev_raw:
            r["ece_before"], r["brier_before"] = M.ece(y, ev_raw[n]), M.brier(y, ev_raw[n])
        res[n] = r

    # ------------------------------------------------ patient-level bootstrap
    boot = {n: {k: [] for k in ["roc_auc", "pr_auc"] + RATES} for n in names}
    core = [n for n in names if n not in base_names]                   # fine-tuned models and their ensemble
    pairs = [(a, b) for i, a in enumerate(core) for b in core[i + 1:]]
    for b in base_names:                                               # fine-tuned model against its own baseline
        pairs += [(m, b) for m in ([m for m in models if b.startswith(m)] or models)]
    diff = {p: [] for p in pairs}
    for idx in M.patient_bootstrap(ev.patient_id.to_numpy(), args.bootstrap, args.seed):
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        auc = {}
        for n in names:
            pb = ev_p[n][idx]
            rk = M.ranking(yb, pb)
            auc[n] = rk["roc_auc"]
            cf = M.confusion(yb, pb, fixed[n]["threshold_primary"])
            for k in ["roc_auc", "pr_auc"]:
                boot[n][k].append(rk[k])
            for k in RATES:
                boot[n][k].append(cf[k])
        for a, b in pairs:
            diff[(a, b)].append(auc[a] - auc[b])
    for n in names:
        res[n]["ci"] = {k: M.percentile_ci(v) for k, v in boot[n].items()}
    comparisons = []
    for (a, b), d in diff.items():
        d = np.asarray(d)
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        comparisons.append({"a": a, "b": b, "delta_auc": res[a]["roc_auc"] - res[b]["roc_auc"],
                            "ci": M.percentile_ci(d), "p_bootstrap": p})

    # ------------------------------------------------ breast and patient level
    levels = {}
    for n in names:
        s = ev[["patient_id", "breast_id", "label"]].assign(score=ev_p[n])
        levels[n] = {lv: M.ranking(g.label.to_numpy().astype(int), g.score.to_numpy())["roc_auc"]
                     for lv, g in (("breast", aggregate(s, "breast")), ("patient", aggregate(s, "patient")))}

    # ------------------------------------------------ subgroups (image level, every model)
    meta = pd.read_csv(args.splits).set_index("image_id").loc[ev.image_id]
    groups = {
        "All images": np.ones(len(ev), bool),
        "View CC": (meta["view"] == "CC").to_numpy(), "View MLO": (meta["view"] == "MLO").to_numpy(),
        "Scans 3580 px high": (meta.orig_h == 3580).to_numpy(), "Other scans": (meta.orig_h != 3580).to_numpy(),
        **{f"Density {d}": (meta.density == d).to_numpy() for d in "ABCD"},
        "With scar or skin marker": ((meta.scar == 1) | (meta.skin_marker == 1)).to_numpy(),
        "Without scar or skin marker": ((meta.scar == 0) & (meta.skin_marker == 0)).to_numpy(),
        "Positive views with a marked finding": ((meta.label == 1) & meta.view_has_box.astype(bool)).to_numpy() | (meta.label == 0).to_numpy(),
    }
    sub = {}
    for g, m in groups.items():
        row = {"n": int(m.sum()), "positive": int(y[m].sum())}
        for n in names:
            ok = 0 < y[m].sum() < m.sum()
            row[n] = {"roc_auc": M.ranking(y[m], ev_p[n][m])["roc_auc"] if ok else float("nan"),
                      **{k: M.confusion(y[m], ev_p[n][m], fixed[n]["threshold_primary"])[k] for k in ("sensitivity", "specificity")}}
        sub[g] = row
    by_birads = {}
    for b in sorted(ev.birads.unique()):
        m = (ev.birads == b).to_numpy()
        by_birads[int(b)] = {"n": int(m.sum()), **{n: float((ev_p[n][m] >= fixed[n]["threshold_primary"]).mean()) for n in names}}

    # ------------------------------------------------ figures
    fig, ax = plt.subplots(figsize=(5, 5))
    for n in names:
        fpr, tpr, _ = roc_curve(y, ev_p[n])
        ax.plot(fpr, tpr, label=f"{n} (AUC {res[n]['roc_auc']:.3f})")
        c = res[n]["primary"]
        ax.plot(1 - c["specificity"], c["sensitivity"], "o", color=ax.lines[-1].get_color())
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set(xlabel="1 − specificity", ylabel="sensitivity", title=f"ROC, {args.eval_set} set (dot = primary threshold)")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(out / "roc.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    for n in names:
        pr, rc, _ = precision_recall_curve(y, ev_p[n])
        ax.plot(rc, pr, label=f"{n} (PR-AUC {res[n]['pr_auc']:.3f})")
    ax.axhline(y.mean(), ls=":", color="grey", label=f"chance ({y.mean():.3f})")
    ax.set(xlabel="recall (sensitivity)", ylabel="precision", title=f"Precision–recall, {args.eval_set} set")
    ax.legend(loc="upper right"); fig.tight_layout(); fig.savefig(out / "pr.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, len(singles), figsize=(4.6 * len(singles), 4.4), squeeze=False)
    for ax, n in zip(axes[0], singles):
        for p, lab in ((ev_raw[n], f"before (ECE {res[n]['ece_before']:.3f})"), (ev_p[n], f"after (ECE {res[n]['ece']:.3f})")):
            pts = M.reliability_points(y, p)
            ax.plot([q[0] for q in pts], [q[1] for q in pts], "o-", label=lab)
        ax.plot([0, 1], [0, 1], ":", color="grey")
        ax.set(xlabel="predicted probability", ylabel="observed share of positives", title=f"Calibration: {n}")
        ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out / "calibration.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.6), squeeze=False)
    for ax, n in zip(axes[0], names):
        c = res[n]["primary"]
        mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > mat.max() / 2 else "black", fontsize=12)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["negative", "positive"], yticklabels=["negative", "positive"],
               xlabel="predicted", ylabel="true", title=n)
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=150); plt.close(fig)

    # ------------------------------------------------ files
    scores = ev[["patient_id", "image_id", "breast_id", "birads", "label"]].copy()
    for n in names:
        scores[n] = ev_p[n]
    scores.to_csv(out / "scores.csv", index=False)
    payload = {"eval_set": args.eval_set, "images": len(ev), "positive": int(y.sum()), "patients": int(ev.patient_id.nunique()),
               "bootstrap": args.bootstrap, "fixed_on_validation": fixed, "results": res, "comparisons": comparisons,
               "levels": levels, "subgroups": sub, "flagged_positive_by_birads": by_birads}
    if excluded:
        payload["excluded_val_patients"] = sorted(excluded)
        payload["excluded_val_images"] = int(n_excluded)
    (out / "metrics.json").write_text(dump(payload), encoding="utf-8")

    L = [f"# Evaluation on the {args.eval_set} set", "",
         f"{len(ev):,} images ({int(y.sum()):,} positive, {100 * y.mean():.1f} %) from {ev.patient_id.nunique():,} patients. "
         f"Ranges are 95 % intervals from {args.bootstrap:,} bootstrap samples drawn by patient.", ""]
    if excluded:
        L += [f"**Sensitivity analysis: {n_excluded} validation images of {len(excluded)} patient(s) "
              f"({', '.join(sorted(excluded))}) were left out before calibration and thresholds were fitted. "
              "These are not the main results.**", ""]
    if args.eval_set == "val":
        L += ["**Validation is also where the calibration and the thresholds were fitted, so these numbers are optimistic. "
              "Use them to check the pipeline, not as results.**", ""]
    if base_names:
        L += [f"Baselines ({', '.join(base_names)}): the same networks with their ImageNet weights frozen and only a new last layer "
              "trained (`scripts/frozen_baseline.py`). They are not part of the ensemble.", ""]
    L += ["## Fixed on validation, before this set was scored", "",
          md_table(["Model", "Calibration a", "Calibration b", f"Primary threshold (sensitivity ≥ {args.target_sensitivity:.2f} on validation)", "Youden threshold"],
                   [[n, fmt(fixed[n].get("calibration_a")), fmt(fixed[n].get("calibration_b")),
                     fmt(fixed[n]["threshold_primary"], d=4), fmt(fixed[n]["threshold_youden"], d=4)] for n in names]), "",
          "## Ranking and calibration", "",
          md_table(["Model", "ROC-AUC", "PR-AUC", "Brier before → after", "ECE before → after"],
                   [[n, fmt(res[n]["roc_auc"], res[n]["ci"]["roc_auc"]), fmt(res[n]["pr_auc"], res[n]["ci"]["pr_auc"]),
                     (fmt(res[n].get("brier_before"), d=4) + " → " if n in ev_raw else "") + fmt(res[n]["brier"], d=4),
                     (fmt(res[n].get("ece_before")) + " → " if n in ev_raw else "") + fmt(res[n]["ece"])] for n in names]), ""]
    for key, title in (("primary", f"At the primary threshold (sensitivity ≥ {args.target_sensitivity:.2f} on validation)"),
                       ("youden", "At the Youden threshold")):
        L += [f"## {title}", "",
              md_table(["Model", "Sensitivity", "Specificity", "Precision", "F1", "NPV", "TP", "FP", "FN", "TN"],
                       [[n] + [fmt(res[n][key][k], res[n]["ci"][k] if key == "primary" else None) for k in ["sensitivity", "specificity", "precision", "f1", "npv"]]
                        + [f"{res[n][key][k]:,}" for k in ["tp", "fp", "fn", "tn"]] for n in names]), ""]
    if comparisons:
        L += ["## Differences in ROC-AUC (paired bootstrap by patient)", "",
              md_table(["Comparison", "Difference", "95 % interval", "p (bootstrap)"],
                       [[f"{c['a']} − {c['b']}", f"{c['delta_auc']:+.3f}", f"{c['ci'][0]:+.3f} to {c['ci'][1]:+.3f}",
                         f"{c['p_bootstrap']:.3f}" if c["p_bootstrap"] >= 0.001 else "< 0.001"] for c in comparisons]), ""]
    L += ["## Other units (ROC-AUC; score = highest of the views)", "",
          md_table(["Model", "Image", "Breast", "Patient"], [[n, fmt(res[n]["roc_auc"]), fmt(levels[n]["breast"]), fmt(levels[n]["patient"])] for n in names]), "",
          "## Subgroups (ROC-AUC; sensitivity / specificity at the primary threshold)", "",
          md_table(["Group", "Images", "Positive"] + names,
                   [[g, f"{r['n']:,}", f"{r['positive']:,}"] + [f"{fmt(r[n]['roc_auc'])}; {fmt(r[n]['sensitivity'], d=2)} / {fmt(r[n]['specificity'], d=2)}" for n in names]
                    for g, r in sub.items()]), "",
          "## Share of images called positive, by BI-RADS category (primary threshold)", "",
          md_table(["BI-RADS", "Images"] + names, [[b, f"{r['n']:,}"] + [f"{100 * r[n]:.1f} %" for n in names] for b, r in by_birads.items()]), ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
