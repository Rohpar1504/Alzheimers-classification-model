#!/usr/bin/env python3
"""
p/q investigation - 95% confidence intervals (advisor's to-do: "confidence intervals").

Adds a range ("how sure are we?") to the main numbers of the p/q study, by bootstrapping:
the subjects are resampled with replacement N_BOOT times, the number is recomputed each
time, and the middle 95% of those values is the confidence interval (percentile method).
Resampling is done WITHIN each group (12 AD, 13 CN stay 12 and 13), so every bootstrap
sample has the same make-up as the real one.

1. Classification accuracy (25 subjects, same 100 folds as Steps 3 and Item 1):
     - the 9 node2vec models at p = q = 1 (Item 1 ranking: 3 measures x RF/MLP/LogReg)
     - node2vec + MLP with p/q tuned by nested CV (Step 3), one per measure
     - the difference tuned minus p = q = 1 (paired: same subjects, same folds)
   Each subject is tested once per repeat, so each subject gets a hit rate over the 25
   repeats; accuracy = mean hit rate over subjects, and the bootstrap resamples SUBJECTS.
   (Bootstrapping the 100 fold scores instead would give falsely narrow ranges, since
   the folds reuse the same 25 people.) Predictions are rebuilt from the saved results:
   the (p, q) chosen per fold is read from pq_nested_cv.csv, and every fold's accuracy
   is checked against the saved files before anything is reported.

2. AD vs CN p and q (Spearman networks, top model):
     - whole brain: each subject's winning p and q (Item 4)
     - per brain area (8) and per region (116): per-region winning p and q
   For each: AD and CN geometric means and the AD/CN ratio, each with its 95% CI.
   A ratio whose CI includes 1 means no clear AD vs CN difference.

Outputs (group-level numbers only, no subject IDs):
    outputs/results/pq_confidence_intervals.csv
    outputs/figures/pq_study/Confidence intervals.png / .pdf

Usage (needs the outputs of pq_nested_cv.py, pq_subject_fit.py and pq_region_fit.py):
    .venv/bin/python src/pq_confidence_intervals.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from pq_nested_cv import (make_mlp, nan_subject_ids, fmt, EMB_DIR, METHODS, N_OUTER,
                          N_REPEATS, SEED)
from pq_rank_models import CLASSIFIERS
from pq_ad_cn_scatter import FIG_DIR, RESULTS_DIR          # also sets the paper font style
from pq_top_model_ad_cn import subject_values
from pq_region_fit import OUT_DIR as REGION_DIR, AREAS

N_BOOT = 10_000
LEVEL = 0.95
MEASURE = "spearman"                       # AD vs CN part: top model's measure
TITLE = "Confidence intervals"
MEASURE_LABEL = {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall"}
CLF_LABEL = {"RandomForest": "RF", "MLP": "MLP", "LogisticReg": "LogReg"}


# ---- bootstrap helpers ------------------------------------------------------------------

def boot_index(n: int, rng) -> np.ndarray:
    """N_BOOT x n resampling indices (with replacement)."""
    return rng.integers(0, n, size=(N_BOOT, n))


def ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [50 * (1 - LEVEL), 50 * (1 + LEVEL)])
    return float(lo), float(hi)


def stratified_means(values: np.ndarray, is_ad: np.ndarray, rng) -> np.ndarray:
    """Bootstrap the overall mean, resampling AD and CN subjects separately."""
    ad, cn = values[is_ad], values[~is_ad]
    boot = np.concatenate([ad[boot_index(len(ad), rng)], cn[boot_index(len(cn), rng)]], axis=1)
    return boot.mean(axis=1)


# ---- 1. classification accuracy ---------------------------------------------------------

def hit_rates(make_clf, feats, y, splits, chosen=None) -> tuple[np.ndarray, np.ndarray]:
    """Per-subject hit rate over the repeats, and the per-fold accuracies (for checking)."""
    hits = np.zeros(len(y))
    fold_acc = []
    for k, (tr, te) in enumerate(splits):
        X = feats[chosen[k]] if chosen is not None else feats
        pred = make_clf().fit(X[tr], y[tr]).predict(X[te])
        hits[te] += pred == y[te]
        fold_acc.append(np.mean(pred == y[te]))
    return hits / N_REPEATS, np.array(fold_acc)


def accuracy_rows(rng) -> pd.DataFrame:
    ids = json.loads((EMB_DIR / "ids.json").read_text())
    labels = np.load(EMB_DIR / "labels.npy")
    excluded = nan_subject_ids()
    keep = np.array([i for i, sid in enumerate(ids) if sid not in excluded])
    y = labels[keep]
    is_ad = y == 1
    splits = list(RepeatedStratifiedKFold(n_splits=N_OUTER, n_repeats=N_REPEATS,
                                          random_state=SEED).split(np.zeros(len(y)), y))
    ranking = pd.read_csv(RESULTS_DIR / "pq_node2vec_ranking.csv")
    nested = pd.read_csv(RESULTS_DIR / "pq_nested_cv.csv")

    rows = []
    for method in METHODS:
        base_X = np.load(EMB_DIR / method / "p1_q1.npy")[keep]
        rates = {}
        for clf_name, make_clf in CLASSIFIERS.items():
            rates[clf_name], fold_acc = hit_rates(make_clf, base_X, y, splits)
            saved = ranking[(ranking.method == method)
                            & (ranking.model == f"node2vec+{clf_name}")].accuracy.iloc[0]
            assert np.isclose(fold_acc.mean(), saved, atol=1e-3), \
                f"{method} {clf_name}: rebuilt {fold_acc.mean():.4f} != saved {saved:.4f}"
            rows.append({"model": f"node2vec+{clf_name}", "method": method, "pq": "p=q=1",
                         "rates": rates[clf_name], "fold_mean": fold_acc.mean()})

        # tuned p/q: refit the (p, q) that Step 3 chose in each fold
        sub = nested[nested.method == method].sort_values(["repeat", "fold"])
        chosen = list(zip(sub.p, sub.q))
        feats = {pq: np.load(EMB_DIR / method / f"p{fmt(pq[0])}_q{fmt(pq[1])}.npy")[keep]
                 for pq in set(chosen)}
        tuned, fold_acc = hit_rates(make_mlp, feats, y, splits, chosen)
        assert np.allclose(fold_acc, sub.test_accuracy.to_numpy(), atol=1e-3), \
            f"{method} tuned: rebuilt fold accuracies differ from pq_nested_cv.csv"
        rows.append({"model": "node2vec+MLP", "method": method, "pq": "tuned (nested CV)",
                     "rates": tuned, "fold_mean": fold_acc.mean()})
        rows.append({"model": "node2vec+MLP", "method": method,
                     "pq": "tuned minus p=q=1", "rates": tuned - rates["MLP"],
                     "fold_mean": fold_acc.mean() - sub.baseline_accuracy.mean()})

    out = []
    for r in rows:
        lo, hi = ci(stratified_means(r["rates"], is_ad, rng))
        out.append({"analysis": "accuracy", "measure": r["method"], "model": r["model"],
                    "setting": r["pq"], "quantity": "accuracy" if "minus" not in r["pq"]
                    else "accuracy difference", "estimate": r["rates"].mean(),
                    "ci_low": lo, "ci_high": hi, "fold_mean": r["fold_mean"],
                    "n_AD": int(is_ad.sum()), "n_CN": int((~is_ad).sum())})
    return pd.DataFrame(out)


# ---- 2. AD vs CN p and q ----------------------------------------------------------------

def group_rows(level: str, category: str, param: str, log2v: np.ndarray, is_ad: np.ndarray,
               rng, area: str = "") -> list:
    """Geometric means per group and the AD/CN ratio, each with a bootstrap CI."""
    ad, cn = log2v[is_ad], log2v[~is_ad]
    boot_ad = ad[boot_index(len(ad), rng)].mean(axis=1)
    boot_cn = cn[boot_index(len(cn), rng)].mean(axis=1)
    base = {"analysis": f"AD vs CN ({level})", "measure": MEASURE, "model": "",
            "setting": category, "area": area, "parameter": param,
            "n_AD": len(ad), "n_CN": len(cn)}
    rows = []
    for name, est, boot in (("AD geometric mean", ad.mean(), boot_ad),
                            ("CN geometric mean", cn.mean(), boot_cn),
                            ("AD/CN ratio", ad.mean() - cn.mean(), boot_ad - boot_cn)):
        lo, hi = ci(boot)
        rows.append({**base, "quantity": name, "estimate": 2 ** est,
                     "ci_low": 2 ** lo, "ci_high": 2 ** hi})
    return rows


def pq_rows(rng) -> pd.DataFrame:
    rows = []
    whole = subject_values()                                   # Item 4, Spearman
    is_ad = (whole.group == "AD").to_numpy()
    for param in ("p", "q"):
        rows += group_rows("whole brain", "Whole brain", param,
                           whole[f"log2_{param}"].to_numpy(), is_ad, rng)

    best = pd.read_csv(REGION_DIR / "region_pq.csv")
    best = best[best.measure == MEASURE]
    groups = best.drop_duplicates("subject").set_index("subject").group.sort_index()
    region_area = best.drop_duplicates("region_name").set_index("region_name").area
    region_order = best.drop_duplicates("region").sort_values("region").region_name
    for param in ("p", "q"):
        lw = best.assign(v=np.log2(best[f"best_{param}"]))
        for level, col, cats in (("area", "area", AREAS), ("region", "region_name", region_order)):
            wide = lw.pivot_table(index="subject", columns=col, values="v",
                                  aggfunc="mean").loc[groups.index]
            for cat in cats:
                v = wide[cat].dropna()
                ad_mask = (groups.loc[v.index] == "AD").to_numpy()
                if ad_mask.sum() >= 2 and (~ad_mask).sum() >= 2:
                    rows += group_rows(level, cat, param, v.to_numpy(), ad_mask, rng,
                                       area=region_area[cat] if level == "region" else cat)
    return pd.DataFrame(rows)


# ---- figure -----------------------------------------------------------------------------

def forest(ax, labels, est, lo, hi, filled, ref, xlabel):
    """One row per label: dot = estimate, line = 95% CI, dashed line = reference."""
    yy = np.arange(len(labels))[::-1]
    ax.axvline(ref, color="0.6", lw=0.7, ls="--", zorder=0)
    for y_, e, a, b, f in zip(yy, est, lo, hi, filled):
        ax.plot([a, b], [y_, y_], color="0.2", lw=1.1, zorder=1)
        ax.scatter([e], [y_], s=26, zorder=2, linewidths=1.1,
                   facecolors="0.2" if f else "white", edgecolors="0.2")
    ax.set_yticks(yy, labels)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.set_xlabel(xlabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def make_figure(acc: pd.DataFrame, pq: pd.DataFrame):
    fig = plt.figure(figsize=(7.09, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.42, wspace=0.08)

    # A - accuracy (p=q=1 models filled, tuned hollow)
    ax = fig.add_subplot(gs[0, :])
    a = acc[acc.quantity == "accuracy"]
    labels = [f"{MEASURE_LABEL[r.measure]} · {CLF_LABEL[r.model.split('+')[1]]}"
              + (", tuned" if r.setting.startswith("tuned") else "")
              for r in a.itertuples()]
    forest(ax, labels, a.estimate, a.ci_low, a.ci_high, ~a.setting.str.startswith("tuned"),
           0.5, "Accuracy (95% CI; dashed line = chance)")
    ax.set_xlim(0.2, 1.0)
    handles = [plt.Line2D([], [], marker="o", ls="", color="0.2", markersize=5.5,
                          markerfacecolor=fc) for fc in ("0.2", "white")]
    ax.legend(handles, ["p = q = 1", "p, q tuned (nested CV)"], loc="lower right",
              frameon=False)
    ax.set_title("A  Classification accuracy, node2vec models (25 subjects)", loc="left")

    # B, C - AD/CN ratio of p and q, whole brain + 8 areas
    for k, param in enumerate(("p", "q")):
        ax = fig.add_subplot(gs[1, k])
        r = pq[(pq.quantity == "AD/CN ratio") & (pq.parameter == param)
               & pq.analysis.isin(["AD vs CN (whole brain)", "AD vs CN (area)"])]
        r = r.set_index("setting").loc[["Whole brain"] + AREAS]
        forest(ax, r.index.tolist(), np.log2(r.estimate), np.log2(r.ci_low),
               np.log2(r.ci_high), [True] * len(r), 0, f"AD / CN ratio of {param}")
        ticks = [0.25, 0.5, 1, 2, 4]
        ax.set_xticks(np.log2(ticks), [f"{t:g}" for t in ticks])
        ax.set_xlim(-2.2, 2.2)
        ax.axhline(len(AREAS) - 0.5, color="0.85", lw=0.6)
        if k:
            ax.tick_params(labelleft=False)
        ax.set_title(f"{'BC'[k]}  {param}, AD vs CN (Spearman)", loc="left")

    fig.suptitle(TITLE, fontsize=10, y=0.995)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.93, bottom=0.08)
    return fig


def main() -> None:
    warnings.filterwarnings("ignore")              # MLP convergence warnings on tiny folds
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    print(f"Confidence intervals: {int(LEVEL * 100)}% percentile bootstrap, {N_BOOT:,} "
          f"resamples, AD and CN resampled separately\n")

    acc = accuracy_rows(rng)
    print("  rebuilt predictions match the saved fold accuracies (Item 1 and Step 3)")
    pq = pq_rows(rng)
    table = pd.concat([acc, pq], ignore_index=True)[
        ["analysis", "measure", "model", "setting", "area", "parameter", "quantity",
         "estimate", "ci_low", "ci_high", "fold_mean", "n_AD", "n_CN"]]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "pq_confidence_intervals.csv"
    table.round(4).to_csv(out_csv, index=False)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = make_figure(acc, pq)
    fig.savefig(FIG_DIR / f"{TITLE}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{TITLE}.pdf")
    plt.close(fig)

    print("\n  Accuracy (mean over subjects, 95% CI)")
    for r in acc.itertuples():
        print(f"    {r.measure:<9}{r.model:<24}{r.setting:<20}{r.estimate:>7.3f}  "
              f"[{r.ci_low:.3f}, {r.ci_high:.3f}]")
    print("\n  AD/CN ratio, whole brain and areas (95% CI; includes 1 = no clear difference)")
    ratios = pq[(pq.quantity == "AD/CN ratio") & (pq.analysis != "AD vs CN (region)")]
    for r in ratios.itertuples():
        flag = "" if r.ci_low <= 1 <= r.ci_high else "   <- CI excludes 1"
        print(f"    {r.setting:<12} {r.parameter}  {r.estimate:.2f}  "
              f"[{r.ci_low:.2f}, {r.ci_high:.2f}]{flag}")
    reg = pq[(pq.quantity == "AD/CN ratio") & (pq.analysis == "AD vs CN (region)")]
    n_out = int(((reg.ci_low > 1) | (reg.ci_high < 1)).sum())
    print(f"    regions: {n_out} of {len(reg)} region ratios have a CI excluding 1 "
          f"(no multiple-testing correction for CIs)")
    print(f"\nSaved -> {out_csv.name}, figure '{TITLE}' (.png/.pdf)  "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
