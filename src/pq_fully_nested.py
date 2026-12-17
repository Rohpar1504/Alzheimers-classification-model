#!/usr/bin/env python3
"""
Fully nested test of the whole pipeline (advisor's to-do: "check and make sure that I am
using a set of subjects and then training the rest of the subjects so that way outputs
are more generalized").

Why: the headline model (Spearman + node2vec p = q = 1 + MLP) was picked because it scored
best on these same 25 subjects, so its accuracy is optimistic. Here the WHOLE choice -
connectivity measure, classifier and node2vec (p, q) - is made inside the training
subjects only, and the hidden subjects are used once, to score that choice.

How (same 100 outer folds as Steps 3/5 and Items 1/#9: 4-fold x 25 repeats, seed 0):
    1. Hide the outer test fold (~6 subjects).
    2. On the ~19 training subjects only, score all 225 recipes
           3 measures x 3 classifiers (RF, MLP, LogReg) x 25 (p, q)
       by 3-fold inner CV (same inner splits as Step 3). Best mean inner accuracy wins;
       ties go to p = q = 1 first (smallest |log2 p| + |log2 q|), then the simpler
       classifier (LogReg, MLP, RF), then Pearson, Spearman, Kendall.
    3. Refit the winner on all training subjects, predict the hidden subjects once.
Also recorded on the same folds, for comparison:
    - "fully nested, 9 recipes": the same choice limited to p = q = 1
    - "picked after looking": Spearman + MLP at p = q = 1 used in every fold
Fixed, not searched (set up front): top 20% edges, embedding size 64, walk settings,
exclusion of the 3 NaN subjects. Embeddings are the cached ones from pq_embeddings.py.

Accuracy and its 95% CI are computed as in #9 (pq_confidence_intervals.py): per-subject
hit rate over the 25 repeats, bootstrap resampling SUBJECTS within AD and CN.

Checks (printed PASS/FAIL):
    - train and test subjects never overlap
    - flipping the hidden subjects' labels does not change the recipe chosen (fold 0)
    - the choice limited to Spearman + MLP reproduces Step 3's saved choice and accuracy
      in every fold (pq_nested_cv.csv)

Outputs:
    outputs/results/pq_fully_nested.csv               one row per outer fold
    outputs/results/pq_fully_nested_summary.csv       accuracies + CIs, how often each
                                                      recipe was chosen
    outputs/results/pq_fully_nested_inner_scores.csv  all 225 inner scores per fold
    outputs/figures/pq_study/Fully nested test of the whole pipeline.png / .pdf
    data/pq_fully_nested/parts/                       per-fold predictions (git-ignored;
                                                      an interrupted run resumes here)

Usage:
    .venv/bin/python src/pq_fully_nested.py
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
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from pq_grid import PQ_GRID, DEEPWALK_BASELINE
from pq_nested_cv import (nan_subject_ids, baseline_distance, fmt, EMB_DIR, METHODS,
                          N_OUTER, N_INNER, N_REPEATS, SEED, PROJECT_ROOT)
from pq_rank_models import CLASSIFIERS
from pq_confidence_intervals import stratified_means, ci, MEASURE_LABEL, CLF_LABEL
from pq_ad_cn_scatter import FIG_DIR, RESULTS_DIR

TITLE = "Fully nested test of the whole pipeline"
PARTS_DIR = PROJECT_ROOT / "data" / "pq_fully_nested" / "parts"
CLF_ORDER = ["LogisticReg", "MLP", "RandomForest"]        # simplest first, for ties
AFTER_LOOKING = ("spearman", "MLP", DEEPWALK_BASELINE)    # the headline model
# every recipe, in tie-break order
RECIPES = sorted([(m, c, pq) for m in METHODS for c in CLF_ORDER for pq in PQ_GRID],
                 key=lambda r: (baseline_distance(r[2]), CLF_ORDER.index(r[1]),
                                METHODS.index(r[0]), PQ_GRID.index(r[2])))


def load_data():
    ids = json.loads((EMB_DIR / "ids.json").read_text())
    labels = np.load(EMB_DIR / "labels.npy")
    excluded = nan_subject_ids()
    keep = np.array([i for i, sid in enumerate(ids) if sid not in excluded])
    feats = {(m, pq): np.load(EMB_DIR / m / f"p{fmt(pq[0])}_q{fmt(pq[1])}.npy")[keep]
             for m in METHODS for pq in PQ_GRID}
    return feats, labels[keep]


def inner_scores(feats, y, tr, inner_seed) -> dict:
    """Mean 3-fold inner accuracy of every recipe, using training subjects only."""
    y_tr = y[tr]
    inner = list(StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=inner_seed)
                 .split(np.zeros(len(y_tr)), y_tr))
    scores = {}
    for m, c, pq in RECIPES:
        X = feats[(m, pq)][tr]
        accs = [accuracy_score(y_tr[va], CLASSIFIERS[c]().fit(X[i], y_tr[i]).predict(X[va]))
                for i, va in inner]
        scores[(m, c, pq)] = float(np.mean(accs))
    return scores


def best(scores: dict, allowed=lambda r: True):
    """Highest inner score among allowed recipes; RECIPES order breaks ties."""
    cands = [r for r in RECIPES if allowed(r)]
    top = max(scores[r] for r in cands)
    return next(r for r in cands if np.isclose(scores[r], top))


def run_fold(k: int, tr: np.ndarray, te: np.ndarray) -> Path:
    warnings.filterwarnings("ignore")
    out = PARTS_DIR / f"fold_{k:03d}.json"
    if out.exists():
        return out
    feats, y = load_data()
    scores = inner_scores(feats, y, tr, inner_seed=SEED + k)    # same seed as Step 3

    def test(recipe):
        m, c, pq = recipe
        X = feats[(m, pq)]
        return CLASSIFIERS[c]().fit(X[tr], y[tr]).predict(X[te]).tolist()

    choices = {"full": best(scores),
               "p1q1": best(scores, lambda r: r[2] == DEEPWALK_BASELINE),
               "step3": best(scores, lambda r: r[0] == "spearman" and r[1] == "MLP"),
               "after_looking": AFTER_LOOKING}
    rec = {"k": k, "test_idx": te.tolist(),
           "choices": {n: [r[0], r[1], r[2][0], r[2][1], scores[r]] for n, r in choices.items()},
           "preds": {n: test(r) for n, r in choices.items()},
           "scores": [[m, c, pq[0], pq[1], s] for (m, c, pq), s in scores.items()]}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.rename(out)
    return out


def report(name: str, ok: bool, detail: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def make_figure(summary: pd.DataFrame, counts: pd.DataFrame):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.09, 3.1),
                                     gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.35})
    # A - accuracy with 95% CI
    rows = summary[summary.quantity == "accuracy"].iloc[::-1]
    yy = np.arange(len(rows))
    ax_a.axvline(0.5, color="0.6", lw=0.7, ls="--", zorder=0)
    for y_, r in zip(yy, rows.itertuples()):
        ax_a.plot([r.ci_low, r.ci_high], [y_, y_], color="0.2", lw=1.1)
        ax_a.scatter([r.estimate], [y_], s=26, zorder=2, linewidths=1.1, edgecolors="0.2",
                     facecolors="white" if r.analysis.startswith("Fully") else "0.2")
    ax_a.set_yticks(yy, rows.label)
    ax_a.set_xlim(0.2, 1.0)
    ax_a.set_ylim(-0.6, len(rows) - 0.4)
    ax_a.set_xlabel("Accuracy (95% CI; dashed line = chance)")
    ax_a.set_title("A  Accuracy on hidden subjects", loc="left")

    # B - which measure x classifier the full search chose (bubble area = % of folds)
    for (m, c), share in counts.items():
        x, y_ = METHODS.index(m), CLF_ORDER.index(c)
        ax_b.scatter([x], [y_], s=share * 9, facecolors="0.35", edgecolors="white", lw=0.6)
        ax_b.annotate(f"{share:.0f}%", (x, y_), xytext=(0, -11 - np.sqrt(share * 9) / 2),
                      textcoords="offset points", ha="center", fontsize=7)
    ax_b.set_xticks(range(3), [MEASURE_LABEL[m] for m in METHODS], fontsize=7)
    ax_b.set_yticks(range(3), [CLF_LABEL[c] for c in CLF_ORDER])
    ax_b.set_xlim(-0.6, 2.6)
    ax_b.set_ylim(-0.8, 2.6)
    ax_b.set_title("B  Recipe chosen (% of folds)", loc="left")
    for ax in (ax_a, ax_b):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(TITLE, fontsize=10, y=0.99)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.82, bottom=0.17)
    return fig


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    feats, y = load_data()
    is_ad = y == 1
    splits = list(RepeatedStratifiedKFold(n_splits=N_OUTER, n_repeats=N_REPEATS,
                                          random_state=SEED).split(np.zeros(len(y)), y))
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [k for k in range(len(splits)) if not (PARTS_DIR / f"fold_{k:03d}.json").exists()]
    print(f"{TITLE}: {len(y)} subjects (AD={int(is_ad.sum())}, CN={int((~is_ad).sum())}), "
          f"{len(splits)} outer folds, {len(RECIPES)} recipes x {N_INNER}-fold inner CV")
    print(f"{len(todo)} folds to run on {min(8, os.cpu_count() or 1)} cores\n", flush=True)

    done = 0
    for _ in Parallel(n_jobs=min(8, os.cpu_count() or 1), return_as="generator_unordered")(
            delayed(run_fold)(k, *splits[k]) for k in todo):
        done += 1
        if done % 10 == 0 or done == len(todo):
            print(f"  {done}/{len(todo)} folds  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    parts = [json.loads((PARTS_DIR / f"fold_{k:03d}.json").read_text())
             for k in range(len(splits))]

    # ---- checks ----
    print("\nChecks")
    ok = report("train/test never overlap", all(not set(tr) & set(te) for tr, te in splits),
                f"{len(splits)} folds")
    tr0, te0 = splits[0]
    y_flip = y.copy()
    y_flip[te0] = 1 - y_flip[te0]
    flip_choice = best(inner_scores(feats, y_flip, tr0, inner_seed=SEED))
    real_choice = parts[0]["choices"]["full"][:4]
    ok &= report("hidden labels do not affect the choice (fold 0)",
                 list(flip_choice[:2]) + list(flip_choice[2]) == real_choice,
                 f"chosen {real_choice}, with hidden labels flipped "
                 f"{[*flip_choice[:2], *flip_choice[2]]}")
    step3 = pd.read_csv(RESULTS_DIR / "pq_nested_cv.csv")
    step3 = step3[step3.method == "spearman"].sort_values(["repeat", "fold"]).reset_index()
    same = all((pt["choices"]["step3"][2], pt["choices"]["step3"][3]) == (r.p, r.q)
               and np.isclose(np.mean(np.array(pt["preds"]["step3"]) == y[pt["test_idx"]]),
                              r.test_accuracy, atol=1e-3)
               for pt, r in zip(parts, step3.itertuples()))
    ok &= report("Spearman + MLP choice reproduces Step 3", same, "all 100 folds")
    if not ok:
        sys.exit("A check failed - results not written.")

    # ---- per-fold table and inner scores ----
    fold_rows, score_rows = [], []
    for pt in parts:
        k, te = pt["k"], np.array(pt["test_idx"])
        row = {"repeat": k // N_OUTER, "fold": k % N_OUTER}
        for name in ("full", "p1q1", "after_looking"):
            m, c, p, q, s = pt["choices"][name]
            acc = float(np.mean(np.array(pt["preds"][name]) == y[te]))
            row.update({f"{name}_measure": m, f"{name}_classifier": c, f"{name}_p": p,
                        f"{name}_q": q, f"{name}_inner_accuracy": round(s, 4),
                        f"{name}_test_accuracy": round(acc, 4)})
        fold_rows.append(row)
        score_rows += [{"repeat": k // N_OUTER, "fold": k % N_OUTER, "measure": m,
                        "classifier": c, "p": p, "q": q, "inner_accuracy": round(s, 4)}
                       for m, c, p, q, s in pt["scores"]]
    folds = pd.DataFrame(fold_rows)

    # ---- accuracy with CI (per-subject hit rate, bootstrap subjects) ----
    rate = {}
    for name in ("full", "p1q1", "after_looking"):
        hits = np.zeros(len(y))
        for pt in parts:
            te = np.array(pt["test_idx"])
            hits[te] += np.array(pt["preds"][name]) == y[te]
        rate[name] = hits / N_REPEATS
    rng = np.random.default_rng(SEED)
    labels = {"after_looking": ("Picked after looking", "Spearman · MLP, p = q = 1"),
              "p1q1": ("Fully nested, 9 recipes", "measure x classifier, p = q = 1"),
              "full": ("Fully nested, 225 recipes", "measure x classifier x p, q")}
    summary = []
    for name, (analysis, detail) in labels.items():
        lo, hi = ci(stratified_means(rate[name], is_ad, rng))
        summary.append({"analysis": analysis, "detail": detail, "quantity": "accuracy",
                        "label": f"{analysis}\n({detail})", "estimate": rate[name].mean(),
                        "ci_low": lo, "ci_high": hi,
                        "fold_mean": folds[f"{name}_test_accuracy"].mean()})
    for name in ("full", "p1q1"):
        lo, hi = ci(stratified_means(rate[name] - rate["after_looking"], is_ad, rng))
        summary.append({"analysis": labels[name][0], "detail": "minus picked after looking",
                        "quantity": "accuracy difference", "label": "",
                        "estimate": (rate[name] - rate["after_looking"]).mean(),
                        "ci_low": lo, "ci_high": hi, "fold_mean": np.nan})
    counts = (folds.groupby(["full_measure", "full_classifier"]).size()
              / len(folds) * 100)
    pq_counts = folds.groupby(["full_p", "full_q"]).size().sort_values(ascending=False)
    for (m, c), share in counts.items():
        summary.append({"analysis": "Fully nested, 225 recipes", "detail": f"{m} + {c}",
                        "quantity": "% of folds choosing measure + classifier",
                        "estimate": share})
    for (p, q), n in pq_counts.items():
        summary.append({"analysis": "Fully nested, 225 recipes", "detail": f"p={p:g}, q={q:g}",
                        "quantity": "% of folds choosing p, q", "estimate": 100 * n / len(folds)})
    summary = pd.DataFrame(summary)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    folds.to_csv(RESULTS_DIR / "pq_fully_nested.csv", index=False)
    summary.drop(columns="label").round(4).to_csv(
        RESULTS_DIR / "pq_fully_nested_summary.csv", index=False)
    pd.DataFrame(score_rows).to_csv(RESULTS_DIR / "pq_fully_nested_inner_scores.csv", index=False)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = make_figure(summary, counts)
    fig.savefig(FIG_DIR / f"{TITLE}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{TITLE}.pdf")
    plt.close(fig)

    print("\nAccuracy on hidden subjects (mean over subjects, 95% CI)")
    for r in summary[summary.quantity.str.startswith("accuracy")].itertuples():
        print(f"  {r.analysis:<27} {r.detail:<34} {r.estimate:>7.3f}  "
              f"[{r.ci_low:.3f}, {r.ci_high:.3f}]")
    print("\nRecipe chosen by the full search (% of 100 folds)")
    for (m, c), share in counts.sort_values(ascending=False).items():
        print(f"  {m:<9} + {c:<13} {share:>4.0f}%")
    print("  most chosen (p, q): " + ", ".join(
        f"({p:g},{q:g}) {100 * n / len(folds):.0f}%" for (p, q), n in pq_counts.head(4).items()))
    print(f"\nSaved -> pq_fully_nested.csv, pq_fully_nested_summary.csv, "
          f"pq_fully_nested_inner_scores.csv, figure '{TITLE}'  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
