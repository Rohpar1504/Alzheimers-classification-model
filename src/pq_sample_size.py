#!/usr/bin/env python3
"""
Sample size analysis (advisor's to-do: "design a sample size empirical analysis on the
ADNI data subjects (power test)" and "power analysis to find the right sample size using
simulation (MLP)").

POWER = the chance that a study of a given size detects a real effect. Target: 80%.

PART 1 - EMPIRICAL (real ADNI subjects, up to the 25 we have)
    For n = 8, 10, ..., 24 and 25 subjects (AD/CN as balanced as possible), draw
    N_DRAWS random subsets of real subjects. On each subset:
      * top model (Spearman node2vec p = q = 1 embeddings + the same MLP(32)):
        accuracy = mean of 4-fold x 5 repeats CV; "significant" = one-sided binomial
        test of the first repeat's out-of-fold predictions (each subject predicted
        once) against chance 0.5, p < 0.05
      * AD vs CN tests used in the paper (permutation test of the difference in means,
        10,000 shuffles, p < 0.05): whole-brain p and q (log2), and for each of the 8
        brain areas p, q (log2 area mean), P(stay local) and P(move out) - 34 tests.
        Figures show the three highlighted ones (insula P(move out), insula q,
        whole-brain q); the tables have all 34.
    Power = share of subsets that reach significance (95% Wilson CI).
    Note: subsets near n = 25 overlap heavily, so those points are not independent.

PART 2 - SIMULATION (standard Monte Carlo power analysis)
    1. a "fake data recipe" estimated from the real (pilot) data
    2. for each sample size, generate many fake studies
    3. run the same analysis on each and record success
    4. power = share of successes; n needed = where power first reaches 80%
    Pilot effects are usually over-estimated (we picked the best model / regions), so
    every simulation is run at 100%, 75% and 50% of the observed effect.

  A. MLP: each subject = 64 numbers (node2vec embedding). Recipe = AD mean, CN mean and
     a shared Ledoit-Wolf shrinkage covariance (multivariate normal). Same MLP, same
     4-fold CV and binomial test as Part 1. Also reports the TRUE accuracy of the model
     trained on the n fake subjects, on N_TEST separate fake subjects.
     CALIBRATION: with 64 numbers per person and 25 people, noise makes the measured
     AD - CN gap look larger than it is (fake data at n = 25 gave ~95% accuracy vs 78%
     real). So the gap is first shrunk by a factor c, found by bisection, until fake
     data at n = 25 gives the real accuracy (Part 1, n = 25). "100%" = calibrated gap;
     75% / 50% are taken from it.
     Check: at n = 25, 100% strength, simulated CV accuracy vs the real one.
  B. AD vs CN p/q differences (all 34 tests): recipe = observed Cohen's d; two-sided
     two-sample t-test (for normal data the permutation test and t-test agree).
     Check: simulated power must match the textbook t-test power formula.

Outputs (group-level only; fake datasets are never saved):
    outputs/results/pq_sample_size_empirical.csv
    outputs/results/pq_sample_size_simulation.csv
    outputs/results/pq_sample_size_summary.csv   (n needed for 80% power)
    outputs/figures/pq_study/
        Sample size empirical analysis on the ADNI data subjects (power test).png / .pdf
        Power analysis to find the right sample size using simulation (MLP).png / .pdf

Usage (needs pq_embeddings.py, pq_subject_fit.py, pq_region_fit.py and
pq_transition_probabilities.py outputs):
    .venv/bin/python src/pq_sample_size.py           # quick: 200 fake MLP studies per size
    .venv/bin/python src/pq_sample_size.py --full    # full: 500 fake MLP studies per size
"""

import os

# Single-threaded BLAS: thousands of tiny MLP fits run in parallel processes instead.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["PYTHONWARNINGS"] = "ignore"   # parallel workers: hide MLP ConvergenceWarnings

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
from scipy.stats import binomtest, ttest_ind, t as t_dist, nct, norm
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from pq_ad_cn_scatter import FIG_DIR, RESULTS_DIR, PROJECT_ROOT   # also sets the paper style
from pq_nested_cv import make_mlp, nan_subject_ids, EMB_DIR
from pq_region_fit import OUT_DIR as REGION_DIR, AREAS
from pq_region_ad_cn import style_axis

SEED = 0
ALPHA = 0.05
TARGET = 0.80
N_JOBS = min(8, os.cpu_count() or 1)

# Part 1
EMP_SIZES = [8, 10, 12, 14, 16, 18, 20, 22, 24, 25]
N_DRAWS = 50
N_FOLDS, N_CV_REPEATS = 4, 5
N_PERMUTATIONS = 10_000

# Part 2
STRENGTHS = [1.0, 0.75, 0.5]
SIM_SIZES = [20, 25, 30, 40, 60, 80, 100, 150, 200]
N_STUDIES_QUICK, N_STUDIES_FULL = 200, 500
N_TEST = 2_000
TT_SIZES = [20, 30, 40, 60, 80, 100, 150, 200, 300, 400]
N_TT_STUDIES = 1_000
N_CALIB_STUDIES = 120     # fake studies per bisection step (same seeds at every step)
N_CALIB_STEPS = 10

SUBJECT_PQ = PROJECT_ROOT / "data" / "pq_subject_fit" / "subject_pq.csv"
TRANSITION_CSV = PROJECT_ROOT / "data" / "pq_transition" / "subject_probabilities.csv"
FIG_EMP = "Sample size empirical analysis on the ADNI data subjects (power test)"
FIG_SIM = "Power analysis to find the right sample size using simulation (MLP)"

MLP_LABEL = "MLP accuracy above chance"
GROUP_TESTS = ["Insula P(move out)", "Insula q", "Whole-brain q"]     # shown in figures
AREA_QUANTITIES = ["p", "q", "P(stay local)", "P(move out)"]
ALL_TESTS = (["Whole-brain p", "Whole-brain q"]
             + [f"{a} {k}" for a in AREAS for k in AREA_QUANTITIES])
STYLE = {MLP_LABEL:            {"color": "#000000", "marker": "o"},   # Okabe-Ito, avoiding
         "Insula P(move out)": {"color": "#E69F00", "marker": "D"},   # the AD/CN colours
         "Insula q":           {"color": "#CC79A7", "marker": "^"},
         "Whole-brain q":      {"color": "#009E73", "marker": "s"}}
STRENGTH_STYLE = {1.0: {"color": "#000000", "marker": "o"},
                  0.75: {"color": "#666666", "marker": "s"},
                  0.5: {"color": "#A8A8A8", "marker": "^"}}


# ---- data -------------------------------------------------------------------------------------

def load_data():
    """Embeddings (Spearman, p = q = 1), labels, and the three per-subject test values."""
    ids = json.loads((EMB_DIR / "ids.json").read_text())
    labels = np.load(EMB_DIR / "labels.npy")
    excluded = nan_subject_ids()
    keep = np.array([i for i, s in enumerate(ids) if s not in excluded])
    ids = [ids[i] for i in keep]
    X = np.load(EMB_DIR / "spearman" / "p1_q1.npy")[keep]
    y = labels[keep]

    best = pd.read_csv(SUBJECT_PQ)
    best = best[best.measure == "spearman"].set_index("subject")
    reg = pd.read_csv(REGION_DIR / "region_pq.csv")
    reg = reg[reg.measure == "spearman"]
    trans = pd.read_csv(TRANSITION_CSV)
    trans = trans[trans.region != "Whole brain"]
    cols = {"Whole-brain p": np.log2(best.best_p), "Whole-brain q": np.log2(best.best_q)}
    for a in AREAS:
        r = reg[reg.area == a]
        t = trans[trans.area == a]
        cols[f"{a} p"] = np.log2(r.best_p).groupby(r.subject).mean()
        cols[f"{a} q"] = np.log2(r.best_q).groupby(r.subject).mean()
        cols[f"{a} P(stay local)"] = t.groupby("subject").local.mean()
        cols[f"{a} P(move out)"] = t.groupby("subject").out.mean()
    values = pd.DataFrame(cols).reindex(ids)[ALL_TESTS]
    assert (best.loc[ids, "group"].eq("AD").to_numpy() == (y == 1)).all()
    return X, y, values


# ---- shared statistics --------------------------------------------------------------------------

def cv_once(X, y, seed):
    """One 4-fold CV pass: each subject predicted once. Returns (#correct, n)."""
    pred = np.empty_like(y)
    for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(X, y):
        pred[te] = make_mlp().fit(X[tr], y[tr]).predict(X[te])
    return int((pred == y).sum()), len(y)


def above_chance(correct: int, n: int) -> bool:
    return binomtest(correct, n, 0.5, alternative="greater").pvalue < ALPHA


def perm_significant(v, is_ad, rng) -> bool:
    real = v[is_ad].mean() - v[~is_ad].mean()
    perms = rng.permuted(np.tile(is_ad, (N_PERMUTATIONS, 1)), axis=1)
    null = (perms @ v) / is_ad.sum() - ((~perms) @ v) / (~is_ad).sum()
    p = (1 + np.sum(np.abs(null) >= abs(real) - 1e-12)) / (1 + N_PERMUTATIONS)
    return p < ALPHA


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def n_for_target(sizes, power) -> tuple[float, str]:
    """Smallest n where power reaches TARGET (linear interpolation between sizes)."""
    sizes, power = np.asarray(sizes, float), np.asarray(power, float)
    hit = np.flatnonzero(power >= TARGET)
    if len(hit) == 0:
        return np.nan, f"> {sizes[-1]:g}"
    i = hit[0]
    if i == 0:
        return sizes[0], f"<= {sizes[0]:g}"
    x0, x1, y0, y1 = sizes[i - 1], sizes[i], power[i - 1], power[i]
    n = x0 + (TARGET - y0) * (x1 - x0) / (y1 - y0)
    return n, f"{np.ceil(n):.0f}"


def split_counts(n: int) -> tuple[int, int]:
    """(n_AD, n_CN): as balanced as possible; odd n gets the extra CN (we have 13 CN)."""
    return n // 2, n - n // 2


# ---- PART 1: empirical subsampling -----------------------------------------------------------

def empirical_draw(X, y, values, n, d):
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([SEED, n, d])
    n_ad, n_cn = split_counts(n)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == 1), n_ad, replace=False),
                          rng.choice(np.flatnonzero(y == 0), n_cn, replace=False)])
    Xs, ys = X[idx], y[idx]
    accs = []
    rep = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_CV_REPEATS,
                                  random_state=int(rng.integers(1 << 31)))
    first = np.empty_like(ys)
    for k, (tr, te) in enumerate(rep.split(Xs, ys)):
        pred = make_mlp().fit(Xs[tr], ys[tr]).predict(Xs[te])
        accs.append((pred == ys[te]).mean())
        if k < N_FOLDS:
            first[te] = pred
    out = {"n": n, "draw": d, "accuracy": float(np.mean(accs)),
           MLP_LABEL: above_chance(int((first == ys).sum()), len(ys))}
    for name in ALL_TESTS:
        v = values[name].to_numpy()[idx]
        ok = ~np.isnan(v)
        is_ad = ys[ok] == 1
        out[f"{name} n_used"] = int(ok.sum())
        out[name] = (perm_significant(v[ok], is_ad, rng)
                     if is_ad.sum() >= 2 and (~is_ad).sum() >= 2 else np.nan)
    return out


def run_empirical(X, y, values):
    jobs = [(n, d) for n in EMP_SIZES for d in range(N_DRAWS)]
    draws = pd.DataFrame(Parallel(n_jobs=N_JOBS)(
        delayed(empirical_draw)(X, y, values, n, d) for n, d in jobs))
    rows = []
    for n, g in draws.groupby("n"):
        a = g.accuracy
        for name in [MLP_LABEL] + ALL_TESTS:
            s = g[name].dropna().astype(bool)
            lo, hi = wilson(int(s.sum()), len(s))
            rows.append({"analysis": name, "n": n, "n_draws": len(s),
                         "mean_n_used": g.get(f"{name} n_used", pd.Series([n])).mean(),
                         "accuracy_mean": a.mean() if name == MLP_LABEL else np.nan,
                         "accuracy_low": a.quantile(0.025) if name == MLP_LABEL else np.nan,
                         "accuracy_high": a.quantile(0.975) if name == MLP_LABEL else np.nan,
                         "power": s.mean(), "power_low": lo, "power_high": hi})
    return pd.DataFrame(rows)


# ---- PART 2A: MLP simulation --------------------------------------------------------------

def mlp_recipe(X, y):
    mu_ad, mu_cn = X[y == 1].mean(axis=0), X[y == 0].mean(axis=0)
    centred = np.where((y == 1)[:, None], X - mu_ad, X - mu_cn)
    cov = LedoitWolf().fit(centred).covariance_
    return {"mid": (mu_ad + mu_cn) / 2, "half": (mu_ad - mu_cn) / 2,
            "L": np.linalg.cholesky(cov), "cov": cov}


def fake_subjects(recipe, strength, n_ad, n_cn, rng):
    z = rng.standard_normal((n_ad + n_cn, len(recipe["mid"]))) @ recipe["L"].T
    sign = np.r_[np.ones(n_ad), -np.ones(n_cn)][:, None]
    X = recipe["mid"] + sign * strength * recipe["half"] + z
    return X, np.r_[np.ones(n_ad, int), np.zeros(n_cn, int)]


def mlp_study(recipe, scale, n, i, tag):
    """One fake study. scale = multiplier on the measured AD - CN gap.
    tag = seed label: 100 / 75 / 50 for the strengths, 0 for calibration (no test set)."""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([SEED, n, tag, i])
    Xf, yf = fake_subjects(recipe, scale, *split_counts(n), rng)
    correct, _ = cv_once(Xf, yf, seed=int(rng.integers(1 << 31)))
    true_acc = np.nan
    if tag > 0:
        Xt, yt = fake_subjects(recipe, scale, N_TEST // 2, N_TEST // 2, rng)
        true_acc = (make_mlp().fit(Xf, yf).predict(Xt) == yt).mean()
    return {"n": n, "cv_accuracy": correct / n,
            "true_accuracy": true_acc, "significant": above_chance(correct, n)}


def calibrate(recipe, target_acc):
    """Bisection on the gap multiplier c so that mean fake CV accuracy at n = 25 equals
    the real accuracy. The same fake-study seeds are used at every step (smoother)."""
    lo, hi = 0.0, 1.0
    with Parallel(n_jobs=N_JOBS, batch_size=8) as par:
        def acc(c):
            return np.mean([r["cv_accuracy"] for r in par(
                delayed(mlp_study)(recipe, c, 25, i, 0) for i in range(N_CALIB_STUDIES))])
        if acc(hi) <= target_acc:
            return 1.0
        for _ in range(N_CALIB_STEPS):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if acc(mid) < target_acc else (lo, mid)
    return (lo + hi) / 2


def run_mlp_simulation(X, y, n_studies, target_acc):
    recipe = mlp_recipe(X, y)
    c = calibrate(recipe, target_acc)
    print(f"  calibration: measured AD - CN gap x {c:.3f} gives the real accuracy "
          f"{target_acc:.3f} at n = 25")
    jobs = [(s, n, i) for s in STRENGTHS for n in SIM_SIZES for i in range(n_studies)]
    out = Parallel(n_jobs=N_JOBS, batch_size=8)(
        delayed(mlp_study)(recipe, c * s, n, i, int(s * 100)) for s, n, i in jobs)
    res = pd.DataFrame([{**r, "strength": s} for (s, _, _), r in zip(jobs, out)])
    # separation of the recipe: Mahalanobis distance and the best possible accuracy
    diff = 2 * recipe["half"]
    D = float(np.sqrt(diff @ np.linalg.solve(recipe["cov"], diff))) * c
    rows = []
    for (s, n), g in res.groupby(["strength", "n"]):
        lo, hi = wilson(int(g.significant.sum()), len(g))
        rows.append({"analysis": MLP_LABEL, "strength": s, "n": n, "n_studies": len(g),
                     "effect_size": D * s, "effect_size_type": "Mahalanobis D",
                     "calibration_factor": c,
                     "best_possible_accuracy": norm.cdf(D * s / 2),
                     "power": g.significant.mean(), "power_low": lo, "power_high": hi,
                     "cv_accuracy_mean": g.cv_accuracy.mean(),
                     "true_accuracy_mean": g.true_accuracy.mean(),
                     "analytic_power": np.nan})
    return pd.DataFrame(rows)


# ---- PART 2B: t-test simulation ---------------------------------------------------------------

def cohens_d(v, is_ad):
    a, b = v[is_ad], v[~is_ad]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                 / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def analytic_power(d, n_ad, n_cn):
    """Textbook two-sided two-sample t-test power (noncentral t)."""
    df = n_ad + n_cn - 2
    ncp = d * np.sqrt(n_ad * n_cn / (n_ad + n_cn))
    tc = t_dist.ppf(1 - ALPHA / 2, df)
    return 1 - nct.cdf(tc, df, ncp) + nct.cdf(-tc, df, ncp)


def run_ttest_simulation(y, values):
    rows = []
    for name in ALL_TESTS:
        v = values[name].to_numpy()
        ok = ~np.isnan(v)
        d_obs = cohens_d(v[ok], y[ok] == 1)
        for s in STRENGTHS:
            d = abs(d_obs) * s
            for n in TT_SIZES:
                rng = np.random.default_rng([SEED, n, int(s * 100), ALL_TESTS.index(name)])
                n_ad, n_cn = split_counts(n)
                a = rng.standard_normal((N_TT_STUDIES, n_ad)) + d
                b = rng.standard_normal((N_TT_STUDIES, n_cn))
                sig = ttest_ind(a, b, axis=1).pvalue < ALPHA
                lo, hi = wilson(int(sig.sum()), N_TT_STUDIES)
                rows.append({"analysis": name, "strength": s, "n": n,
                             "n_studies": N_TT_STUDIES, "effect_size": d,
                             "effect_size_type": "Cohen's d (observed sign "
                                                 f"{'AD>CN' if d_obs > 0 else 'AD<CN'})",
                             "best_possible_accuracy": np.nan,
                             "power": sig.mean(), "power_low": lo, "power_high": hi,
                             "cv_accuracy_mean": np.nan, "true_accuracy_mean": np.nan,
                             "analytic_power": analytic_power(d, n_ad, n_cn)})
    return pd.DataFrame(rows)


# ---- summary ---------------------------------------------------------------------------------

def summary_table(emp, sim):
    rows = []
    for name, g in emp.groupby("analysis", sort=False):
        n, label = n_for_target(g.n, g.power)
        rows.append({"source": "empirical (real subjects)", "analysis": name, "strength": 1.0,
                     "effect_size": np.nan, "power_at_25": g[g.n == 25].power.iloc[0],
                     "n_for_80pct_power": n, "n_for_80pct_power_label": label})
    for (name, s), g in sim.groupby(["analysis", "strength"], sort=False):
        n, label = n_for_target(g.n, g.power)
        p25 = g[g.n == 25].power
        rows.append({"source": "simulation", "analysis": name, "strength": s,
                     "effect_size": g.effect_size.iloc[0],
                     "power_at_25": p25.iloc[0] if len(p25) else np.nan,
                     "n_for_80pct_power": n, "n_for_80pct_power_label": label})
    out = pd.DataFrame(rows)
    out["in_figure"] = out.analysis.isin([MLP_LABEL] + GROUP_TESTS)
    return out


# ---- figures -------------------------------------------------------------------------------------

def errorbar(ax, x, y, lo, hi, style, label, dx=0.0, ls="-"):
    x = np.asarray(x, float) + dx
    ax.errorbar(x, y, yerr=[np.asarray(y) - lo, np.asarray(hi) - y], fmt=style["marker"],
                color=style["color"], ms=4, lw=0.8, elinewidth=0.7, capsize=1.5,
                markerfacecolor=style["color"], label=label, zorder=3)
    ax.plot(x, y, color=style["color"], lw=0.8, ls=ls, zorder=2)


def figure_empirical(emp):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.09, 2.9))
    g = emp[emp.analysis == MLP_LABEL]
    errorbar(a1, g.n, g.accuracy_mean, g.accuracy_low, g.accuracy_high, STYLE[MLP_LABEL],
             "mean (bars: middle 95% of subsets)")
    a1.axhline(0.5, color="0.6", lw=0.7, ls="--")
    a1.text(EMP_SIZES[-1], 0.51, "chance", ha="right", va="bottom", fontsize=7, color="0.4")
    a1.set_ylim(0.2, 1.02)
    a1.set_ylabel("Cross-validated accuracy")
    a1.set_title("A  Top model accuracy (Spearman node2vec + MLP)", loc="left", fontsize=8)
    a1.legend(loc="lower right", frameon=False, fontsize=7)
    names = [MLP_LABEL] + GROUP_TESTS
    for k, name in enumerate(names):
        g = emp[emp.analysis == name]
        errorbar(a2, g.n, g.power, g.power_low, g.power_high, STYLE[name], name,
                 dx=(k - 1.5) * 0.18)
    a2.axhline(TARGET, color="0.6", lw=0.7, ls="--")
    a2.set_ylim(-0.02, 1.02)
    a2.set_ylabel("Power (share of subsets significant)")
    a2.set_title("B  Power with real subjects", loc="left", fontsize=8)
    a2.legend(loc="upper left", frameon=False, fontsize=6.5)
    for ax in (a1, a2):
        ax.set_xticks(EMP_SIZES)
        ax.set_xlabel("Number of subjects (AD + CN)")
        style_axis(ax)
    fig.suptitle(FIG_EMP, fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def figure_simulation(sim, summ):
    fig, axes = plt.subplots(2, 2, figsize=(7.09, 5.6), sharey=True)
    panels = [("A", MLP_LABEL), ("B", "Insula P(move out)"), ("C", "Insula q"),
              ("D", "Whole-brain q")]
    for ax, (letter, name) in zip(axes.flat, panels):
        g_all = sim[sim.analysis == name]
        for s in STRENGTHS:
            g = g_all[g_all.strength == s]
            st = STRENGTH_STYLE[s]
            es = g.effect_size.iloc[0]
            lab = f"{s:.0%} of observed ({'D' if name == MLP_LABEL else 'd'} = {es:.2f})"
            errorbar(ax, g.n, g.power, g.power_low, g.power_high, st, lab)
            if name != MLP_LABEL:
                ax.plot(g.n, g.analytic_power, color=st["color"], lw=0.6, ls=":", zorder=1)
            n80 = summ[(summ.source == "simulation") & (summ.analysis == name)
                       & (summ.strength == s)].n_for_80pct_power.iloc[0]
            if not np.isnan(n80):
                ax.plot([n80, n80], [0, TARGET], color=st["color"], lw=0.6, ls="--")
        ax.axhline(TARGET, color="0.6", lw=0.7, ls="--")
        ax.set_xscale("log")
        sizes = SIM_SIZES if name == MLP_LABEL else TT_SIZES
        ax.set_xticks(sizes, [f"{s}" for s in sizes], fontsize=6.5)
        ax.minorticks_off()
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{letter}  {name}", loc="left", fontsize=8)
        ax.legend(loc="lower right", frameon=False, fontsize=6)
        style_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Power")
    for ax in axes[1]:
        ax.set_xlabel("Number of subjects (AD + CN, log scale)")
    fig.suptitle(FIG_SIM, fontsize=9, y=0.995)
    fig.text(0.5, 0.005, "Dashed vertical lines: n where power reaches 80%. "
             "Dotted curves (B-D): textbook t-test power formula.",
             ha="center", fontsize=6.5, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96), h_pad=1.5)
    return fig


# ---- main --------------------------------------------------------------------------------------

def main() -> None:
    warnings.filterwarnings("ignore")             # MLP ConvergenceWarnings on tiny folds
    n_studies = N_STUDIES_FULL if "--full" in sys.argv[1:] else N_STUDIES_QUICK
    t0 = time.time()
    X, y, values = load_data()
    print(f"subjects: {len(y)} (AD = {int(y.sum())}, CN = {int((y == 0).sum())}); "
          f"features: {X.shape[1]}; {N_JOBS} cores")

    print(f"\nPart 1: empirical, {N_DRAWS} subsets per size ...")
    emp = run_empirical(X, y, values)
    print(f"  done ({time.time() - t0:.0f} s)")

    print(f"Part 2A: MLP simulation, {n_studies} fake studies per size x strength ...")
    t1 = time.time()
    real25 = emp[(emp.analysis == MLP_LABEL) & (emp.n == 25)].accuracy_mean.iloc[0]
    sim_mlp = run_mlp_simulation(X, y, n_studies, real25)
    print(f"  done ({time.time() - t1:.0f} s)")
    print(f"Part 2B: t-test simulation, {N_TT_STUDIES} fake studies per size x strength ...")
    sim_tt = run_ttest_simulation(y, values)
    sim = pd.concat([sim_mlp, sim_tt], ignore_index=True)
    summ = summary_table(emp, sim)

    # checks
    sim25 = sim_mlp[(sim_mlp.n == 25) & (sim_mlp.strength == 1.0)].cv_accuracy_mean.iloc[0]
    gap = np.abs(sim_tt.power - sim_tt.analytic_power).max()
    tol = 4 * np.sqrt(0.25 / N_TT_STUDIES)     # 4 x the largest Monte Carlo standard error
    print(f"\nCheck 1: n = 25 CV accuracy  real {real25:.3f}  vs simulated (100%) {sim25:.3f}"
          + ("" if abs(real25 - sim25) < 0.1 else "   <- recipe is easier/harder than the "
             "real data; read the 75% / 50% rows"))
    print(f"Check 2: t-test simulation vs textbook formula, largest power gap = {gap:.3f} "
          f"over {len(sim_tt)} points ({'OK' if gap < tol else 'MISMATCH'}; random-noise "
          f"limit with {N_TT_STUDIES} studies = {tol:.3f})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    emp.round(4).to_csv(RESULTS_DIR / "pq_sample_size_empirical.csv", index=False)
    sim.round(4).to_csv(RESULTS_DIR / "pq_sample_size_simulation.csv", index=False)
    summ.round(4).to_csv(RESULTS_DIR / "pq_sample_size_summary.csv", index=False)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, fig in ((FIG_EMP, figure_empirical(emp)), (FIG_SIM, figure_simulation(sim, summ))):
        fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
        fig.savefig(FIG_DIR / f"{name}.pdf")
        plt.close(fig)

    print("\nPower at n = 25 and subjects needed for 80% power "
          "(highlighted analyses; all 34 tests are in pq_sample_size_summary.csv):")
    print(f"  {'source':<26} {'analysis':<26} {'strength':>8} {'effect':>7} "
          f"{'power@25':>9} {'n for 80%':>10}")
    for r in summ[summ.in_figure].itertuples():
        es = "" if np.isnan(r.effect_size) else f"{r.effect_size:.2f}"
        p25 = "" if np.isnan(r.power_at_25) else f"{r.power_at_25:.2f}"
        print(f"  {r.source:<26} {r.analysis:<26} {r.strength:>8.0%} {es:>7} "
              f"{p25:>9} {r.n_for_80pct_power_label:>10}")
    full = summ[(summ.source == "simulation") & (summ.strength == 1.0)
                & (summ.analysis != MLP_LABEL)].sort_values("n_for_80pct_power")
    print(f"\nAll {len(full)} AD vs CN tests (simulation, 100%): "
          f"{int(full.n_for_80pct_power.notna().sum())} reach 80% power within "
          f"{TT_SIZES[-1]} subjects. Smallest n needed:")
    for r in full.head(5).itertuples():
        print(f"  {r.analysis:<28} d = {r.effect_size:.2f}   n for 80% = "
              f"{r.n_for_80pct_power_label}")
    print(f"\nSaved -> outputs/results/pq_sample_size_{{empirical,simulation,summary}}.csv, "
          f"figures '{FIG_EMP}' and '{FIG_SIM}' ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
