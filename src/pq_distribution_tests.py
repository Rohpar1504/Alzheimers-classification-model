#!/usr/bin/env python3
"""
AD vs CN distribution tests (advisor's to-do: "Significant test for difference between
the AD CN for each experiment (e.g. via Kolmogorov-Smirnov distance or KL-divergence
score) - In the insula, we have different means and also different variances" and
"Mann-Whitney U Test / Wilcoxon rank-sum").

Earlier tests only compared AD and CN AVERAGES. These compare the whole distribution:

    Kolmogorov-Smirnov (KS)   largest gap between the two groups' cumulative curves
                              (0 = identical, 1 = fully separated); catches differences
                              in average, spread or shape.
    Jensen-Shannon (JS)       symmetric, always-finite version of the KL divergence
                              (base 2: 0 = same distribution, 1 = no overlap). Plain KL is
                              one-directional and infinite when a value occurs in only one
                              group - common with 12-13 people. Distributions are taken
                              over the observed values for discrete data (winning p/q:
                              0.25 ... 4), and over N_BINS equal-width bins otherwise.
    Mann-Whitney U            do AD values tend to be higher or lower than CN? Rank-based
    (Wilcoxon rank-sum)       (robust to extreme subjects). Effect size = P(AD > CN),
                              ties counted half. Standard scipy p-value (tie-corrected).
    Brown-Forsythe            is one group more spread out? (Levene's test around the
                              group medians.) Effect size = SD ratio AD/CN.

KS, JS and Brown-Forsythe p-values: permutation, N_PERMUTATIONS label shuffles (12 AD /
13 CN kept), two-sided, p = (1 + #shuffles >= real) / (1 + N). Exact KS formulas are
unreliable here because winning p/q take only 5 values (many ties).
FDR (Benjamini-Hochberg) within each experiment, separately per test.
Stars (from the FDR p-value): *** < 0.001, ** < 0.01, * < 0.05, ns otherwise.

Experiments (all on log2 p/q, so doubling and halving count the same):
    Item 3   whole-brain winning p and q, Pearson / Spearman / Kendall       (6 tests)
    Item 4   top model (Spearman): p, q, outward and no-backtracking pref.  (4 tests)
    Area     per brain area p and q, Spearman (8 areas)                     (16 tests)
    Region   per AAL region p and q, Spearman (116 regions)                 (232 tests)

Outputs (group-level only, no subject IDs):
    outputs/results/pq_distribution_tests.csv
    outputs/figures/pq_study/Distribution tests - AD vs CN.png / .pdf

Usage (needs pq_subject_fit.py and pq_region_fit.py outputs):
    .venv/bin/python src/pq_distribution_tests.py
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, levene

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from pq_ad_cn_scatter import GROUPS, FIG_DIR, RESULTS_DIR, PROJECT_ROOT
from pq_top_model_ad_cn import subject_values
from pq_region_fit import OUT_DIR as REGION_DIR, AREAS
from pq_region_ad_cn import fdr_bh
from pq_grid import P_VALUES

N_PERMUTATIONS = 10_000
N_BINS = 5
SEED = 0
TITLE = "Distribution tests - AD vs CN"
SUBJECT_PQ = PROJECT_ROOT / "data" / "pq_subject_fit" / "subject_pq.csv"
TESTS = ["KS", "JS", "MWU", "spread"]


# ---- statistics (vectorised over permutations) --------------------------------------------

def perm_labels(n_ad: int, n: int, rng) -> np.ndarray:
    """(N_PERMUTATIONS x n) boolean AD masks, each a random 12/13-style split."""
    base = np.zeros(n, bool)
    base[:n_ad] = True
    return rng.permuted(np.tile(base, (N_PERMUTATIONS, 1)), axis=1)


def ks_stat(v: np.ndarray, L: np.ndarray) -> np.ndarray:
    """KS distance for each row of label masks L (rows x n)."""
    t = np.unique(v)
    below = (v[:, None] <= t[None, :]).astype(float)            # n x T
    n_ad = L.sum(axis=1, keepdims=True)
    cdf_ad = (L @ below) / n_ad
    cdf_cn = ((~L) @ below) / (L.shape[1] - n_ad)
    return np.abs(cdf_ad - cdf_cn).max(axis=1)


def bin_index(v: np.ndarray) -> np.ndarray:
    """Discrete values -> their own category; continuous -> N_BINS equal-width bins."""
    u = np.unique(v)
    if len(u) <= len(P_VALUES):
        return np.searchsorted(u, v)
    edges = np.linspace(v.min(), v.max(), N_BINS + 1)
    return np.clip(np.digitize(v, edges[1:-1]), 0, N_BINS - 1)


def js_stat(v: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence (base 2) between AD and CN value distributions."""
    b = bin_index(v)
    onehot = np.eye(b.max() + 1)[b]                                # n x B
    p = (L @ onehot) / L.sum(axis=1, keepdims=True)
    q = ((~L) @ onehot) / (~L).sum(axis=1, keepdims=True)
    m = (p + q) / 2

    def kl(a, c):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, a * np.log2(a / c), 0).sum(axis=1)
    return (kl(p, m) + kl(q, m)) / 2


def spread_stat(v: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Brown-Forsythe (Levene, median-centred) F statistic for each row of L."""
    V = np.broadcast_to(v, L.shape)
    med_ad = np.nanmedian(np.where(L, V, np.nan), axis=1, keepdims=True)
    med_cn = np.nanmedian(np.where(~L, V, np.nan), axis=1, keepdims=True)
    z = np.where(L, np.abs(V - med_ad), np.abs(V - med_cn))
    n1 = L.sum(axis=1)
    n2 = L.shape[1] - n1
    m1 = (z * L).sum(axis=1) / n1
    m2 = (z * ~L).sum(axis=1) / n2
    mz = z.mean(axis=1)
    between = n1 * (m1 - mz) ** 2 + n2 * (m2 - mz) ** 2
    within = ((z - np.where(L, m1[:, None], m2[:, None])) ** 2).sum(axis=1)
    return between / (within / (L.shape[1] - 2))


def compare(v: np.ndarray, is_ad: np.ndarray, rng) -> dict:
    """All four tests for one AD vs CN comparison."""
    L = perm_labels(int(is_ad.sum()), len(v), rng)
    real = is_ad[None, :]
    out = {"n_AD": int(is_ad.sum()), "n_CN": int((~is_ad).sum()),
           "AD_SD": v[is_ad].std(ddof=1), "CN_SD": v[~is_ad].std(ddof=1)}
    for name, fn in (("KS", ks_stat), ("JS", js_stat), ("spread", spread_stat)):
        obs = fn(v, real)[0]
        null = fn(v, L)
        out[f"{name}_stat"] = obs
        out[f"{name}_p"] = (1 + np.sum(null >= obs - 1e-12)) / (1 + N_PERMUTATIONS)
    assert np.isclose(out["spread_stat"], levene(v[is_ad], v[~is_ad], center="median").statistic)
    mw = mannwhitneyu(v[is_ad], v[~is_ad], alternative="two-sided")
    out["MWU_U"] = mw.statistic
    out["MWU_stat"] = mw.statistic / (is_ad.sum() * (~is_ad).sum())     # P(AD > CN)
    out["MWU_p"] = mw.pvalue
    out["SD_ratio"] = out["AD_SD"] / out["CN_SD"] if out["CN_SD"] > 0 else np.nan
    return out


def stars(p: float) -> str:
    if np.isnan(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# ---- the experiments ------------------------------------------------------------------------

def experiments():
    """Yield (experiment, measure, category, parameter, log2-or-raw values, is_ad, area)."""
    best = pd.read_csv(SUBJECT_PQ)
    for measure in ("pearson", "spearman", "kendall"):
        sub = best[best.measure == measure]
        for param in ("p", "q"):
            yield ("Item 3: whole brain", measure, "Whole brain", param,
                   np.log2(sub[f"best_{param}"].to_numpy()), (sub.group == "AD").to_numpy(), "")

    top = subject_values()
    is_ad = (top.group == "AD").to_numpy()
    for col, label in (("log2_p", "p"), ("log2_q", "q"), ("outward", "outward preference"),
                       ("no_backtrack", "no-backtracking preference")):
        yield ("Item 4: top model", "spearman", "Whole brain", label,
               top[col].to_numpy(), is_ad, "")

    reg = pd.read_csv(REGION_DIR / "region_pq.csv")
    reg = reg[reg.measure == "spearman"]
    groups = reg.drop_duplicates("subject").set_index("subject").group.sort_index()
    area_of = reg.drop_duplicates("region_name").set_index("region_name").area
    order = reg.drop_duplicates("region").sort_values("region").region_name
    for param in ("p", "q"):
        lw = reg.assign(v=np.log2(reg[f"best_{param}"]))
        for level, col, cats in (("Area", "area", AREAS), ("Region", "region_name", order)):
            wide = lw.pivot_table(index="subject", columns=col, values="v",
                                  aggfunc="mean").loc[groups.index]
            for cat in cats:
                v = wide[cat].dropna()
                ad = (groups.loc[v.index] == "AD").to_numpy()
                if ad.sum() >= 2 and (~ad).sum() >= 2:
                    yield (level, "spearman", cat, param, v.to_numpy(), ad,
                           area_of[cat] if level == "Region" else cat)


# ---- figure: cumulative curves ------------------------------------------------------------

def make_figure(panels, table):
    fig, axes = plt.subplots(2, 2, figsize=(7.09, 5.2), sharey=True)
    for ax, (label, (exp, cat, param), v, is_ad) in zip(axes.flat, panels):
        grid = np.unique(v)
        lo, hi = grid.min() - 0.3, grid.max() + 0.3
        for g, mask, ls in (("AD", is_ad, "-"), ("CN", ~is_ad, "--")):
            x = np.sort(v[mask])
            xs = np.concatenate([[lo], x, [hi]])
            ys = np.concatenate([[0], np.arange(1, len(x) + 1) / len(x), [1]])
            ax.step(xs, ys, where="post", color=GROUPS[g]["color"], lw=1.6, ls=ls,
                    label=f"{g} (n = {mask.sum()})")
        # mark the KS gap
        cdf = lambda m: (v[m][:, None] <= grid[None, :]).mean(axis=0)
        gap = np.abs(cdf(is_ad) - cdf(~is_ad))
        t = grid[gap.argmax()]
        y1, y2 = sorted([cdf(is_ad)[gap.argmax()], cdf(~is_ad)[gap.argmax()]])
        ax.plot([t, t], [y1, y2], color="0.2", lw=1.0, ls=":")
        r = table[(table.experiment == exp) & (table.category == cat)
                  & (table.parameter == param)].iloc[0]
        ax.text(0.02, 0.98, f"KS = {r.KS_stat:.2f}, p(FDR) = {r.KS_p_FDR:.2f} {r.KS_stars}\n"
                f"spread: SD ratio = {r.SD_ratio:.2f}, p(FDR) = {r.spread_p_FDR:.2f} "
                f"{r.spread_stars}", transform=ax.transAxes, ha="left", va="top",
                fontsize=7)
        ticks = [t_ for t_ in np.log2(P_VALUES) if lo <= t_ <= hi]
        ax.set_xticks(ticks, [f"{2 ** t_:g}" for t_ in ticks])
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.03, 1.3)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_title(label, loc="left")
        ax.set_xlabel(f"{param}" + (" (area mean)" if exp == "Area" else ""))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of subjects at or below")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(TITLE, fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.5)
    return fig


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows, keep = [], {}
    for exp, measure, cat, param, v, is_ad, area in experiments():
        rows.append({"experiment": exp, "measure": measure, "category": cat, "area": area,
                     "parameter": param, **compare(v, is_ad, rng)})
        keep[(exp, cat, param)] = (v, is_ad)
    table = pd.DataFrame(rows)
    for exp, idx in table.groupby("experiment", sort=False).groups.items():
        for t in TESTS:
            table.loc[idx, f"{t}_p_FDR"] = fdr_bh(table.loc[idx, f"{t}_p"].to_numpy())
    for t in TESTS:
        table[f"{t}_stars"] = table[f"{t}_p_FDR"].map(stars)

    cols = ["experiment", "measure", "category", "area", "parameter", "n_AD", "n_CN",
            "AD_SD", "CN_SD", "SD_ratio",
            "KS_stat", "KS_p", "KS_p_FDR", "KS_stars",
            "JS_stat", "JS_p", "JS_p_FDR", "JS_stars",
            "MWU_U", "MWU_stat", "MWU_p", "MWU_p_FDR", "MWU_stars",
            "spread_stat", "spread_p", "spread_p_FDR", "spread_stars"]
    out = table[cols].rename(columns={"KS_stat": "KS_distance", "JS_stat": "JS_divergence",
                                      "MWU_stat": "prob_AD_higher",
                                      "spread_stat": "BrownForsythe_F"})
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "pq_distribution_tests.csv"
    out.round(4).to_csv(out_csv, index=False)

    panels = [("A  Whole brain p (Spearman)", ("Item 3: whole brain", "Whole brain", "p")),
              ("B  Whole brain q (Spearman)", ("Item 3: whole brain", "Whole brain", "q")),
              ("C  Insula p", ("Area", "Insula", "p")),
              ("D  Insula q", ("Area", "Insula", "q"))]
    spearman_wb = table[(table.experiment == "Item 3: whole brain")]
    fig_table = table.copy()
    # whole-brain panels use the Spearman rows of Item 3
    fig_table = fig_table[~((fig_table.experiment == "Item 3: whole brain")
                            & (fig_table.measure != "spearman"))]
    best = pd.read_csv(SUBJECT_PQ)
    best = best[best.measure == "spearman"]
    keep[("Item 3: whole brain", "Whole brain", "p")] = (
        np.log2(best.best_p.to_numpy()), (best.group == "AD").to_numpy())
    keep[("Item 3: whole brain", "Whole brain", "q")] = (
        np.log2(best.best_q.to_numpy()), (best.group == "AD").to_numpy())
    fig = make_figure([(lab, key, *keep[key]) for lab, key in panels], fig_table)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{TITLE}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{TITLE}.pdf")
    plt.close(fig)

    print(f"{TITLE}: KS, Jensen-Shannon, Mann-Whitney U, Brown-Forsythe "
          f"({N_PERMUTATIONS:,} label shuffles; FDR within each experiment)\n")
    show = out[out.experiment != "Region"]
    print(f"  {'experiment':<20} {'measure':<9} {'category':<12} {'param':<27} "
          f"{'KS':>5} {'JS':>5} {'P(AD>CN)':>8} {'SDratio':>7}   FDR p: KS / JS / MWU / spread")
    for r in show.itertuples():
        print(f"  {r.experiment:<20} {r.measure:<9} {r.category:<12} {r.parameter:<27} "
              f"{r.KS_distance:>5.2f} {r.JS_divergence:>5.2f} {r.prob_AD_higher:>8.2f} "
              f"{r.SD_ratio:>7.2f}   {r.KS_p_FDR:.2f} {r.KS_stars:<3} / {r.JS_p_FDR:.2f} "
              f"{r.JS_stars:<3} / {r.MWU_p_FDR:.2f} {r.MWU_stars:<3} / {r.spread_p_FDR:.2f} "
              f"{r.spread_stars}")
    reg = out[out.experiment == "Region"]
    print(f"\n  Regions ({len(reg)} tests): raw p < 0.05 -> " + ", ".join(
        f"{t} {int((reg[f'{t}_p'] < 0.05).sum())}" for t in TESTS)
          + "; significant after FDR -> " + ", ".join(
        f"{t} {int((reg[f'{t}_p_FDR'] < 0.05).sum())}" for t in TESTS))
    print(f"\nSaved -> {out_csv.relative_to(PROJECT_ROOT)}, figure '{TITLE}' (.png/.pdf)  "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
