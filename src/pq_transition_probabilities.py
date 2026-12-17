#!/usr/bin/env python3
"""
p and q as valid probabilities, and the reconstructed transition probability matrix
(advisor's to-do: "machine learning paper topic - reconstruct prob. transition matrix for
p and q values" and "ICML paper - transform p and q values to valid probabilities (to
tackle normalization issue) (and transition probability matrix if needed)").

WHY
---
p and q are not probabilities. They are weights on the next step of the walk:
    go back to the previous region  -> 1/p
    stay near (neighbour of both)   -> 1
    move out (farther away)         -> 1/q
What the walk actually does with a given p/q depends on each person's network (how many
near vs far neighbours each region has), so raw p/q are not comparable across subjects
or regions (the "normalization issue"). Here we turn each subject's winning p/q into
real probabilities computed on that subject's own Spearman network.

WHAT
----
1. Three probabilities (always sum to 1):
       P(return)      the walk steps straight back
       P(stay local)  the walk moves to a region also connected to the previous one
       P(move out)    the walk moves farther away
   Computed as the long-run average over the walk (weighted by how often the walk is
   really on each connection - the stationary distribution of node2vec's edge-level
   Markov chain from pq_transition.edge_transition_matrix).
       Whole brain  subject's own winning p/q (pq_subject_fit)
       Region       each region's own winning p/q (pq_region_fit); area = mean of regions
2. Reconstructed 116 x 116 transition probability matrix T (row = current region,
   column = next region). node2vec's walk is defined on connections (it remembers where
   it came from), so T[v, x] = sum_t pi(t, v) P[(t, v) -> (v, x)] / sum_t pi(t, v),
   with pi the long-run weights. Uses each subject's whole-brain winning p/q.
   Summarised into an 8 x 8 area-to-area matrix (P(next step in area B | walk in area A)).

AD vs CN: difference of means, permutation test (10,000 label shuffles), FDR within each
family (whole brain 3, area 24, area block 64), stars, and 95% stratified bootstrap CI
of the AD - CN difference (10,000 resamples).

Checks: every matrix row sums to 1; the three probabilities sum to 1; the fast edge
matrix equals pq_transition.edge_transition_matrix; long-run weights are stationary;
at p = q = 1 the matrix equals the plain DeepWalk matrix (weight / region total).

Outputs
    outputs/results/pq_transition_probabilities_tests.csv   (group-level tests)
    outputs/results/pq_transition_matrix_AD.csv / _CN.csv    (group-mean 116 x 116)
    outputs/figures/pq_study/p and q as probabilities - AD vs CN.png / .pdf
    outputs/figures/pq_study/Transition probability matrix - AD vs CN.png / .pdf
    data/pq_transition/  (per-subject probabilities and matrices; git-ignored)

Usage (needs pq_subject_fit.py and pq_region_fit.py outputs):
    .venv/bin/python src/pq_transition_probabilities.py
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, PowerNorm

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from pq_ad_cn_scatter import GROUPS, FIG_DIR, RESULTS_DIR, PROJECT_ROOT, marker_style
from pq_region_fit import OUT_DIR as REGION_DIR, AREAS, region_table
from pq_region_ad_cn import fdr_bh, style_axis
from pq_distribution_tests import stars
from pq_confidence_intervals import boot_index, ci
from pq_transition import edge_transition_matrix
from pq_grid import P_VALUES, Q_VALUES
from graph_utils import build_nx_graph

CONN_DIR = PROJECT_ROOT / "data" / "connectivity"
SUBJECT_PQ = PROJECT_ROOT / "data" / "pq_subject_fit" / "subject_pq.csv"
OUT_DIR = PROJECT_ROOT / "data" / "pq_transition"
MEASURE = "spearman"
N_PERMUTATIONS = 10_000
SEED = 0
PROBS = [("return", "P(return)"), ("local", "P(stay local)"), ("out", "P(move out)")]
FIG_PROBS = "p and q as probabilities - AD vs CN"
FIG_MATRIX = "Transition probability matrix - AD vs CN"
ABBR = {"Frontal": "Front.", "Temporal": "Temp.", "Parietal": "Par.", "Occipital": "Occ.",
        "Limbic": "Limb.", "Insula": "Ins.", "Subcortical": "Sub.", "Cerebellum": "Cer."}


# ---- node2vec's edge-level chain (fast, vectorised) ---------------------------------------

class EdgeChain:
    """Directed edges of one graph and, for every step (t,v)->(v,x), its distance class."""

    def __init__(self, G):
        self.G = G
        und = list(G.edges())
        self.edges = [(u, w) for u, w in und] + [(w, u) for u, w in und]  # same order as
        self.n_nodes = G.number_of_nodes()                                  # pq_transition
        index = {e: i for i, e in enumerate(self.edges)}
        rows, cols, cls, wts = [], [], [], []
        for i, (t, v) in enumerate(self.edges):
            for x in G.neighbors(v):
                rows.append(i)
                cols.append(index[(v, x)])
                cls.append(0 if x == t else 1 if G.has_edge(t, x) else 2)
                wts.append(G[v][x]["weight"])
        self.rows, self.cols = np.array(rows), np.array(cols)
        self.cls, self.w = np.array(cls), np.array(wts)
        self.src = np.array([t for t, _ in self.edges])     # previous region t
        self.dst = np.array([v for _, v in self.edges])     # current region v
        self.weight = np.array([G[t][v]["weight"] for t, v in self.edges])

    def matrix(self, p: float, q: float) -> sp.csr_matrix:
        n = len(self.edges)
        return sp.csr_matrix((chain_values(self, p, q), (self.rows, self.cols)), shape=(n, n))


def stationary(P: sp.csr_matrix, start: np.ndarray, tol=1e-13, max_iter=100_000) -> np.ndarray:
    """Long-run weights of the edge chain: power iteration on the lazy chain (I + P) / 2
    (same stationary distribution, never periodic). Starts from the DeepWalk weights, so a
    disconnected graph keeps each piece's share of the walk."""
    pi = start / start.sum()
    PT = P.T.tocsr()
    for _ in range(max_iter):
        new = 0.5 * (pi + PT @ pi)
        if np.abs(new - pi).sum() < tol:
            return new / new.sum()
        pi = new
    raise RuntimeError("stationary distribution did not converge")


def node_matrix(chain: EdgeChain, P: sp.csr_matrix, pi: np.ndarray) -> np.ndarray:
    """Region-level matrix T[v, x] = sum_t pi(t,v) P[(t,v),(v,x)] / sum_t pi(t,v)."""
    Pc = P.tocoo()
    v = chain.dst[Pc.row]
    x = chain.dst[Pc.col]
    T = np.zeros((chain.n_nodes, chain.n_nodes))
    np.add.at(T, (v, x), pi[Pc.row] * Pc.data)
    occ = np.bincount(chain.dst, weights=pi, minlength=chain.n_nodes)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = T / occ[:, None]
    T[occ == 0] = np.nan                       # isolated region: walk never there
    return T, occ


# ---- per-subject computation -----------------------------------------------------------

def subject_results(sid: str, best_pq: tuple, region_pq: pd.DataFrame, check: bool):
    G = build_nx_graph(np.load(CONN_DIR / MEASURE / f"{sid}.npy"))
    chain = EdgeChain(G)
    out = {}
    for p in P_VALUES:
        for q in Q_VALUES:
            P = chain.matrix(p, q)
            pi = stationary(P, chain.weight)
            mass = np.zeros((len(chain.edges), 3))      # return / stay local / move out
            np.add.at(mass, (chain.rows, chain.cls), chain_values(chain, p, q))
            out[(p, q)] = (P, pi, mass)
            if check:
                assert np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1)
                assert np.allclose(mass.sum(axis=1), 1)
                assert np.abs(P.T @ pi - pi).sum() < 1e-10
    if check:   # fast matrix == the reference implementation in pq_transition.py
        for pq in [(1.0, 1.0), (0.25, 4.0), (4.0, 0.25)]:
            ref, idx = edge_transition_matrix(G, *pq)
            assert [e for e, _ in sorted(idx.items(), key=lambda kv: kv[1])] == chain.edges
            assert abs(ref - out[pq][0]).max() < 1e-12

    # whole brain: subject's own winning p/q
    P, pi, mass = out[best_pq]
    T, occ = node_matrix(chain, P, pi)
    wb = pi @ mass
    if check:
        ok = ~np.isnan(T[:, 0])
        assert np.allclose(T[ok].sum(axis=1), 1)
        P1, pi1, _ = out[(1.0, 1.0)]
        T1, _ = node_matrix(chain, P1, pi1)
        A = np.zeros((chain.n_nodes, chain.n_nodes))
        for a, b, d in G.edges(data=True):
            A[a, b] = A[b, a] = d["weight"]
        deg = A.sum(axis=1)
        assert np.allclose(T1[deg > 0], A[deg > 0] / deg[deg > 0, None])   # DeepWalk

    # per region: each region's own winning p/q
    reg = np.full((chain.n_nodes, 3), np.nan)
    for r in region_pq.itertuples():
        if np.isnan(r.best_p):
            continue
        _, pi_r, mass_r = out[(r.best_p, r.best_q)]
        into = chain.dst == r.region
        if pi_r[into].sum() > 0:
            reg[r.region] = pi_r[into] @ mass_r[into] / pi_r[into].sum()
    return wb, reg, T, occ


def chain_values(chain: EdgeChain, p: float, q: float) -> np.ndarray:
    """Normalised next-step probabilities in (rows, cols) construction order."""
    val = np.array([1 / p, 1.0, 1 / q])[chain.cls] * chain.w
    z = np.bincount(chain.rows, weights=val, minlength=len(chain.edges))
    return val / z[chain.rows]


def area_block(T: np.ndarray, occ: np.ndarray, area: np.ndarray) -> np.ndarray:
    """8 x 8: P(next step in area B | walk currently in area A), long-run weighted."""
    B = np.full((len(AREAS), len(AREAS)), np.nan)
    ok = ~np.isnan(T[:, 0])
    for i, a in enumerate(AREAS):
        rows = ok & (area == a)
        if occ[rows].sum() == 0:
            continue
        flow = occ[rows] @ T[rows]
        for j, b in enumerate(AREAS):
            B[i, j] = flow[area == b].sum() / occ[rows].sum()
    return B


# ---- statistics --------------------------------------------------------------------------

def compare(v: np.ndarray, is_ad: np.ndarray, rng) -> dict:
    ok = ~np.isnan(v)
    v, is_ad = v[ok], is_ad[ok]
    ad, cn = v[is_ad], v[~is_ad]
    real = ad.mean() - cn.mean()
    perms = rng.permuted(np.tile(is_ad, (N_PERMUTATIONS, 1)), axis=1)
    null = (perms @ v) / is_ad.sum() - ((~perms) @ v) / (~is_ad).sum()
    p = (1 + np.sum(np.abs(null) >= abs(real) - 1e-12)) / (1 + N_PERMUTATIONS)
    boot = ad[boot_index(len(ad), rng)].mean(axis=1) - cn[boot_index(len(cn), rng)].mean(axis=1)
    lo, hi = ci(boot)
    return {"n_AD": len(ad), "n_CN": len(cn), "AD_mean": ad.mean(), "CN_mean": cn.mean(),
            "AD_minus_CN": real, "CI_low": lo, "CI_high": hi, "p_value": p}


# ---- figures -------------------------------------------------------------------------------

def probs_figure(cats, values, is_ad, tests):
    """Rows = the three probabilities; x = whole brain + 8 areas; one dot per subject."""
    fig, axes = plt.subplots(3, 1, figsize=(7.09, 7.2), sharex=True)
    jit = np.random.default_rng(SEED)
    for ax, (key, label) in zip(axes, PROBS):
        top = 0
        for x, cat in enumerate(cats):
            v = values[cat][:, [k for k, _ in PROBS].index(key)]
            for g, mask in (("AD", is_ad), ("CN", ~is_ad)):
                y = v[mask & ~np.isnan(v)]
                xs = x + GROUPS[g]["dx"] * 1.3 + jit.uniform(-0.08, 0.08, len(y))
                ax.scatter(xs, y, s=14, zorder=3, **marker_style(g))
                ax.plot([x + GROUPS[g]["dx"] * 1.3 - 0.13, x + GROUPS[g]["dx"] * 1.3 + 0.13],
                        [y.mean()] * 2, color="0.15", lw=1.2, zorder=4)
                top = max(top, np.nanmax(y))
        for x, cat in enumerate(cats):
            r = tests[(tests.category == cat) & (tests.quantity == label)].iloc[0]
            ax.text(x, 1.0, r.stars, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7 if r.stars == "ns" else 9, color="0.3")
        ax.axvline(0.5, color="0.75", lw=0.7)
        ax.set_ylabel(label)
        ax.set_ylim(0, min(1.0, top * 1.08))
        style_axis(ax)
    axes[-1].set_xticks(range(len(cats)), [c.replace("Subcortical", "Subcort.")
                                            for c in cats])
    axes[-1].set_xlim(-0.6, len(cats) - 0.4)
    n = {"AD": int(is_ad.sum()), "CN": int((~is_ad).sum())}
    handles = [plt.scatter([], [], s=14, label=f"{g} (n = {n[g]})", **marker_style(g))
               for g in GROUPS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(FIG_PROBS, fontsize=9, y=0.995)
    fig.text(0.5, 0.005, "Whole brain: subject's winning p/q. Areas: mean of regions, each "
             "with its own winning p/q. Stars: AD vs CN, FDR (ns = not significant).",
             ha="center", fontsize=6.5, color="0.35")
    fig.tight_layout(rect=(0, 0.015, 1, 0.94), h_pad=1.8)
    return fig


def matrix_figure(T_ad, T_cn, order, area_sorted):
    diff = T_ad - T_cn
    seq = "Greys"
    div = LinearSegmentedColormap.from_list("cn_ad", [GROUPS["CN"]["color"], "#f2f2f2",
                                                      GROUPS["AD"]["color"]])
    vmax = np.nanpercentile(np.concatenate([T_ad.ravel(), T_cn.ravel()]), 99.5)
    dmax = np.nanpercentile(np.abs(diff), 99.5)
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.6))
    bounds = np.flatnonzero(np.r_[True, area_sorted[1:] != area_sorted[:-1], True])
    centers = (bounds[:-1] + bounds[1:]) / 2 - 0.5
    panels = [("A  AD mean", T_ad, seq, PowerNorm(0.5, 0, vmax), "probability"),
              ("B  CN mean", T_cn, seq, PowerNorm(0.5, 0, vmax), "probability"),
              ("C  AD minus CN", diff, div, TwoSlopeNorm(0, -dmax, dmax), "AD - CN")]
    for ax, (title, M, cmap, norm, clabel) in zip(axes, panels):
        im = ax.imshow(M[np.ix_(order, order)], cmap=cmap, norm=norm, interpolation="nearest")
        for b in bounds[1:-1]:
            ax.axhline(b - 0.5, color="0.35", lw=0.4)
            ax.axvline(b - 0.5, color="0.35", lw=0.4)
        short = [ABBR[a] for a in area_sorted[bounds[:-1]]]
        ax.set_xticks(centers, short, rotation=90, fontsize=5)
        ax.set_yticks(centers, short if ax is axes[0] else [], fontsize=5)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", fontsize=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, shrink=0.8)
        cb.ax.tick_params(labelsize=5.5, length=2)
        cb.set_label(clabel, fontsize=6)
    axes[0].set_ylabel("current region", fontsize=7)
    for ax in axes:
        ax.set_xlabel("next region", fontsize=7)
    fig.suptitle(FIG_MATRIX, fontsize=9, y=0.995)
    fig.text(0.5, 0.01, "Front. = Frontal, Temp. = Temporal, Par. = Parietal, Occ. = "
             "Occipital, Limb. = Limbic, Ins. = Insula, Sub. = Subcortical, Cer. = Cerebellum",
             ha="center", fontsize=5.5, color="0.35")
    fig.tight_layout(rect=(0, 0.045, 1, 0.97), w_pad=0.6)
    return fig


# ---- main ------------------------------------------------------------------------------------

def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    regions = region_table()
    area = regions.area.to_numpy()

    best = pd.read_csv(SUBJECT_PQ)
    best = best[best.measure == MEASURE].sort_values("subject").reset_index(drop=True)
    reg_pq = pd.read_csv(REGION_DIR / "region_pq.csv")
    reg_pq = reg_pq[reg_pq.measure == MEASURE]
    is_ad = (best.group == "AD").to_numpy()

    wb, reg, Ts, occs = [], [], [], []
    for i, r in enumerate(best.itertuples()):
        out = subject_results(r.subject, (r.best_p, r.best_q),
                              reg_pq[reg_pq.subject == r.subject], check=True)
        for lst, val in zip((wb, reg, Ts, occs), out):
            lst.append(val)
        print(f"  subject {i + 1:>2}/{len(best)} done", end="\r")
    print(f"  {len(best)} subjects done; all checks passed "
          f"(rows sum to 1, probabilities sum to 1, matches pq_transition, stationary, "
          f"DeepWalk at p = q = 1)")
    wb, reg, Ts, occs = map(np.array, (wb, reg, Ts, occs))

    # per-subject intermediate results (git-ignored)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "subject_matrices.npz", subjects=best.subject.to_numpy(),
                        group=best.group.to_numpy(), T=Ts, occupancy=occs,
                        region_probs=reg, whole_brain_probs=wb)
    rows = []
    for s, r in enumerate(best.itertuples()):
        rows.append({"subject": r.subject, "group": r.group, "region": "Whole brain",
                     "area": "", **dict(zip([k for k, _ in PROBS], wb[s]))})
        for j, name in enumerate(regions.region_name):
            rows.append({"subject": r.subject, "group": r.group, "region": name,
                         "area": area[j], **dict(zip([k for k, _ in PROBS], reg[s, j]))})
    pd.DataFrame(rows).round(6).to_csv(OUT_DIR / "subject_probabilities.csv", index=False)

    # AD vs CN tests
    cats = ["Whole brain"] + AREAS
    values = {"Whole brain": wb}
    for a in AREAS:
        values[a] = np.nanmean(reg[:, area == a, :], axis=1)
    tests = []
    for cat in cats:
        for k, (key, label) in enumerate(PROBS):
            tests.append({"family": "Whole brain" if cat == "Whole brain" else "Area",
                          "category": cat, "quantity": label,
                          **compare(values[cat][:, k], is_ad, rng)})
    blocks = np.array([area_block(T, o, area) for T, o in zip(Ts, occs)])
    for i, a in enumerate(AREAS):
        for j, b in enumerate(AREAS):
            tests.append({"family": "Area block", "category": f"{a} -> {b}",
                          "quantity": "P(next step in area)",
                          **compare(blocks[:, i, j], is_ad, rng)})
    tests = pd.DataFrame(tests)
    for fam, idx in tests.groupby("family", sort=False).groups.items():
        tests.loc[idx, "p_FDR"] = fdr_bh(tests.loc[idx, "p_value"].to_numpy())
    tests["stars"] = tests.p_FDR.map(stars)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tests.round(4).to_csv(RESULTS_DIR / "pq_transition_probabilities_tests.csv", index=False)

    names = regions.region_name.to_numpy()
    T_ad, T_cn = np.nanmean(Ts[is_ad], axis=0), np.nanmean(Ts[~is_ad], axis=0)
    for g, M in (("AD", T_ad), ("CN", T_cn)):
        pd.DataFrame(M, index=names, columns=names).round(6).to_csv(
            RESULTS_DIR / f"pq_transition_matrix_{g}.csv")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = probs_figure(cats, values, is_ad, tests[tests.family != "Area block"])
    fig.savefig(FIG_DIR / f"{FIG_PROBS}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{FIG_PROBS}.pdf")
    plt.close(fig)
    order = np.argsort([AREAS.index(a) for a in area], kind="stable")
    fig = matrix_figure(T_ad, T_cn, order, area[order])
    fig.savefig(FIG_DIR / f"{FIG_MATRIX}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{FIG_MATRIX}.pdf")
    plt.close(fig)

    # summary
    print(f"\n{'family':<12} {'category':<25} {'quantity':<14} {'AD':>6} {'CN':>6} "
          f"{'AD-CN [95% CI]':>24} {'p':>7} {'p_FDR':>7}")
    show = pd.concat([tests[tests.family != "Area block"],
                      tests[tests.family == "Area block"].nsmallest(5, "p_value")])
    for r in show.itertuples():
        print(f"{r.family:<12} {r.category:<25} {r.quantity:<14} {r.AD_mean:>6.3f} "
              f"{r.CN_mean:>6.3f} {r.AD_minus_CN:>+8.3f} [{r.CI_low:+.3f}, {r.CI_high:+.3f}] "
              f"{r.p_value:>7.4f} {r.p_FDR:>7.3f} {r.stars}")
    for fam in ("Whole brain", "Area", "Area block"):
        t = tests[tests.family == fam]
        print(f"  {fam}: {len(t)} tests, raw p < 0.05: {(t.p_value < 0.05).sum()}, "
              f"significant after FDR: {(t.p_FDR < 0.05).sum()}")
    n_missing = int(np.isnan(reg[:, :, 0]).sum())
    print(f"  region probabilities missing (no winning p/q for that region): {n_missing} "
          f"of {reg.shape[0] * reg.shape[1]}")
    print(f"\nSaved -> outputs/results/pq_transition_probabilities_tests.csv, "
          f"pq_transition_matrix_AD/CN.csv, figures '{FIG_PROBS}' and '{FIG_MATRIX}' "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
