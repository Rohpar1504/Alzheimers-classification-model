#!/usr/bin/env python3
"""
Inclusion / exclusion criteria and subject characteristics (advisor's to-do:
"inclusion and exclusion criteria - resting state and age - to mention in research paper").

Reads data/subjects.csv (one row per downloaded ADNI subject, built when the scans were
downloaded) and the connectivity matrices (to find the subjects excluded for NaN values),
and writes a group-level table for the paper:

    1. Subject flow: downloaded -> excluded (connectivity contains NaN, i.e. an
       undefined correlation) -> final analysed cohort, per group.
    2. Inclusion checks, printed and saved: every scan is resting-state fMRI, 3 T,
       ADNI-2, TR ~ 3 s; scanner makes listed.
    3. Characteristics of the FINAL cohort (12 AD, 13 CN): age, sex, APOE e4 carriers,
       and the clinical scores (MMSE, CDR, GDS, FAQ - only available for some subjects,
       so n is given per row). AD vs CN compared with the Mann-Whitney U test for
       numbers and Fisher's exact test for yes/no counts (both suit small groups).

Output (group-level only, no subject IDs - ADNI Data Use Agreement):
    outputs/results/subject_demographics.csv

Usage:
    .venv/bin/python src/subject_criteria.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, fisher_exact

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from pq_nested_cv import nan_subject_ids, RESULTS_DIR, PROJECT_ROOT

SUBJECTS_CSV = PROJECT_ROOT / "data" / "subjects.csv"
GROUPS = ["AD", "CN"]
NUMERIC = [("age", "Age (years)"), ("mmse", "MMSE"), ("cdr", "CDR global"),
           ("gds", "GDS"), ("faq", "FAQ")]


def mean_sd(v: pd.Series) -> str:
    v = v.dropna()
    if v.empty:
        return "n/a"
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f} ({v.min():g}–{v.max():g}), n={len(v)}"


def count_pct(mask: pd.Series) -> str:
    return f"{int(mask.sum())}/{len(mask)} ({100 * mask.mean():.0f}%)"


def main() -> None:
    s = pd.read_csv(SUBJECTS_CSV)
    s["sid"] = s.group + "/" + s.subject_id
    s["excluded"] = s.sid.isin(nan_subject_ids())
    s["apoe4"] = s.apoe.astype(str).str.contains("4")
    s["phase"] = s.visit.str.extract(r"^(ADNI\w*?)\s")[0]
    final = s[~s.excluded]
    rows = []

    def add(section, item, ad, cn, test="", p=np.nan):
        rows.append({"section": section, "characteristic": item, "AD": ad, "CN": cn,
                     "test": test, "p_value": p})

    # 1. subject flow
    for label, df in (("Downloaded", s), ("Excluded: connectivity contains NaN", s[s.excluded]),
                      ("Final analysed cohort", final)):
        add("Subject flow", label, *(int((df.group == g).sum()) for g in GROUPS))

    # 2. inclusion checks (whole downloaded set)
    tr = s.TR_ms / 1000
    checks = [
        ("Scan type", ", ".join(sorted(s.description.unique()))),
        ("ADNI phase", ", ".join(sorted(s.phase.dropna().unique()))),
        ("Field strength", ", ".join(f"{t:g} T" for t in sorted(s.field_strength_T.unique()))),
        ("TR (s)", f"{tr.min():.2f}–{tr.max():.2f}"),
        ("TE (ms)", ", ".join(f"{t:g}" for t in sorted(s.TE_ms.unique()))),
        ("Scanner make", ", ".join(sorted(s.scanner.str.split().str[0].unique()))),
    ]
    for item, val in checks:
        add("Inclusion (all downloaded scans)", item, val, val)

    # 3. final cohort characteristics
    g = {grp: final[final.group == grp] for grp in GROUPS}
    for col, label in NUMERIC:
        a, c = g["AD"][col].dropna(), g["CN"][col].dropna()
        p = mannwhitneyu(a, c).pvalue if len(a) >= 2 and len(c) >= 2 else np.nan
        add("Final cohort", label, mean_sd(g["AD"][col]), mean_sd(g["CN"][col]),
            "Mann-Whitney U" if not np.isnan(p) else "", p)
    for label, col in (("Sex: male", None), ("APOE e4 carrier", "apoe4")):
        masks = {k: (v.sex == "M") if col is None else v[col] for k, v in g.items()}
        table = [[int(masks[k].sum()), int((~masks[k]).sum())] for k in GROUPS]
        add("Final cohort", label, count_pct(masks["AD"]), count_pct(masks["CN"]),
            "Fisher's exact", fisher_exact(table).pvalue)

    out = pd.DataFrame(rows)
    out["p_value"] = out.p_value.round(4)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "subject_demographics.csv"
    out.to_csv(out_csv, index=False)

    print("Inclusion / exclusion criteria and subject characteristics\n")
    for section, sub in out.groupby("section", sort=False):
        print(f"  {section}")
        for r in sub.itertuples():
            if r.AD == r.CN and section.startswith("Inclusion"):
                print(f"    {r.characteristic:<38} {r.AD}")
            else:
                p = f"  p={r.p_value:.3f} ({r.test})" if not pd.isna(r.p_value) else ""
                print(f"    {r.characteristic:<38} AD: {r.AD:<34} CN: {r.CN}{p}")
        print()
    print(f"Saved -> {out_csv.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
