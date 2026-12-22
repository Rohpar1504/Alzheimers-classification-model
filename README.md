# Does the Correlation Method Matter? Pearson vs. Spearman vs. Kendall Functional Connectivity for Alzheimer's Classification

**Author:** Rohan Pareek, Graduate Researcher, Siebel School of Computing and Data Science, University of Illinois Urbana-Champaign<br>
**Advisor:** Prof. Pablo D. Robles-Granda<br>
**Status:** work in progress (results below are from 25 subjects and are indicative, not final)

## Summary
Brain functional-connectivity networks are built from resting-state fMRI by correlating
the signals of every pair of brain regions. Most studies use Pearson correlation without
asking whether the choice matters. This project compares **Pearson, Spearman and Kendall**
connectivity for classifying **Alzheimer's disease (AD) vs. cognitively normal (CN)**
subjects from ADNI, across several graph-based models (GCN, node2vec, TopER, GGVec, GEE,
Brain Network Transformer).

The best model, **node2vec + MLP on Spearman networks**, is then studied in depth through
its two random-walk parameters **p** and **q**: whether tuning them helps, whether they
differ between AD and CN, how they behave per brain region, and how they translate into
real transition probabilities of the walk.

## Key Findings
- **Spearman + node2vec + MLP is the best model:** 77.6% accuracy (95% CI 66–87%) on
  25 subjects. Of the three connectivity measures, only Spearman beats a label-shuffling
  test (p = 0.001).
- **The result partly reflects model selection.** When the measure, classifier and p/q
  are all chosen using training subjects only (fully nested test), accuracy is
  **65.8% (56–75%)** when picking from 9 setups and **53.3% (47–59%)**, about chance,
  when picking from all 225.
- **Tuning p and q does not help.** The default p = q = 1 (DeepWalk) beats tuned p/q by
  20 points on Spearman (CI −28 to −12 points); tuning overfits with ~19 training subjects.
- **The insula is the most consistent AD vs. CN difference:** lower q in AD
  (AD/CN ratio 0.58, CI 0.37–0.92), less spread (SD ratio 0.61), and the walk moves out of
  the insula more often in AD (54% vs. 41% of steps). **None of these survive correction
  for multiple tests** (FDR) with 25 subjects.
- **Sample size:** results pending (see [Sample size analysis](#sample-size-analysis)).

## Main Results

**Classification accuracy** (node2vec, p = q = 1, 4-fold CV × 25 repeats; 95% bootstrap CI
over subjects):

| Connectivity | MLP | Random Forest | Logistic Regression |
|---|---|---|---|
| Pearson | 0.616 (0.478–0.747) | 0.707 (0.563–0.837) | 0.590 (0.485–0.701) |
| **Spearman** | **0.776 (0.662–0.872)** | 0.638 (0.514–0.760) | 0.613 (0.512–0.707) |
| Kendall | 0.472 (0.354–0.590) | 0.514 (0.395–0.629) | 0.454 (0.386–0.518) |

**How honest is 77.6%?** (fully nested test, 100 outer folds)

| How the model was chosen | Accuracy (95% CI) |
|---|---|
| Picked after seeing all results (Spearman · MLP · p = q = 1) | 0.776 (0.667–0.875) |
| Chosen inside training folds from 9 setups (measure × classifier) | 0.658 (0.563–0.749) |
| Chosen inside training folds from 225 setups (× 25 p/q pairs) | 0.533 (0.474–0.589) |

**AD vs. CN differences** (Spearman; permutation tests, FDR within each family):

| Comparison | Result | Significant after FDR? |
|---|---|---|
| Whole-brain winning p, q | AD/CN ratio 0.90 (p), 0.89 (q) | No |
| Insula q (area mean) | ratio 0.58 (CI 0.37–0.92), raw p = 0.043 | No (p_FDR = 0.69) |
| Insula q distribution | KS = 0.50 (raw p = 0.054), SD ratio 0.61 (raw p = 0.069) | No |
| Insula P(move out) | 0.54 vs. 0.41, +0.13 (CI +0.02 to +0.24), raw p = 0.049 | No |
| 116 regions × p, q | 5 of 232 raw p < 0.05 | No (0 of 232) |
| 8 × 8 area-to-area transition probabilities | 1 of 64 raw p < 0.05 | No (0 of 64) |

**Key figures**

![Confidence intervals](outputs/figures/pq_study/Confidence%20intervals.png)
*Confidence intervals: model accuracies (A) and AD/CN ratios of p (B) and q (C) for the
whole brain and 8 brain areas.*

![Distribution tests - AD vs CN](outputs/figures/pq_study/Distribution%20tests%20-%20AD%20vs%20CN.png)
*Distribution tests: cumulative share of subjects for whole-brain p and q (A, B) and
insula p and q (C, D). The dotted line marks the largest gap (KS distance).*

![p and q as probabilities - AD vs CN](outputs/figures/pq_study/p%20and%20q%20as%20probabilities%20-%20AD%20vs%20CN.png)
*p and q as probabilities: chance that the walk's next step returns, stays local or
moves out, per subject (dots) and group mean (bars).*

All result tables are in [`outputs/results/`](outputs/results/) and all figures (PNG and
PDF) in [`outputs/figures/pq_study/`](outputs/figures/pq_study/).

## Dataset
[ADNI](https://adni.loni.usc.edu) (Alzheimer's Disease Neuroimaging Initiative).

**Inclusion:** resting-state fMRI from **ADNI-2**, 3T Philips scanners, TR = 3 s,
TE = 30 ms, 140 time points; diagnosis AD or CN only (no MCI).

**Exclusion:** 3 subjects (2 AD, 1 CN) whose connectivity matrices contain undefined
(NaN) values, caused by brain regions with a flat signal. All p/q analyses use the
remaining **25 subjects (12 AD, 13 CN)**.

| | AD (n = 12) | CN (n = 13) | Test, p |
|---|---|---|---|
| Downloaded / excluded | 14 / 2 | 14 / 1 | |
| Age, years (mean ± SD, range) | 78.7 ± 3.8 (74.5–86.6) | 78.9 ± 3.2 (75.7–85.1) | Mann-Whitney, 0.62 |
| Male | 6 (50%) | 8 (62%) | Fisher, 0.70 |
| APOE ε4 carrier | 12 (100%) | 2 (15%) | Fisher, < 0.001 |

MMSE, CDR, GDS and FAQ are available for only 3 AD and 7 CN subjects (full table:
[`outputs/results/subject_demographics.csv`](outputs/results/subject_demographics.csv)).

## Methods

**Pipeline.** DICOM → NIfTI (`dcm2niix`) → 116 AAL-atlas region time series →
three 116 × 116 connectivity matrices per subject (Pearson, Spearman, Kendall) →
graph keeping the strongest 20% of edges by |correlation| → model.

**Models compared.** GCN; node2vec, TopER, GGVec and GEE embeddings, each followed by
Random Forest, MLP or Logistic Regression; Brain Network Transformer. All models see the
same graphs (except BNT, which uses the full matrix by design).

**node2vec p/q study.** node2vec's walk has two parameters: **p** (below 1 the walk often
steps back, above 1 it avoids stepping back) and **q** (below 1 it moves outward across
the network, above 1 it stays local). p = q = 1 is the neutral walk (DeepWalk). Grid:
p, q ∈ {0.25, 0.5, 1, 2, 4} (25 pairs, as in Grover & Leskovec 2016). node2vec settings:
64 dimensions, walk length 20, 200 walks per node, window 10.

| Analysis | What it does |
|---|---|
| Nested CV | p/q chosen by inner 3-fold CV on training subjects, tested on held-out subjects (4-fold × 25 repeats) |
| Per subject / per region | Each subject's (and each region's) best p/q by link prediction on its own network |
| AD vs. CN | Permutation tests (10,000 shuffles) on log2 p/q, FDR (Benjamini-Hochberg) correction |
| Distribution tests | Kolmogorov-Smirnov, Jensen-Shannon (a finite version of KL divergence), Mann-Whitney U, Brown-Forsythe (variance) |
| Confidence intervals | Bootstrap over subjects (10,000 resamples, AD and CN resampled separately) |
| Fully nested test | Measure, classifier and p/q all chosen inside the training folds only |
| Transition probabilities | p/q converted into real probabilities (return / stay local / move out) using each subject's network, and the 116 × 116 transition probability matrix reconstructed from node2vec's edge-level Markov chain |
| Sample size | Subsampling of real subjects, plus Monte Carlo power simulation (MLP and AD vs. CN tests) |

Random seed 0 throughout.

## Sample size analysis
**Results pending.** `src/pq_sample_size.py` estimates how many subjects are needed for
80% power, in two ways:
1. **Empirical:** retrain on random subsets of the real subjects (8 to 25) and measure
   accuracy and power.
2. **Simulation (Monte Carlo):** generate fake studies of 20 to 400 subjects from a
   recipe fitted to the real data (calibrated so fake data at n = 25 gives the real
   accuracy), at 100%, 75% and 50% of the observed effect, and count how often the
   analysis succeeds.

## Reproducing the Results

### Setup
Tested on macOS (Apple Silicon), Python 3.12.6. Key versions: numpy 1.26.4, scipy 1.13.1,
pandas 3.0.6, scikit-learn 1.9.1, networkx 3.7, node2vec 0.5.0, gensim 4.4.0,
nilearn 0.14.1, torch 2.14.1, matplotlib 3.11.2.

```bash
brew install dcm2niix                       # DICOM -> NIfTI (Phase 2)
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
git clone https://github.com/Houliang-Zhou/SGCN.git reference/SGCN                          # read-only reference
git clone https://github.com/Wayfear/BrainNetworkTransformer.git reference/BrainNetworkTransformer  # used unmodified
```

<details>
<summary>Separate environment for GGVec (Phase 5d), and other setup notes</summary>

**GGVec / nodevectors** needs `networkx==2.5.1`, which conflicts with the rest of the
project (`networkx>=3`), so it has its own environment. `phase6_model_comparison.py`
calls it through `src/ggvec_bridge.py`:
```bash
python3 -m venv ~/.venvs/nodevectors
~/.venvs/nodevectors/bin/pip install -r requirements-nodevectors.txt
~/.venvs/nodevectors/bin/python src/phase5d_nodevectors.py   # standalone GGVec results
```

**macOS crash in Phase 6:** loading torch, gensim and networkit in one process can
segfault because of conflicting OpenMP runtimes. If Phase 6 crashes with no traceback:
```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python src/phase6_model_comparison.py
```

**Brain Network Transformer:** the 2022 code predates a PyTorch 2.0 change
(`TransformerEncoderLayer` now passes an `is_causal` argument). With the advisor's
approval, `phase5f_brain_transformer.py` wraps their unchanged function at runtime to
accept and discard that argument; their files on disk are never edited.
</details>

### Data
ADNI data cannot be redistributed. Request access at
[adni.loni.usc.edu](https://adni.loni.usc.edu), download the resting-state fMRI scans
listed in `data/subjects.csv` (kept locally, not in this repository), and place the raw
DICOM folders in `data/raw/{AD,CN}/`.

### Run order
Each script reads the previous step's outputs. Run from the project root.

| Step | Command | Output | Time |
|---|---|---|---|
| Phase 2: DICOM → NIfTI | `.venv/bin/python src/phase2_dicom_to_nifti.py` | `data/nifti/` | |
| Phase 3: region time series | `.venv/bin/python src/phase3_extract_timeseries.py` | `data/timeseries/` | |
| Phase 4: connectivity | `.venv/bin/python src/phase4_connectivity.py` | `data/connectivity/` | |
| Phase 5–5f: single models | `.venv/bin/python src/phase5_gcn.py` (and `phase5b`–`phase5f`) | | |
| Phase 6: model comparison | `.venv/bin/python src/phase6_model_comparison.py` | `model_comparison.csv` | |
| p/q: embeddings (75 sets) | `.venv/bin/python src/pq_embeddings.py` | `data/pq_embeddings/` | |
| p/q: nested CV | `.venv/bin/python src/pq_nested_cv.py` | `pq_nested_cv.csv` | ~30 min |
| p/q: bottom model | `.venv/bin/python src/pq_nested_cv.py kendall --clf logreg` | `pq_nested_cv_logreg.csv` | |
| p/q: selection summary | `.venv/bin/python src/pq_selection_summary.py` | `pq_selection_*.csv`, figures | ~1 min |
| p/q: permutation test | `.venv/bin/python src/pq_permutation_test.py` | `pq_permutation_*.csv` | ~15 min |
| p/q: rank node2vec models | `.venv/bin/python src/pq_rank_models.py` | `pq_node2vec_ranking.csv` | |
| p/q: per-subject fit | `.venv/bin/python src/pq_subject_fit.py` | `data/pq_subject_fit/` | long, resumable |
| p/q: AD vs. CN scatter | `.venv/bin/python src/pq_ad_cn_scatter.py` | figure, `pq_subject_ad_cn_counts.csv` | |
| p/q: top model AD vs. CN | `.venv/bin/python src/pq_top_model_ad_cn.py` | `pq_top_model_ad_cn_tests.csv` | |
| p/q: top vs. bottom model | `.venv/bin/python src/pq_top_bottom.py` | `pq_top_bottom_*.csv` | |
| p/q: per-region fit | `.venv/bin/python src/pq_region_fit.py` | `data/pq_region_fit/` | long, resumable |
| p/q: per-region AD vs. CN | `.venv/bin/python src/pq_region_ad_cn.py` | `pq_region_ad_cn_tests.csv` | |
| Demographics table | `.venv/bin/python src/subject_criteria.py` | `subject_demographics.csv` | seconds |
| Confidence intervals | `.venv/bin/python src/pq_confidence_intervals.py` | `pq_confidence_intervals.csv` | ~1.5 min |
| Fully nested test | `.venv/bin/python src/pq_fully_nested.py` | `pq_fully_nested*.csv` | ~13 min (resumable) |
| Distribution tests | `.venv/bin/python src/pq_distribution_tests.py` | `pq_distribution_tests.csv` | ~10 s |
| Transition illustration | `.venv/bin/python src/pq_transition.py` | `transition_mass_by_pq.png` | seconds |
| Transition probabilities | `.venv/bin/python src/pq_transition_probabilities.py` | `pq_transition_*.csv` | ~30 s |
| Sample size | `.venv/bin/python src/pq_sample_size.py` (add `--full` for final numbers) | `pq_sample_size_*.csv` | ~12 min (`--full` ~25 min) |

Results go to `outputs/results/`, figures to `outputs/figures/pq_study/`, and
subject-level intermediate results to git-ignored folders under `data/`.

## Repository Structure
```
.
├── src/
│   ├── phase2_ ... phase6_*.py     # main pipeline and model comparison
│   ├── graph_utils.py              # shared graph construction (top 20% edges)
│   ├── ggvec_bridge.py             # bridge to the separate GGVec environment
│   ├── qc_atlas_overlay.py         # atlas alignment check
│   ├── subject_criteria.py         # inclusion/exclusion and demographics table
│   └── pq_*.py                     # node2vec p/q study (see Run order)
├── outputs/
│   ├── results/                    # group-level result tables (CSV)
│   └── figures/pq_study/           # paper figures (PNG + PDF)
├── data/                           # NOT in the repository (ADNI Data Use Agreement)
│   ├── raw/, nifti/, timeseries/, connectivity/, metadata/, subjects.csv
│   └── pq_embeddings/, pq_subject_fit/, pq_region_fit/, pq_fully_nested/, pq_transition/
├── reference/                      # cloned reference code, read-only, not in the repository
├── requirements.txt
├── requirements-nodevectors.txt
├── CITATION.cff
└── LICENSE
```

## Known Issues and Limitations
- **Small sample:** 25 subjects (12 AD, 13 CN) from one ADNI phase and one scanner make.
  All findings are indicative; none of the AD vs. CN differences survive FDR correction.
- **Model selection:** Spearman was identified as best on the same subjects; the fully
  nested test shows the honest estimate is lower (about 66%).
- **Phase 6 table** (`model_comparison.csv`) still uses all 28 subjects and needs a rerun
  on the 25. Its GCN and BNT rows collapse to one class because of the 3 NaN subjects.
- **GGVec** has no random seed option, so its numbers change between runs.
- **Clinical scores** (MMSE, CDR) are missing for most subjects.

<details>
<summary>Earlier model comparison (Phase 6, 28 subjects, 4-fold CV)</summary>

Best result per model family (mean ± SD over 4 folds):

| Model | Best setting | Accuracy |
|---|---|---|
| node2vec | MLP, Spearman | 0.857 ± 0.117 |
| GEE | Random Forest, Kendall | 0.536 ± 0.137 |
| TopER | MLP (Spearman, Kendall); LogReg (Pearson) | 0.500 |
| GCN, BNT | all | 0.500 (collapsed, NaN artifact) |
| GGVec | LogReg, Pearson | 0.429 (unstable between runs) |

A graph-construction bug (NaN thresholds producing empty graphs for 3 subjects) was
found and fixed in `graph_utils.py`; these numbers include the fix.
</details>

## Roadmap
- [x] Inclusion/exclusion criteria and demographics
- [x] Confidence intervals
- [x] Fully nested test (train/test separation)
- [x] Intermediate results stored
- [x] Distribution tests (KS, Jensen-Shannon, Mann-Whitney U, Brown-Forsythe)
- [x] p and q as probabilities; transition probability matrix
- [ ] Sample size analysis (script ready, results pending)
- [ ] Normalize p and q by the physical size of brain regions
- [ ] Why ADNI-2 only; other ADNI phases and scan types as separate datasets
- [ ] Replicate node2vec + MLP on a second dataset (e.g. HCP resting state)
- [ ] Test whether the relations hold in general
- [ ] Rerun Phase 6 on the 25 clean subjects

## Data Access and Ethics
ADNI data is used under the ADNI Data Use Agreement. **No subject-level data or subject
IDs are stored in this repository** (raw scans, NIfTI, time series, connectivity
matrices, metadata, the subject list and per-subject results are all git-ignored). Only
code, group-level result tables and group-level figures are tracked.

Data used in preparation of this work were obtained from the Alzheimer's Disease
Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). As such, the investigators
within the ADNI contributed to the design and implementation of ADNI and/or provided data
but did not participate in analysis or writing of this report. Publications must also
include the full ADNI funding acknowledgment from the Data Use Agreement.

## Citation
If you use this code, please cite it (GitHub's "Cite this repository" button uses
[`CITATION.cff`](CITATION.cff)):
```bibtex
@software{pareek2026correlation,
  author = {Pareek, Rohan},
  title  = {Does the Correlation Method Matter? Pearson vs. Spearman vs. Kendall
            Functional Connectivity for Alzheimer's Classification},
  year   = {2026},
  url    = {https://github.com/Rohpar1504/Summer-2026-Research-Project}
}
```

## Attribution
All pipeline code is written from scratch; inspiration is credited inline.
- GCN design inspired by [SGCN](https://github.com/Houliang-Zhou/SGCN) and *Multi-Modal
  Diagnosis of Alzheimer's Disease Using Interpretable Graph Convolutional Networks*
  ([IEEE](https://ieeexplore.ieee.org/document/10606492)).
- node2vec and the p/q grid: Grover & Leskovec, *node2vec: Scalable Feature Learning for
  Networks*, KDD 2016 ([arXiv](https://arxiv.org/abs/1607.00653)).
- TopER: unmodified [`toper`](https://github.com/AstritTola/TopER) package (Tola, Taiwo,
  Akcora & Coskunuzer, NeurIPS 2025).
- GGVec: unmodified [`nodevectors`](https://github.com/VHRanger/nodevectors) package (Ranger).
- GEE: unmodified [`gee`](https://github.com/cshen6/GraphEmd) package (Shen, Wang & Priebe,
  *One-hot graph encoder embedding*, IEEE TPAMI 45(6), 2023).
- Brain Network Transformer: unmodified official
  [code](https://github.com/Wayfear/BrainNetworkTransformer) (Kan et al., NeurIPS 2022),
  with only a runtime PyTorch compatibility shim.

## License
Code: [MIT](LICENSE). ADNI data is not covered by this license and is subject to the ADNI
Data Use Agreement.
