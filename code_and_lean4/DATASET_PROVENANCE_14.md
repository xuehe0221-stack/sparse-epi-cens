# Dataset Provenance Registry (All 14 Public Datasets)

This document records the exact provenance, raw data filenames, alphabet/length dimensions, censoring floor definitions, train/test split protocols, random seeds, and primary literature citations for all 14 datasets evaluated in **Epistasis Track 1 (`HierEpi-Tobit` / `v7.5-Hier-Auto`)**.

## Group A: Original 6 Combinatorial Datasets (`scripts/benchmark_v743_unified_fair.py`, `logs/log_v75_orig6_unified_fair.txt`)

| # | Task | Raw File | $L, q$ | Transform & Floor ($y_{\min}$) | Split Protocol & Seeds | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **PhoQ-A** | `PhoQ.xlsx` (`Podgornaia2015`) | $L=4, q=20$ | `log1p(y)`, 63.7% exact-0 floor (`y_min=0.0`) | Random $n_{\text{tr}}=1,400$ vs held-out rest; seeds `100, 101, 102` | Podgornaia & Laub (2015), *Science* 347(6222):673–677 |
| 2 | **Ribozyme-HDV-B** | `ribozyme.csv` (HDV self-cleaving column) | $L=14, q=2$ | `log10`, 42.9% left-censored floor | Order extrapolation $k \le 4 \to k \ge 5$; seeds `200, 201, 202` | Bendixsen et al. (2019), *PLOS Biology* 17(5):e3000300 |
| 3 | **TrpB-B** | `TrpB.xlsx` (`Johnston2024`) | $L=4, q=20$ | `log10`, 24.0% strict floor (`y_min=-3.0`), 93.85% low/inactive (`active=6.15%`) | Order extrapolation $k \le 2 \to k \in \{3,4\}$, `rate=0.28`; seeds `200, 201, 202` | Johnston et al. (2024), *PNAS* 121(32):e2400439121 |
| 4 | **GB1-B** | `gb1_wu2016.csv` | $L=4, q=20$ | `log10`, left floor at `y_min=-3.0` | Order extrapolation $k \le 2 \to k \in \{3,4\}$, `rate=0.28`; seeds `200, 201, 202` | Wu et al. (2016), *eLife* 5:e16965 |
| 5 | **MPSA (5'ss RNA)** | `mpsa_5ss.csv` | $L=8, q=4$ | Uncensored continuous PSI | Random $n_{\text{tr}}=1,500$ vs held-out rest; seeds `100, 101, 102` | Wong, Kinney & Krainer (2018), *Molecular Cell* 71(6):1012–1026.e3 |
| 6 | **Ligase Ribozyme** | `ribozyme.csv` (Ligase activity column) | $L=14, q=2$ | Uncensored continuous activity | Random $n_{\text{tr}}=820$ vs held-out rest; seeds `100, 101, 102` | Bendixsen et al. (2019), *PLOS Biology* 17(5):e3000300 |

## Group B: Seven New Public Combinatorial Datasets (`scripts/run_new_5datasets_fair_benchmark.py`, `scripts/run_v75_ablation.py`, `logs/log_v75_new7_final.txt`)

| # | Dataset | Raw File | $L, q$ | Floor / Censoring Regime | Split Protocol & Seeds | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 7 | **CR9114-H3** | `cr9114_h3.tsv` / Phillips 2021 | $L=16, q=2$ | 89.1% left-censored floor ($-\log_{10} K_D$ lower bound `6.0`) | Order extrapolation $k \le 4 \to k \ge 5$; seeds `100, 101, 102` | Phillips et al. (2021), *eLife* 10:e71393 |
| 8 | **CR6261-H9** | `cr6261_h9.tsv` / Phillips 2021 | $L=11, q=2$ | 20.2% left-censored floor ($-\log_{10} K_D$ lower bound `7.0`) | Order extrapolation $k \le 4 \to k \ge 5$; seeds `100, 101, 102` | Phillips et al. (2021), *eLife* 10:e71393 |
| 9 | **AncSR1-ERE** | `ancsr1_ere.csv` / Starr 2017 | $L=4, q=20$ | Left-censored non-binding floor | Order extrapolation $k \le 2 \to k \in \{3,4\}$; seeds `200, 201, 202` | Starr et al. (2017), *Nature* 549:409–413 |
| 10 | **AncSR1-SRE** | `ancsr1_sre.csv` / Starr 2017 | $L=4, q=20$ | Left-censored non-binding floor | Order extrapolation $k \le 2 \to k \in \{3,4\}$; seeds `200, 201, 202` | Starr et al. (2017), *Nature* 549:409–413 |
| 11 | **ParD3-ParE2** | `pard3_pare2.csv` / Lite 2020 | $L=3, q=20$ | Stop-codon / non-binding left floor | Order extrapolation $k \le 2 \to k = 3$; seeds `200, 201, 202` | Lite et al. (2020), *eLife* 9:e60924 |
| 12 | **eqFP611-Red** | `eqfp611.csv` / Poelwijk 2019 | $L=13, q=2$ | Dark floor `0.15`, bimodal red/blue non-monotone switch | Order extrapolation $k \le 4 \to k \ge 5$; seeds `200, 201, 202` | Poelwijk et al. (2019), *Nature Communications* 10:4213 |
| 13 | **DHFR-folA-9nt** | `dhfr_fola_9nt.csv` / Papkou 2023 | $L=9, q=4$ | 93.2% left-censored lethal floor (`y_min=-0.507774`) | Order extrapolation $k \le 3 \to k \ge 4$; seeds `200, 201, 202` | Papkou et al. (2023), *Science* 382(6673):eadh3860 |

## Group C: Full-Length Protein Landscape (`scripts/run_avgfp_v75_hier.py`, `scripts/run_avgfp_n5562_fair.py`, `scripts/run_avgfp_blosum62_ref.py`)

| # | Dataset | Raw File | $L, q$ | Floor / Censoring Regime | Split Protocol & Seeds | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 14 | **avGFP (Full-Length)** | `amino_acid_genotypes_to_brightness.tsv` (51,715 non-stop variants) | $L=233, q=20$ | Dark-state floor `y_min=1.35`, active threshold `y > 2.5` | WT ($k=0$) + random subsample of $k \in \{1,2\}$ ($n_{\text{tr}} \in \{1500, 5562\}$) $\to$ **all 37,853** $k \ge 3$ variants; seeds `200, 201, 202` | Sarkisyan et al. (2016), *Nature* 533:397–401 |

## Shared Evaluation & Fairness Standards Across All 14 Datasets
1. **Identical Train/Test & CV Folds**: Within each seed, every competing model sees the exact same training indices, test indices, and $K$-fold CV splits (`k_folds=5` in `avGFP n=5,562` and `BLOSUM62-KRR`).
2. **Symmetric Post-Processing & Naming**: All competitors receive the same out-of-fold monotone calibration (`SM` / `SoftSat` / `AutoTail`) using fold-local standardization on `oof[tr]` (zero test-set leakage). The NumPy/L-BFGS/Huber global-epistasis baseline in `scripts/expanded_models.py` is explicitly designated **`MAVE-NN-style (reimpl.)`** / **`MAVE-NN-style-Tobit (reimpl.)`** to distinguish it from the official `mavenn` TensorFlow package.
3. **5-Metric Reporting**: Every experiment logs `RMSE_clp` (clipped at assay floor $y_{\min}$), `RMSE_unc` (unclipped / uncensored subset), `Spearman`, `AUROC` (active vs. inactive), and `NDCG@100` (top-100 hit retrieval).
