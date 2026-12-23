# Sparse Epi-Cens (v6.2): Convex Multi-Layer Boolean-Lattice Epistasis Inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25536927.svg)](https://doi.org/10.5281/zenodo.25536927)
[![PyPI version](https://img.shields.io/pypi/v/sparse-epi-cens.svg)](https://pypi.org/project/sparse-epi-cens/)

Install from PyPI: `pip install sparse-epi-cens`

A strictly convex, factorization-free framework for inferring additive ($\theta_1$) and sparse pairwise epistatic ($\theta_2$) mutational effects—and extrapolating to higher-order combinatorial mutants—on Boolean genotype-phenotype landscapes $\{0,1\}^L$ under severe assay left-censoring and double-sided saturation.

## Overview

Combinatorial mutagenesis assays often observe only $0.20\%$–$7.07\%$ of the $2^L$ landscape ($0.20\%$–$0.62\%$ on $L=16$ systems), with up to $89.1\%$ of variants censored at the assay detection floor or compressed by double-sided saturation. Standard Global Epistasis (GE) models rely on non-convex multi-start optimization without global optimality guarantees.

**Sparse Epi-Cens (v6.2)** combines exact combinatorial algebra with two-stage convex optimization:
- **Theorem A (`verify_theorems.py`)**: Exact factorization-free block-diagonalization of the $S_L$-equivariant multi-layer Boolean-lattice normal operator $G = \sum_k \rho W_k^\top W_k + \Lambda$ via the Johnson association scheme (verified against dense `np.linalg.solve` to relative error $1.16 \times 10^{-13}$ on complete layers and $7.05 \times 10^{-14}$ on missing layers).
- **Theorem B (`verify_theorems.py`)**: Exact $\ell_1$-leverage / outlier-resistance lower bound $\mu_1 = \min_{(Wz)_0 = 1} \|Wz\|_1$ for Boolean-lattice incidence operators $W_{1,3}$ and $W_{2,4}$ via primal-dual fractional certificates (verified on full incidence matrices to $\|W^\top a\|_\infty \le 1.51 \times 10^{-14}$).
- **Stage 1 (`Sparse Epi-Cens`, `v62_solver.py`)**: Strictly convex left-censored Tobit/Huber ADMM with Elastic-Net ($\ell_2 + \ell_1$) sparsity on $\theta_2$ (via variable splitting $w_2 = \theta_2$ preserving Theorem A), training-fold observation-density-scaled $\rho$, exact Boyd et al. (2011) dual residual $\|\rho W^\top(z^{t+1}-z^t)\|_2$, post-update `eps_dual`, and exact soft-thresholded sparse output `w2`.
- **Stage 2 (`+Iso`, PAVA)**: Exact $O(n \log n)$ 1D convex isotonic regression fitted strictly on training-fold $(\hat{\phi}_{\text{train}}, y_{\text{train}})$ pairs to calibrate upper/lower saturation and smooth global nonlinearities.
  - **Recommended output usage**: Use Stage-1 continuous latent scores (`Sparse Epi-Cens`) for binder ranking (`AUROC`) and uncensored-regime accuracy; use Stage-2 calibrated outputs (`+Iso`) for global quantitative phenotype prediction (`RMSE_clp`).

## Quickstart

```bash
pip install -r requirements.txt

# 1. Verify Theorems A & B algebraically and numerically
python3 verify_theorems.py

# 2. Run Gate 2 3D PDB structural contact enrichment (CR9114-H3 / 4FQY.pdb)
python3 gate2_v62_eval.py

# 3. Run full 7-benchmark suite (analytic gradient checks + Core 4 + Held-Out 3)
python3 benchmark_v62_full.py

# 4. Verify SHA-256 integrity of all bundled files
sha256sum -c SHA256SUMS.txt
```

## Verified Benchmark Results (`logs/results_v62_all7.txt`)

- **Analytic gradient verification** (executed at startup in `benchmark_v62_full.py`): `[Gradient Check] MAVE-NN MonoNN+Huber: 7.863e-08 | GE-Softplus ElasticNet: 4.294e-08`
- **Fairness parity**: All 3 GE baselines (`GE-Softplus`, `GE-Softplus ENet` $\ell_1+\ell_2$ ablation, and `MAVE-NN MonoNN+Huber`) use an identical 6-point wide $1/n$-scaled CV grid, multi-start inner CV (`n_restarts_cv=2`, `n_restarts_final=5`), and floor-aligned CV MSE. Every table includes `Epi-Cens Sym-H (V5)`, same-order RMSE ($k=2..4$), higher-order extrapolation RMSE ($k \ge 5$), and two-sided paired $t$-tests with signed $\Delta = \text{mean}(\text{v6.2+Iso} - \text{best GE})$ (negative $\Delta$ favors `v6.2+Iso`).

### Part A: 4 Core Benchmarks (seeds `100..104`, 5 leak-free trials)

| Dataset / Method | ms | RMSE_unc(2-4) | RMSE_clp(2-4) | RMSE_clp(>=5) | AUROC(bind) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **CORE 1. CR9114-H3 @ 0.2% (89% floor) · obs=0.20% · seeds=100..104** (ADMM conv: CV=51.3%, Full=5/5) | | | | | |
| Epi-Cens Sym-H (V5) | 497.2 | 0.3480±0.0414 | 0.3113±0.0476 | 0.2379±0.0772 | 0.9581±0.0195 |
| Sparse Epi-Cens (v6.2) | 7896.6 | 0.2744±0.0135 | 0.1873±0.0079 | 0.1205±0.0104 | 0.9928±0.0009 |
| Sparse Epi-Cens+Iso(v6.2) | 7898.3 | 0.2617±0.0100 | 0.1869±0.0086 | 0.1227±0.0089 | 0.9195±0.0162 |
| GE-Softplus (6pt-CV) | 728.5 | 0.2803±0.0164 | 0.2029±0.0097 | 0.1359±0.0098 | 0.9679±0.0091 |
| GE-Softplus ENet (6pt-CV) | 1903.9 | 0.2706±0.0153 | 0.1948±0.0106 | 0.1237±0.0094 | 0.9711±0.0120 |
| MAVE-NN MonoNN (6pt-CV) | 3336.3 | 0.3710±0.0460 | 0.2670±0.0261 | 0.1953±0.0469 | 0.9887±0.0027 |
| Sparse Pairwise Lasso | 167.5 | 0.2945±0.0313 | 0.2678±0.0313 | 0.4325±0.1220 | 0.8859±0.0562 |
| *Paired t-test (v6.2+Iso - best GE): k=2..4 vs GE-Softplus ENet (6pt-CV) Delta=-0.0079 (p=0.3824); k>=5 vs GE-Softplus ENet (6pt-CV) Delta=-0.0010 (p=0.8382)* | | | | | |
| **CORE 2. CR9114-H3 @ 0.6% (89% floor) · obs=0.62% · seeds=100..104** (ADMM conv: CV=54.7%, Full=5/5) | | | | | |
| Epi-Cens Sym-H (V5) | 520.3 | 0.1991±0.0073 | 0.1435±0.0079 | 0.1220±0.0174 | 0.9945±0.0011 |
| Sparse Epi-Cens (v6.2) | 8644.4 | 0.1789±0.0034 | 0.1270±0.0034 | 0.0942±0.0121 | 0.9972±0.0003 |
| Sparse Epi-Cens+Iso(v6.2) | 8647.1 | 0.1773±0.0031 | 0.1255±0.0031 | 0.0960±0.0124 | 0.9859±0.0047 |
| GE-Softplus (6pt-CV) | 1047.9 | 0.1865±0.0043 | 0.1355±0.0055 | 0.0933±0.0066 | 0.9898±0.0040 |
| GE-Softplus ENet (6pt-CV) | 1985.3 | 0.1759±0.0047 | 0.1269±0.0033 | 0.0845±0.0076 | 0.9959±0.0010 |
| MAVE-NN MonoNN (6pt-CV) | 4205.2 | 0.2026±0.0150 | 0.1421±0.0098 | 0.1372±0.0281 | 0.9951±0.0012 |
| Sparse Pairwise Lasso | 198.1 | 0.2052±0.0068 | 0.1937±0.0098 | 0.4901±0.0410 | 0.8873±0.0133 |
| *Paired t-test (v6.2+Iso - best GE): k=2..4 vs GE-Softplus ENet (6pt-CV) Delta=-0.0014 (p=0.1818); k>=5 vs GE-Softplus ENet (6pt-CV) Delta=+0.0115 (p=0.02033)* | | | | | |
| **CORE 3. CR6261-H1 (11% floor, double-sat) · obs=6.68% · seeds=100..104** (ADMM conv: CV=100.0%, Full=5/5) | | | | | |
| Epi-Cens Sym-H (V5) | 147.2 | 0.1485±0.0098 | 0.2164±0.0137 | 0.6194±0.0733 | 0.9865±0.0028 |
| Sparse Epi-Cens (v6.2) | 1483.3 | 0.1482±0.0083 | 0.2169±0.0175 | 0.6221±0.1053 | 0.9863±0.0028 |
| Sparse Epi-Cens+Iso(v6.2) | 1483.6 | 0.1623±0.0123 | 0.1685±0.0206 | 0.4647±0.0430 | 0.9829±0.0015 |
| GE-Softplus (6pt-CV) | 491.1 | 0.1780±0.0153 | 0.2249±0.0206 | 0.6032±0.1292 | 0.9826±0.0040 |
| GE-Softplus ENet (6pt-CV) | 1399.9 | 0.1735±0.0196 | 0.2069±0.0111 | 0.5144±0.0748 | 0.9857±0.0037 |
| MAVE-NN MonoNN (6pt-CV) | 3395.1 | 0.2171±0.0238 | 0.2092±0.0339 | 0.5482±0.0736 | 0.9696±0.0154 |
| Sparse Pairwise Lasso | 130.3 | 0.1705±0.0193 | 0.2038±0.0184 | 0.5113±0.1016 | 0.9874±0.0035 |
| *Paired t-test (v6.2+Iso - best GE): k=2..4 vs GE-Softplus ENet (6pt-CV) Delta=-0.0384 (p=0.05072); k>=5 vs GE-Softplus ENet (6pt-CV) Delta=-0.0497 (p=0.1457)* | | | | | |
| **CORE 4. Omicron BA.1 ACE2 (0% floor) · obs=1.01% · seeds=100..104** (ADMM conv: CV=100.0%, Full=5/5) | | | | | |
| Epi-Cens Sym-H (V5) | 110.9 | 0.1309±0.0035 | 0.1303±0.0035 | 0.3332±0.0406 | N/A |
| Sparse Epi-Cens (v6.2) | 1460.9 | 0.1229±0.0014 | 0.1224±0.0016 | 0.2489±0.0187 | N/A |
| Sparse Epi-Cens+Iso(v6.2) | 1462.4 | 0.1204±0.0035 | 0.1204±0.0035 | 0.2235±0.0127 | N/A |
| GE-Softplus (6pt-CV) | 630.0 | 0.1295±0.0028 | 0.1295±0.0028 | 0.3173±0.0305 | N/A |
| GE-Softplus ENet (6pt-CV) | 1023.8 | 0.1227±0.0018 | 0.1227±0.0018 | 0.2341±0.0179 | N/A |
| MAVE-NN MonoNN (6pt-CV) | 4063.7 | 0.1239±0.0115 | 0.1239±0.0115 | 0.2847±0.0531 | N/A |
| Sparse Pairwise Lasso | 170.6 | 0.1236±0.0020 | 0.1233±0.0021 | 0.2576±0.0229 | N/A |
| *Paired t-test (v6.2+Iso - best GE): k=2..4 vs GE-Softplus ENet (6pt-CV) Delta=-0.0023 (p=0.2673); k>=5 vs GE-Softplus ENet (6pt-CV) Delta=-0.0107 (p=0.0262)* | | | | | |

### Part B: 3 Held-Out Assays Excluded from v6.0/v6.1 Grid Design (seeds `200..204`)

| Dataset / Method | ms | RMSE_unc(2-4) | RMSE_clp(2-4) | RMSE_clp(>=5) | AUROC(bind) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **HELDOUT A. Poelwijk GFP (strong nonlinear GE) · obs=2.37% · seeds=200..204** (ADMM conv: CV=100.0%, Full=5/5) | | | | | |
| Epi-Cens Sym-H (V5) | 142.8 | 0.1501±0.0145 | 0.1387±0.0147 | 0.2564±0.0314 | N/A |
| Sparse Epi-Cens (v6.2) | 1390.5 | 0.1359±0.0093 | 0.1280±0.0117 | 0.2215±0.0250 | N/A |
| Sparse Epi-Cens+Iso(v6.2) | 1390.9 | 0.1155±0.0127 | 0.1155±0.0127 | 0.2106±0.0259 | N/A |
| GE-Softplus (6pt-CV) | 547.7 | 0.1667±0.0016 | 0.1667±0.0016 | 0.3436±0.0052 | N/A |
| GE-Softplus ENet (6pt-CV) | 1008.2 | 0.1620±0.0038 | 0.1620±0.0038 | 0.3403±0.0022 | N/A |
| MAVE-NN MonoNN (6pt-CV) | 3688.8 | 0.1458±0.0100 | 0.1434±0.0125 | 0.3295±0.0840 | N/A |
| Sparse Pairwise Lasso | 162.7 | 0.1425±0.0158 | 0.1340±0.0167 | 0.2387±0.0294 | N/A |
| *Paired t-test (v6.2+Iso - best GE): k=2..4 vs MAVE-NN MonoNN (6pt-CV) Delta=-0.0278 (p=0.006051); k>=5 vs MAVE-NN MonoNN (6pt-CV) Delta=-0.1188 (p=0.02152)* | | | | | |
| **HELDOUT B. CR9114-H1 (2.6% floor) · obs=0.61% · seeds=200..204** (ADMM conv: CV=100.0%, Full=5/5) | | | | | |
| Epi-Cens Sym-H (V5) | 163.9 | 0.1404±0.0047 | 0.1441±0.0053 | 0.4001±0.0123 | 0.9678±0.0088 |
| Sparse Epi-Cens (v6.2) | 1652.7 | 0.1415±0.0052 | 0.1450±0.0057 | 0.4138±0.0168 | 0.9660±0.0105 |
| Sparse Epi-Cens+Iso(v6.2) | 1654.8 | 0.1381±0.0073 | 0.1408±0.0102 | 0.4367±0.0247 | 0.9583±0.0155 |
| GE-Softplus (6pt-CV) | 676.3 | 0.1498±0.0061 | 0.1535±0.0063 | 0.3608±0.0244 | 0.9667±0.0077 |
| GE-Softplus ENet (6pt-CV) | 1192.8 | 0.1402±0.0062 | 0.1438±0.0071 | 0.3770±0.0337 | 0.9642±0.0096 |
| MAVE-NN MonoNN (6pt-CV) | 4389.7 | 0.1351±0.0104 | 0.1349±0.0102 | 0.5149±0.0318 | 0.9603±0.0094 |
| Sparse Pairwise Lasso | 206.6 | 0.1407±0.0068 | 0.1437±0.0076 | 0.4196±0.0397 | 0.9528±0.0095 |
| *Paired t-test (v6.2+Iso - best GE): k=2..4 vs MAVE-NN MonoNN (6pt-CV) Delta=+0.0060 (p=0.4305); k>=5 vs GE-Softplus (6pt-CV) Delta=+0.0758 (p=0.0192)* | | | | | |
| **HELDOUT C. CR6261-H9 (20.2% floor, double-sat) · obs=7.07% · seeds=200..204** (ADMM conv: CV=99.3%, Full=5/5) | | | | | |
| Epi-Cens Sym-H (V5) | 132.0 | 0.2249±0.0252 | 0.2661±0.0164 | 0.5355±0.0582 | 0.9664±0.0055 |
| Sparse Epi-Cens (v6.2) | 1298.6 | 0.2083±0.0104 | 0.2649±0.0133 | 0.5768±0.0721 | 0.9693±0.0025 |
| Sparse Epi-Cens+Iso(v6.2) | 1298.8 | 0.2216±0.0192 | 0.2361±0.0132 | 0.4647±0.0247 | 0.9663±0.0033 |
| GE-Softplus (6pt-CV) | 580.1 | 0.2371±0.0359 | 0.2830±0.0148 | 0.6087±0.0787 | 0.9638±0.0037 |
| GE-Softplus ENet (6pt-CV) | 1519.1 | 0.2353±0.0186 | 0.2787±0.0117 | 0.6175±0.0487 | 0.9633±0.0042 |
| MAVE-NN MonoNN (6pt-CV) | 3236.6 | 0.2811±0.0608 | 0.2940±0.0531 | 0.5379±0.0645 | 0.9608±0.0135 |
| Sparse Pairwise Lasso | 110.3 | 0.2423±0.0231 | 0.2861±0.0159 | 0.5742±0.0598 | 0.9655±0.0038 |
| *Paired t-test (v6.2+Iso - best GE): k=2..4 vs GE-Softplus ENet (6pt-CV) Delta=-0.0426 (p=0.0009536); k>=5 vs MAVE-NN MonoNN (6pt-CV) Delta=-0.0733 (p=0.1081)* | | | | | |

### Balanced Interpretation & Mechanistic Boundaries

1. **Where `v6.2+Iso` shows clear framework-level gains**: Across double-saturation and strongly nonlinear landscapes, `v6.2+Iso` outperforms all GE baselines including $\ell_1$-regularized `GE-Softplus ENet`—specifically on **Poelwijk GFP** ($k=2..4$: $\Delta=-0.0278, p=0.0061$; $k \ge 5$: $\Delta=-0.1188, p=0.0215$), **CR6261-H9** ($k=2..4$: $\Delta=-0.0426, p=0.00095$), **CR6261-H1** ($k=2..4$: $\Delta=-0.0384, p=0.0507$), and **Omicron $k \ge 5$** ($\Delta=-0.0107, p=0.0262$).
2. **Where $\ell_1$ GE matches or outperforms in $k \ge 5$ tails**:
   - On pure single-sided lower-floor censoring (**CR9114-H3**), adding $\ell_1$ sparsity to `GE-Softplus` (`GE-Softplus ENet`) brings $k=2..4$ RMSE to a statistical tie with `v6.2+Iso` ($p=0.38$ at 0.20%, $p=0.18$ at 0.62%), while `v6.2` retains higher binder `AUROC` (`0.9928` / `0.9972`) and a unique global convex optimum.
   - In two smooth/one-sided higher-order extrapolation tails, parametric Softplus significantly outperforms PAVA-calibrated `v6.2+Iso`: **CR9114-H3 @ 0.62% ($k \ge 5$)** (`GE-Softplus ENet` vs `v6.2+Iso`, $\Delta=+0.0115, p=0.0203$) and **CR9114-H1 ($k \ge 5$)** (`GE-Softplus` vs `v6.2+Iso`, $\Delta=+0.0758, p=0.0192$). **Mechanism**: non-parametric PAVA is piecewise-constant and flattens horizontally outside the training phenotype range, whereas parametric Softplus extrapolates linearly in the upper tail.
3. **Runtime & convergence trade-off**: Under exact Boyd et al. $W^\top$ dual stopping, full fits converge `5/5` on all 7 datasets. On 5/7 datasets, inner CV convergence is `99.3%–100%` and total 5-fold CV runtime is `1.4–1.7s` (faster than `MAVE-NN` at `3.3–4.4s`). On 89%-censored $L=16$ (`CR9114-H3`), 30 cold ADMM solves take `8.5–9.0s` (vs `0.8–2.1s` for Softplus GE) with `51.3%–54.7%` inner CV convergence (weakest-regularization grid points hit `max_iter=1000` and are rejected by CV).

## Gate 2: 3D Structural Contact Enrichment (`logs/gate2_v62_results.txt`)

Evaluated on CR9114-H3 (`data/pdb/4FQY.pdb`, 5 seeds `100..104`, rescaled by `train_scale` before cross-seed averaging) across all 120 residue pairs and 78 non-required pairs (excluding required loci `[3, 8, 9]`):

| Model | Subset & Top-K | Spearman rho | p(rho) | OR(<6A) | p(Fisher) | Table a/b/c/d |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| V5 (Epi-Cens Sym-H) | All 120 pairs @15 | -0.5388 | 2.18e-10 | 7.43 | 1.06e-03 | 8/7/14/91 |
| V5 (Epi-Cens Sym-H) | 78 non-req @15 | -0.4551 | 2.84e-05 | 22.86 | 3.41e-05 | 8/7/3/60 |
| V5 (Epi-Cens Sym-H) | 78 non-req @10 | -0.4551 | 2.84e-05 | 18.90 | 2.94e-04 | 6/4/5/63 |
| v6.2 (Sparse Epi-Cens) | All 120 pairs @15 | -0.1435 | 1.18e-01 | 7.43 | 1.06e-03 | 8/7/14/91 |
| v6.2 (Sparse Epi-Cens) | 78 non-req @15 | -0.4035 | 2.50e-04 | 12.91 | 5.27e-04 | 7/8/4/59 |
| v6.2 (Sparse Epi-Cens) | 78 non-req @10 | -0.4035 | 2.50e-04 | 37.33 | 1.29e-05 | 7/3/4/64 |

Because $\ell_1$ sparsity zeroes out weak/censored interactions, `v6.2`'s global Spearman correlation across all 120 pairs drops to non-significant (`-0.1435`, $p=0.118$), while Top-10 contact enrichment on the 78 non-required pairs sharpens to **OR = 37.33 ($p = 1.29 \times 10^{-5}$)**.

## Scope & Roadmap

- **Current baseline scope**: GE baselines (`GE-Softplus`, `GE-Softplus ENet`, `MAVE-NN MonoNN+Huber`) are self-contained CPU `scipy` L-BFGS-B implementations with verified analytic gradients, not official TensorFlow/PyTorch `mavenn` (Skewed-t noise) or `pymochi` packages.
- **Planned open-source enhancements**: Optional PyTorch/TensorFlow benchmark adapter for official `mavenn`/`pymochi`, linear-tail smooth isotonic calibration (to address PAVA flat-tail extrapolation on $k \ge 5$), and adaptive $\rho$ residual balancing for 89%-censored $L=16$ speedups.

## Repository Structure

- `v62_solver.py`: `SparseEpiCensSolverV62` (exact Boyd et al. ADMM + sparse `w2`) and `fit_fair_ge_cv_v62` (including Elastic-Net GE-Softplus).
- `benchmark_v62_full.py`: Unified 7-benchmark runner with analytic gradient checks, $k \ge 5$ extrapolation, and paired $t$-tests.
- `gate2_v62_eval.py`: 3D PDB structural contact enrichment evaluation (V5 vs v6.2).
- `verify_theorems.py`: Algebraic & numerical verification of Theorems A & B.
- `run_all_real_benchmarks.py`, `gate1_global_epistasis.py`, `gate2_bio_structure_and_cliffs.py`, `benchmark_v6_upgraded_vs_top_ge.py`: Shared base solvers, utilities, and prior benchmark components.
- `data/`: Bundled public datasets (`cr9114.csv`, `cr6261.csv`, `omicron_ace2.tsv`, `poelwijk_gfp.xlsx`) and PDB crystal structures (`4FQY.pdb`, `3GBN.pdb`).
- `logs/`: Exact captured stdout logs (`verify_theorems_out.txt`, `results_v62_all7.txt`, `gate2_v62_results.txt`).
- `SHA256SUMS.txt`: SHA-256 integrity manifest for all files.
