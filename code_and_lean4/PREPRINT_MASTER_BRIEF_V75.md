# Epistasis Track 1 — Master Preprint Brief (`HierEpi-Tobit` / `v7.5-Hier-Auto` Final Unified Release)

**Release Package**: `epistasis_track1_v75_final_unified_release_pack`
**Date**: 2026-12-24
**Core Solver**: `solvers/v75_hier_solver.py` (`HierEpi-Tobit`, release tag `v7.5-Hier-Auto`: Hierarchical Mean-Centered Shrinkage Prior + Convex Half-Space Projection $\mu_2 \le 0$ + Unified Huber-Tobit AutoTail)
**Formal Verification**: `lean4/EpistasisTrack1Verified.lean` (29 public theorems across 6 groups, `Lean 4.14.0` verified, 0 errors, 0 warnings, 0 `sorryAx`, 0 custom global axioms; standalone `RealSpec` specification, no Mathlib dependency, not Python code-level refinement)

## 1. Core Methodological Contributions

1. **Hierarchical Mean-Centered Shrinkage Prior (`solvers/v75_hier_solver.py`)**:
   - Reparameterizes the latent phenotype as $\phi(x) = \theta_0 + \mu_1 k(x) + \mu_2 \binom{k(x)}{2} + X w$, shrinking site/pair residuals $w$ toward the empirical order-wise background mean rather than zero, with **no new tuned hyperparameters**.
   - Enforces the convex half-space projection $\Pi_{\le 0}(\mu_2) = \min(\mu_2, 0)$ in both Stage-1 FISTA and Stage-2 alternating blocks, eliminating positive $O(k^2)$ U-turn extrapolation blow-up under heavy low-order censoring while preserving Stage-1 global convexity and monotone Huber-Tobit descent (`check_grad ~ 1e-6`, with `eps_mu = 1e-6` synchronized across objective and gradient).
2. **Unified Huber-Tobit Objective + OOF AutoTail (`v7.2`–`v7.5`)**:
   - Combines smooth Huber-Tobit left-censoring likelihood with fold-local OOF selection between `linear` and `softsat` upper/lower monotone tails, preventing over-saturation on uncensored assays while preserving sharp floor clamping on heavily censored assays.
3. **Zero-Handicap Audit Protocol**:
   - Gauge-fixed `MAVE-NN-style (reimpl.)` and `MAVE-NN-style-Tobit (reimpl.)` (NumPy/L-BFGS/Huber reimplementation with fold-local latent standardization), true 2-hidden-layer `MLP-2Layer` and `MLP-2Layer-Tobit` (`l2 <= 64.0`), unsaturated 8-point `RIBO_GRID` (`0/3` boundary hits), strict symmetric 5-fold CV on `avGFP` ($n=5,562$), and external `BLOSUM62-RBF-KRR` evolutionary reference.

## 2. Original 6 Combinatorial Tasks — Unified Full-Baseline Re-Run (`logs/log_v75_orig6_unified_fair.txt`)

All 10 models evaluated under identical splits, seeds, 8-point `RIBO_GRID` (`0` boundary hits), gauge-fixed `MAVE-NN-style (reimpl.)`, and true 2-layer `MLP`:

| Task | **`HierEpi-Tobit` (`v7.5`) `RMSE_clp`** | `v7.4.3-Auto` | `MAVE-NN-style-Tobit (reimpl.)` | Best Other Baseline | `HierEpi-Tobit` Standing |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PhoQ-A** ($L=4,q=20$, 63.7% floor) | **`0.4345±0.0069`** | `0.4363±0.0056` | `0.4606±0.0085` | `0.4610` (KRR-RBF) | **#1 OVERALL on all 5 metrics** (`Sp 0.6547`, `AUROC 0.8872`, `NDCG 0.6321`) |
| **TrpB-B** ($L=4,q=20, k\le 2\to 3,4$) | **`0.6034±0.0070`** | `0.6302±0.0107` | `0.6099±0.0083` | `0.6101` (`MAVE-NN-style`) | **#1 OVERALL** (`RMSE_clp` & `AUROC 0.8961`; statistically comparable to `MAVE-NN-style-Tobit`, 3/3 wins vs `v7.4.3`) |
| **Ribozyme-HDV-B** ($L=14,q=2, k\le 4\to\ge 5$) | `1.2207±0.0236` | `1.2195±0.0257` | `1.2118±0.0168` | **`1.1758`** (MLP-Tobit) | **#1 Spearman (`0.3740`) & AUROC (`0.7734`)**; beats `v7.2` (`1.3196`) & `KRR` (`1.2330`) |
| **GB1-B** ($L=4,q=20, k\le 2\to 3,4$) | `0.5572±0.0092` | `0.5605±0.0181` | `0.5211±0.0131` | **`0.5178`** (`MAVE-NN-style`) | Tighter std than `v7.4.3`; trails `MAVE-NN-style`/`KRR` on dense 4-site interpolation |
| **MPSA 5'ss RNA** ($L=8,q=4$, uncensored) | `0.3597±0.0052` | `0.3588±0.0051` | `0.3694±0.0033` | **`0.3301`** (MLP-2Layer) | Auto-picks `linear` 3/3 (beats `v7.3` `0.3805`); uncensored boundary |
| **Ligase Ribozyme** ($L=14,q=2$, uncensored) | `0.2262±0.0004` | `0.2271±0.0002` | `0.2414±0.0019` | **`0.1910`** (MLP-2Layer) | Beats `v7.4.3` & `v7.3` (`0.2417`) 3/3; uncensored boundary |

## 3. Seven New Public Combinatorial Datasets (`logs/log_v75_new7_final.txt`)

Zero-handicap baselines with symmetric OOF AutoCal and gauge-fixed `MAVE-NN-style (reimpl.)` / `MAVE-NN-style-Tobit (reimpl.)` (3 seeds each):

| Dataset | **`HierEpi-Tobit` (`v7.5`) `RMSE_clp`** | `v7.4.3-Auto` | `MAVE-NN-style-Tobit (reimpl.)` | Best Other Baseline | `HierEpi-Tobit` Standing |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CR9114-H3** ($L=16,q=2$, 89.1% floor) | **`0.0751±0.0019`** | `0.0793±0.0015` | `0.0758±0.0018` | `0.0794` (MLP-Tobit) | **#1 RMSE_clp** (statistically comparable to `MAVE-NN-style-Tobit`) / **#1 Sp `0.5061`** / **#1 AUROC `0.9977`** |
| **CR6261-H9** ($L=11,q=2$, 20.2% floor) | **`0.3685±0.0118`** | `0.3803±0.0164` | `0.3916±0.0116` | `0.3915` (`MAVE-NN-style`) | **#1 RMSE_clp** (`AUROC 0.9810`, `NDCG@100 0.9835`) |
| **AncSR1-ERE** ($L=4,q=20$, ~60% floor) | `0.3832±0.0039` | `0.3849±0.0150` | **`0.3690±0.0030`** | `0.3710` (`MAVE-NN-style`) | **#1 AUROC `0.6328`** & **#1 NDCG@100 `0.7733`** |
| **AncSR1-SRE** ($L=4,q=20$, ~57% floor) | **`0.2973±0.0085`** | `0.3584±0.0217` | `0.3581±0.0236` | `0.3166` (MLP) | **#1 RMSE_clp** / **#1 RMSE_unc `0.3754`** / **#1 NDCG `0.7853`** |
| **ParD3-ParE2** ($L=3,q=20$, stop-floor) | **`0.0800±0.0013`** | `0.1216±0.0033` | `0.1023±0.0110` | `0.0808` (KRR-RBF) | **#1 RMSE_clp** (-34.2% vs `v7.4.3`, comparable to `KRR-RBF`) / **#1 Sp `0.8587`** |
| **eqFP611-Red** ($L=13,q=2$, bimodal) | `0.1149±0.0065` | `0.1080±0.0024` | `0.1021±0.0052` | **`0.0730`** (MLP) | Non-monotone red/blue bimodal switch (documented boundary) |
| **DHFR-folA-9nt** ($L=9,q=4$, 93.2% floor) | **`0.1300±0.0029`** | `0.3021±0.0134` | `0.3082±0.0142` | `0.1354` (MLP) | **#1 RMSE_clp** (-57.0% vs `v7.4.3`) / **#1 Sp `0.3949`** / **#1 AUROC `0.9544`** |

## 4. Full-Length avGFP ($L=233, q=20$) & BLOSUM62-KRR Reference

Training on $k \le 2$ ($n_{\text{tr}} \in \{1500, 5562\}$) and extrapolating to all $37,853$ $k \ge 3$ variants (seeds `200..202`; `logs/log_avgfp_v75.txt`, `logs/log_avgfp_n5562_fair.txt`, `logs/log_avgfp_blosum62.txt`):

### Regime A: $n_{\text{tr}} = 1,500$
| Method | `RMSE_clp` | `RMSE_unc` | `Spearman` | `AUROC` | `NDCG@100` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HierEpi-Tobit` (`v7.5`)** | **`0.6316±0.0505`** | **`0.6034±0.1159`** | **`0.7632±0.0118`** | **`0.9593±0.0112`** | **`0.8875±0.0094`** |
| `BLOSUM62-KRR+AutoTail` (5-fold CV) | `0.7831±0.0376` | `0.6239±0.0265` | `0.7543±0.0085` | `0.9571±0.0047` | `0.8507±0.0069` |
| `KRR-RBF-Hamming` (prior ref) | `0.8924±0.0184` | `0.6299±0.0158` | `0.7072±0.0047` | `0.9362±0.0026` | `0.7977±0.0416` |
| `Active-GE-2nd` (old, zero-centered) | `1.0633±0.0050` | `0.8382±0.0028` | `0.6152±0.0048` | `0.8780±0.0034` | `0.5857±0.0296` |

### Regime B: $n_{\text{tr}} = 5,562$ (Strict Symmetric 5-Fold CV for Every Model)
| Method | `RMSE_clp` | `RMSE_unc` | `Spearman` | `AUROC` | `NDCG@100` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HierEpi-Tobit` (`v7.5`)** (~5.6–15s/seed) | **`0.4275±0.0052`** | **`0.4079±0.0079`** | `0.8117±0.0014` | **`0.9887±0.0006`** | **`0.9109±0.0073`** |
| `KRR-RBF-Hamming+AutoTail` (5-fold CV) | `0.5454±0.0058` | `0.4401±0.0027` | `0.8087±0.0020` | `0.9866±0.0005` | `0.8819±0.0127` |
| `BLOSUM62-KRR+AutoTail` (5-fold CV, ~90s/seed) | `0.5868±0.0112` | `0.4780±0.0098` | **`0.8124±0.0020`** | `0.9864±0.0006` | `0.8830±0.0134` |
| `MLP-1Hidden-Tobit+AutoTail` (5-fold CV) | `0.6172±0.0368` | `0.5204±0.0176` | `0.7867±0.0117` | `0.9840±0.0012` | `0.8588±0.0129` |
| `MLP-1Hidden-MSE+AutoTail` (5-fold CV) | `0.6326±0.0228` | `0.5171±0.0120` | `0.7931±0.0033` | `0.9854±0.0009` | `0.8615±0.0098` |
| `Active-GE-2nd` (old, zero-centered) | `0.8538±0.0063` | `0.6251±0.0044` | `0.7510±0.0015` | `0.9613±0.0007` | `0.7429±0.0173` |

*Mechanistic Note*: Within-order Spearman on `avGFP` ($n=5,562$) is identical between `HierEpi-Tobit` and zero-centered `Active-GE-2nd` (mean `0.400`, vanishing at $k \ge 8$). The dramatic global gain stems from **Cross-Order Level Calibration** — eliminating the positive $k$-dependent upward bias that otherwise pushes inactive high-order variants into the Top-100.

## 5. Honest Limitations & Scope Boundaries

1. **Uncensored Interpolation (`MPSA`, `Ligase`)**: When assays have no detection floor and test sequences lie within the training mutational support, unconstrained nonlinear interpolators (`MLP-2Layer`, `KRR-RBF`) outperform monotone global-epistasis models (`MPSA`: `0.3301` vs `0.3597`; `Ligase`: `0.1910` vs `0.2262`).
2. **Non-Monotone Bimodal Switches (`eqFP611-Red`)**: A single 1-D monotone link $g(\phi)$ cannot represent a two-channel red/blue spectral switch where intermediate states are dark (`0.1149` vs `MLP` `0.0730`).
3. **Dense Short-Chain Interpolation (`GB1-B`)**: On $L=4, q=20$ with high mutational density, neural/kernel latent models (`MAVE-NN-style` `0.5178`, `KRR` `0.5212`) slightly outperform `HierEpi-Tobit` (`0.5572`), whereas on sparser/heavier-floor 4-site tasks (`PhoQ-A`, `TrpB-B`, `AncSR1-SRE`) `HierEpi-Tobit` ranks #1 overall.
4. **Scope of Comparisons**: All comparative claims apply strictly to the tested lightweight sequence-only baseline family (`MAVE-NN-style (reimpl.)`, `MLP`, `KRR-RBF`, `BLOSUM62-KRR`, `LightGBM`). Official `mavenn` / `MoCHI` / `LANTERN` implementations and pretrained protein language models (`ESM-2`, `MSA Transformer`) are outside this lightweight CPU benchmark and remain natural complementary extensions.
