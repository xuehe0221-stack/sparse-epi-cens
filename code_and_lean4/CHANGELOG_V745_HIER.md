# Changelog: v7.5-Hier-Auto Final Unified Release

## 1. Core Algorithm (`solvers/v75_hier_solver.py`)
- **Hierarchical Empirical-Bayes Mean-Centered Shrinkage Prior**:
  `phi(x) = th0 + mu1 * k(x) + mu2 * C(k(x), 2) + X_csr @ w`
  subject to the convex half-space projection `Pi_{<=0}(mu2) = min(mu2, 0)` in both Stage-1 FISTA and Stage-2 alternating blocks.
- **Zero new hyperparameters**; preserves Stage-1 global convexity and monotone Huber-Tobit descent (`scipy.optimize.check_grad` verified to `~1e-6`).
- **Code Hygiene Fix (Final Unified Release)**: Synchronized `eps_mu = 1e-6` inside `_eval_huber_unified_J_hier` so objective and proximal gradient evaluations match identically at `mu2 = 0`.

## 2. Fairness, Symmetry & Hygiene Fixes (Final Unified Release)
- **Gauge-Fixed `MAVE-NN` / `MAVE-NN-Tobit` (`scripts/benchmark_v743_unified_fair.py`)**: Standardizes each CV fold's `oof_phi[va]` using that fold's own `phi_tr` mean/std, and test latent predictions using the full model's `phi_tr` mean/std.
- **Unsaturated 8-Point `RIBO_GRID` & True 2-Hidden-Layer `MLP-2Layer` (`scripts/benchmark_v743_unified_fair.py`)**: Expanded `RIBO_GRID` to `[0.15, 0.5, 1.5, 4.0, 12.0, 30.0, 75.0, 150.0]` (`0/3` boundary hits across all 6 original tasks) and upgraded `MLP` baselines to true 2-hidden-layer networks `(h1, h2)` with expanded `l2 <= 64.0`.
- **Fold-Local OOF Standardization (`scripts/run_avgfp_v75_hier.py`)**: Replaced full-OOF `(mu, sd)` inside the inner OOF tail-selection CV loop with strictly fold-local `(mu_f, sd_f)` computed on `oof[tr]`.
- **Portable Path Cleanup (`scripts/benchmark_v743_avgfp_active_set.py`)**: Removed legacy hardcoded `/tmp/epistasis_track1_v742_preprint_final/scripts` path fallback.
- **Single-Pack Consolidation**: Merged `run_avgfp_n5562_fair.py` and `log_avgfp_n5562_fair.txt` (strict symmetric 5-fold CV for all models on `avGFP` $n=5,562$) and removed the superseded `results_v743_unified_fair.txt`.

## 3. Verified Unified 14-Dataset Highlights
1. **Original 6 Tasks — Full-Baseline Unified Re-Run (`logs/log_v75_orig6_unified_fair.txt`)**:
   - **PhoQ-A**: `v7.5-Hier-Auto` **#1 overall on all 5 metrics** (`RMSE_clp = 0.4345±0.0069`, `Sp = 0.6547`, `AUROC = 0.8872`, `NDCG@100 = 0.6321`; 3/3 wins vs all 9 competitors).
   - **TrpB-B**: `v7.5-Hier-Auto` **#1 overall** (`RMSE_clp = 0.6034±0.0070`, `AUROC = 0.8961`; beats `v7.4.3-Auto` `0.6302`, `MAVE-NN-Tobit` `0.6099`, `MLP-2Layer-Tobit` `0.6182`, `KRR-RBF` `0.6281`).
   - **Ribozyme-HDV-B**: `v7.5-Hier-Auto` **#1 Spearman (`0.3740`) & AUROC (`0.7734`)**; `RMSE_clp = 1.2207` (beats `v7.2` `1.3196` and `KRR` `1.2330`; trails `MLP-2Layer-Tobit` `1.1758`).
   - **GB1-B / MPSA / Ligase**: Improved or matched `v7.4.3-Auto` with `0` grid saturation; uncensored `MPSA`/`Ligase` interpolation remains a documented boundary where `MLP-2Layer`/`KRR` lead.
2. **New 7 Combinatorial Tasks (`logs/log_v75_new7_final.txt`)**:
   - **5/7 `#1 RMSE_clp`**: `CR9114-H3` (`0.0751`), `CR6261-H9` (`0.3685`, `#1 RMSE_clp` only; `AUROC 0.9810`, `NDCG@100 0.9835`), `AncSR1-SRE` (`0.2973`), `ParD3-ParE2` (`0.0800`), `DHFR-folA-9nt` (`0.1300`).
   - **6/7 `#1` primary accuracy or ranking**: `AncSR1-ERE` (`#1 AUROC 0.6328`, `#1 NDCG@100 0.7733`; `RMSE_clp 0.3832` vs `MAVE-NN-Tobit` `0.3690`).
   - **1/7 documented boundary**: `eqFP611-Red` (`0.1149` vs `MLP` `0.0730`, bimodal non-monotone spectral switch).
3. **Full-Length `avGFP` ($L=233, q=20$) & `BLOSUM62-KRR` Reference (`logs/log_avgfp_v75.txt`, `logs/log_avgfp_n5562_fair.txt`, `logs/log_avgfp_blosum62.txt`)**:
   - $n_{\text{tr}}=1,500$: `Active-GE-2nd-Hier (v7.5)` **`0.6316±0.0505`** beats `BLOSUM62-KRR+AutoTail` (`0.7831`), `KRR-RBF-Hamming` (`0.8924`), and old `Active-GE-2nd` (`1.0633`) on all 5 metrics.
   - $n_{\text{tr}}=5,562$ (strict symmetric 5-fold CV): `Active-GE-2nd-Hier (v7.5)` **`0.4275±0.0052`** (`AUROC 0.9887`, `NDCG@100 0.9109`, ~5.6–15s/seed) beats `KRR-RBF-Hamming+AutoTail` (`0.5454`), `BLOSUM62-KRR+AutoTail` (`0.5868`), `MLP-2Layer-Tobit+AutoTail` (`0.6172`), `MLP-2Layer-MSE+AutoTail` (`0.6326`), and old `Active-GE-2nd` (`0.8538`).
4. **Long-Chain `mu2_ridge` Ablation (`logs/log_mu2_ridge.txt`)**:
   - With `MU2_RIDGE` wired into both Stage-1 and Stage-2 (`check_grad ~ 1e-6`), sweeping `mu2_ridge in {0, 1e-3, 1e-2, 1, 10}` smoothly shrinks `mu2` on `CR6261-H9` (`-0.05184 -> -0.03822`) and `eqFP611-Red` (`-0.03019 -> -0.02227`) while `CR9114-H3` stays at `0.0`; `mu2_ridge = 0` is already optimal (`0.0747`, `0.3774`, `0.1082`).
5. **Lean 4 Mechanical Verification (`lean4/EpistasisTrack1Verified.lean`)**:
   - 29 public theorems across 6 groups (including Section 6 `HierarchicalPrior`), Lean 4.14.0 verified with 0 errors, 0 `sorryAx`, 0 custom global axioms.
