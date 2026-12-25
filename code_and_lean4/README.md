# Epistasis Track 1 — Final Unified Release Pack (v7.5-Hier-Auto)

This repository is the single, consolidated, audit-verified release package for **Epistasis Track 1** (`v7.5-Hier-Auto`: Hierarchical Mean-Centered Shrinkage Prior + Convex Half-Space Projection $\mu_2 \le 0$ + Unified Huber-Tobit AutoTail).

It supersedes all earlier split releases (`v7.4.3`, `v7.5-hier`, and `supplement_v75_avgfp_n5562`) and resolves every audit item across **14 public combinatorial and full-length protein/RNA fitness datasets**.

## Directory Structure

- `solvers/`: Core solvers (`v70`–`v75_hier_solver.py`). `v75_hier_solver.py` enforces exact `eps_mu = 1e-6` consistency across objective and gradient evaluations (verified via `scipy.optimize.check_grad`).
- `scripts/`: Reproducible benchmark and verification scripts:
  - `benchmark_v743_unified_fair.py`: Unified 6-task full-baseline benchmark (`v7.5-Hier-Auto`, `v7.4.3-Auto`, `v7.2`, gauge-fixed `MAVE-NN`/`MAVE-NN-Tobit`, true 2-hidden-layer `MLP-2Layer`/`MLP-2Layer-Tobit`, `KRR-RBF`, `LightGBM-OH`) on unsaturated 8-point `RIBO_GRID`.
  - `run_new_5datasets_fair_benchmark.py` & `run_v75_ablation.py`: 7 new public combinatorial datasets (`CR9114-H3`, `CR6261-H9`, `AncSR1-ERE`, `AncSR1-SRE`, `ParD3-ParE2`, `eqFP611-Red`, `DHFR-folA-9nt`).
  - `run_avgfp_v75_hier.py`: Full-length `avGFP` ($L=233, q=20$, $n_{\text{tr}}=1,500 \to 37,853$ $k \ge 3$ variants) with strictly fold-local OOF standardization.
  - `run_avgfp_n5562_fair.py`: Full-length `avGFP` ($n_{\text{tr}}=5,562$, symmetric 5-fold CV for all models including `KRR-RBF-Hamming`, `MLP-2Layer-Tobit`, and `MLP-2Layer-MSE`).
  - `run_avgfp_blosum62_ref.py`: External evolutionary-matrix reference (`BLOSUM62-RBF-KRR`, symmetric 5-fold CV + OOF AutoTail) on `avGFP` at both $n_{\text{tr}}=1,500$ and $n_{\text{tr}}=5,562$.
  - `run_mu2_ridge_ablation.py`: Long-chain `mu2_ridge` ablation (`L=11..16`).
  - `verify_qary_theorem_a.py`: Numerical verification of $q$-ary Theorem A.
- `logs/`: Verbatim execution logs for every table in `PREPRINT_MASTER_BRIEF_V75.md`.
- `lean4/EpistasisTrack1Verified.lean`: Standalone Lean 4.14.0 formalization (29 public theorems, 0 `sorryAx`, 0 custom global axioms).
- `PREPRINT_MASTER_BRIEF_V75.md`: Complete 14-dataset experimental synthesis, external 2024–2026 literature anchors, and Limitations.
- `DATASET_PROVENANCE_14.md`: Full dataset provenance, filenames, splits, seeds, and citations.
- `SHA256SUMS.txt`: Cryptographic integrity manifest covering all files in the pack.

## Quick Verification

```bash
sha256sum -c SHA256SUMS.txt
EPISTASIS_DATA_DIR=/path/to/data python3 scripts/benchmark_v743_unified_fair.py --tasks 1,2,3,4,5,6
EPISTASIS_DATA_DIR=/path/to/data python3 scripts/run_avgfp_n5562_fair.py
EPISTASIS_DATA_DIR=/path/to/data python3 scripts/run_avgfp_blosum62_ref.py
```
