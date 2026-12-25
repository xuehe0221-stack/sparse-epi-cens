# Epistasis Track 1 (`v7.4.4-Final-Merged`) — Changelog

Built cleanly on top of `epistasis_track1_v743_preprint_and_lean4_pack` with three targeted upgrades:

1. **Lean 4.14.0 Mechanically Verified Proof (`lean4/EpistasisTrack1Verified.lean`)**:
   - Merged the zero-Mathlib, zero-`sorry`, zero-custom-global-axiom formalization (**23 public theorems**) mechanically compiled with `Lean 4.14.0` (0 errors, 0 warnings) and audited via `#print axioms`.
   - Preserved `lean4/EpistasisTrack1Theorems.lean` and `lean4/lakefile.lean` alongside for provenance; updated `lean4/README_LEAN4.md` with honest Mathlib scope boundaries.
2. **Fixed `MLP-2Layer` Architecture & Sum-Loss Regularization Scale in `scripts/benchmark_v743_unified_fair.py`**:
   - Upgraded `_mlp_fit_single` / `_mlp_predict` from 1 hidden layer (`W1 -> GELU -> w2`) to a **true 2-hidden-layer MLP** (`W1 -> GELU -> W2 -> GELU -> w3`), matching `scripts/expanded_models.py`.
   - Expanded `MLP_GRID` to 8 points with `l2` up to `64.0` under sum-loss to eliminate the `idx6 (3/3)` upper-bound saturation observed across 5/6 tasks in v7.4.3.
   - Verified `MLP-2Layer-Tobit` analytic gradient via `scipy.optimize.check_grad` (`err = 6.746e-07`).
3. **Fixed `MAVE-NN` Sum-Loss `reg_nn` Scaling & Positive Weight Parameterization in `scripts/benchmark_v743_unified_fair.py`**:
   - Scaled `reg_nn_eff = reg_nn * n` to match sum-loss units (preventing 1,000x gauge-bypass) and replaced `exp(clip(..., -8, 8))` with `softplus` (matching `scripts/benchmark_v72_full_fair.py`).
   - Verified `MAVE-NN-Tobit` analytic gradient via `scipy.optimize.check_grad` (`err = 9.774e-07`).

## Next Step for Full Re-Run
Re-run `python3 scripts/benchmark_v743_unified_fair.py` with your full `data/` directory to refresh `logs/results_v743_unified_fair.txt` (updating `MLP-2Layer(-Tobit)` and `MAVE-NN(-Tobit)` numbers in `PREPRINT_MASTER_BRIEF_V743.md`), and run `lean lean4/EpistasisTrack1Verified.lean` (exit code 0 in ~1s without Mathlib).
