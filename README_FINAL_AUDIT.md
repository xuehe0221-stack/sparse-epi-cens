# HierEpi-Tobit (v7.5-Hier-Auto) — FINAL Self-Contained Audit Bundle (v3)

This is the **cross-verified Final audit bundle** ready for independent end-to-end review by a local audit agent.
Dual-agent cross-verification confirmed bit-for-bit identical 3-seed avGFP predictions (`max_abs_diff = 0.00e+00`) and eliminated a `-1e9` `y_min` scaling bug in an earlier `CR9114-H3 Naive-Uncensored` ablation script.

## Contents
- `manuscript/` — `hierepi_tobit_biorxiv_v3_final.pdf`, `.tex`, 4 vector PDF figures, `generate_v3_figures.py`, verified `.bib`.
- `code_and_lean4/` — All 6 solvers, 20 benchmark scripts, 10 original raw logs, `requirements.txt`, `ENVIRONMENT.txt`, and `lean4/` (`EpistasisTrack1Verified.lean`, `leanprover/lean4:v4.14.0`, cleaned `lakefile.lean`).
- `audit_p0_p1_p2_verified/` — Bug-free P0/P1/P2-2 CSV/JSON/raw logs + 69-assay ProteinGym v1.3 floor prevalence audit.
- `splits_and_predictions/` — 45 fixed `splits/*.json` and 54 verified `predictions/*.npz` (zero NaN/Inf/constant arrays).
- `data/` — All 14 raw combinatorial DMS datasets (222 verified files (+ SHA256SUMS_FINAL.txt = 223 total files), 75 MB uncompressed).
- `SHA256SUMS_FINAL.txt` — SHA-256 checksums for every file in the bundle.
