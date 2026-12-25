# HierEpi-Tobit (`v7.5.0`): Hierarchical Mean-Centered Shrinkage and Left-Censored Tobit Calibration for High-Order Epistasis Extrapolation

[![ORCID](https://img.shields.io/badge/ORCID-0009--0008--2479--7348-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0008-2479-7348)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Data & Manuscript: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20Manuscript-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Lean 4.14.0](https://img.shields.io/badge/Lean-4.14.0%20(29%20theorems%2C%200%20sorry)-brightgreen)](code_and_lean4/lean4/EpistasisTrack1Verified.lean)

**Author**: Zhenji Xue (Independent Researcher) · **Correspondence**: `xzj666@nwafu.edu.cn`

- **Preprint PDF (7 pp., bioRxiv v3 format)**: [`manuscript/hierepi_tobit_biorxiv_v3_final.pdf`](manuscript/hierepi_tobit_biorxiv_v3_final.pdf)
- **Full 14-Dataset Archive, Splits & Predictions (Hugging Face)**: https://huggingface.co/datasets/Zhenji-Xue/hierepi-tobit-dms-14-benchmark
- **Full 63.30 MB Audit Bundle (GitHub Release Asset)**: [`v7.5.0` Release](https://github.com/xuehe0221-stack/sparse-epi-cens/releases/tag/v7.5.0) (`hierepi_tobit_v3_final_audit_bundle.zip`)
- **Zenodo Permanent DOI (v7.5.0)**: [10.5281/zenodo.25627349](https://doi.org/10.5281/zenodo.25627349) *(earlier binary Boolean-lattice release `v6.2.0` remains archived at tag [`v6.2.0`](https://github.com/xuehe0221-stack/sparse-epi-cens/releases/tag/v6.2.0) and DOI [10.5281/zenodo.25536927](https://doi.org/10.5281/zenodo.25536927))*
- **PyPI Package**: `sparse-epi-cens`
- **Companion Study (Part II, `v8.0`)**: *Backbone-Locked Graph-Laplacian Epistasis Extrapolation and Model-Agnostic Conformal Exploration on Long Proteins* (submitted concurrently to bioRxiv)
- **Licensing**: Source code & Lean 4 scripts under **`Apache-2.0`** (with [`NOTICE`](NOTICE)); manuscripts, figures, fixed splits & audit tables under **`CC BY 4.0`**.

---

## Core Takeaways

1. **Two-Wheel Architecture**: Couples hierarchical mean-centered order shrinkage $\phi(x)=\theta_0+\mu_1 k(x)+\mu_2\binom{k(x)}{2}+Xw$ under a hyperparameter-free convex half-space projection $\Pi_{\le 0}(\mu_2)=\min(\mu_2,0)$ with a smooth left-censored Huber–Tobit likelihood and fold-local OOF monotone tail calibration (`AutoTail`).
2. **14 Combinatorial DMS Benchmarks & Counterfactual Audits**: Halves clipped RMSE on full-length `avGFP` extrapolation ($k\le 2 \to k\ge 3$, $n=5,562$: `0.4275 ± 0.0052` vs. `0.8538 ± 0.0063` zero-centered and `0.5454 ± 0.0058` KRR-RBF-Hamming) in 5.6–15.4 s/seed on CPU, beats trivial `Floor-Only` by 45.6% on `DHFR-folA-9nt` (`0.1300` vs. `0.2388`), and proves via counterfactual ablations that `Drop-Floor` degrades RMSE up to `3.3×` while `Naive-Uncensored` inflates pairwise epistasis variance share up to `6.7×` on `CR9114-H3`.
3. **Mechanized Specification Guarantees**: 29 public theorems across six mathematical modules verified under `leanprover/lean4:v4.14.0` with zero `sorryAx` and zero custom global axioms (`code_and_lean4/lean4/EpistasisTrack1Verified.lean`).

---

## Repository Structure (Lightweight Git Checkout)

Large raw datasets (`data/`, 74.2 MB) and archived splits/predictions (`splits_and_predictions/`, 40.4 MB) are hosted on [Hugging Face](https://huggingface.co/datasets/Zhenji-Xue/hierepi-tobit-dms-14-benchmark) and bundled inside the `v7.5.0` Release Asset (`hierepi_tobit_v3_final_audit_bundle.zip`) to keep this Git repository lightweight (~2.1 MB).

- `manuscript/` — 7-page bioRxiv v3 PDF, LaTeX source, 4 vector PDF figures, `.bib`, and `generate_v3_figures.py`.
- `code_and_lean4/` — All 6 solvers (`v70`–`v75_hier_solver.py`), 20 benchmark scripts, 10 verbatim benchmark logs, `ENVIRONMENT.txt`, and `lean4/` (`EpistasisTrack1Verified.lean`, `lean-toolchain`, `lakefile.lean`).
- `audit_p0_p1_p2_verified/` — Verified P0/P1/P2 CSV/JSON result tables, 69-assay ProteinGym v1.3 floor prevalence audit, raw logs, and portable audit scripts.
- `SHA256SUMS_GITHUB.txt` — SHA-256 checksums for every file tracked in this GitHub repository.
- `SHA256SUMS_FINAL.txt` — Master SHA-256 manifest for all 222 files in the complete `hierepi_tobit_v3_final_audit_bundle.zip` archive.

---

## Quick Reproduction

```bash
# 1. Install compatible Python dependencies (exact Linux environment in code_and_lean4/ENVIRONMENT.txt)
pip install -r requirements.txt

# 2. Verify GitHub repository file integrity
sha256sum -c SHA256SUMS_GITHUB.txt

# 3. Regenerate all 4 vector PDF figures directly from verified audit tables (no raw data download required)
python3 manuscript/generate_v3_figures.py

# 4. Mechanically verify all 29 Lean 4.14.0 specification theorems (requires leanprover/lean4:v4.14.0)
lean code_and_lean4/lean4/EpistasisTrack1Verified.lean
```

To re-run the full 14-dataset benchmarks from scratch, download `data/` and `splits_and_predictions/` from the [Hugging Face Dataset](https://huggingface.co/datasets/Zhenji-Xue/hierepi-tobit-dms-14-benchmark) (or unzip `hierepi_tobit_v3_final_audit_bundle.zip`) and set `EPISTASIS_DATA_DIR`:

```bash
EPISTASIS_DATA_DIR=/path/to/data python3 code_and_lean4/scripts/benchmark_v743_unified_fair.py --tasks 1,2,3,4,5,6
EPISTASIS_DATA_DIR=/path/to/data python3 code_and_lean4/scripts/run_avgfp_n5562_fair.py
```
