# HierEpi-Tobit (`sparse-epi-cens` v7.5.0)

**Hierarchical Mean-Centered Shrinkage and Left-Censored Tobit Calibration for High-Order Epistasis Extrapolation**

- **Author**: Zhenji Xue (Independent Researcher)
- **ORCID**: [0009-0008-2479-7348](https://orcid.org/0009-0008-2479-7348)
- **Correspondence**: `xzj666@nwafu.edu.cn`
- **Source Code & Lean 4.14.0 Proofs**: [GitHub (`xuehe0221-stack/sparse-epi-cens`)](https://github.com/xuehe0221-stack/sparse-epi-cens)
- **14-Dataset DMS Archive & Predictions**: [Hugging Face Datasets](https://huggingface.co/datasets/Zhenji-Xue/hierepi-tobit-dms-14-benchmark)
- **Permanent Archive DOI**: [10.5281/zenodo.25627349](https://doi.org/10.5281/zenodo.25627349)
- **License**: Source code under **Apache-2.0** (with `NOTICE`); manuscripts, figures, fixed splits, and audit tables under **CC BY 4.0**.

---

## Overview

`sparse-epi-cens` v7.5.0 provides the **HierEpi-Tobit (`v7.5-Hier-Auto`)** framework for extrapolating high-order combinatorial mutant fitness (`k >= 3`) from low-order deep mutational scanning (DMS) measurements (`k <= 2`) under assay detection-floor censoring:

1. **Hierarchical Mean-Centered Order Shrinkage**: Reparameterizes the latent potential as `phi(x) = theta_0 + mu_1 * k(x) + mu_2 * C(k(x), 2) + X w` under a hyperparameter-free convex half-space projection `mu_2 <= 0`, anchoring unseen high-order mutations to the mutational background instead of shrinking toward zero.
2. **Smooth Left-Censored Huber-Tobit Likelihood & AutoTail**: Preserves the negative mutational signal of detection-floor variants without discarding them (`Drop-Floor`) or distorting pairwise epistasis maps (`Naive-Uncensored`), paired with fold-local out-of-fold monotone tail calibration (`AutoTail`).
3. **Backward Compatibility**: Retains the original `v6.2.0` Boolean-lattice solver (`SparseEpiCensSolver`, `SparseMultiLayerBooleanSolver`, `fit_sparse_epicens_cv`) alongside the new `q`-ary `v7.5` hierarchical solver (`QarySparseEpiCensSolver`, `fit_v75_hier_auto_cv`, `predict_v75`).

---

## Installation

```bash
pip install sparse-epi-cens
```

For full 14-dataset benchmark scripts and plotting dependencies:

```bash
pip install "sparse-epi-cens[benchmarks]"
```

---

## Quickstart (v7.5 Hierarchical q-ary Solver)

```python
import numpy as np
from sparse_epi_cens import (
    QarySparseEpiCensSolver,
    fit_v75_hier_auto_cv,
    predict_v75,
)

rng = np.random.default_rng(42)
L, q = 4, 4  # 4 sites, alphabet size 4 (0 = wild type)
X = rng.integers(0, q, size=(120, L), dtype=np.int32)
k1 = (X != 0).sum(axis=1).astype(float)
k2 = 0.5 * k1 * (k1 - 1.0)
y_floor = -1.5
y = np.maximum(0.5 - 0.6 * k1 - 0.15 * k2 + rng.normal(0.0, 0.1, len(X)), y_floor)
cens_mask = y <= y_floor + 1e-6

solver = QarySparseEpiCensSolver(L=L, q=q)
model = fit_v75_hier_auto_cv(
    solver, X, y, cens_mask, y_min_norm=y_floor, seed=42, k_folds=5, n_outer=2
)
y_pred = np.maximum(predict_v75(model, solver, X), y_floor)
print("Learned (mu1, mu2):", model["hier_mu"], "Tail mode:", model["tail_mode"])
```

---

## Companion Series

This release accompanies the two-part bioRxiv companion preprint series:
- **Part I (v7.5)**: *Hierarchical Mean-Centered Shrinkage and Left-Censored Tobit Calibration for High-Order Epistasis Extrapolation*
- **Part II (v8.0)**: *Backbone-Locked Graph-Laplacian Epistasis Extrapolation and Model-Agnostic Conformal Exploration on Long Proteins*
