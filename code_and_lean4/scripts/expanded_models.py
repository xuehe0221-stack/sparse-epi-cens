"""
Expanded external ML and biophysical baseline models for combinatorial fitness landscapes.
Reusable for arbitrary sequence length L and alphabet size q.

Models included:
  1. KRR-RBF-Hamming (Exact Connectedness / Higher-order Epistasis Kernel Ridge,
     Zhou & McCandlish 2020 style: K(x, x') = exp(-gamma * d_H(x, x')))
  2. LightGBM (Gradient Boosted Decision Trees on one-hot + physicochemical AA features + HD)
  3. Tuned 2-Layer MLP (Neural Network with ReLU/Tanh + L2 weight decay, L-BFGS)
  4. GE-LowRank (Rank-r factorized bilinear pairwise interactions U_p V_p^T + Softplus)
  5. Pairwise ElasticNet (sklearn ElasticNet on sparse additive + pairwise mutant indicators)

All hyperparameter tuning uses strictly training-fold 5-fold CV with zero test leakage.
Every model returns out-of-fold training predictions (oof_tr) so downstream SmoothMono
calibration does not suffer from in-sample overfitting on flexible nonparametric models.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Standard 20-AA alphabet matching benchmark_v70_real_gb1_and_qary.py
DEFAULT_AA_LIST = [
    "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
    "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
]

# 7 physicochemical / biophysical AA properties:
# [Kyte-Doolittle hydrophobicity, molecular weight (Da), net charge at pH 7.4,
#  polarity (Grantham), aromaticity (0/1), volume (Zamyatnin A^3), helix propensity (Pace-Scholtz kcal/mol)]
AA_PROPERTIES: Dict[str, List[float]] = {
    "A": [1.8, 89.09, 0.0, 8.1, 0.0, 88.6, 0.00],
    "C": [2.5, 121.16, 0.0, 5.5, 0.0, 108.5, 0.68],
    "D": [-3.5, 133.10, -1.0, 13.0, 0.0, 111.1, 0.69],
    "E": [-3.5, 147.13, -1.0, 12.3, 0.0, 138.4, 0.40],
    "F": [2.8, 165.19, 0.0, 5.2, 1.0, 189.9, 0.54],
    "G": [-0.4, 75.07, 0.0, 9.0, 0.0, 60.1, 1.00],
    "H": [-3.2, 155.16, 0.1, 10.4, 1.0, 153.2, 0.61],
    "I": [4.5, 131.17, 0.0, 5.2, 0.0, 166.7, 0.41],
    "K": [-3.9, 146.19, 1.0, 11.3, 0.0, 168.6, 0.26],
    "L": [3.8, 131.17, 0.0, 4.9, 0.0, 166.7, 0.21],
    "M": [1.9, 149.21, 0.0, 5.7, 0.0, 162.9, 0.24],
    "N": [-3.5, 132.12, 0.0, 11.6, 0.0, 114.1, 0.65],
    "P": [-1.6, 115.13, 0.0, 8.0, 0.0, 112.7, 3.16],
    "Q": [-3.5, 146.15, 0.0, 10.5, 0.0, 143.8, 0.39],
    "R": [-4.5, 174.20, 1.0, 10.5, 0.0, 173.4, 0.21],
    "S": [-0.8, 105.09, 0.0, 9.2, 0.0, 89.0, 0.50],
    "T": [-0.7, 119.12, 0.0, 8.6, 0.0, 116.1, 0.66],
    "V": [4.2, 117.15, 0.0, 5.9, 0.0, 140.0, 0.61],
    "W": [-0.9, 204.23, 0.0, 5.4, 1.0, 227.8, 0.49],
    "Y": [-1.3, 181.19, 0.0, 6.2, 1.0, 193.6, 0.53],
}


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


# =====================================================================
# Feature builders (arbitrary L, q)
# =====================================================================
def build_onehot_features(X_int: np.ndarray, L: int, q: int, drop_wt: bool = True) -> np.ndarray:
    """Dense one-hot encoding of integer sequences X_int of shape (N, L) with alleles in 0..q-1."""
    X = np.asarray(X_int, dtype=np.int32)
    N = X.shape[0]
    if drop_wt:
        m = q - 1
        out = np.zeros((N, L * m), dtype=np.float32)
        rows = np.arange(N)
        for i in range(L):
            nz = X[:, i] > 0
            if np.any(nz):
                out[rows[nz], i * m + (X[nz, i] - 1)] = 1.0
        return out
    out = np.zeros((N, L * q), dtype=np.float32)
    rows = np.arange(N)
    for i in range(L):
        out[rows, i * q + X[:, i]] = 1.0
    return out


def build_rich_tree_features(
    X_int: np.ndarray,
    L: int,
    q: int,
    wt_seq: Optional[str] = None,
    aa_list: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Build rich sequence features for GBDT:
      - One-hot mutant indicators (L * (q - 1))
      - Mutation count k (Hamming distance to WT allele 0)
      - If q == 20 and wt_seq/aa_list provided (or default 20-AA):
          * 7 standardized physicochemical properties per site (L * 7)
          * 7 delta-from-WT properties per site (L * 7)
          * Mean/sum/std summary across sites for key properties (7 * 2 = 14)
    """
    X = np.asarray(X_int, dtype=np.int32)
    N = X.shape[0]
    oh = build_onehot_features(X, L, q, drop_wt=True)
    hd_feat = np.sum(X > 0, axis=1, keepdims=True).astype(np.float32)

    use_phys = (q == 20) and (wt_seq is not None and len(wt_seq) == L)
    if not use_phys:
        return np.hstack([oh, hd_feat])

    aas = aa_list if aa_list is not None else DEFAULT_AA_LIST
    prop_mat = np.array([AA_PROPERTIES[a] for a in aas], dtype=np.float32)  # (20, 7)
    # Standardize each property column across the 20 AAs
    mu = prop_mat.mean(axis=0, keepdims=True)
    sd = np.maximum(prop_mat.std(axis=0, keepdims=True), 1e-6)
    prop_z = (prop_mat - mu) / sd

    n_props = prop_z.shape[1]
    site_props = np.empty((N, L * n_props), dtype=np.float32)
    site_deltas = np.empty((N, L * n_props), dtype=np.float32)

    # For each position, map allele index 0 -> wt_seq[pos], 1..19 -> others in `aas`
    for pos in range(L):
        others = [a for a in aas if a != wt_seq[pos]]
        idx_map = np.array([aas.index(wt_seq[pos])] + [aas.index(a) for a in others], dtype=np.int32)
        lut = prop_z[idx_map]  # (20, 7)
        p_pos = lut[X[:, pos]]  # (N, 7)
        site_props[:, pos * n_props:(pos + 1) * n_props] = p_pos
        site_deltas[:, pos * n_props:(pos + 1) * n_props] = p_pos - lut[0:1]

    sp_3d = site_props.reshape(N, L, n_props)
    sum_props = sp_3d.sum(axis=1)  # (N, 7)
    std_props = sp_3d.std(axis=1)  # (N, 7)

    return np.hstack([oh, hd_feat, site_props, site_deltas, sum_props, std_props])


def compute_hamming_matrix(X_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distance matrix of shape (len(X_a), len(X_b)) using int8/float32 BLAS."""
    A = np.asarray(X_a, dtype=np.int32)
    B = np.asarray(X_b, dtype=np.int32)
    # Use vectorized broadcasting on chunks to stay memory-safe
    L = A.shape[1]
    # Exact Hamming via one-hot dot product: matches = sum_i I(A_i == B_i)
    q = int(max(A.max(initial=0), B.max(initial=0))) + 1
    oa = build_onehot_features(A, L, q, drop_wt=False)
    ob = build_onehot_features(B, L, q, drop_wt=False)
    matches = oa @ ob.T
    return np.maximum(float(L) - matches, 0.0).astype(np.float64)


# =====================================================================
# Model 1: Exact Global-Epistasis Kernel Ridge (RBF-Hamming Kernel)
# =====================================================================
def fit_predict_krr_hamming_cv(
    X_tr_int: np.ndarray,
    y_tr_norm: np.ndarray,
    y_min_norm: float,
    seed: int = 0,
    k_folds: int = 5,
    gammas: Optional[List[float]] = None,
    alphas: Optional[List[float]] = None,
) -> Dict:
    """
    Exact RBF-Hamming Kernel Ridge Regression: K(x, x') = exp(-gamma * d_H(x, x')).
    Captures ALL higher-order epistasis orders (k=1..L) automatically.
    Exact Cholesky solve inside 5-fold CV.
    """
    if gammas is None:
        gammas = [0.08, 0.25, 0.6, 1.4]
    if alphas is None:
        alphas = [3e-3, 3e-2, 2e-1, 1.5]

    n = len(y_tr_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)
    D_tr = compute_hamming_matrix(X_tr_int, X_tr_int)
    L = X_tr_int.shape[1]
    q = int(X_tr_int.max()) + 1

    cache_K = {}
    cache_eval = {}

    def eval_cfg(gamma: float, alpha: float) -> Tuple[float, Optional[np.ndarray]]:
        key = (round(gamma, 5), round(alpha, 6))
        if key in cache_eval:
            return cache_eval[key]
        gk = round(gamma, 5)
        if gk not in cache_K:
            cache_K[gk] = np.exp(-gamma * D_tr)
        K_full = cache_K[gk]
        oof = np.empty(n, dtype=np.float64)
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            y_mu = float(np.mean(y_tr_norm[tr]))
            K_tt = K_full[np.ix_(tr, tr)].copy()
            K_tt[np.diag_indices_from(K_tt)] += alpha
            try:
                c, low = cho_factor(K_tt, lower=True, check_finite=False)
                dual = cho_solve((c, low), y_tr_norm[tr] - y_mu, check_finite=False)
                oof[va] = y_mu + K_full[np.ix_(va, tr)] @ dual
            except np.linalg.LinAlgError:
                cache_eval[key] = (np.inf, None)
                return np.inf, None
        mse = float(np.mean((np.maximum(oof, y_min_norm) - y_tr_norm) ** 2))
        cache_eval[key] = (mse, oof)
        return mse, oof

    # Stage 1: coarse grid
    best_mse = np.inf
    best_cfg = (gammas[0], alphas[0])
    best_oof = None
    for gamma in gammas:
        for alpha in alphas:
            mse, oof = eval_cfg(gamma, alpha)
            if mse < best_mse:
                best_mse = mse
                best_cfg = (gamma, alpha)
                best_oof = oof.copy()

    # Stage 2: local zoom around best (gamma, alpha)
    g0, a0 = best_cfg
    fine_g = [max(0.02, g0 * f) for f in (0.6, 1.0, 1.6)]
    fine_a = [max(1e-4, a0 * f) for f in (0.4, 1.0, 2.5)]
    for gamma in fine_g:
        for alpha in fine_a:
            mse, oof = eval_cfg(gamma, alpha)
            if mse < best_mse:
                best_mse = mse
                best_cfg = (gamma, alpha)
                best_oof = oof.copy()

    gamma_b, alpha_b = best_cfg
    y_mu_all = float(np.mean(y_tr_norm))
    K_all = np.exp(-gamma_b * D_tr)
    K_all[np.diag_indices_from(K_all)] += alpha_b
    c, low = cho_factor(K_all, lower=True, check_finite=False)
    dual_all = cho_solve((c, low), y_tr_norm - y_mu_all, check_finite=False)
    oa_tr = build_onehot_features(X_tr_int, L, q, drop_wt=False)

    return {
        "model": "krr_hamming",
        "gamma": round(gamma_b, 4),
        "alpha": round(alpha_b, 5),
        "y_mu": y_mu_all,
        "dual": dual_all,
        "oa_tr": oa_tr,
        "L": L,
        "q": q,
        "oof_tr": best_oof,
        "best_cfg": {"gamma": round(gamma_b, 4), "alpha": round(alpha_b, 5)},
        "cv_mse": best_mse,
    }


def predict_krr_hamming(model: Dict, X_new_int: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Batched exact prediction for RBF-Hamming KRR using integer lookup table for exp(-gamma * dH)."""
    N = len(X_new_int)
    L, q = model["L"], model["q"]
    gamma = model["gamma"]
    y_mu = model["y_mu"]
    dual = model["dual"]
    oa_tr_T = model["oa_tr"].T  # (L*q, n_tr)
    # Hamming distance is an exact integer in 0..L; LUT avoids 10^8 transcendental exp() calls
    lut = np.exp(-gamma * np.arange(L + 1, dtype=np.float64))
    preds = np.empty(N, dtype=np.float64)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        ob = build_onehot_features(X_new_int[s:e], L, q, drop_wt=False)
        dH_int = np.clip(np.rint(float(L) - (ob @ oa_tr_T)).astype(np.int32), 0, L)
        preds[s:e] = y_mu + lut[dH_int] @ dual
    return preds


# =====================================================================
# Model 2: LightGBM on Rich Sequence Features
# =====================================================================
def fit_lgbm_cv(
    X_tr_feat: np.ndarray,
    y_tr_norm: np.ndarray,
    y_min_norm: float,
    seed: int = 0,
    k_folds: int = 5,
    n_jobs: int = 2,
) -> Dict:
    """
    Strictly training-fold 5-fold CV LightGBM regressor with early stopping.
    Tunes learning_rate, num_leaves, reg_lambda, subsample/colsample_bytree, min_child_samples.
    """
    n = len(y_tr_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)

    # Focused 10-config grid spanning learning_rate, num_leaves, L2 reg, colsample, min_child_samples
    grid = [
        {"learning_rate": lr, "num_leaves": nl, "reg_lambda": rl, "colsample_bytree": cs, "min_child_samples": mc}
        for lr, nl, rl, cs, mc in [
            (0.05, 7, 1.0, 0.8, 10),
            (0.05, 15, 0.5, 0.8, 10),
            (0.05, 15, 2.0, 0.7, 10),
            (0.05, 15, 10.0, 0.7, 20),
            (0.05, 31, 2.0, 0.7, 12),
            (0.05, 31, 10.0, 0.6, 20),
            (0.08, 15, 1.0, 0.8, 10),
            (0.08, 15, 5.0, 0.7, 15),
            (0.08, 31, 5.0, 0.6, 15),
            (0.04, 23, 3.0, 0.65, 12),
        ]
    ]

    best_mse = np.inf
    best_cfg = grid[0]
    best_oof = None
    best_iters = 150

    for ci, cfg in enumerate(grid):
        oof = np.empty(n, dtype=np.float64)
        iters = []
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            reg = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=500,
                max_bin=63,
                learning_rate=cfg["learning_rate"],
                num_leaves=cfg["num_leaves"],
                reg_lambda=cfg["reg_lambda"],
                reg_alpha=0.05,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=cfg["colsample_bytree"],
                min_child_samples=cfg["min_child_samples"],
                random_state=seed + 17 * ci + fi,
                n_jobs=1,
                force_col_wise=True,
                verbosity=-1,
            )
            reg.fit(
                X_tr_feat[tr], y_tr_norm[tr],
                eval_set=[(X_tr_feat[va], y_tr_norm[va])],
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
            oof[va] = reg.predict(X_tr_feat[va])
            iters.append(reg.best_iteration_ if reg.best_iteration_ else 150)
        mse = float(np.mean((np.maximum(oof, y_min_norm) - y_tr_norm) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_cfg = cfg
            best_oof = oof.copy()
            best_iters = max(20, int(round(np.mean(iters) * 1.1)))

    final_reg = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=best_iters,
        max_bin=63,
        learning_rate=best_cfg["learning_rate"],
        num_leaves=best_cfg["num_leaves"],
        reg_lambda=best_cfg["reg_lambda"],
        reg_alpha=0.05,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=best_cfg["colsample_bytree"],
        min_child_samples=best_cfg["min_child_samples"],
        random_state=seed + 999,
        n_jobs=1,
        force_col_wise=True,
        verbosity=-1,
    )
    final_reg.fit(X_tr_feat, y_tr_norm)

    return {
        "model": "lgbm",
        "estimator": final_reg,
        "oof_tr": best_oof,
        "best_cfg": {**best_cfg, "n_estimators": best_iters},
        "cv_mse": best_mse,
    }


def predict_lgbm(model: Dict, X_new_feat: np.ndarray) -> np.ndarray:
    return np.asarray(model["estimator"].predict(X_new_feat), dtype=np.float64)


# =====================================================================
# Model 3: Tuned 2-Layer Neural Network (Vectorized NumPy/SciPy L-BFGS-B MLP)
# =====================================================================
def _gelu_and_grad(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Smooth tanh approximation of GELU
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x * x * x)
    th = np.tanh(u)
    y = 0.5 * x * (1.0 + th)
    du = c * (1.0 + 3.0 * 0.044715 * x * x)
    dy = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * du
    return y, dy


def _act_and_grad(x: np.ndarray, activation: str) -> Tuple[np.ndarray, np.ndarray]:
    if activation == "tanh":
        th = np.tanh(x)
        return th, 1.0 - th * th
    return _gelu_and_grad(x)


def _act_only(x: np.ndarray, activation: str) -> np.ndarray:
    if activation == "tanh":
        return np.tanh(x)
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def _fit_mlp_single(
    X: np.ndarray,
    y: np.ndarray,
    h: int,
    activation: str,
    weight_decay: float,
    n_restarts: int = 1,
    seed: int = 0,
    maxiter: int = 150,
) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    n, d = X64.shape
    s1 = d * h
    s2 = h
    s3 = h * h
    s4 = h
    s5 = h

    def unpack(p):
        i = 0
        W1 = p[i:i + s1].reshape(d, h); i += s1
        b1 = p[i:i + s2]; i += s2
        W2 = p[i:i + s3].reshape(h, h); i += s3
        b2 = p[i:i + s4]; i += s4
        W3 = p[i:i + s5]; i += s5
        b3 = p[i]
        return W1, b1, W2, b2, W3, b3

    def obj_and_grad(p):
        W1, b1, W2, b2, W3, b3 = unpack(p)
        Z1 = X64 @ W1 + b1
        H1, dA1 = _act_and_grad(Z1, activation)
        Z2 = H1 @ W2 + b2
        H2, dA2 = _act_and_grad(Z2, activation)
        yhat = H2 @ W3 + b3
        r = yhat - y
        # MSE + L2 weight decay scaled by 1/n (matching sklearn convention)
        reg_val = 0.5 * (weight_decay / n) * (np.sum(W1 * W1) + np.sum(W2 * W2) + np.sum(W3 * W3))
        loss = 0.5 * float(np.mean(r * r)) + float(reg_val)

        dr = r / n
        g_b3 = float(np.sum(dr))
        g_W3 = H2.T @ dr + (weight_decay / n) * W3
        dZ2 = np.outer(dr, W3) * dA2
        g_b2 = np.sum(dZ2, axis=0)
        g_W2 = H1.T @ dZ2 + (weight_decay / n) * W2
        dZ1 = (dZ2 @ W2.T) * dA1
        g_b1 = np.sum(dZ1, axis=0)
        g_W1 = X64.T @ dZ1 + (weight_decay / n) * W1
        return loss, np.concatenate([g_W1.ravel(), g_b1, g_W2.ravel(), g_b2, g_W3, [g_b3]])

    rng = np.random.default_rng(seed)
    dim = s1 + s2 + s3 + s4 + s5 + 1
    best_f, best_p = np.inf, None
    for ri in range(n_restarts):
        p0 = np.zeros(dim, dtype=np.float64)
        p0[:s1] = rng.normal(0.0, np.sqrt(1.0 / d), size=s1)
        p0[s1 + s2:s1 + s2 + s3] = rng.normal(0.0, np.sqrt(1.0 / h), size=s3)
        p0[s1 + s2 + s3 + s4:dim - 1] = rng.normal(0.0, np.sqrt(1.0 / h), size=s5)
        p0[dim - 1] = float(np.mean(y))
        res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-8})
        if res.fun < best_f:
            best_f, best_p = res.fun, res.x.copy()
    return best_p


def _predict_mlp_params(p: np.ndarray, X: np.ndarray, h: int, activation: str) -> np.ndarray:
    d = X.shape[1]
    i = 0
    W1 = p[i:i + d * h].reshape(d, h); i += d * h
    b1 = p[i:i + h]; i += h
    W2 = p[i:i + h * h].reshape(h, h); i += h * h
    b2 = p[i:i + h]; i += h
    W3 = p[i:i + h]; i += h
    b3 = p[i]
    H1 = _act_only(X @ W1 + b1, activation)
    H2 = _act_only(H1 @ W2 + b2, activation)
    return H2 @ W3 + b3


def fit_mlp_cv(
    X_tr_oh: np.ndarray,
    y_tr_norm: np.ndarray,
    y_min_norm: float,
    seed: int = 0,
    k_folds: int = 5,
    n_restarts_final: int = 3,
) -> Dict:
    """
    Fast vectorized 2-layer MLP (GELU/Tanh + L2 weight decay, exact analytic gradients, L-BFGS-B).
    CV-tuned over hidden width, activation (gelu/tanh), and L2 weight decay (alpha).
    """
    n = len(y_tr_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)

    grid = [
        {"hidden": (h, h), "activation": act, "alpha": alpha}
        for act, h, alpha in [
            ("tanh", 32, 0.5),
            ("tanh", 32, 2.0),
            ("tanh", 32, 8.0),
            ("tanh", 16, 2.0),
            ("gelu", 32, 2.0),
            ("gelu", 32, 8.0),
        ]
    ]

    best_mse = np.inf
    best_cfg = grid[0]
    best_oof = None

    for ci, cfg in enumerate(grid):
        oof = np.empty(n, dtype=np.float64)
        h = cfg["hidden"][0]
        act = cfg["activation"]
        alpha = cfg["alpha"]
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            p = _fit_mlp_single(
                X_tr_oh[tr], y_tr_norm[tr], h=h, activation=act, weight_decay=alpha,
                n_restarts=1, seed=seed + 31 * ci + fi, maxiter=80,
            )
            oof[va] = _predict_mlp_params(p, X_tr_oh[va], h, act)
        mse = float(np.mean((np.maximum(oof, y_min_norm) - y_tr_norm) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_cfg = cfg
            best_oof = oof.copy()

    h_b = best_cfg["hidden"][0]
    act_b = best_cfg["activation"]
    alpha_b = best_cfg["alpha"]
    p_final = _fit_mlp_single(
        X_tr_oh, y_tr_norm, h=h_b, activation=act_b, weight_decay=alpha_b,
        n_restarts=min(n_restarts_final, 2), seed=seed + 999, maxiter=200,
    )

    return {
        "model": "mlp_2layer",
        "params": p_final,
        "hidden": h_b,
        "activation": act_b,
        "oof_tr": best_oof,
        "best_cfg": best_cfg,
        "cv_mse": best_mse,
    }


def predict_mlp(model: Dict, X_new_oh: np.ndarray) -> np.ndarray:
    return _predict_mlp_params(model["params"], X_new_oh, model["hidden"], model["activation"])


# =====================================================================
# Model 4: Low-Rank Bilinear Global Epistasis (GE-LowRank + Softplus)
# =====================================================================
def _fit_ge_lowrank_single(
    X_int: np.ndarray,
    y: np.ndarray,
    L: int,
    q: int,
    y_min_norm: float,
    rank: int,
    lam1: float,
    lam_uv: float,
    n_restarts: int = 2,
    seed: int = 0,
    maxiter: int = 200,
) -> np.ndarray:
    """
    Latent phenotype:
        phi(x) = b + sum_i w1[i, x_i] + sum_{p=(i,j)} <U_p[x_i], V_p[x_j]>
    Global epistasis readout:
        yhat(x) = y_min_norm + softplus(a0 + a1 * phi(x))  (or a0 + softplus(phi))
    Here we use yhat = c + softplus(phi) with Huber(delta=1.5) loss matching v7.2.
    Wild-type allele 0 has zero contribution for both w1 and U_p/V_p.
    """
    n = len(y)
    m = q - 1
    pairs = list(itertools.combinations(range(L), 2))
    n_pairs = len(pairs)
    huber_delta = 1.5

    # Precompute integer masks/indices for fast vectorized forward/backward
    # For each site i, mutant indices > 0
    nz_sites = [np.where(X_int[:, i] > 0)[0] for i in range(L)]
    al_sites = [X_int[nz_sites[i], i] - 1 for i in range(L)]

    nz_pairs = [np.where((X_int[:, i] > 0) & (X_int[:, j] > 0))[0] for (i, j) in pairs]
    ai_pairs = [X_int[nz_pairs[p], pairs[p][0]] - 1 for p in range(n_pairs)]
    aj_pairs = [X_int[nz_pairs[p], pairs[p][1]] - 1 for p in range(n_pairs)]

    # Parameter layout: [b, s_scale, w1(L*m), U(n_pairs*m*rank), V(n_pairs*m*rank)]
    n_w1 = L * m
    n_uv = n_pairs * m * rank
    dim = 2 + n_w1 + 2 * n_uv

    def obj_and_grad(p):
        b = p[0]
        s_raw = p[1]
        s_pos = _softplus(s_raw)
        sig_s = _sigmoid(s_raw)
        w1 = p[2:2 + n_w1].reshape(L, m)
        U = p[2 + n_w1:2 + n_w1 + n_uv].reshape(n_pairs, m, rank)
        V = p[2 + n_w1 + n_uv:].reshape(n_pairs, m, rank)

        phi = np.full(n, b, dtype=np.float64)
        for i in range(L):
            idx = nz_sites[i]
            if len(idx):
                phi[idx] += w1[i, al_sites[i]]

        for p_idx in range(n_pairs):
            idx = nz_pairs[p_idx]
            if len(idx):
                u_sel = U[p_idx, ai_pairs[p_idx]]  # (k, r)
                v_sel = V[p_idx, aj_pairs[p_idx]]  # (k, r)
                phi[idx] += np.sum(u_sel * v_sel, axis=1)

        z = s_pos * phi
        sp_z = _softplus(z)
        sig_z = _sigmoid(z)
        yhat = y_min_norm + sp_z
        r = yhat - y
        ar = np.abs(r)
        hl = np.where(ar <= huber_delta, 0.5 * r * r, huber_delta * (ar - 0.5 * huber_delta))
        dh = np.where(ar <= huber_delta, r, huber_delta * np.sign(r)) / n
        dz = dh * sig_z
        dphi = dz * s_pos

        loss = (
            float(np.mean(hl))
            + 0.5 * lam1 * float(np.sum(w1 * w1))
            + 0.5 * lam_uv * float(np.sum(U * U) + np.sum(V * V))
            + 0.5 * 1e-2 * (s_raw * s_raw)
        )

        g_b = float(np.sum(dphi))
        g_s = float(np.sum(dz * phi)) * sig_s + 1e-2 * s_raw

        g_w1 = lam1 * w1
        for i in range(L):
            idx = nz_sites[i]
            if len(idx):
                np.add.at(g_w1[i], al_sites[i], dphi[idx])

        g_U = lam_uv * U
        g_V = lam_uv * V
        for p_idx in range(n_pairs):
            idx = nz_pairs[p_idx]
            if len(idx):
                dp = dphi[idx, None]
                ai = ai_pairs[p_idx]
                aj = aj_pairs[p_idx]
                np.add.at(g_U[p_idx], ai, dp * V[p_idx, aj])
                np.add.at(g_V[p_idx], aj, dp * U[p_idx, ai])

        return loss, np.concatenate([[g_b, g_s], g_w1.ravel(), g_U.ravel(), g_V.ravel()])

    rng = np.random.default_rng(seed)
    best_f, best_p = np.inf, None
    for ri in range(n_restarts):
        p0 = np.zeros(dim, dtype=np.float64)
        p0[0] = float(np.log(max(np.exp(np.median(y) - y_min_norm) - 1.0, 0.2)))
        p0[1] = 0.5
        p0[2 + n_w1:] = rng.normal(0.0, 0.08, size=2 * n_uv)
        res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-8})
        if res.fun < best_f:
            best_f, best_p = res.fun, res.x.copy()
    return best_p


def _predict_ge_lowrank_params(
    p: np.ndarray, X_int: np.ndarray, L: int, q: int, y_min_norm: float, rank: int
) -> np.ndarray:
    m = q - 1
    pairs = list(itertools.combinations(range(L), 2))
    n_pairs = len(pairs)
    n_w1 = L * m
    n_uv = n_pairs * m * rank

    b = p[0]
    s_pos = _softplus(p[1])
    w1 = p[2:2 + n_w1].reshape(L, m)
    U = p[2 + n_w1:2 + n_w1 + n_uv].reshape(n_pairs, m, rank)
    V = p[2 + n_w1 + n_uv:].reshape(n_pairs, m, rank)

    phi = np.full(len(X_int), b, dtype=np.float64)
    for i in range(L):
        nz = np.where(X_int[:, i] > 0)[0]
        if len(nz):
            phi[nz] += w1[i, X_int[nz, i] - 1]
    for p_idx, (i, j) in enumerate(pairs):
        nz = np.where((X_int[:, i] > 0) & (X_int[:, j] > 0))[0]
        if len(nz):
            ai = X_int[nz, i] - 1
            aj = X_int[nz, j] - 1
            # Materialize pair matrix W_p = U_p @ V_p.T (19x19) for fast lookup on huge test sets
            Wp = U[p_idx] @ V[p_idx].T
            phi[nz] += Wp[ai, aj]
    return y_min_norm + _softplus(s_pos * phi)


def fit_ge_lowrank_cv(
    X_tr_int: np.ndarray,
    y_tr_norm: np.ndarray,
    L: int,
    q: int,
    y_min_norm: float,
    seed: int = 0,
    k_folds: int = 5,
    ranks: Optional[List[int]] = None,
    lam_uvs: Optional[List[float]] = None,
) -> Dict:
    """CV-tuned rank-r bilinear Global Epistasis (GE-LowRank + Softplus)."""
    if ranks is None:
        ranks = [1, 2, 4]
    sn = max(float(len(y_tr_norm)), 20.0)
    if lam_uvs is None:
        lam_uvs = [1.0 / sn, 4.0 / sn, 16.0 / sn]

    n = len(y_tr_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)

    best_mse = np.inf
    best_cfg = (ranks[0], lam_uvs[1])
    best_oof = None

    for ci, (rk, luv) in enumerate(itertools.product(ranks, lam_uvs)):
        l1 = max(luv * 0.25, 0.2 / sn)
        oof = np.empty(n, dtype=np.float64)
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            f_mult = sn / max(float(len(tr)), 20.0)
            p = _fit_ge_lowrank_single(
                X_tr_int[tr], y_tr_norm[tr], L, q, y_min_norm,
                rank=rk, lam1=l1 * f_mult, lam_uv=luv * f_mult,
                n_restarts=1, seed=seed + 53 * ci + fi, maxiter=120,
            )
            oof[va] = _predict_ge_lowrank_params(p, X_tr_int[va], L, q, y_min_norm, rk)
        mse = float(np.mean((np.maximum(oof, y_min_norm) - y_tr_norm) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_cfg = (rk, luv)
            best_oof = oof.copy()

    rk_b, luv_b = best_cfg
    l1_b = max(luv_b * 0.25, 0.2 / sn)
    p_final = _fit_ge_lowrank_single(
        X_tr_int, y_tr_norm, L, q, y_min_norm,
        rank=rk_b, lam1=l1_b, lam_uv=luv_b,
        n_restarts=3, seed=seed + 999, maxiter=250,
    )

    return {
        "model": "ge_lowrank",
        "params": p_final,
        "L": L,
        "q": q,
        "y_min_norm": y_min_norm,
        "rank": rk_b,
        "oof_tr": best_oof,
        "best_cfg": {"rank": rk_b, "lam_uv": round(luv_b, 5), "lam_uv_x_n": round(luv_b * sn, 2)},
        "cv_mse": best_mse,
    }


def predict_ge_lowrank(model: Dict, X_new_int: np.ndarray) -> np.ndarray:
    return _predict_ge_lowrank_params(
        model["params"], X_new_int, model["L"], model["q"], model["y_min_norm"], model["rank"]
    )


# =====================================================================
# Model 5: sklearn Pairwise ElasticNet (Additive + Pairwise CSR)
# =====================================================================
def fit_pairwise_elasticnet_cv(
    X_tr_csr: csr_matrix,
    y_tr_norm: np.ndarray,
    y_min_norm: float,
    seed: int = 0,
    k_folds: int = 5,
    alphas: Optional[List[float]] = None,
    l1_ratios: Optional[List[float]] = None,
) -> Dict:
    """Strictly training-fold 5-fold CV sklearn ElasticNet on pairwise sparse design."""
    if alphas is None:
        alphas = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    if l1_ratios is None:
        l1_ratios = [0.05, 0.2, 0.5, 0.8]

    n = len(y_tr_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)

    best_mse = np.inf
    best_cfg = (alphas[2], l1_ratios[1])
    best_oof = None

    for ci, (alpha, l1r) in enumerate(itertools.product(alphas, l1_ratios)):
        oof = np.empty(n, dtype=np.float64)
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            en = ElasticNet(alpha=alpha, l1_ratio=l1r, max_iter=2000, tol=1e-4, random_state=seed + 19 * ci + fi)
            en.fit(X_tr_csr[tr], y_tr_norm[tr])
            oof[va] = en.predict(X_tr_csr[va])
        mse = float(np.mean((np.maximum(oof, y_min_norm) - y_tr_norm) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_cfg = (alpha, l1r)
            best_oof = oof.copy()

    alpha_b, l1r_b = best_cfg
    final_en = ElasticNet(alpha=alpha_b, l1_ratio=l1r_b, max_iter=4000, tol=1e-5, random_state=seed + 999)
    final_en.fit(X_tr_csr, y_tr_norm)

    return {
        "model": "pairwise_enet",
        "estimator": final_en,
        "oof_tr": best_oof,
        "best_cfg": {"alpha": alpha_b, "l1_ratio": l1r_b},
        "cv_mse": best_mse,
    }


def predict_pairwise_elasticnet(model: Dict, X_new_csr: csr_matrix) -> np.ndarray:
    return np.asarray(model["estimator"].predict(X_new_csr), dtype=np.float64)
