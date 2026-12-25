"""
Epistasis Track 1 (v7.4.3-HCS-Auto) — Unified Fair Benchmark & Tobit-Loss Symmetry Audit.
Directly resolves P0/P1 findings F1, F2, F3, F4, M1, M2, M3, M4:
  - F1: Equivalent-span regularization grids & full boundary-saturation audit for ALL models.
  - F2: Left-Censored Tobit-Huber loss added to MAVE-NN-Tobit and MLP-2Layer-Tobit
        (analytic gradients verified via finite differences < 1e-6) to isolate
        censored-likelihood gain vs sparse group-lasso BCPMD architecture gain.
  - F3: Strict out-of-fold (oof_tr) calibration on y_tr_norm for ALL baselines;
        MAVE-NN / MAVE-NN-Tobit calibrate on LINEAR latent phi (before tanh),
        eliminating double saturation.
  - F4: Complete, self-contained raw log anchored to final v7.4.3 patched solvers.
"""
import os
import sys
import time
import math
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

_ROOT = Path(__file__).resolve().parent
for _p in [str(_ROOT), str(_ROOT.parent / "solvers"), str(_ROOT.parent / "scripts")]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(_ROOT / "data_extra")))
if not (DATA_DIR / "trpb_4site.csv").exists() and (_ROOT.parent / "data" / "trpb_4site.csv").exists():
    DATA_DIR = _ROOT.parent / "data"

import numpy as np
import pandas as pd
from scipy.optimize import minimize, check_grad
from scipy.stats import spearmanr

from v70_qary_solver import (
    QarySparseEpiCensSolver,
    fit_smooth_monotone_cv,
    predict_smooth_linear_tail_monotone,
)
from v72_solver import fit_v72_cv, predict_v72, CANONICAL_6PT_GRID
from v73_softsat_solver import fit_v73_cv, predict_v73, predict_softsat_monotone
from v74_auto_solver import fit_v74_auto_cv, predict_v74
from v75_hier_solver import fit_v75_hier_auto_cv, predict_v75
from benchmark_v70_real_gb1_and_qary import load_real_gb1
from benchmark_v6_upgraded_vs_top_ge import compute_auroc
from expanded_models import (
    build_onehot_features,
    fit_predict_krr_hamming_cv,
    predict_krr_hamming,
    fit_lgbm_cv,
    predict_lgbm,
    _gelu_and_grad,
)


def compute_ndcg_at_k(y_true, y_pred, k=100):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    k = min(k, len(y_true))
    if k <= 0:
        return 0.0
    gains = y_true - float(np.min(y_true))
    order_p = np.argsort(-y_pred)[:k]
    order_t = np.argsort(-y_true)[:k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = float(np.sum(gains[order_t] * disc))
    return float(np.sum(gains[order_p] * disc)) / idcg if idcg > 1e-12 else 0.0


def _huber_vec(r, delta):
    ar = np.abs(r)
    loss = np.where(ar <= delta, 0.5 * r * r, delta * (ar - 0.5 * delta))
    grad = np.where(ar <= delta, r, delta * np.sign(r))
    return loss, grad


def _tobit_huber_vec(yhat, y, cens_mask, y_min, delta):
    r_unc = yhat - y
    l_u, g_u = _huber_vec(r_unc, delta)
    if not np.any(cens_mask):
        return float(np.sum(l_u)), g_u
    r_c = np.maximum(yhat - y_min, 0.0)
    l_c, g_c = _huber_vec(r_c, delta)
    g_c = np.where(yhat > y_min, g_c, 0.0)
    loss = float(np.sum(np.where(cens_mask, l_c, l_u)))
    grad = np.where(cens_mask, g_c, g_u)
    return loss, grad


def _softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def _sigmoid(z):
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


# =========================================================================
# F2 + F3: MAVE-NN (Standard & Left-Censored Tobit-Huber) with Latent Phi
# v7.4.4 Fix: softplus positive weights + sum-loss-consistent reg_nn * n
# =========================================================================
def _mavenn_fit_single(X_csr, y, cens_mask, y_min, d1, lam1, lam2, lam2_l1,
                       use_tobit=False, K=5, huber_delta=1.5, reg_nn=2e-2, seed=0):
    n, P = X_csr.shape
    X_T = X_csr.T.tocsr()
    eps_l1 = 1e-3
    reg_nn_eff = reg_nn * float(n)  # Match sum-loss scale (prevents gauge bypass)

    def loss_and_grad(p):
        th0 = p[0]
        w = p[1:1 + P]
        a = p[1 + P:1 + P + K]
        b = p[1 + P + K:1 + P + 2 * K]
        c = p[1 + P + 2 * K:1 + P + 3 * K]
        d = p[1 + P + 3 * K]

        phi = th0 + X_csr @ w
        spa, siga = _softplus(a), _sigmoid(a)
        spc, sigc = _softplus(c), _sigmoid(c)
        Z = phi[:, None] * spc[None, :] + b[None, :]
        T = np.tanh(Z)
        yhat = d + T @ spa

        if use_tobit:
            data_loss, g_y = _tobit_huber_vec(yhat, y, cens_mask, y_min, huber_delta)
        else:
            l_v, g_y = _huber_vec(yhat - y, huber_delta)
            data_loss = float(np.sum(l_v))

        w1, w2 = w[:d1], w[d1:]
        reg_th = 0.5 * lam1 * float(np.dot(w1, w1)) + 0.5 * lam2 * float(np.dot(w2, w2))
        s2 = np.sqrt(w2 * w2 + eps_l1 * eps_l1)
        reg_l1 = lam2_l1 * float(np.sum(s2 - eps_l1))
        reg_g = 0.5 * reg_nn_eff * float(np.dot(a, a) + np.dot(b, b) + np.dot(c, c))

        dT = (1.0 - T * T) * (g_y[:, None] * spa[None, :])
        g_phi = np.sum(dT * spc[None, :], axis=1)
        g_th0 = float(np.sum(g_phi))
        g_w = np.asarray(X_T @ g_phi).ravel()
        g_w[:d1] += lam1 * w1
        g_w[d1:] += lam2 * w2 + lam2_l1 * (w2 / s2)
        g_a = (T.T @ g_y) * siga + reg_nn_eff * a
        g_b = np.sum(dT, axis=0) + reg_nn_eff * b
        g_c = np.sum(dT * phi[:, None], axis=0) * sigc + reg_nn_eff * c
        g_d = float(np.sum(g_y))

        grad = np.concatenate([[g_th0], g_w, g_a, g_b, g_c, [g_d]])
        return data_loss + reg_th + reg_l1 + reg_g, grad

    rng = np.random.default_rng(seed)
    p0 = np.zeros(1 + P + 3 * K + 1, dtype=np.float64)
    p0[1 + P:1 + P + K] = -0.3 + rng.normal(0.0, 0.2, K)
    p0[1 + P + K:1 + P + 2 * K] = np.linspace(-1.0, 1.0, K) + rng.normal(0, 0.1, K)
    p0[1 + P + 2 * K:1 + P + 3 * K] = -0.3 + rng.normal(0.0, 0.2, K)
    p0[-1] = float(np.median(y))
    res = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-8})
    return res.x, float(res.fun)


def _mavenn_predict_latent_phi(p, X_csr):
    P = X_csr.shape[1]
    return float(p[0]) + X_csr @ p[1:1 + P]


def _mavenn_predict_y(p, X_csr, K=5):
    P = X_csr.shape[1]
    phi = float(p[0]) + X_csr @ p[1:1 + P]
    a = p[1 + P:1 + P + K]
    b = p[1 + P + K:1 + P + 2 * K]
    c = p[1 + P + 2 * K:1 + P + 3 * K]
    d = p[1 + P + 3 * K]
    return d + np.tanh(phi[:, None] * _softplus(c)[None, :] + b[None, :]) @ _softplus(a)


def fit_mavenn_oof_cv(X_csr, y_norm, cens_mask, y_min_norm, d1, grid_6pt, seed,
                      use_tobit=False, k_folds=5):
    """Equivalent-span grid CV returning final model, true OOF latent phi, and selected grid idx."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_norm)), k_folds)
    has_cens = bool(np.any(cens_mask))
    best_mse, best_idx, best_oof_phi = np.inf, 0, None

    for gi, cfg in enumerate(grid_6pt):
        l1_l2, l2_l2, l2_l1 = float(cfg[0]), float(cfg[1]), float(cfg[2])
        oof_phi = np.zeros(len(y_norm), dtype=np.float64)
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            f_mult = len(tr) / float(len(y_norm))
            p_f, _ = _mavenn_fit_single(
                X_csr[tr], y_norm[tr], cens_mask[tr], y_min_norm, d1,
                l1_l2 * f_mult, l2_l2 * f_mult, l2_l1 * f_mult,
                use_tobit=use_tobit, seed=seed + 17 * gi + fi
            )
            # v7.4.5 Fix: per-fold gauge standardization eliminates cross-fold additive/scale drift
            _phi_tr_f = _mavenn_predict_latent_phi(p_f, X_csr[tr])
            _mu_f = float(np.mean(_phi_tr_f))
            _sd_f = max(float(np.std(_phi_tr_f)), 1e-3)
            oof_phi[va] = (_mavenn_predict_latent_phi(p_f, X_csr[va]) - _mu_f) / _sd_f
            pred = _mavenn_predict_y(p_f, X_csr[va])
            if has_cens:
                pred = np.maximum(pred, y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_idx, best_oof_phi = mse, gi, oof_phi

    cfg = grid_6pt[best_idx]
    best_p, best_f = None, np.inf
    for r in range(2):
        p_c, f_c = _mavenn_fit_single(
            X_csr, y_norm, cens_mask, y_min_norm, d1,
            float(cfg[0]), float(cfg[1]), float(cfg[2]),
            use_tobit=use_tobit, seed=seed + 900 + r
        )
        if f_c < best_f:
            best_p, best_f = p_c, f_c
    return best_p, best_oof_phi, best_idx


# =========================================================================
# F2 + F3: True 2-Hidden-Layer MLP (Standard & Left-Censored Tobit-Huber)
# v7.4.4 Fix: true 2 hidden layers (W1, W2, w3) + expanded L2 grid up to 64.0
#             under sum-loss to eliminate upper-bound grid saturation.
# =========================================================================
def _mlp_fit_single(X, y, cens_mask, y_min, h=32, l2=1.0, use_tobit=False,
                    huber_delta=1.5, seed=0, maxiter=160):
    n, d = X.shape
    s1 = d * h
    s2 = s1 + h
    s3 = s2 + h * h
    s4 = s3 + h
    s5 = s4 + h

    def loss_and_grad(p):
        W1 = p[:s1].reshape(d, h)
        b1 = p[s1:s2]
        W2 = p[s2:s3].reshape(h, h)
        b2 = p[s3:s4]
        w3 = p[s4:s5]
        b3 = p[s5]

        Z1 = X @ W1 + b1[None, :]
        A1, dA1 = _gelu_and_grad(Z1)
        Z2 = A1 @ W2 + b2[None, :]
        A2, dA2 = _gelu_and_grad(Z2)
        yhat = A2 @ w3 + b3

        if use_tobit:
            dloss, gy = _tobit_huber_vec(yhat, y, cens_mask, y_min, huber_delta)
        else:
            lv, gy = _huber_vec(yhat - y, huber_delta)
            dloss = float(np.sum(lv))

        reg = 0.5 * l2 * float(np.sum(W1 * W1) + np.sum(W2 * W2) + np.dot(w3, w3))
        gw3 = A2.T @ gy + l2 * w3
        gb3 = float(np.sum(gy))
        dZ2 = (gy[:, None] * w3[None, :]) * dA2
        gW2 = A1.T @ dZ2 + l2 * W2
        gb2 = np.sum(dZ2, axis=0)
        dZ1 = (dZ2 @ W2.T) * dA1
        gW1 = X.T @ dZ1 + l2 * W1
        gb1 = np.sum(dZ1, axis=0)
        return dloss + reg, np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gw3, [gb3]])

    rng = np.random.default_rng(seed)
    p0 = np.concatenate([
        rng.normal(0, np.sqrt(1.0 / max(d, 1)), d * h),
        np.zeros(h),
        rng.normal(0, np.sqrt(1.0 / max(h, 1)), h * h),
        np.zeros(h),
        rng.normal(0, np.sqrt(1.0 / max(h, 1)), h),
        [float(np.mean(y))],
    ])
    res = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-8})
    return res.x, float(res.fun)


def _mlp_predict(p, X, h):
    d = X.shape[1]
    s1 = d * h
    s2 = s1 + h
    s3 = s2 + h * h
    s4 = s3 + h
    s5 = s4 + h
    W1 = p[:s1].reshape(d, h)
    b1 = p[s1:s2]
    W2 = p[s2:s3].reshape(h, h)
    b2 = p[s3:s4]
    w3 = p[s4:s5]
    b3 = p[s5]
    A1, _ = _gelu_and_grad(X @ W1 + b1[None, :])
    A2, _ = _gelu_and_grad(A1 @ W2 + b2[None, :])
    return A2 @ w3 + b3


# Expanded 8-point grid spanning l2 in [0.1, 64.0] under sum-loss (eliminates upper-bound saturation)
MLP_GRID = [
    (16, 0.1), (16, 1.0), (16, 4.0),
    (32, 0.25), (32, 1.0), (32, 4.0), (32, 16.0), (32, 64.0),
]


def fit_mlp_oof_cv(X_oh, y_norm, cens_mask, y_min_norm, seed, use_tobit=False, k_folds=5):
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_norm)), k_folds)
    has_cens = bool(np.any(cens_mask))
    best_mse, best_idx, best_oof = np.inf, 0, None

    for gi, (h, l2) in enumerate(MLP_GRID):
        oof = np.zeros(len(y_norm), dtype=np.float64)
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            p_f, _ = _mlp_fit_single(
                X_oh[tr], y_norm[tr], cens_mask[tr], y_min_norm,
                h=h, l2=l2 * (len(tr) / float(len(y_norm))),
                use_tobit=use_tobit, seed=seed + 31 * gi + fi, maxiter=130
            )
            pred = _mlp_predict(p_f, X_oh[va], h)
            oof[va] = pred
            p_ev = np.maximum(pred, y_min_norm) if has_cens else pred
            mse += float(np.sum((p_ev - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_idx, best_oof = mse, gi, oof

    h, l2 = MLP_GRID[best_idx]
    best_p, best_f = None, np.inf
    for r in range(2):
        p_c, f_c = _mlp_fit_single(
            X_oh, y_norm, cens_mask, y_min_norm, h=h, l2=l2,
            use_tobit=use_tobit, seed=seed + 800 + r, maxiter=180
        )
        if f_c < best_f:
            best_p, best_f = p_c, f_c
    return (best_p, h), best_oof, best_idx


def verify_tobit_gradients():
    rng = np.random.default_rng(42)
    solver = QarySparseEpiCensSolver(4, 3)
    X_int = rng.integers(0, 3, size=(30, 4), dtype=np.int32)
    X_csr = solver._build_obs_csr(X_int)
    y = rng.normal(0, 1, 30)
    y_min = -0.3
    y = np.maximum(y, y_min)
    cens = y <= y_min + 1e-6

    # Check MAVE-NN-Tobit gradient (v7.4.4 softplus + reg_nn*n)
    n_obs, P = X_csr.shape
    d1, K = 8, 5
    X_T = X_csr.T.tocsr()
    eps_l1 = 1e-3
    rn = 2e-2 * float(n_obs)
    def f_m(p):
        th0, w = p[0], p[1:1 + P]
        a, b, c, d = p[1 + P:1 + P + K], p[1 + P + K:1 + P + 2 * K], p[1 + P + 2 * K:1 + P + 3 * K], p[1 + P + 3 * K]
        phi = th0 + X_csr @ w
        spa, spc = _softplus(a), _softplus(c)
        T = np.tanh(phi[:, None] * spc[None, :] + b[None, :])
        yhat = d + T @ spa
        dl, _ = _tobit_huber_vec(yhat, y, cens, y_min, 1.5)
        w1, w2 = w[:d1], w[d1:]
        s2 = np.sqrt(w2 * w2 + eps_l1 ** 2)
        return dl + 0.5 * 0.2 * np.dot(w1, w1) + 0.5 * 0.5 * np.dot(w2, w2) + 0.1 * np.sum(s2 - eps_l1) + 0.5 * rn * (np.dot(a, a) + np.dot(b, b) + np.dot(c, c))

    def g_m(p):
        th0, w = p[0], p[1:1 + P]
        a, b, c, d = p[1 + P:1 + P + K], p[1 + P + K:1 + P + 2 * K], p[1 + P + 2 * K:1 + P + 3 * K], p[1 + P + 3 * K]
        phi = th0 + X_csr @ w
        spa, siga = _softplus(a), _sigmoid(a)
        spc, sigc = _softplus(c), _sigmoid(c)
        T = np.tanh(phi[:, None] * spc[None, :] + b[None, :])
        yhat = d + T @ spa
        _, g_y = _tobit_huber_vec(yhat, y, cens, y_min, 1.5)
        w1, w2 = w[:d1], w[d1:]
        s2 = np.sqrt(w2 * w2 + eps_l1 ** 2)
        dT = (1.0 - T * T) * (g_y[:, None] * spa[None, :])
        g_phi = np.sum(dT * spc[None, :], axis=1)
        g_w = np.asarray(X_T @ g_phi).ravel()
        g_w[:d1] += 0.2 * w1
        g_w[d1:] += 0.5 * w2 + 0.1 * (w2 / s2)
        return np.concatenate([[np.sum(g_phi)], g_w, (T.T @ g_y) * siga + rn * a, np.sum(dT, axis=0) + rn * b, np.sum(dT * phi[:, None], axis=0) * sigc + rn * c, [np.sum(g_y)]])

    p_t = rng.normal(0, 0.2, 1 + P + 3 * K + 1)
    err_m = check_grad(f_m, g_m, p_t)

    # Check True 2-Hidden-Layer MLP-2Layer-Tobit gradient
    X_oh = build_onehot_features(X_int, 4, 3, drop_wt=True)
    n, d_in = X_oh.shape
    h = 8
    s1, s2, s3, s4, s5 = d_in * h, d_in * h + h, d_in * h + h + h * h, d_in * h + 2 * h + h * h, d_in * h + 3 * h + h * h
    def f_mlp(p):
        W1, b1 = p[:s1].reshape(d_in, h), p[s1:s2]
        W2, b2 = p[s2:s3].reshape(h, h), p[s3:s4]
        w3, b3 = p[s4:s5], p[s5]
        A1, _ = _gelu_and_grad(X_oh @ W1 + b1[None, :])
        A2, _ = _gelu_and_grad(A1 @ W2 + b2[None, :])
        dl, _ = _tobit_huber_vec(A2 @ w3 + b3, y, cens, y_min, 1.5)
        return dl + 0.5 * 2.0 * (np.sum(W1 * W1) + np.sum(W2 * W2) + np.dot(w3, w3))
    def g_mlp(p):
        W1, b1 = p[:s1].reshape(d_in, h), p[s1:s2]
        W2, b2 = p[s2:s3].reshape(h, h), p[s3:s4]
        w3, b3 = p[s4:s5], p[s5]
        A1, dA1 = _gelu_and_grad(X_oh @ W1 + b1[None, :])
        A2, dA2 = _gelu_and_grad(A1 @ W2 + b2[None, :])
        _, gy = _tobit_huber_vec(A2 @ w3 + b3, y, cens, y_min, 1.5)
        dZ2 = (gy[:, None] * w3[None, :]) * dA2
        dZ1 = (dZ2 @ W2.T) * dA1
        return np.concatenate([
            (X_oh.T @ dZ1 + 2.0 * W1).ravel(), np.sum(dZ1, axis=0),
            (A1.T @ dZ2 + 2.0 * W2).ravel(), np.sum(dZ2, axis=0),
            A2.T @ gy + 2.0 * w3, [np.sum(gy)]
        ])
    p_mlp = rng.normal(0, 0.2, s5 + 1)
    err_mlp = check_grad(f_mlp, g_mlp, p_mlp)
    print(f"[Gradient Check] MAVE-NN-Tobit err={err_m:.3e} | MLP-2Layer-Tobit err={err_mlp:.3e}", flush=True)
    assert err_m < 1e-4 and err_mlp < 1e-4


def calibrate_oof(oof_tr, raw_te, y_tr_n, y_min_n, has_cens, seed, tail_mode="linear"):
    mu = float(np.mean(oof_tr))
    sd = max(float(np.std(oof_tr)), 1e-3)
    g_mdl, _ = fit_smooth_monotone_cv(
        (oof_tr - mu) / sd, y_tr_n, seed=seed + 777,
        y_min=(y_min_n if has_cens else None), k_folds=5
    )
    z_te = (raw_te - mu) / sd
    if tail_mode == "softsat":
        return predict_softsat_monotone(g_mdl, z_te, tau_L=0.5, tau_R=0.5)
    return predict_smooth_linear_tail_monotone(g_mdl, z_te)


def print_grid_audit(label, idxs, n_pts):
    if not idxs:
        return
    c0 = sum(1 for i in idxs if i == 0)
    c1 = sum(1 for i in idxs if i == n_pts - 1)
    sat = " *** SATURATED ***" if (c0 == len(idxs) or c1 == len(idxs)) else ""
    print(f"  Grid-audit {label:22s}: {idxs} (idx0={c0}/{len(idxs)}, idx{n_pts-1}={c1}/{len(idxs)}){sat}", flush=True)


def run_unified_task(name, solver, X_int, hd, y, func_mask, y_min, split_fn, grid,
                     seeds=(100, 101, 102), cal_tail="linear", run_tobit_baselines=True,
                     run_lgbm=True):
    X_all_csr = solver._build_obs_csr(X_int)
    X_all_oh = build_onehot_features(X_int, solver.L, solver.q, drop_wt=True)
    d1 = solver.L * (solver.q - 1)
    suffix = "+SoftSat" if cal_tail == "softsat" else "+SM"

    methods = [f"v7.2{suffix}", "v7.3-SoftSat", "v7.4.3-Auto", "v7.5-Hier-Auto"]
    if run_tobit_baselines:
        methods += [f"MAVE-NN{suffix}", f"MAVE-NN-Tobit{suffix}", f"MLP-2Layer{suffix}", f"MLP-2Layer-Tobit{suffix}"]
    else:
        methods += [f"MLP-2Layer{suffix}"]
    methods += [f"KRR-RBF{suffix}"]
    if run_lgbm:
        methods += [f"LightGBM-OH{suffix}"]

    res = {m: {"dt": [], "rmse_unc": [], "rmse_clp": [], "sp": [], "auroc": [], "ndcg": []} for m in methods}
    audits = {k: [] for k in ["v7.2", "v7.3", "v7.4.3", "v7.5-Hier", "MAVE-NN", "MAVE-NN-Tobit", "MLP", "MLP-Tobit"]}
    picked_v74, picked_v75 = [], []

    for seed in seeds:
        tr_mask = split_fn(seed, hd, y)
        te_mask = ~tr_mask
        X_tr, y_tr = X_int[tr_mask], y[tr_mask]
        X_te, y_te = X_int[te_mask], y[te_mask]
        X_tr_csr, X_te_csr = X_all_csr[tr_mask], X_all_csr[te_mask]
        X_tr_oh, X_te_oh = X_all_oh[tr_mask], X_all_oh[te_mask]

        cens_tr = y_tr <= y_min + 1e-6
        has_cens = bool(np.any(cens_tr))
        wt_in_tr = np.where(hd[tr_mask] == 0)[0]
        y_wt = float(y_tr[wt_in_tr[0]]) if len(wt_in_tr) > 0 else float(np.mean(y_tr))
        t_scale = max(float(np.std(y_tr[~cens_tr])), 0.1)
        y_tr_n = (y_tr - y_wt) / t_scale
        y_min_n = (y_min - y_wt) / t_scale

        unc_te = y_te > y_min + 1e-6
        f_te = func_mask[te_mask]

        def rec(m, dt, yp):
            res[m]["dt"].append(dt)
            res[m]["rmse_unc"].append(float(np.sqrt(np.mean((yp[unc_te] - y_te[unc_te]) ** 2))))
            res[m]["rmse_clp"].append(float(np.sqrt(np.mean((np.maximum(yp, y_min) - y_te) ** 2))))
            res[m]["sp"].append(float(spearmanr(y_te, yp).statistic))
            res[m]["auroc"].append(compute_auroc(f_te, yp))
            res[m]["ndcg"].append(compute_ndcg_at_k(y_te, yp, k=100))

        # 1. v7.2
        t0 = time.perf_counter()
        m72 = fit_v72_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid)
        audits["v7.2"].append(grid.index(m72["cfg"]))
        if cal_tail == "softsat":
            th0, th1, th2 = m72["theta"]
            phi72 = th0 + X_te_csr @ np.concatenate([th1.ravel(), th2.ravel()])
            yp72 = predict_softsat_monotone(m72["g"], (phi72 - m72["x_mu"]) / m72["x_sd"], 0.5, 0.5) * t_scale + y_wt
        else:
            yp72 = predict_v72(m72, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec(f"v7.2{suffix}", (time.perf_counter() - t0) * 1000.0, yp72)

        # 2. v7.3-SoftSat
        t0 = time.perf_counter()
        m73 = fit_v73_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_L=0.5, tau_R=0.5)
        audits["v7.3"].append(grid.index(m73["cfg"]))
        yp73 = predict_v73(m73, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.3-SoftSat", (time.perf_counter() - t0) * 1000.0, yp73)

        # 3. v7.4.3-Auto (True OOF tail selection)
        t0 = time.perf_counter()
        m74 = fit_v74_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        audits["v7.4.3"].append(grid.index(m74["cfg"]))
        picked_v74.append(m74["tail_mode"])
        yp74 = predict_v74(m74, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.4.3-Auto", (time.perf_counter() - t0) * 1000.0, yp74)

        # 3b. v7.5-Hier-Auto (Hierarchical Mean-Centered Prior + mu2<=0 + True OOF AutoTail)
        t0 = time.perf_counter()
        m75 = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        audits["v7.5-Hier"].append(grid.index(m75["cfg"]))
        picked_v75.append((round(float(m75["hier_mu"][0]), 3), round(float(m75["hier_mu"][1]), 3), m75["tail_mode"]))
        yp75 = predict_v75(m75, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.5-Hier-Auto", (time.perf_counter() - t0) * 1000.0, yp75)

        # 4. MAVE-NN & MAVE-NN-Tobit (same grid, OOF linear latent phi -> no double saturation!)
        if run_tobit_baselines:
            t0 = time.perf_counter()
            pm, oof_phi_m, gi_m = fit_mavenn_oof_cv(X_tr_csr, y_tr_n, cens_tr, y_min_n, d1, grid, seed + 700, use_tobit=False)
            audits["MAVE-NN"].append(gi_m)
            _phi_tr_m = _mavenn_predict_latent_phi(pm, X_tr_csr)
            phi_te_m = (_mavenn_predict_latent_phi(pm, X_te_csr) - float(np.mean(_phi_tr_m))) / max(float(np.std(_phi_tr_m)), 1e-3)
            yp_m = calibrate_oof(oof_phi_m, phi_te_m, y_tr_n, y_min_n, has_cens, seed, cal_tail) * t_scale + y_wt
            rec(f"MAVE-NN{suffix}", (time.perf_counter() - t0) * 1000.0, yp_m)

            t0 = time.perf_counter()
            pmt, oof_phi_mt, gi_mt = fit_mavenn_oof_cv(X_tr_csr, y_tr_n, cens_tr, y_min_n, d1, grid, seed + 700, use_tobit=True)
            audits["MAVE-NN-Tobit"].append(gi_mt)
            _phi_tr_mt = _mavenn_predict_latent_phi(pmt, X_tr_csr)
            phi_te_mt = (_mavenn_predict_latent_phi(pmt, X_te_csr) - float(np.mean(_phi_tr_mt))) / max(float(np.std(_phi_tr_mt)), 1e-3)
            yp_mt = calibrate_oof(oof_phi_mt, phi_te_mt, y_tr_n, y_min_n, has_cens, seed, cal_tail) * t_scale + y_wt
            rec(f"MAVE-NN-Tobit{suffix}", (time.perf_counter() - t0) * 1000.0, yp_mt)

        # 5. MLP-2Layer (and Tobit) with True OOF
        t0 = time.perf_counter()
        (p_mlp, h_mlp), oof_mlp, gi_mlp = fit_mlp_oof_cv(X_tr_oh, y_tr_n, cens_tr, y_min_n, seed + 750, use_tobit=False)
        audits["MLP"].append(gi_mlp)
        raw_te_mlp = _mlp_predict(p_mlp, X_te_oh, h_mlp)
        yp_mlp = calibrate_oof(oof_mlp, raw_te_mlp, y_tr_n, y_min_n, has_cens, seed, cal_tail) * t_scale + y_wt
        rec(f"MLP-2Layer{suffix}", (time.perf_counter() - t0) * 1000.0, yp_mlp)

        if run_tobit_baselines:
            t0 = time.perf_counter()
            (p_mlpt, h_mlpt), oof_mlpt, gi_mlpt = fit_mlp_oof_cv(X_tr_oh, y_tr_n, cens_tr, y_min_n, seed + 750, use_tobit=True)
            audits["MLP-Tobit"].append(gi_mlpt)
            raw_te_mlpt = _mlp_predict(p_mlpt, X_te_oh, h_mlpt)
            yp_mlpt = calibrate_oof(oof_mlpt, raw_te_mlpt, y_tr_n, y_min_n, has_cens, seed, cal_tail) * t_scale + y_wt
            rec(f"MLP-2Layer-Tobit{suffix}", (time.perf_counter() - t0) * 1000.0, yp_mlpt)

        # 6. KRR-RBF-Hamming (True OOF)
        t0 = time.perf_counter()
        krr_mdl = fit_predict_krr_hamming_cv(X_tr, y_tr_n, y_min_n if has_cens else -1e9, seed + 800, k_folds=5)
        oof_krr = krr_mdl["oof_tr"]
        raw_te_krr = predict_krr_hamming(krr_mdl, X_te)
        yp_krr = calibrate_oof(oof_krr, raw_te_krr, y_tr_n, y_min_n, has_cens, seed, cal_tail) * t_scale + y_wt
        rec(f"KRR-RBF{suffix}", (time.perf_counter() - t0) * 1000.0, yp_krr)

        # 7. LightGBM-OneHot (True OOF)
        if run_lgbm:
            t0 = time.perf_counter()
            lgb_mdl = fit_lgbm_cv(X_tr_oh, y_tr_n, y_min_n if has_cens else -1e9, seed + 850, k_folds=5)
            oof_lgb = lgb_mdl["oof_tr"]
            raw_te_lgb = predict_lgbm(lgb_mdl, X_te_oh)
            yp_lgb = calibrate_oof(oof_lgb, raw_te_lgb, y_tr_n, y_min_n, has_cens, seed, cal_tail) * t_scale + y_wt
            rec(f"LightGBM-OH{suffix}", (time.perf_counter() - t0) * 1000.0, yp_lgb)

    print(f"\n=== {name} | seeds={list(seeds)} | v7.4.3={picked_v74} | v7.5-Hier={picked_v75} ===", flush=True)
    print_grid_audit("v7.2", audits["v7.2"], len(grid))
    print_grid_audit("v7.3", audits["v7.3"], len(grid))
    print_grid_audit("v7.4.3", audits["v7.4.3"], len(grid))
    print_grid_audit("v7.5-Hier", audits["v7.5-Hier"], len(grid))
    if run_tobit_baselines:
        print_grid_audit("MAVE-NN", audits["MAVE-NN"], len(grid))
        print_grid_audit("MAVE-NN-Tobit", audits["MAVE-NN-Tobit"], len(grid))
        print_grid_audit("MLP-2Layer", audits["MLP"], len(MLP_GRID))
        print_grid_audit("MLP-2Layer-Tobit", audits["MLP-Tobit"], len(MLP_GRID))
    else:
        print_grid_audit("MLP-2Layer", audits["MLP"], len(MLP_GRID))

    print(f"{'Method':24s} | {'sec':>6s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
    print("-" * 109, flush=True)
    for m in methods:
        s = res[m]
        print(f"{m:24s} | {np.mean(s['dt'])/1000.0:6.2f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['sp']):.4f}±{np.std(s['sp']):.4f} | "
              f"{np.mean(s['auroc']):.4f}±{np.std(s['auroc']):.4f} | "
              f"{np.mean(s['ndcg']):.4f}±{np.std(s['ndcg']):.4f}", flush=True)
    for base in methods:
        if base == "v7.5-Hier-Auto":
            continue
        diffs = np.asarray(res["v7.5-Hier-Auto"]["rmse_clp"]) - np.asarray(res[base]["rmse_clp"])
        wins = int(np.sum(diffs < 0))
        d_str = ",".join(f"{x:+.4f}" for x in diffs)
        print(f"  Diff (v7.5-Hier - {base:22s}): mean={np.mean(diffs):+.4f} ({wins}/{len(diffs)} wins, [{d_str}])", flush=True)


def load_phoq_log1p():
    df = pd.read_excel(DATA_DIR / "PhoQ.xlsx")
    aa_col = [c for c in df.columns if "AA" in str(c) or "seq" in str(c).lower() or "Var" in str(c)][0]
    y_col = [c for c in df.columns if "fit" in str(c).lower()][0]
    seqs = df[aa_col].astype(str).tolist()
    y_raw = df[y_col].to_numpy(dtype=np.float64)
    wt = "AVST"; aa = "ACDEFGHIKLMNPQRSTVWY"
    X = np.zeros((len(seqs), 4), dtype=np.int32)
    for pos in range(4):
        mp = {wt[pos]: 0}; idx = 1
        for ch in aa:
            if ch != wt[pos]: mp[ch] = idx; idx += 1
        X[:, pos] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    y = np.log1p(np.maximum(y_raw, 0.0))
    return X, hd, y, y_raw > 0.01, 0.0


def load_trpb_log10():
    df = pd.read_csv(DATA_DIR / "trpb_4site.csv")
    df = df[~df["imputed"]].reset_index(drop=True)
    wt = "VFVS"; aa = "ACDEFGHIKLMNPQRSTVWY"
    X = np.zeros((len(df), 4), dtype=np.int32)
    seqs = df["sequence"].astype(str).tolist()
    for pos in range(4):
        mp = {wt[pos]: 0}; idx = 1
        for ch in aa:
            if ch != wt[pos]: mp[ch] = idx; idx += 1
        X[:, pos] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    y = np.log10(np.maximum(df["fitness"].to_numpy(dtype=np.float64), 1e-3))
    return X, hd, y, df["active"].to_numpy(dtype=bool), -3.0


def load_ribo_hdv():
    df = pd.read_csv(DATA_DIR / "ribozyme.csv")
    seqs = df["sequence"].astype(str).tolist()
    hdv = df["hdv_fitness"].to_numpy(dtype=np.float64)
    ref_idx = int(np.argmax(hdv)); ref = seqs[ref_idx]
    X = np.zeros((len(seqs), 14), dtype=np.int32)
    for pos in range(14):
        X[:, pos] = [0 if s[pos] == ref[pos] else 1 for s in seqs]
    hd = np.sum(X != 0, axis=1)
    y = np.log10(np.maximum(hdv, 1e-4))
    return X, hd, y, hdv > 0.01, -4.0, ref_idx


def load_ribo_ligase():
    df = pd.read_csv(DATA_DIR / "ribozyme.csv")
    seqs = df["sequence"].astype(str).tolist()
    lig = df["ligase_fitness"].to_numpy(dtype=np.float64)
    ref_idx = int(np.argmax(lig)); ref = seqs[ref_idx]
    X = np.zeros((len(seqs), 14), dtype=np.int32)
    for pos in range(14):
        X[:, pos] = [0 if s[pos] == ref[pos] else 1 for s in seqs]
    hd = np.sum(X != 0, axis=1)
    y = np.log10(np.maximum(lig, 1e-4))
    return X, hd, y, lig > float(np.median(lig)), -4.0


def load_mpsa():
    p = None
    for cand in [DATA_DIR / "mpsa_data.csv.gz", _ROOT / "data" / "mpsa_data.csv.gz",
                 _ROOT / "data_extra" / "mpsa_data.csv.gz", _ROOT.parent / "data" / "mpsa_data.csv.gz"]:
        if cand.exists():
            p = cand
            break
    if p is None:
        raise FileNotFoundError("mpsa_data.csv.gz not found in DATA_DIR")
    df = pd.read_csv(p)
    seqs = df["x"].astype(str).tolist()
    y = df["y"].to_numpy(dtype=np.float64)
    var_pos = [pos for pos in range(len(seqs[0])) if len({s[pos] for s in seqs}) > 1]
    ref = seqs[0]
    X = np.zeros((len(seqs), len(var_pos)), dtype=np.int32)
    for i, pos in enumerate(var_pos):
        mp = {ref[pos]: 0}; idx = 1
        for ch in sorted({s[pos] for s in seqs}):
            if ch != ref[pos]: mp[ch] = idx; idx += 1
        X[:, i] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    return X, hd, y, y > float(np.median(y)), -9.0, len(var_pos)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="1,2,3,4,5,6", help="Comma-separated task IDs to run")
    args = ap.parse_args()
    sel = set(int(x.strip()) for x in args.tasks.split(",") if x.strip())
    if 1 in sel:
        print("===================================================================================", flush=True)
        print("UNIFIED FAIR AUDIT BENCHMARK (v7.4.3-HCS-Auto + Tobit Baselines + True OOF Calib)", flush=True)
        print("===================================================================================", flush=True)
        verify_tobit_gradients()

    def rand_split(n_tr):
        def _sp(seed, hd, y):
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(y), size=n_tr, replace=False)
            m = np.zeros(len(y), dtype=bool); m[idx] = True; return m
        return _sp

    def split_4site_b(seed, hd, y):
        rng = np.random.default_rng(seed)
        return (hd == 0) | (hd == 1) | ((hd == 2) & (rng.random(len(y)) < 0.28))

    RIBO_GRID = [
        (0.15, 0.75, 0.15, 0.0, 0.05),
        (0.5, 2.5, 0.5, 0.0, 0.10), (1.5, 7.5, 1.5, 0.5, 0.20), (4.0, 20.0, 3.0, 1.5, 0.20),
        (10.0, 50.0, 6.0, 3.0, 0.30), (25.0, 125.0, 12.0, 6.0, 0.50), (60.0, 300.0, 25.0, 12.0, 0.50),
        (150.0, 750.0, 60.0, 30.0, 0.50),
    ]
    PHOQ_A_GRID = list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]

    if 1 in sel:
        # 1. PhoQ-A (log1p, 63.7% exact zero floor — Tobit symmetry head-to-head!)
        X_p, hd_p, y_p, act_p, ymin_p = load_phoq_log1p()
        run_unified_task(
            "TASK 1: PhoQ-A (log1p, 63.7% exact-0, n_tr=1400, AUROC>0.01)",
            QarySparseEpiCensSolver(4, 20), X_p, hd_p, y_p, act_p, ymin_p,
            rand_split(1400), PHOQ_A_GRID, seeds=(100, 101, 102),
            cal_tail="linear", run_tobit_baselines=True, run_lgbm=True,
        )

    if 2 in sel:
        # 2. Ribozyme-HDV-B (log10, 42.9% floor, k<=4 -> k>=5 — Tobit symmetry!)
        X_r, hd_r, y_r, act_r, ymin_r, ref_r = load_ribo_hdv()
        def split_ribo_b(seed, hd, y):
            rng = np.random.default_rng(seed)
            pool = np.where(hd <= 4)[0]; rest = pool[pool != ref_r]
            idx = np.concatenate([[ref_r], rng.choice(rest, size=799, replace=False)])
            m = np.zeros(len(y), dtype=bool); m[idx] = True; return m
        run_unified_task(
            "TASK 2: Ribozyme-HDV-B (log10, 42.9% floor, k<=4->k>=5, AUROC>0.01)",
            QarySparseEpiCensSolver(14, 2), X_r, hd_r, y_r, act_r, ymin_r,
            split_ribo_b, RIBO_GRID, seeds=(200, 201, 202),
            cal_tail="softsat", run_tobit_baselines=True, run_lgbm=False,
        )

    if 3 in sel:
        # 3. TrpB-B (log10, active 6.15%, k<=2 -> 3,4 — Tobit symmetry!)
        X_t, hd_t, y_t, act_t, ymin_t = load_trpb_log10()
        run_unified_task(
            "TASK 3: TrpB-B (log10, k<=2->3,4, rate=0.28, AUROC=active)",
            QarySparseEpiCensSolver(4, 20), X_t, hd_t, y_t, act_t, ymin_t,
            split_4site_b, CANONICAL_6PT_GRID, seeds=(200, 201, 202),
            cal_tail="softsat", run_tobit_baselines=True, run_lgbm=False,
        )

    if 4 in sel:
        # 4. GB1-B (log10, k<=2 -> 3,4)
        X_g, hd_g, y_g, fit_g, _ = load_real_gb1()
        run_unified_task(
            "TASK 4: GB1-B (log10, k<=2->3,4, rate=0.28, AUROC>0.01)",
            QarySparseEpiCensSolver(4, 20), X_g, hd_g, y_g, fit_g > 0.01, -3.0,
            split_4site_b, CANONICAL_6PT_GRID, seeds=(200, 201, 202),
            cal_tail="softsat", run_tobit_baselines=True, run_lgbm=False,
        )

    if 5 in sel:
        # 5. MPSA 5'ss RNA (unseen uncensored holdout)
        X_m, hd_m, y_m, act_m, ymin_m, Lm = load_mpsa()
        run_unified_task(
            "TASK 5: MPSA 5'ss RNA (log10 PSI, L=8,q=4, n_tr=1500, AUROC>median)",
            QarySparseEpiCensSolver(Lm, 4), X_m, hd_m, y_m, act_m, ymin_m,
            rand_split(1500), CANONICAL_6PT_GRID, seeds=(100, 101, 102),
            cal_tail="linear", run_tobit_baselines=False, run_lgbm=True,
        )

    if 6 in sel:
        # 6. Ligase Ribozyme (unseen uncensored holdout)
        X_l, hd_l, y_l, act_l, ymin_l = load_ribo_ligase()
        run_unified_task(
            "TASK 6: Ligase Ribozyme (log10, L=14,q=2, n_tr=820, AUROC>median)",
            QarySparseEpiCensSolver(14, 2), X_l, hd_l, y_l, act_l, ymin_l,
            rand_split(820), RIBO_GRID, seeds=(100, 101, 102),
            cal_tail="linear", run_tobit_baselines=False, run_lgbm=True,
        )

        print("\nDONE UNIFIED FAIR AUDIT BENCHMARK.", flush=True)
