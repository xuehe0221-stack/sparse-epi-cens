"""
Full-Length avGFP (L=233, q=20, 51,715 variants; Sarkisyan et al. 2016)
Strict Symmetric 5-Fold CV Head-to-Head Benchmark at n_tr = 5,562 (k <= 2 -> all 37,853 k >= 3 variants).

Usage:
    EPISTASIS_PACK_ROOT=/path/to/epistasis_track1_v75_hier_release_pack \
    EPISTASIS_DATA_DIR=/path/to/data_dir \
    python3 run_avgfp_n5562_fair.py

Every method shares the EXACT same 5-fold CV splits (k_folds=5) and symmetric 5-fold OOF AutoTail:
  1. Active-GE-2nd (old v7.4, zero-centered)
  2. Active-GE-2nd-Hier (v7.5, mu2 <= 0, ridge=0)
  3. KRR-RBF-Hamming (raw & +AutoTail; full 4x4=16 gamma/alpha grid, exact 5-fold CV via block-LOO identity)
  4. MLP-2Layer-Tobit (raw & +AutoTail; L-BFGS-B Tobit-Huber MLP, 6-point h/l2 grid, 5-fold CV)
  5. MLP-2Layer-MSE (raw & +AutoTail; L-BFGS-B MSE MLP, 6-point h/l2 grid, 5-fold CV)
"""
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
PACK_ROOT = Path(os.environ.get("EPISTASIS_PACK_ROOT", _HERE.parent / "epistasis_track1_v75_hier_release_pack"))
for _sub in ("scripts", "solvers"):
    _p = PACK_ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from benchmark_v743_avgfp_active_set import load_avgfp_full, build_active_design, fit_active_tobit_cv
from benchmark_v743_unified_fair import _tobit_huber_vec
from run_avgfp_v75_hier import fit_active_tobit_hier_cv, _score_predictions
from v70_qary_solver import fit_smooth_monotone_cv, predict_smooth_linear_tail_monotone
from v73_softsat_solver import predict_softsat_monotone


def apply_autotail_oof(oof, raw_te, y_tr_n, y_min_n, folds, seed):
    mu, sd = float(np.mean(oof)), max(float(np.std(oof)), 1e-3)
    se_raw = float(np.sum((np.maximum(oof, y_min_n) - y_tr_n) ** 2))
    se_l, se_s = 0.0, 0.0
    k_folds = len(folds)
    for fi in range(k_folds):
        va = folds[fi]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
        gm, _ = fit_smooth_monotone_cv((oof[tr] - mu) / sd, y_tr_n[tr], seed=seed + 20 + fi, y_min=y_min_n, k_folds=3)
        pl = np.maximum(predict_smooth_linear_tail_monotone(gm, (oof[va] - mu) / sd), y_min_n)
        ps = np.maximum(predict_softsat_monotone(gm, (oof[va] - mu) / sd, 0.5, 0.5), y_min_n)
        se_l += float(np.sum((pl - y_tr_n[va]) ** 2))
        se_s += float(np.sum((ps - y_tr_n[va]) ** 2))
    if se_raw <= min(se_l, se_s):
        return raw_te, "raw"
    gm, _ = fit_smooth_monotone_cv((oof - mu) / sd, y_tr_n, seed=seed + 777, y_min=y_min_n, k_folds=5)
    z_te = (raw_te - mu) / sd
    if se_s < se_l:
        return predict_softsat_monotone(gm, z_te, 0.5, 0.5), "softsat"
    return predict_smooth_linear_tail_monotone(gm, z_te), "linear"


def fit_krr_hamming_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed):
    """Exact 5-fold CV for Hamming RBF KRR using the exact block leave-fold-out identity."""
    n_tr, L = X_tr.shape
    rows = np.repeat(np.arange(n_tr, dtype=np.int32), L)
    cols = (np.tile(np.arange(L, dtype=np.int32), n_tr) * 20 + X_tr.ravel().astype(np.int32))
    B_tr = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_tr, L * 20))
    D_tr = (L - (B_tr @ B_tr.T).toarray()).astype(np.float64)

    k_folds = len(folds)
    gammas = [0.005, 0.015, 0.05, 0.15]
    alphas = [1e-3, 1e-2, 1e-1, 1.0]
    best_mse, best_ga, best_oof, best_coef = np.inf, (0.015, 0.01), None, None

    # Precompute permutation so each fold is a contiguous block (reuses single full Cholesky)
    perm = np.concatenate(folds)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n_tr)
    fold_slices = []
    pos = 0
    for f in folds:
        fold_slices.append((pos, pos + len(f)))
        pos += len(f)

    D_p = D_tr[np.ix_(perm, perm)]
    y_p = y_tr_n[perm]
    eye_n = np.eye(n_tr, dtype=np.float64)

    for g in gammas:
        K_p = np.exp(-g * D_p)
        for a in alphas:
            A = K_p.copy()
            A[np.diag_indices_from(A)] += a
            L_mat, lower = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
            coef_p = cho_solve((L_mat, lower), y_p, check_finite=False)
            oof_p = np.empty(n_tr, dtype=np.float64)
            for s, e in fold_slices:
                U = solve_triangular(L_mat, eye_n[:, s:e], lower=True, check_finite=False)
                M_vv = U.T @ U
                oof_p[s:e] = y_p[s:e] - np.linalg.solve(M_vv, coef_p[s:e])
            oof = oof_p[inv_perm]
            mse = float(np.sum((np.maximum(oof, y_min_n) - y_tr_n) ** 2))
            if mse < best_mse:
                best_mse, best_ga, best_oof = mse, (g, a), oof
                best_coef = coef_p[inv_perm]

    g, _ = best_ga
    n_te = X_te.shape[0]
    raw_te = np.empty(n_te, dtype=np.float64)
    bs = 4096
    B_tr_T = B_tr.T.tocsr()
    for s in range(0, n_te, bs):
        e = min(s + bs, n_te)
        nb = e - s
        r_b = np.repeat(np.arange(nb, dtype=np.int32), L)
        c_b = (np.tile(np.arange(L, dtype=np.int32), nb) * 20 + X_te[s:e].ravel().astype(np.int32))
        B_te = csr_matrix((np.ones(len(r_b), dtype=np.float32), (r_b, c_b)), shape=(nb, L * 20))
        D_te = (L - (B_te @ B_tr_T).toarray()).astype(np.float64)
        raw_te[s:e] = np.exp(-g * D_te) @ best_coef

    yp_cal, tl = apply_autotail_oof(best_oof, raw_te, y_tr_n, y_min_n, folds, seed)
    return raw_te, yp_cal, best_ga, tl


def _fit_sparse_mlp_single(X1, X1T, yc, cc, y_min_n, h, l2, use_tobit, seed, maxiter=160):
    d = X1.shape[1]
    rg = np.random.default_rng(seed)
    W1 = rg.normal(0, 0.1 / np.sqrt(max(d, 1)), (d, h))
    b1 = np.zeros(h, dtype=np.float64)
    w2 = rg.normal(0, 0.1 / np.sqrt(h), h)
    b2 = np.array([float(np.mean(yc))], dtype=np.float64)
    p0 = np.concatenate([W1.ravel(), b1, w2, b2])

    def fg(p):
        W1_ = p[:d * h].reshape(d, h)
        b1_ = p[d * h:d * h + h]
        w2_ = p[d * h + h:d * h + 2 * h]
        b2_ = p[-1]
        Z = X1 @ W1_ + b1_
        H = np.tanh(Z)
        yhat = H @ w2_ + b2_
        if use_tobit:
            loss_v, gy = _tobit_huber_vec(yhat, yc, cc, y_min_n, 1.5)
            dl = float(np.sum(loss_v))
        else:
            r = yhat - yc
            dl = 0.5 * float(np.dot(r, r))
            gy = r
        reg = 0.5 * l2 * (float(np.sum(W1_ * W1_)) + float(np.dot(w2_, w2_)))
        gw2 = H.T @ gy + l2 * w2_
        gb2 = float(np.sum(gy))
        dZ = (gy[:, None] * w2_[None, :]) * (1.0 - H * H)
        gW1 = X1T @ dZ + l2 * W1_
        gb1 = np.sum(dZ, axis=0)
        return dl + reg, np.concatenate([gW1.ravel(), gb1, gw2, [gb2]])

    res = minimize(fg, p0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return res.x, float(res.fun)


def _pred_sparse_mlp(p, X1, h):
    d = X1.shape[1]
    W1 = p[:d * h].reshape(d, h)
    b1 = p[d * h:d * h + h]
    w2 = p[d * h + h:d * h + 2 * h]
    b2 = p[-1]
    return np.tanh(X1 @ W1 + b1) @ w2 + b2


def fit_sparse_mlp_5fold(X1_tr, X1_te, y_tr_n, cens_tr, y_min_n, folds, use_tobit, seed):
    n_tr = X1_tr.shape[0]
    k_folds = len(folds)
    grid = [(32, 0.1), (32, 0.3), (32, 1.0), (64, 0.1), (64, 0.3), (64, 1.0)]
    best_mse, best_cfg, best_oof = np.inf, grid[0], None

    fold_data = []
    for fi in range(k_folds):
        va = folds[fi]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
        X_s = X1_tr[tr]
        fold_data.append((tr, va, X_s, X_s.T.tocsr()))

    for gi, (h, l2) in enumerate(grid):
        oof = np.zeros(n_tr, dtype=np.float64)
        for fi, (tr, va, X_s, XT_s) in enumerate(fold_data):
            f_m = len(tr) / float(n_tr)
            p_f, _ = _fit_sparse_mlp_single(
                X_s, XT_s, y_tr_n[tr], cens_tr[tr], y_min_n,
                h=h, l2=l2 * f_m, use_tobit=use_tobit,
                seed=seed + 31 * gi + fi, maxiter=150
            )
            oof[va] = _pred_sparse_mlp(p_f, X1_tr[va], h)
        mse = float(np.sum((np.maximum(oof, y_min_n) - y_tr_n) ** 2))
        if mse < best_mse:
            best_mse, best_cfg, best_oof = mse, (h, l2), oof

    h, l2 = best_cfg
    X1_tr_T = X1_tr.T.tocsr()
    best_p, best_f = None, np.inf
    for r in range(2):
        p_c, f_c = _fit_sparse_mlp_single(
            X1_tr, X1_tr_T, y_tr_n, cens_tr, y_min_n,
            h=h, l2=l2, use_tobit=use_tobit,
            seed=seed + 800 + r, maxiter=200
        )
        if f_c < best_f:
            best_p, best_f = p_c, f_c

    raw_te = _pred_sparse_mlp(best_p, X1_te, h)
    yp_cal, tl = apply_autotail_oof(best_oof, raw_te, y_tr_n, y_min_n, folds, seed)
    return raw_te, yp_cal, best_cfg, tl


def main():
    t0 = time.time()
    X, hd, y, L = load_avgfp_full()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5

    methods = [
        "Active-GE-2nd (old)",
        "Active-GE-2nd-Hier (v7.5)",
        "KRR-RBF-Hamming (raw)",
        "KRR-RBF-Hamming+AutoTail",
        "MLP-2Layer-Tobit (raw)",
        "MLP-2Layer-Tobit+AutoTail",
        "MLP-2Layer-MSE (raw)",
        "MLP-2Layer-MSE+AutoTail",
    ]
    res = {m: {k: [] for k in ("rmse_clp", "rmse_unc", "sp", "auroc", "ndcg")} for m in methods}
    mus = []

    for seed in (200, 201, 202):
        rng = np.random.default_rng(seed)
        wt = np.where(hd == 0)[0]
        mut12 = np.where((hd >= 1) & (hd <= 2))[0]
        tr_idx = np.concatenate([wt, rng.choice(mut12, 5561, replace=False)])
        te_idx = np.where(hd >= 3)[0]

        X_tr, X_te = X[tr_idx], X[te_idx]
        hd_tr, hd_te = hd[tr_idx], hd[te_idx]
        y_tr, y_te = y_clp[tr_idx], y_clp[te_idx]
        act_te = act[te_idx]
        cens_tr = y_tr <= y_min + 1e-6
        ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
        y_tr_n = (y_tr - ym) / ys
        y_min_n = (y_min - ym) / ys

        # Shared 5-fold CV split identical across ALL methods
        folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)

        X_tr_csr, X_te_csr, n1, n2 = build_active_design(X_tr, X_te, order=2)
        X1_tr, X1_te = X_tr_csr[:, :n1].tocsr(), X_te_csr[:, :n1].tocsr()
        print(f"[seed={seed}] n_tr={len(tr_idx)}, n_te={len(te_idx)}, P_act={n1}+{n2}={n1+n2}, k_folds=5", flush=True)

        t1 = time.time()
        yp_old, _ = fit_active_tobit_cv(X_tr_csr, X_te_csr, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5)
        m_old = _score_predictions(yp_old, ym, ys, y_te, y_min, act_te)
        print(f"  Active-GE-2nd (old):       RMSE_clp={m_old['rmse_clp']:.4f}, Sp={m_old['sp']:.4f} ({time.time()-t1:.1f}s)", flush=True)

        t1 = time.time()
        yp_v75, tl75, mu75 = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0)
        m_v75 = _score_predictions(yp_v75, ym, ys, y_te, y_min, act_te)
        mus.append((round(mu75[0], 3), round(mu75[1], 3), tl75))
        print(f"  Active-GE-2nd-Hier (v7.5): RMSE_clp={m_v75['rmse_clp']:.4f}, Sp={m_v75['sp']:.4f}, mu={mus[-1]} ({time.time()-t1:.1f}s)", flush=True)

        t1 = time.time()
        krr_raw, krr_cal, krr_ga, krr_tl = fit_krr_hamming_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed)
        m_krr_raw = _score_predictions(krr_raw, ym, ys, y_te, y_min, act_te)
        m_krr_cal = _score_predictions(krr_cal, ym, ys, y_te, y_min, act_te)
        print(f"  KRR-RBF 5-fold ({krr_ga},{krr_tl}): raw={m_krr_raw['rmse_clp']:.4f}, cal={m_krr_cal['rmse_clp']:.4f}, Sp={m_krr_cal['sp']:.4f} ({time.time()-t1:.1f}s)", flush=True)

        t1 = time.time()
        mt_raw, mt_cal, mt_cfg, mt_tl = fit_sparse_mlp_5fold(X1_tr, X1_te, y_tr_n, cens_tr, y_min_n, folds, use_tobit=True, seed=seed)
        m_mt_raw = _score_predictions(mt_raw, ym, ys, y_te, y_min, act_te)
        m_mt_cal = _score_predictions(mt_cal, ym, ys, y_te, y_min, act_te)
        print(f"  MLP-Tobit 5-fold ({mt_cfg},{mt_tl}): raw={m_mt_raw['rmse_clp']:.4f}, cal={m_mt_cal['rmse_clp']:.4f}, Sp={m_mt_cal['sp']:.4f} ({time.time()-t1:.1f}s)", flush=True)

        t1 = time.time()
        mm_raw, mm_cal, mm_cfg, mm_tl = fit_sparse_mlp_5fold(X1_tr, X1_te, y_tr_n, cens_tr, y_min_n, folds, use_tobit=False, seed=seed)
        m_mm_raw = _score_predictions(mm_raw, ym, ys, y_te, y_min, act_te)
        m_mm_cal = _score_predictions(mm_cal, ym, ys, y_te, y_min, act_te)
        print(f"  MLP-MSE 5-fold ({mm_cfg},{mm_tl}):   raw={m_mm_raw['rmse_clp']:.4f}, cal={m_mm_cal['rmse_clp']:.4f}, Sp={m_mm_cal['sp']:.4f} ({time.time()-t1:.1f}s)", flush=True)

        for name, md in [
            ("Active-GE-2nd (old)", m_old),
            ("Active-GE-2nd-Hier (v7.5)", m_v75),
            ("KRR-RBF-Hamming (raw)", m_krr_raw),
            ("KRR-RBF-Hamming+AutoTail", m_krr_cal),
            ("MLP-2Layer-Tobit (raw)", m_mt_raw),
            ("MLP-2Layer-Tobit+AutoTail", m_mt_cal),
            ("MLP-2Layer-MSE (raw)", m_mm_raw),
            ("MLP-2Layer-MSE+AutoTail", m_mm_cal),
        ]:
            for k in ("rmse_clp", "rmse_unc", "sp", "auroc", "ndcg"):
                res[name][k].append(md[k])

    print(f"\n=== Full-Length avGFP Symmetric 5-Fold CV (L=233, q=20, n_tr=5562, k<=2 -> 37,853 k>=3) | hier_mu={mus} | {time.time()-t0:.1f}s ===", flush=True)
    print(f"{'Method':28s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
    print("-" * 105, flush=True)
    for name, d in res.items():
        print(
            f"{name:28s} | {np.mean(d['rmse_clp']):.4f}±{np.std(d['rmse_clp']):.4f} | "
            f"{np.mean(d['rmse_unc']):.4f}±{np.std(d['rmse_unc']):.4f} | "
            f"{np.mean(d['sp']):.4f}±{np.std(d['sp']):.4f} | "
            f"{np.mean(d['auroc']):.4f}±{np.std(d['auroc']):.4f} | "
            f"{np.mean(d['ndcg']):.4f}±{np.std(d['ndcg']):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
