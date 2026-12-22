"""
Scheme A: Upgraded Convex Method (Sparse Epi-Cens + Fast Over-Relaxed ADMM + Convex Isotonic Calibration)
vs Top-Tier Non-Convex GE Baselines (FairCV GE-Softplus + MAVE-NN-Style 5-Unit Monotonic NN w/ Robust Loss).
All preprocessing, 5-fold inner CV, and isotonic calibration are strictly confined to each training fold.
"""
import math, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize, check_grad
from scipy.stats import spearmanr, rankdata, wilcoxon

from run_all_real_benchmarks import SparseMultiLayerBooleanSolver, build_layer_arrays, flip_geno
from gate1_global_epistasis import (
    build_pairwise_features, _softplus, _sigmoid,
    fit_ge_softplus_single, predict_ge_softplus, fit_lasso_cv
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def compute_auroc(y_true_bin, scores):
    pos = y_true_bin.astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(scores)
    u = float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


# =====================================================================
# 1. Exact 1D Convex Isotonic Regression (PAVA) for Stage-2 Calibration
# =====================================================================
def fit_isotonic_pava(x, y):
    """Pool Adjacent Violators Algorithm (strictly convex O(n log n) non-decreasing fit)."""
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    # Blocks: [sum_y, count, min_x, max_x]
    blocks = []
    for xi, yi in zip(xs, ys):
        blocks.append([float(yi), 1, float(xi), float(xi)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[3] = b2[3]
    knots_x = np.array([0.5 * (b[2] + b[3]) for b in blocks], dtype=np.float64)
    knots_y = np.array([b[0] / b[1] for b in blocks], dtype=np.float64)
    return knots_x, knots_y


def predict_isotonic(knots_x, knots_y, x_new):
    return np.interp(x_new, knots_x, knots_y)


# =====================================================================
# 2. Upgraded Sparse Epi-Cens Solver (L1 on theta_2 + Over-Relaxed ADMM)
# =====================================================================
class SparseEpiCensSolver(SparseMultiLayerBooleanSolver):
    def fit_admm_sparse(self, y_obs, mask_obs, censored_mask=None, y_min=-3.0,
                        beta_h=3.0, lam1_l2=0.02, lam2_l2=0.05, lam2_l1=0.05,
                        rho=2.0, alpha_relax=1.6, max_iter=1000, eps_abs=1e-4, eps_rel=1e-3,
                        warm_state=None):
        """
        Strictly convex Sparse Epi-Cens Sym-H:
          - Theorem A factorization-free block-diagonalization preserved intact!
          - Adds splitting w2 = theta_2 for L1 sparsity on pairwise interactions theta_2.
          - Uses over-relaxation (alpha_relax=1.6) and optional warm-start for fast CV.
        """
        rho_w = rho if lam2_l1 > 0.0 else 0.0
        lams = [0.0, lam1_l2 * beta_h, lam2_l2 * beta_h + rho_w]
        rhos = [rho] * len(self.layers)
        B_inv = self._build_B_inv(rhos, lams)

        if warm_state is not None:
            z = {k: v.copy() for k, v in warm_state["z"].items()}
            u = {k: v.copy() for k, v in warm_state["u"].items()}
            w2 = warm_state["w2"].copy()
            uw = warm_state["uw"].copy()
        else:
            z = {k: np.zeros(math.comb(self.L, k)) for k in self.layers}
            u = {k: np.zeros(math.comb(self.L, k)) for k in self.layers}
            w2 = np.zeros(self.dims[2])
            uw = np.zeros(self.dims[2])

        theta = [np.zeros(d) for d in self.dims]
        thr = 1.0 / beta_h + 1.0 / rho
        n_total = sum(math.comb(self.L, k) for k in self.layers) + (self.dims[2] if rho_w > 0 else 0)
        sqrt_n = math.sqrt(n_total)
        l1_step = (lam2_l1 * beta_h) / rho_w if rho_w > 0 else 0.0

        iters_used = max_iter
        for it in range(1, max_iter + 1):
            rhs = [np.zeros(d) for d in self.dims]
            for k in self.layers:
                target = z[k] - u[k]
                for r in range(min(self.R, k) + 1):
                    rhs[r] += rho * (self.WT[(r, k)] @ target)
            if rho_w > 0.0:
                rhs[2] += rho_w * (w2 - uw)
            theta = self.apply_G_inv(rhs, B_inv)

            preds = self.forward(theta)
            r_sq = s_sq = p_sq = z_sq = u_sq = 0.0
            check = (it % 25 == 0)

            for k in self.layers:
                p_hat = alpha_relax * preds[k] + (1.0 - alpha_relax) * z[k]
                v = p_hat + u[k]
                zk = v.copy()
                obs = mask_obs[k]
                cens = censored_mask[k] if censored_mask is not None else np.zeros_like(obs, dtype=bool)
                unc = obs & (~cens)

                if k <= self.R:
                    zk[unc] = (beta_h * y_obs[k][unc] + rho * v[unc]) / (beta_h + rho)
                    zk[cens] = self.prox_tobit_quad(v[cens], y_min, rho, beta_h)
                else:
                    zk[unc] = self.prox_sym_huber(v[unc], y_obs[k][unc], rho, beta_h)
                    sc_v = v[cens] - y_min
                    sc_new = np.where(
                        sc_v <= 0.0, sc_v,
                        np.where(sc_v < thr, (rho / (rho + beta_h)) * sc_v, sc_v - 1.0 / rho)
                    )
                    zk[cens] = y_min + sc_new

                if check:
                    r_sq += float(np.sum((preds[k] - zk) ** 2))
                    s_sq += float(np.sum((rho * (zk - z[k])) ** 2))
                    p_sq += float(np.sum(preds[k] ** 2))
                    z_sq += float(np.sum(zk ** 2))
                    u_sq += float(np.sum((rho * u[k]) ** 2))
                z[k] = zk
                u[k] = u[k] + p_hat - zk

            if rho_w > 0.0:
                t2_hat = alpha_relax * theta[2] + (1.0 - alpha_relax) * w2
                vw = t2_hat + uw
                w2_new = np.sign(vw) * np.maximum(np.abs(vw) - l1_step, 0.0)
                if check:
                    r_sq += float(np.sum((theta[2] - w2_new) ** 2))
                    s_sq += float(np.sum((rho_w * (w2_new - w2)) ** 2))
                    p_sq += float(np.sum(theta[2] ** 2))
                    z_sq += float(np.sum(w2_new ** 2))
                    u_sq += float(np.sum((rho_w * uw) ** 2))
                w2 = w2_new
                uw = uw + t2_hat - w2

            if check:
                eps_pri = sqrt_n * eps_abs + eps_rel * max(math.sqrt(p_sq), math.sqrt(z_sq))
                eps_dual = sqrt_n * eps_abs + eps_rel * math.sqrt(u_sq)
                if math.sqrt(r_sq) < eps_pri and math.sqrt(s_sq) < eps_dual:
                    iters_used = it
                    break

        state = {"z": z, "u": u, "w2": w2, "uw": uw}
        return theta, iters_used, state


def fit_sparse_epicens_cv(solver, y_obs_norm, mask_obs, cens_mask, y_min_norm, seed, k_folds=5):
    """Strictly leak-free 5-fold inner CV over (lam2_l2, lam2_l1) with warm-start."""
    rng = np.random.default_rng(seed)
    # Collect all observed (k, idx) pairs for stratified fold splitting
    obs_entries = []
    for k in solver.layers:
        for idx in np.where(mask_obs[k])[0]:
            obs_entries.append((k, int(idx)))
    perm = rng.permutation(len(obs_entries))
    folds = np.array_split(perm, k_folds)

    # Descending regularization grid for warm-start efficiency
    grid = [
        (0.15, 0.00),
        (0.05, 0.10),
        (0.02, 0.05),
        (0.01, 0.02),
        (0.05, 0.00),
    ]
    best_cv = np.inf
    best_cfg = grid[0]

    # Pre-build fold masks
    fold_tr_masks, fold_va_entries = [], []
    for fi in range(k_folds):
        va_set = set(folds[fi].tolist())
        m_tr = {k: mask_obs[k].copy() for k in solver.layers}
        va_list = []
        for pos in va_set:
            k, idx = obs_entries[pos]
            m_tr[k][idx] = False
            va_list.append((k, idx))
        fold_tr_masks.append(m_tr)
        fold_va_entries.append(va_list)

    warm_by_fold = [None] * k_folds
    for l2, l1 in grid:
        cv_err = 0.0
        for fi in range(k_folds):
            m_tr = fold_tr_masks[fi]
            c_tr = {k: cens_mask[k] & m_tr[k] for k in solver.layers}
            th, _, st = solver.fit_admm_sparse(
                y_obs_norm, m_tr, c_tr, y_min=y_min_norm,
                beta_h=3.0, lam1_l2=0.02, lam2_l2=l2, lam2_l1=l1,
                rho=2.0, alpha_relax=1.6, max_iter=600, warm_state=warm_by_fold[fi]
            )
            warm_by_fold[fi] = st
            preds = solver.forward(th)
            for k, idx in fold_va_entries[fi]:
                yp = max(preds[k][idx], y_min_norm)
                cv_err += (yp - y_obs_norm[k][idx]) ** 2
        if cv_err < best_cv:
            best_cv = cv_err
            best_cfg = (l2, l1)

    l2, l1 = best_cfg
    th, iters, _ = solver.fit_admm_sparse(
        y_obs_norm, mask_obs, cens_mask, y_min=y_min_norm,
        beta_h=3.0, lam1_l2=0.02, lam2_l2=l2, lam2_l1=l1,
        rho=2.0, alpha_relax=1.6, max_iter=1500
    )
    return th, best_cfg, iters


# =====================================================================
# 3. Top-Tier MAVE-NN-Style GE: 5-Unit Monotonic NN + Robust Huber Loss
# =====================================================================
def fit_mavenn_mono_nn_single(X, y, n1, lam1, lam2, rng, K_units=5, huber_delta=0.5):
    """
    MAVE-NN-style flexible monotonic GE neural network with robust Huber noise:
      phi = b + X @ w
      g(phi) = a0 + sum_{m=1}^K softplus(c_m) * tanh(softplus(s_m) * phi + d_m)
    Strictly monotonic in phi (dg/dphi > 0 everywhere).
    Minimizes mean(Huber_delta(g(phi) - y)) + 0.5*(lam1 ||w1||^2 + lam2 ||w2||^2) + 1e-4*(||c||^2 + ||s||^2 + ||d||^2).
    """
    n, p = X.shape
    n2 = p - n1

    def obj_and_grad(params):
        a0 = params[0]
        c = params[1:1 + K_units]
        s = params[1 + K_units:1 + 2 * K_units]
        d = params[1 + 2 * K_units:1 + 3 * K_units]
        b = params[1 + 3 * K_units]
        w = params[2 + 3 * K_units:]

        sp_c = _softplus(c)
        sig_c = _sigmoid(c)
        sp_s = _softplus(s)
        sig_s = _sigmoid(s)

        phi = b + X @ w  # (n,)
        z = phi[:, None] * sp_s[None, :] + d[None, :]  # (n, K)
        th = np.tanh(z)
        sech2 = 1.0 - th * th
        yhat = a0 + th @ sp_c  # (n,)

        r = yhat - y
        abs_r = np.abs(r)
        quad = abs_r <= huber_delta
        huber_loss = np.where(quad, 0.5 * r * r, huber_delta * (abs_r - 0.5 * huber_delta))
        d_huber = np.where(quad, r, huber_delta * np.sign(r)) / n

        loss = float(np.mean(huber_loss))
        loss += 0.5 * lam1 * float(np.dot(w[:n1], w[:n1]))
        if n2 > 0:
            loss += 0.5 * lam2 * float(np.dot(w[n1:], w[n1:]))
        reg_nn = 1e-4
        loss += 0.5 * reg_nn * float(np.dot(c, c) + np.dot(s, s) + np.dot(d, d))

        g_a0 = float(np.sum(d_huber))
        g_c = (th.T @ d_huber) * sig_c + reg_nn * c
        # d(yhat)/dz = sp_c * sech2
        d_z = d_huber[:, None] * (sp_c[None, :] * sech2)  # (n, K)
        g_d = np.sum(d_z, axis=0) + reg_nn * d
        g_s = (d_z.T @ phi) * sig_s + reg_nn * s
        d_phi = d_z @ sp_s  # (n,)
        g_b = float(np.sum(d_phi))
        g_w = X.T @ d_phi
        g_w[:n1] += lam1 * w[:n1]
        if n2 > 0:
            g_w[n1:] += lam2 * w[n1:]

        grad = np.concatenate([[g_a0], g_c, g_s, g_d, [g_b], g_w])
        return loss, grad

    p0 = np.zeros(2 + 3 * K_units + p, dtype=np.float64)
    p0[0] = float(np.median(y))
    p0[1:1 + K_units] = rng.normal(-0.5, 0.3, size=K_units)
    p0[1 + K_units:1 + 2 * K_units] = rng.normal(0.0, 0.3, size=K_units)
    p0[1 + 2 * K_units:1 + 3 * K_units] = np.linspace(-1.5, 1.5, K_units) + rng.normal(0.0, 0.2, size=K_units)
    p0[1 + 3 * K_units] = rng.normal(0.0, 0.2)
    p0[2 + 3 * K_units:2 + 3 * K_units + n1] = rng.normal(0.0, 0.2, size=n1)
    if n2 > 0:
        p0[2 + 3 * K_units + n1:] = rng.normal(0.0, 0.05, size=n2)

    res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1e-9})
    return res.x, float(res.fun)


def predict_mavenn_mono_nn(params, X, K_units=5):
    a0 = params[0]
    c = params[1:1 + K_units]
    s = params[1 + K_units:1 + 2 * K_units]
    d = params[1 + 2 * K_units:1 + 3 * K_units]
    b = params[1 + 3 * K_units]
    w = params[2 + 3 * K_units:]
    phi = b + X @ w
    z = phi[:, None] * _softplus(s)[None, :] + d[None, :]
    return a0 + np.tanh(z) @ _softplus(c)


def fit_fair_ge_cv(X_tr, y_tr, n1, mode, y_min_norm, seed, n_restarts=5, k_folds=5):
    """Fair 1/n-scaled wide log grid (fixing V4 bug) for GE-Softplus & MAVE-NN Monotonic-NN."""
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)
    # 1/n-scaled regularization grid covering weak to strong penalties fairly at any sample size n
    grid = [(1e-2 / n, 1e-1 / n), (5e-2 / n, 5e-1 / n), (2e-1 / n, 2.0 / n), (1.0 / n, 8.0 / n)]

    best_cv = np.inf
    best_lams = grid[1]
    for lam1, lam2 in grid:
        fold_mse = 0.0
        for fi in range(k_folds):
            va_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            if mode == "softplus":
                pf, _ = fit_ge_softplus_single(X_tr[tr_idx], y_tr[tr_idx], n1, lam1, lam2, y_min_norm, rng)
                pred_va = predict_ge_softplus(pf, X_tr[va_idx], y_min_norm)
            else:
                pf, _ = fit_mavenn_mono_nn_single(X_tr[tr_idx], y_tr[tr_idx], n1, lam1, lam2, rng)
                pred_va = predict_mavenn_mono_nn(pf, X_tr[va_idx])
            fold_mse += float(np.sum((pred_va - y_tr[va_idx]) ** 2))
        if fold_mse < best_cv:
            best_cv = fold_mse
            best_lams = (lam1, lam2)

    lam1, lam2 = best_lams
    best_obj, best_p, all_p = np.inf, None, []
    for _ in range(n_restarts):
        if mode == "softplus":
            pr, obj = fit_ge_softplus_single(X_tr, y_tr, n1, lam1, lam2, y_min_norm, rng)
        else:
            pr, obj = fit_mavenn_mono_nn_single(X_tr, y_tr, n1, lam1, lam2, rng)
        all_p.append(pr)
        if obj < best_obj:
            best_obj, best_p = obj, pr
    return best_p, all_p


def run_benchmark_dataset(name, L, geno_to_y_raw, y_min_raw, floor_tol=1e-6, flip_bits=False,
                          layers=(0, 1, 2, 3, 4), obs_rates=None, n_trials=5):
    if flip_bits:
        geno_to_y_raw = {flip_geno(k): v for k, v in geno_to_y_raw.items()}
    geno_to_y_clean = {k: v for k, v in geno_to_y_raw.items() if not np.isnan(v)}

    solver = SparseEpiCensSolver(L, 2, layers)
    y_full_raw, valid_mask, layer_keys = build_layer_arrays(L, layers, geno_to_y_clean)

    all_keys = list(geno_to_y_clean.keys())
    X_all = np.array([[int(c) for c in s] for s in all_keys], dtype=np.float64)
    X_all_pair = build_pairwise_features(X_all)
    y_all_raw = np.array([geno_to_y_clean[s] for s in all_keys], dtype=np.float64)
    wt_all = X_all.sum(axis=1).astype(int)
    key_to_allidx = {s: i for i, s in enumerate(all_keys)}

    layer_X = {k: np.array([[int(c) for c in s] for s in layer_keys[k]], dtype=np.float64) for k in layers}
    layer_X_pair = {k: build_pairwise_features(layer_X[k]) for k in layers}

    methods = [
        "Epi-Cens Sym-H (V5)",
        "Sparse Epi-Cens (NEW)",
        "Sparse Epi-Cens+Iso (NEW)",
        "GE-Softplus (FairCV)",
        "MAVE-NN MonoNN+Huber",
        "Sparse Pairwise Lasso",
    ]
    res = {m: {"dt": [], "rmse_unc": [], "rmse_clp": [], "auroc": [], "rho_unseen": []} for m in methods}

    for seed in range(100, 100 + n_trials):
        rng = np.random.default_rng(seed)
        mask_obs, cens_mask = {}, {}
        train_all_mask = np.zeros(len(all_keys), dtype=bool)
        train_unc_vals, X_tr_2_list, y_tr_raw_list = [], [], []

        for k in layers:
            n_k = len(y_full_raw[k])
            mk = valid_mask[k] & (rng.random(n_k) < obs_rates[k])
            ck = mk & (y_full_raw[k] <= y_min_raw + floor_tol)
            mask_obs[k], cens_mask[k] = mk, ck
            unc_k = mk & (~ck)
            if unc_k.any():
                train_unc_vals.append(y_full_raw[k][unc_k])
            if mk.any():
                X_tr_2_list.append(layer_X_pair[k][mk])
                y_tr_raw_list.append(y_full_raw[k][mk])
                for idx in np.where(mk)[0]:
                    s = layer_keys[k][idx]
                    if s in key_to_allidx:
                        train_all_mask[key_to_allidx[s]] = True

        y_wt = float(y_full_raw[0][0]) if (valid_mask[0][0] and mask_obs[0][0]) else float(np.median(np.concatenate(train_unc_vals)))
        train_scale = max(float(np.std(np.concatenate(train_unc_vals))), 0.1)
        y_obs_norm = {k: np.where(valid_mask[k], (y_full_raw[k] - y_wt) / train_scale, 0.0) for k in layers}
        y_min_norm = (y_min_raw - y_wt) / train_scale

        X_tr_2 = np.vstack(X_tr_2_list)
        y_tr_raw = np.concatenate(y_tr_raw_list)
        y_tr_norm = (y_tr_raw - y_wt) / train_scale

        X_h2 = np.vstack([layer_X_pair[k][valid_mask[k] & (~mask_obs[k])] for k in (2, 3, 4)])
        y_true_h = np.concatenate([y_full_raw[k][valid_mask[k] & (~mask_obs[k])] for k in (2, 3, 4)])
        unc_h = y_true_h > y_min_raw + floor_tol

        unseen_ge2 = (wt_all >= 2) & (~train_all_mask)
        X_u1 = X_all[unseen_ge2]
        X_u2 = X_all_pair[unseen_ge2]
        y_u_true = y_all_raw[unseen_ge2]
        y_u_bin = y_u_true > y_min_raw + floor_tol

        def rec(m, dt, y_ph, y_pu):
            ru = float(np.sqrt(np.mean((y_ph[unc_h] - y_true_h[unc_h]) ** 2))) if unc_h.sum() > 2 else np.nan
            rc = float(np.sqrt(np.mean((np.maximum(y_ph, y_min_raw) - y_true_h) ** 2)))
            au = compute_auroc(y_u_bin, y_pu)
            rh = float(spearmanr(y_pu, y_u_true).statistic)
            res[m]["dt"].append(dt)
            res[m]["rmse_unc"].append(ru)
            res[m]["rmse_clp"].append(rc)
            res[m]["auroc"].append(au)
            res[m]["rho_unseen"].append(rh)

        # 1. V5 baseline (fixed, no L1)
        t0 = time.perf_counter()
        th_v5, _, _ = solver.fit_admm_sparse(
            y_obs_norm, mask_obs, cens_mask, y_min=y_min_norm,
            beta_h=3.0, lam1_l2=0.02, lam2_l2=0.15, lam2_l1=0.0, rho=2.0, alpha_relax=1.0, max_iter=1500
        )
        dt = (time.perf_counter() - t0) * 1000.0
        pr_v5 = solver.forward(th_v5)
        y_ph = np.concatenate([pr_v5[k][valid_mask[k] & (~mask_obs[k])] * train_scale + y_wt for k in (2, 3, 4)])
        y_pu = solver.predict_binary_matrix(th_v5, X_u1) * train_scale + y_wt
        rec("Epi-Cens Sym-H (V5)", dt, y_ph, y_pu)

        # 2. NEW: Sparse Epi-Cens (CV + Warm-Start + Over-Relaxed ADMM)
        t0 = time.perf_counter()
        th_sp, cfg, _ = fit_sparse_epicens_cv(solver, y_obs_norm, mask_obs, cens_mask, y_min_norm, seed + 500)
        dt_sp = (time.perf_counter() - t0) * 1000.0
        pr_sp = solver.forward(th_sp)
        y_ph_sp = np.concatenate([pr_sp[k][valid_mask[k] & (~mask_obs[k])] * train_scale + y_wt for k in (2, 3, 4)])
        y_pu_sp = solver.predict_binary_matrix(th_sp, X_u1) * train_scale + y_wt
        rec("Sparse Epi-Cens (NEW)", dt_sp, y_ph_sp, y_pu_sp)

        # 3. NEW: Sparse Epi-Cens + 1D Convex Isotonic Calibration (strictly fitted on training fold!)
        t1 = time.perf_counter()
        y_tr_pred_sp = np.concatenate([pr_sp[k][mask_obs[k]] * train_scale + y_wt for k in layers if mask_obs[k].any()])
        kx, ky = fit_isotonic_pava(y_tr_pred_sp, y_tr_raw)
        y_ph_iso = predict_isotonic(kx, ky, y_ph_sp)
        y_pu_iso = predict_isotonic(kx, ky, y_pu_sp)
        dt_iso = dt_sp + (time.perf_counter() - t1) * 1000.0
        rec("Sparse Epi-Cens+Iso (NEW)", dt_iso, y_ph_iso, y_pu_iso)

        # 4. FairCV GE-Softplus (MoCHI-style)
        t0 = time.perf_counter()
        bp_sp, _ = fit_fair_ge_cv(X_tr_2, y_tr_norm, L, "softplus", y_min_norm, seed + 2000, n_restarts=5)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = predict_ge_softplus(bp_sp, X_h2, y_min_norm) * train_scale + y_wt
        y_pu = predict_ge_softplus(bp_sp, X_u2, y_min_norm) * train_scale + y_wt
        rec("GE-Softplus (FairCV)", dt, y_ph, y_pu)

        # 5. Top-Tier MAVE-NN-Style 5-Unit Monotonic NN + Robust Huber Loss
        t0 = time.perf_counter()
        bp_nn, _ = fit_fair_ge_cv(X_tr_2, y_tr_norm, L, "mavenn", y_min_norm, seed + 3000, n_restarts=5)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = predict_mavenn_mono_nn(bp_nn, X_h2) * train_scale + y_wt
        y_pu = predict_mavenn_mono_nn(bp_nn, X_u2) * train_scale + y_wt
        rec("MAVE-NN MonoNN+Huber", dt, y_ph, y_pu)

        # 6. Sparse Pairwise Lasso
        t0 = time.perf_counter()
        b_l, w_l = fit_lasso_cv(X_tr_2, y_tr_norm, seed + 4000)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = (b_l + X_h2 @ w_l) * train_scale + y_wt
        y_pu = (b_l + X_u2 @ w_l) * train_scale + y_wt
        rec("Sparse Pairwise Lasso", dt, y_ph, y_pu)

    print(f"\n=== {name} ({n_trials} seeds, leak-free FairCV) ===")
    print(f"{'Method':26s} | {'ms':>6s} | {'RMSE_unc':>13s} | {'RMSE_clp':>13s} | {'AUROC(bind)':>13s}")
    print("-" * 82)
    for m in methods:
        s = res[m]
        au_str = f"{np.nanmean(s['auroc']):.4f}±{np.nanstd(s['auroc']):.4f}" if not np.all(np.isnan(s['auroc'])) else "     N/A     "
        print(f"{m:26s} | {np.mean(s['dt']):6.1f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | {au_str:>13s}")


if __name__ == "__main__":
    # First check MAVE-NN MonoNN analytic gradient!
    rng0 = np.random.default_rng(0)
    X0 = rng0.integers(0, 2, size=(15, 8)).astype(float)
    y0 = rng0.normal(size=15)
    # Quick gradient check via finite diff
    K_u = 5
    def _f(p):
        a0, c, s, d, b, w = p[0], p[1:6], p[6:11], p[11:16], p[16], p[17:]
        z = (b + X0 @ w)[:, None] * _softplus(s)[None, :] + d[None, :]
        r = a0 + np.tanh(z) @ _softplus(c) - y0
        ar = np.abs(r)
        hl = np.where(ar <= 0.5, 0.5*r*r, 0.5*(ar - 0.25))
        return float(np.mean(hl)) + 0.5*0.01*np.dot(w[:4], w[:4]) + 0.5*0.05*np.dot(w[4:], w[4:]) + 5e-5*(np.dot(c,c)+np.dot(s,s)+np.dot(d,d))
    def _g(p):
        a0, c, s, d, b, w = p[0], p[1:6], p[6:11], p[11:16], p[16], p[17:]
        spc, sigc, sps, sigs = _softplus(c), _sigmoid(c), _softplus(s), _sigmoid(s)
        phi = b + X0 @ w
        z = phi[:, None]*sps[None, :] + d[None, :]
        th = np.tanh(z); sech2 = 1.0 - th*th
        r = a0 + th @ spc - y0
        dh = np.where(np.abs(r) <= 0.5, r, 0.5*np.sign(r)) / len(y0)
        dz = dh[:, None]*(spc[None, :]*sech2)
        gw = X0.T @ (dz @ sps); gw[:4] += 0.01*w[:4]; gw[4:] += 0.05*w[4:]
        return np.concatenate([[np.sum(dh)], (th.T @ dh)*sigc + 1e-4*c, (dz.T @ phi)*sigs + 1e-4*s, np.sum(dz, axis=0) + 1e-4*d, [np.sum(dz @ sps)], gw])
    print(f"MAVE-NN MonoNN+Huber gradient check error: {check_grad(_f, _g, rng0.normal(size=25)):.3e}")

    df1 = pd.read_csv("data/cr9114.csv", dtype={"genotype": str})
    cr9114_h3 = dict(zip(df1["genotype"], df1["h3_mean"]))
    df2 = pd.read_csv("data/cr6261.csv", dtype={"genotype": str})
    cr6261_h1 = dict(zip(df2["genotype"], df2["h1_mean"]))
    df3 = pd.read_csv("data/omicron_ace2.tsv", sep="\t", dtype={"geno": str})
    df3["geno_pad"] = df3["geno"].str.zfill(15)
    omicron = dict(zip(df3["geno_pad"], df3["log10Kd"]))

    run_benchmark_dataset("1. CR9114-H3 @ 0.2% (132 obs, 89% floor)", 16, cr9114_h3, y_min_raw=6.0, flip_bits=True,
                          obs_rates={0: 1.0, 1: 1.0, 2: 0.35, 3: 0.10, 4: 0.01}, n_trials=5)
    run_benchmark_dataset("2. CR9114-H3 @ 0.6% (404 obs, 89% floor)", 16, cr9114_h3, y_min_raw=6.0, flip_bits=True,
                          obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, n_trials=5)
    run_benchmark_dataset("3. CR6261-H1 (129 obs, 11% floor, double-sat)", 11, cr6261_h1, y_min_raw=7.0, flip_bits=True,
                          obs_rates={0: 1.0, 1: 1.0, 2: 0.60, 3: 0.30, 4: 0.15}, n_trials=5)
    run_benchmark_dataset("4. Omicron BA.1 ACE2 (324 obs, 0% floor)", 15, omicron, y_min_raw=6.87, flip_bits=False,
                          obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, n_trials=5)
