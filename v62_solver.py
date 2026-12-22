"""
v6.2 Core Solvers:
  1. SparseEpiCensSolverV62:
     - Fixes ADMM dual residual to exact Boyd et al. (2011) norm ||rho * W^T (z^{t+1} - z^t)||_2.
     - Computes eps_dual using post-update dual variables u^{t+1} mapped through W^T.
     - Returns exact soft-thresholded sparse variable w2 for theta[2] when lam2_l1 > 0.
     - Tracks convergence flag so CV convergence rates are explicitly auditable.
  2. GE-Softplus ElasticNet (P2 ablation):
     - Adds smooth L1 (Charbonnier sqrt(w^2 + eps)) + L2 penalty on pairwise weights w2
       to isolate convex Boolean-lattice gains from L1 sparsity gains.
"""
import math
import numpy as np
from scipy.optimize import minimize
from run_all_real_benchmarks import SparseMultiLayerBooleanSolver
from gate1_global_epistasis import _softplus, _sigmoid, fit_ge_softplus_single, predict_ge_softplus
from benchmark_v6_upgraded_vs_top_ge import fit_mavenn_mono_nn_single, predict_mavenn_mono_nn


class SparseEpiCensSolverV62(SparseMultiLayerBooleanSolver):
    def fit_admm_sparse(self, y_obs, mask_obs, censored_mask=None, y_min=-3.0,
                        beta_h=3.0, lam1_l2=0.02, lam2_l2=0.05, lam2_l1=0.05,
                        rho=0.5, alpha_relax=1.6, max_iter=1500, eps_abs=1e-4, eps_rel=1e-3,
                        warm_state=None):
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
        n_pri = sum(math.comb(self.L, k) for k in self.layers) + (self.dims[2] if rho_w > 0 else 0)
        n_dual = sum(self.dims)
        sqrt_pri = math.sqrt(n_pri)
        sqrt_dual = math.sqrt(n_dual)
        l1_step = (lam2_l1 * beta_h) / rho_w if rho_w > 0 else 0.0

        iters_used = max_iter
        converged = False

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
            check = (it % 25 == 0)
            r_sq = p_sq = z_sq = 0.0
            if check:
                s_vec = [np.zeros(d) for d in self.dims]
                ut_vec = [np.zeros(d) for d in self.dims]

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

                dz = zk - z[k]
                z[k] = zk
                u[k] = u[k] + p_hat - zk  # post-update dual variable

                if check:
                    r_sq += float(np.sum((preds[k] - zk) ** 2))
                    p_sq += float(np.sum(preds[k] ** 2))
                    z_sq += float(np.sum(zk ** 2))
                    for r in range(min(self.R, k) + 1):
                        s_vec[r] += rho * (self.WT[(r, k)] @ dz)
                        ut_vec[r] += rho * (self.WT[(r, k)] @ u[k])

            if rho_w > 0.0:
                t2_hat = alpha_relax * theta[2] + (1.0 - alpha_relax) * w2
                vw = t2_hat + uw
                w2_new = np.sign(vw) * np.maximum(np.abs(vw) - l1_step, 0.0)
                dw = w2_new - w2
                w2 = w2_new
                uw = uw + t2_hat - w2  # post-update dual variable
                if check:
                    r_sq += float(np.sum((theta[2] - w2) ** 2))
                    p_sq += float(np.sum(theta[2] ** 2))
                    z_sq += float(np.sum(w2 ** 2))
                    s_vec[2] += rho_w * dw
                    ut_vec[2] += rho_w * uw

            if check:
                s_norm = math.sqrt(sum(float(np.sum(v * v)) for v in s_vec))
                ut_norm = math.sqrt(sum(float(np.sum(v * v)) for v in ut_vec))
                eps_pri = sqrt_pri * eps_abs + eps_rel * max(math.sqrt(p_sq), math.sqrt(z_sq))
                eps_dual = sqrt_dual * eps_abs + eps_rel * ut_norm
                if math.sqrt(r_sq) < eps_pri and s_norm < eps_dual:
                    iters_used = it
                    converged = True
                    break

        # Return exact soft-thresholded sparse variable w2 when L1 is active
        theta_out = [theta[0].copy(), theta[1].copy(), w2.copy() if rho_w > 0.0 else theta[2].copy()]
        state = {"z": z, "u": u, "w2": w2, "uw": uw, "converged": converged}
        return theta_out, iters_used, state


def fit_sparse_epicens_cv_v62(solver, y_obs_norm, mask_obs, cens_mask, y_min_norm, seed, k_folds=5):
    """Strictly leak-free 5-fold inner CV with density-scaled rho & exact Boyd et al. stopping."""
    rng = np.random.default_rng(seed)
    obs_entries = []
    total_slots = 0
    for k in solver.layers:
        total_slots += len(mask_obs[k])
        for idx in np.where(mask_obs[k])[0]:
            obs_entries.append((k, int(idx)))
    perm = rng.permutation(len(obs_entries))
    folds = np.array_split(perm, k_folds)

    obs_frac = len(obs_entries) / max(total_slots, 1)
    rho_cv = float(np.clip(2.5 * obs_frac * (k_folds - 1) / k_folds, 0.20, 1.50))
    rho_full = float(np.clip(2.5 * obs_frac, 0.25, 1.50))

    grid = [
        (0.15, 0.20),
        (0.10, 0.15),
        (0.05, 0.10),
        (0.02, 0.05),
        (0.01, 0.02),
        (0.10, 0.00),
    ]
    best_cv = np.inf
    best_cfg = grid[0]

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

    cv_total = 0
    cv_conv = 0
    for l2, l1 in grid:
        cv_err = 0.0
        for fi in range(k_folds):
            m_tr = fold_tr_masks[fi]
            c_tr = {k: cens_mask[k] & m_tr[k] for k in solver.layers}
            th, _, st = solver.fit_admm_sparse(
                y_obs_norm, m_tr, c_tr, y_min=y_min_norm,
                beta_h=3.0, lam1_l2=0.02, lam2_l2=l2, lam2_l1=l1,
                rho=rho_cv, alpha_relax=1.6, max_iter=1000,
                eps_abs=1e-4, eps_rel=1e-3, warm_state=None
            )
            cv_total += 1
            if st["converged"]:
                cv_conv += 1
            preds = solver.forward(th)
            for k, idx in fold_va_entries[fi]:
                yp = max(preds[k][idx], y_min_norm)
                cv_err += (yp - y_obs_norm[k][idx]) ** 2
        if cv_err < best_cv:
            best_cv = cv_err
            best_cfg = (l2, l1)

    l2, l1 = best_cfg
    th, iters, st_full = solver.fit_admm_sparse(
        y_obs_norm, mask_obs, cens_mask, y_min=y_min_norm,
        beta_h=3.0, lam1_l2=0.02, lam2_l2=l2, lam2_l1=l1,
        rho=rho_full, alpha_relax=1.6, max_iter=2000,
        eps_abs=1e-5, eps_rel=1e-4, warm_state=None
    )
    info = {
        "cfg": best_cfg,
        "iters": iters,
        "rho": round(rho_full, 2),
        "full_conv": st_full["converged"],
        "cv_conv_rate": cv_conv / max(cv_total, 1),
    }
    return th, info


# =====================================================================
# P2 Ablation: GE-Softplus with Elastic-Net (smooth L1 + L2 on w2)
# =====================================================================
def fit_ge_softplus_enet_single(X, y, n1, lam1_l2, lam2_l2, lam2_l1, y_min_norm, rng, eps_l1=1e-6):
    """
    GE-Softplus (identical parameterization to fit_ge_softplus_single) + smooth Elastic-Net L1 on w2:
      tau = softplus(a_tau) + 0.02
      yhat = y_min_norm + tau * softplus((phi - y_min_norm) / tau)
      loss = 0.5*mean((yhat - y)^2) + 0.5*lam1_l2*||w1||^2 + 0.5*lam2_l2*||w2||^2 + lam2_l1*sum(sqrt(w2^2 + eps_l1))
    """
    n, p = X.shape
    n2 = p - n1

    def obj_and_grad(params):
        a_tau = params[0]
        b = params[1]
        w = params[2:]
        tau = float(_softplus(a_tau)) + 0.02
        dtau_da = float(_sigmoid(a_tau))
        phi = b + X @ w
        z = (phi - y_min_norm) / tau
        sp_z = _softplus(z)
        sig_z = _sigmoid(z)
        yhat = y_min_norm + tau * sp_z
        resid = yhat - y

        loss = 0.5 * float(np.mean(resid * resid))
        loss += 0.5 * lam1_l2 * float(np.dot(w[:n1], w[:n1]))
        if n2 > 0:
            w2 = w[n1:]
            sq = np.sqrt(w2 * w2 + eps_l1)
            loss += 0.5 * lam2_l2 * float(np.dot(w2, w2)) + lam2_l1 * float(np.sum(sq))

        d_yhat = resid / n
        g_atau = float(np.sum(d_yhat * (sp_z - z * sig_z))) * dtau_da
        d_phi = d_yhat * sig_z
        g_b = float(np.sum(d_phi))
        g_w = X.T @ d_phi
        g_w[:n1] += lam1_l2 * w[:n1]
        if n2 > 0:
            g_w[n1:] += lam2_l2 * w2 + lam2_l1 * (w2 / sq)

        grad = np.empty_like(params)
        grad[0] = g_atau
        grad[1] = g_b
        grad[2:] = g_w
        return loss, grad

    p0 = np.zeros(2 + p, dtype=np.float64)
    p0[0] = rng.normal(-0.5, 0.3)
    p0[1] = rng.normal(0.0, 0.2)
    p0[2:2 + n1] = rng.normal(0.0, 0.2, size=n1)
    if n2 > 0:
        p0[2 + n1:] = rng.normal(0.0, 0.05, size=n2)

    res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1e-10})
    return res.x, float(res.fun)


def fit_fair_ge_cv_v62(X_tr, y_tr, n1, mode, y_min_norm, seed, n_restarts_cv=2, n_restarts_final=5, k_folds=5):
    """
    Fair 6-point wide 1/n-scaled CV for all GE baselines:
      - mode="softplus": standard L2 GE-Softplus
      - mode="softplus_enet": L1+L2 Elastic-Net GE-Softplus (P2 ablation)
      - mode="mavenn": 5-unit monotonic tanh NN + Huber loss
    Uses multi-start (n_restarts_cv=2) inside inner CV to guard non-convex models against bad local minima.
    """
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)

    if mode == "softplus_enet":
        # 6-point Elastic-Net grid scaled by 1/n (matching v6.2's 6-point budget)
        grid = [
            (2e-2 / n, 1.0 / n, 1.5 / n),
            (2e-2 / n, 0.5 / n, 0.8 / n),
            (2e-2 / n, 0.2 / n, 0.4 / n),
            (2e-2 / n, 0.1 / n, 0.15 / n),
            (2e-2 / n, 0.05 / n, 0.05 / n),
            (1e-1 / n, 1.0 / n, 0.0),
        ]
    else:
        grid = [
            (5e-3 / n, 5e-2 / n),
            (2e-2 / n, 2e-1 / n),
            (1e-1 / n, 1.0 / n),
            (4e-1 / n, 4.0 / n),
            (1.5 / n, 12.0 / n),
            (5.0 / n, 30.0 / n),
        ]

    best_cv = np.inf
    best_idx = 2
    for gi, cfg in enumerate(grid):
        fold_mse = 0.0
        for fi in range(k_folds):
            va_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            best_f_obj, pf = np.inf, None
            for _ in range(n_restarts_cv):
                if mode == "softplus":
                    p_try, o_try = fit_ge_softplus_single(X_tr[tr_idx], y_tr[tr_idx], n1, cfg[0], cfg[1], y_min_norm, rng)
                elif mode == "softplus_enet":
                    p_try, o_try = fit_ge_softplus_enet_single(X_tr[tr_idx], y_tr[tr_idx], n1, cfg[0], cfg[1], cfg[2], y_min_norm, rng)
                else:
                    p_try, o_try = fit_mavenn_mono_nn_single(X_tr[tr_idx], y_tr[tr_idx], n1, cfg[0], cfg[1], rng)
                if o_try < best_f_obj:
                    best_f_obj, pf = o_try, p_try
            if mode in ("softplus", "softplus_enet"):
                pred_va = predict_ge_softplus(pf, X_tr[va_idx], y_min_norm)
            else:
                pred_va = np.maximum(predict_mavenn_mono_nn(pf, X_tr[va_idx]), y_min_norm)
            fold_mse += float(np.sum((pred_va - y_tr[va_idx]) ** 2))
        if fold_mse < best_cv:
            best_cv = fold_mse
            best_idx = gi

    cfg = grid[best_idx]
    best_obj, best_p = np.inf, None
    for _ in range(n_restarts_final):
        if mode == "softplus":
            pr, obj = fit_ge_softplus_single(X_tr, y_tr, n1, cfg[0], cfg[1], y_min_norm, rng)
        elif mode == "softplus_enet":
            pr, obj = fit_ge_softplus_enet_single(X_tr, y_tr, n1, cfg[0], cfg[1], cfg[2], y_min_norm, rng)
        else:
            pr, obj = fit_mavenn_mono_nn_single(X_tr, y_tr, n1, cfg[0], cfg[1], rng)
        if obj < best_obj:
            best_obj, best_p = obj, pr
    return best_p, best_idx
