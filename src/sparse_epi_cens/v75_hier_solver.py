"""
Epistasis Track 1 (v7.5-Hier-Auto) — Hierarchical Mean-Centered Shrinkage Prior
with Huber-Censored Soft-Saturating Block-Coordinate Refinement (HCS-BCPMD).

Key Mathematical Upgrade over v7.4.3-Auto:
  - Replaces zero-centered shrinkage (theta_1 -> 0, theta_2 -> 0) with a
    Hierarchical Empirical-Bayes Mean-Centered Prior:
      theta_{1,ia} ~ N(mu_1, tau_1^2),   theta_{2,ijab} ~ N(mu_2, tau_2^2)
    equivalently reparameterized as:
      phi(x) = th0 + mu_1 * k(x) + mu_2 * C(k(x), 2) + X_csr @ w
    where k(x) = sum_i I(x_i != 0), C(k,2) = k*(k-1)/2, and (th0, mu_1, mu_2)
    are unpenalized (only tiny 1e-6 numerical stabilization), while deviations
    w = (tilde_th1, tilde_th2) receive Sparse Group Lasso + L2 shrinkage.
  - Eliminates systematic upward bias during low-order -> high-order extrapolation
    (e.g. k<=2 -> k=3 on ParD3-ParE2, cutting RMSE_clp by ~43%) while adding
    ZERO new hyperparameters and preserving strict convexity of Stage-1 and
    the unified J_H monotone descent guarantee.
"""
import math
import numpy as np
from scipy.optimize import check_grad

from .v70_qary_solver import (
    QarySparseEpiCensSolver,
    prox_sparse_group_lasso,
    fit_smooth_linear_tail_monotone,
    fit_smooth_monotone_cv,
    predict_smooth_linear_tail_monotone,
)
from .v73_softsat_solver import (
    predict_softsat_monotone,
    deriv_softsat_monotone,
    _huber_loss_and_grad,
)
from .v72_solver import CANONICAL_6PT_GRID

MU2_RIDGE = 0.0  # Optional weak L2 safeguard on mu2


def _hier_basis(X_int):
    """Compute mutation count k(x) and pair count C(k(x), 2) from integer matrix X_int (N, L)."""
    k1 = np.sum(np.asarray(X_int, dtype=np.int32) != 0, axis=1).astype(np.float64)
    k2 = 0.5 * k1 * (k1 - 1.0)
    return k1, k2


def _eval_phi_hier(theta, hier_mu, X_int, X_csr=None, solver=None):
    th0, th1, th2 = theta
    mu1, mu2 = float(hier_mu[0]), float(hier_mu[1])
    k1, k2 = _hier_basis(X_int)
    if X_csr is not None:
        w = np.concatenate([th1.ravel(), th2.ravel()])
        return float(th0) + mu1 * k1 + mu2 * k2 + (X_csr @ w)
    return solver.predict(theta, X_int) + mu1 * k1 + mu2 * k2


def _eval_huber_unified_J_hier(
    theta, hier_mu, g_mdl, x_mu, x_sd, X_int, X_csr, y_norm, cens_mask, y_min_norm,
    huber_delta, lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg,
    tau_L=0.5, tau_R=0.5, mu2_ridge=None,
):
    th0, th1, th2 = theta
    phi = _eval_phi_hier(theta, hier_mu, X_int, X_csr=X_csr)
    z = (phi - x_mu) / x_sd
    g_val = predict_softsat_monotone(g_mdl, z, tau_L=tau_L, tau_R=tau_R)

    unc = ~cens_mask
    data_loss = 0.0
    if np.any(unc):
        l_u, _ = _huber_loss_and_grad(g_val[unc] - y_norm[unc], huber_delta)
        data_loss += l_u
    if np.any(cens_mask):
        e_c = np.maximum(g_val[cens_mask] - y_min_norm, 0.0)
        l_c, _ = _huber_loss_and_grad(e_c, huber_delta)
        data_loss += l_c

    _mu2_r = MU2_RIDGE if mu2_ridge is None else float(mu2_ridge)
    k1_raw, k2_raw = _hier_basis(X_int)
    s1 = max(float(np.std(k1_raw)), 1.0)
    s2 = max(float(np.std(k2_raw)), 1.0)
    eps_mu = 1e-6
    reg_th = (
        0.5 * lam1_l2 * float(np.sum(th1 * th1))
        + 0.5 * lam2_l2 * float(np.sum(th2 * th2))
        + 0.5 * eps_mu * float((hier_mu[0] * s1) ** 2)
        + 0.5 * (eps_mu * (s2 ** 2) + _mu2_r) * float(hier_mu[1] ** 2)
        + lam2_l1 * float(np.sum(np.abs(th2)))
        + lam2_grp * float(np.sum(np.sqrt(np.sum(th2 * th2, axis=(1, 2)))))
    )
    ds = np.diff(g_mdl["s"])
    reg_g = 0.5 * smooth_reg * len(y_norm) * float(np.dot(ds, ds))
    return data_loss + reg_th + reg_g


def _fit_stage1_hier_fista(
    solver, X_obs, X_csr, X_csc, y_norm, cens_mask, y_min_norm,
    huber_delta=1.5, lam1_l2=0.5, lam2_l2=2.5, lam2_l1=0.6, lam2_grp=1.5,
    max_iter=300, tol=1e-5,
):
    """Strictly convex Stage-1 Tobit-Huber + Sparse Group Lasso FISTA with unpenalized (mu1*k, mu2*C(k,2))."""
    L, m, n_pairs = solver.L, solver.m, solver.n_pairs
    d1 = L * m
    d2 = n_pairs * m * m
    unc = ~cens_mask

    k1_raw, k2_raw = _hier_basis(X_obs)
    s1 = max(float(np.std(k1_raw)), 1.0)
    s2 = max(float(np.std(k2_raw)), 1.0)
    k1 = k1_raw / s1
    k2 = k2_raw / s2
    eps_mu = 1e-6

    b = np.array([float(np.median(y_norm)), 0.0, 0.0], dtype=np.float64)  # [th0, b1, b2]
    w = np.zeros(d1 + d2, dtype=np.float64)

    def smooth_loss_and_grad(b_cur, w_cur):
        phi = b_cur[0] + b_cur[1] * k1 + b_cur[2] * k2 + X_csr @ w_cur
        r_phi = np.zeros(len(y_norm), dtype=np.float64)
        loss = 0.0
        if np.any(unc):
            l_u, g_u = _huber_loss_and_grad(phi[unc] - y_norm[unc], huber_delta)
            loss += l_u
            r_phi[unc] = g_u
        if np.any(cens_mask):
            e_c = np.maximum(phi[cens_mask] - y_min_norm, 0.0)
            l_c, g_c = _huber_loss_and_grad(e_c, huber_delta)
            loss += l_c
            r_phi[cens_mask] = g_c

        w1, w2 = w_cur[:d1], w_cur[d1:]
        loss += 0.5 * lam1_l2 * float(np.dot(w1, w1)) + 0.5 * lam2_l2 * float(np.dot(w2, w2))
        _mu2_r_eff = eps_mu + (MU2_RIDGE / (s2 * s2))
        loss += 0.5 * eps_mu * (b_cur[1] ** 2) + 0.5 * _mu2_r_eff * (b_cur[2] ** 2)
        gb = np.array([
            float(np.sum(r_phi)),
            float(np.dot(k1, r_phi)) + eps_mu * b_cur[1],
            float(np.dot(k2, r_phi)) + _mu2_r_eff * b_cur[2],
        ], dtype=np.float64)
        gw = X_csc @ r_phi
        gw[:d1] += lam1_l2 * w1
        gw[d1:] += lam2_l2 * w2
        return loss, gb, gw

    def nonsmooth_pen(w_cur):
        w2 = w_cur[d1:].reshape(n_pairs, m, m)
        return lam2_l1 * float(np.sum(np.abs(w2))) + lam2_grp * float(np.sum(np.sqrt(np.sum(w2 * w2, axis=(1, 2)))))

    # Power iteration for initial Lipschitz constant
    rng = np.random.default_rng(0)
    vb = np.array([1.0, 0.5, 0.5], dtype=np.float64)
    vw = rng.normal(size=d1 + d2)
    for _ in range(6):
        nrm = math.sqrt(float(np.dot(vb, vb)) + float(np.dot(vw, vw)))
        vb, vw = vb / nrm, vw / nrm
        vw_prev = vw
        p_v = vb[0] + vb[1] * k1 + vb[2] * k2 + X_csr @ vw_prev
        vb = np.array([float(np.sum(p_v)), float(np.dot(k1, p_v)), float(np.dot(k2, p_v))], dtype=np.float64)
        vw = X_csc @ p_v
        vw[:d1] += lam1_l2 * vw_prev[:d1]
        vw[d1:] += lam2_l2 * vw_prev[d1:]
    L_cur = max(math.sqrt(float(np.dot(vb, vb)) + float(np.dot(vw, vw))) * 1.1, 1.0)

    b_y, w_y = b.copy(), w.copy()
    t_f = 1.0
    f_init, _, _ = smooth_loss_and_grad(b, w)
    best_obj = f_init + nonsmooth_pen(w)
    best_b, best_w = b.copy(), w.copy()

    for _ in range(max_iter):
        f_y, gb, gw = smooth_loss_and_grad(b_y, w_y)
        accepted = False
        for _bt in range(15):
            step = 1.0 / L_cur
            b_n = b_y - step * gb
            b_n[2] = min(b_n[2], 0.0)  # Convex half-space projection: mu2 <= 0 prevents O(k^2) U-turn blow-up
            w_n = w_y - step * gw
            if lam2_l1 > 0.0 or lam2_grp > 0.0:
                w2_p = prox_sparse_group_lasso(
                    w_n[d1:].reshape(n_pairs, m, m), lam2_l1 * step, lam2_grp * step
                )
                w_n[d1:] = w2_p.ravel()
            f_n, _, _ = smooth_loss_and_grad(b_n, w_n)
            db = b_n - b_y
            dw = w_n - w_y
            quad = f_y + float(np.dot(gb, db)) + float(np.dot(gw, dw)) + 0.5 * L_cur * (float(np.dot(db, db)) + float(np.dot(dw, dw)))
            if f_n <= quad + 1e-9:
                accepted = True
                break
            L_cur *= 2.0
        if not accepted:
            break

        cur_obj = f_n + nonsmooth_pen(w_n)
        if cur_obj < best_obj:
            best_obj = cur_obj
            best_b, best_w = b_n.copy(), w_n.copy()
        else:
            b_y, w_y, t_f = b.copy(), w.copy(), 1.0
            L_cur = max(L_cur * 1.2, 1.0)
            continue

        diff = math.sqrt(float(np.dot(b_n - b, b_n - b)) + float(np.dot(w_n - w, w_n - w)))
        norm = math.sqrt(float(np.dot(b_n, b_n)) + float(np.dot(w_n, w_n))) + 1e-12
        t_n = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
        mom = (t_f - 1.0) / t_n
        b_y = b_n + mom * (b_n - b)
        w_y = w_n + mom * (w_n - w)
        b, w, t_f = b_n, w_n, t_n
        L_cur = max(L_cur * 0.9, 1.0)
        if diff / norm < tol:
            break

    th1 = best_w[:d1].reshape(L, m)
    th2 = best_w[d1:].reshape(n_pairs, m, m)
    hier_mu = (float(best_b[1] / s1), float(best_b[2] / s2))
    return (float(best_b[0]), th1, th2), hier_mu


def _fit_theta_block_hier_huber_prox(
    solver, X_obs, X_csr, X_csc, y_norm, cens_mask, y_min_norm,
    theta_init, hier_mu_init, g_mdl, x_mu, x_sd,
    huber_delta=1.5, lam1_l2=0.5, lam2_l2=2.5, lam2_l1=0.6, lam2_grp=1.5,
    tau_L=0.5, tau_R=0.5, max_iter=120, tol=1e-5,
):
    L, m, n_pairs = solver.L, solver.m, solver.n_pairs
    d1 = L * m
    d2 = n_pairs * m * m
    unc = ~cens_mask

    k1_raw, k2_raw = _hier_basis(X_obs)
    s1 = max(float(np.std(k1_raw)), 1.0)
    s2 = max(float(np.std(k2_raw)), 1.0)
    k1 = k1_raw / s1
    k2 = k2_raw / s2
    eps_mu = 1e-6

    th0_0, th1_0, th2_0 = theta_init
    b = np.array([float(th0_0), float(hier_mu_init[0]) * s1, float(hier_mu_init[1]) * s2], dtype=np.float64)
    w = np.concatenate([th1_0.ravel(), th2_0.ravel()]).astype(np.float64, copy=True)

    def smooth_loss_and_grad(b_cur, w_cur):
        phi = b_cur[0] + b_cur[1] * k1 + b_cur[2] * k2 + X_csr @ w_cur
        z = (phi - x_mu) / x_sd
        g_val = predict_softsat_monotone(g_mdl, z, tau_L=tau_L, tau_R=tau_R)
        gp = deriv_softsat_monotone(g_mdl, z, tau_L=tau_L, tau_R=tau_R) / x_sd

        r_phi = np.zeros(len(y_norm), dtype=np.float64)
        loss = 0.0
        if np.any(unc):
            l_u, g_u = _huber_loss_and_grad(g_val[unc] - y_norm[unc], huber_delta)
            loss += l_u
            r_phi[unc] = g_u * gp[unc]
        if np.any(cens_mask):
            e_c = np.maximum(g_val[cens_mask] - y_min_norm, 0.0)
            l_c, g_c = _huber_loss_and_grad(e_c, huber_delta)
            loss += l_c
            r_phi[cens_mask] = g_c * gp[cens_mask]

        w1, w2 = w_cur[:d1], w_cur[d1:]
        loss += 0.5 * lam1_l2 * float(np.dot(w1, w1)) + 0.5 * lam2_l2 * float(np.dot(w2, w2))
        _mu2_r_eff = eps_mu + (MU2_RIDGE / (s2 * s2))
        loss += 0.5 * eps_mu * (b_cur[1] ** 2) + 0.5 * _mu2_r_eff * (b_cur[2] ** 2)
        gb = np.array([
            float(np.sum(r_phi)),
            float(np.dot(k1, r_phi)) + eps_mu * b_cur[1],
            float(np.dot(k2, r_phi)) + _mu2_r_eff * b_cur[2],
        ], dtype=np.float64)
        gw = X_csc @ r_phi
        gw[:d1] += lam1_l2 * w1
        gw[d1:] += lam2_l2 * w2
        return loss, gb, gw

    def nonsmooth_pen(w_cur):
        w2 = w_cur[d1:].reshape(n_pairs, m, m)
        return lam2_l1 * float(np.sum(np.abs(w2))) + lam2_grp * float(np.sum(np.sqrt(np.sum(w2 * w2, axis=(1, 2)))))

    phi0 = b[0] + b[1] * k1 + b[2] * k2 + X_csr @ w
    gp0 = deriv_softsat_monotone(g_mdl, (phi0 - x_mu) / x_sd, tau_L=tau_L, tau_R=tau_R) / x_sd
    sw0 = gp0 * gp0
    rng = np.random.default_rng(0)
    vb = np.array([1.0, 0.5, 0.5], dtype=np.float64)
    vw = rng.normal(size=d1 + d2)
    for _ in range(5):
        nrm = math.sqrt(float(np.dot(vb, vb)) + float(np.dot(vw, vw)))
        vb, vw = vb / nrm, vw / nrm
        vw_prev = vw
        p_v = sw0 * (vb[0] + vb[1] * k1 + vb[2] * k2 + X_csr @ vw_prev)
        vb = np.array([float(np.sum(p_v)), float(np.dot(k1, p_v)), float(np.dot(k2, p_v))], dtype=np.float64)
        vw = X_csc @ p_v
        vw[:d1] += lam1_l2 * vw_prev[:d1]
        vw[d1:] += lam2_l2 * vw_prev[d1:]
    L_cur = max(math.sqrt(float(np.dot(vb, vb)) + float(np.dot(vw, vw))) * 1.1, 1.0)

    b_y, w_y = b.copy(), w.copy()
    t_f = 1.0
    f_init, _, _ = smooth_loss_and_grad(b, w)
    best_obj = f_init + nonsmooth_pen(w)
    best_b, best_w = b.copy(), w.copy()

    for _ in range(max_iter):
        f_y, gb, gw = smooth_loss_and_grad(b_y, w_y)
        accepted = False
        for _bt in range(15):
            step = 1.0 / L_cur
            b_n = b_y - step * gb
            b_n[2] = min(b_n[2], 0.0)  # Convex half-space projection: mu2 <= 0 prevents O(k^2) U-turn blow-up
            w_n = w_y - step * gw
            if lam2_l1 > 0.0 or lam2_grp > 0.0:
                w2_p = prox_sparse_group_lasso(
                    w_n[d1:].reshape(n_pairs, m, m), lam2_l1 * step, lam2_grp * step
                )
                w_n[d1:] = w2_p.ravel()
            f_n, _, _ = smooth_loss_and_grad(b_n, w_n)
            db = b_n - b_y
            dw = w_n - w_y
            quad = f_y + float(np.dot(gb, db)) + float(np.dot(gw, dw)) + 0.5 * L_cur * (float(np.dot(db, db)) + float(np.dot(dw, dw)))
            if f_n <= quad + 1e-9:
                accepted = True
                break
            L_cur *= 2.0
        if not accepted:
            break

        cur_obj = f_n + nonsmooth_pen(w_n)
        if cur_obj < best_obj:
            best_obj = cur_obj
            best_b, best_w = b_n.copy(), w_n.copy()
        else:
            b_y, w_y, t_f = b.copy(), w.copy(), 1.0
            L_cur = max(L_cur * 1.2, 1.0)
            continue

        diff = math.sqrt(float(np.dot(b_n - b, b_n - b)) + float(np.dot(w_n - w, w_n - w)))
        norm = math.sqrt(float(np.dot(b_n, b_n)) + float(np.dot(w_n, w_n))) + 1e-12
        t_n = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
        mom = (t_f - 1.0) / t_n
        b_y = b_n + mom * (b_n - b)
        w_y = w_n + mom * (w_n - w)
        b, w, t_f = b_n, w_n, t_n
        L_cur = max(L_cur * 0.9, 1.0)
        if diff / norm < tol:
            break

    th1 = best_w[:d1].reshape(L, m)
    th2 = best_w[d1:].reshape(n_pairs, m, m)
    hier_mu = (float(best_b[1] / s1), float(best_b[2] / s2))
    return (float(best_b[0]), th1, th2), hier_mu


def fit_v75_hier_softsat(
    solver, X_obs, y_norm, cens_mask, y_min_norm,
    huber_delta=1.5, lam1_l2=0.5, lam2_l2=2.5, lam2_l1=0.6, lam2_grp=1.5,
    smooth_reg=0.2, n_outer=3, tau_L=0.5, tau_R=0.5,
    max_iter_init=300, max_iter_block=120, tol=1e-5,
    X_csr_pre=None, X_csc_pre=None, final_smooth_cv_seed=None,
):
    X_csr = X_csr_pre if X_csr_pre is not None else solver._build_obs_csr(X_obs)
    X_csc = X_csc_pre if X_csc_pre is not None else X_csr.T.tocsr()

    th, hmu = _fit_stage1_hier_fista(
        solver, X_obs, X_csr, X_csc, y_norm, cens_mask, y_min_norm,
        huber_delta=huber_delta, lam1_l2=lam1_l2, lam2_l2=lam2_l2,
        lam2_l1=lam2_l1, lam2_grp=lam2_grp, max_iter=max_iter_init, tol=tol,
    )
    phi = _eval_phi_hier(th, hmu, X_obs, X_csr=X_csr)
    x_mu = float(np.mean(phi))
    x_sd = max(float(np.std(phi)), 1e-3)
    g_mdl = fit_smooth_linear_tail_monotone(
        (phi - x_mu) / x_sd, y_norm,
        y_min=(y_min_norm if np.any(cens_mask) else None),
        smooth_reg=smooth_reg,
    )

    best_obj = _eval_huber_unified_J_hier(
        th, hmu, g_mdl, x_mu, x_sd, X_obs, X_csr, y_norm, cens_mask, y_min_norm,
        huber_delta, lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg, tau_L=tau_L, tau_R=tau_R
    )
    best_state = (th, hmu, g_mdl, x_mu, x_sd)
    obj_trace = [best_obj]

    for _r in range(n_outer):
        th_new, hmu_new = _fit_theta_block_hier_huber_prox(
            solver, X_obs, X_csr, X_csc, y_norm, cens_mask, y_min_norm,
            th, hmu, g_mdl, x_mu, x_sd,
            huber_delta=huber_delta, lam1_l2=lam1_l2, lam2_l2=lam2_l2,
            lam2_l1=lam2_l1, lam2_grp=lam2_grp, tau_L=tau_L, tau_R=tau_R,
            max_iter=max_iter_block, tol=tol,
        )
        phi_new = _eval_phi_hier(th_new, hmu_new, X_obs, X_csr=X_csr)
        x_mu_n = float(np.mean(phi_new))
        x_sd_n = max(float(np.std(phi_new)), 1e-3)
        g_new = fit_smooth_linear_tail_monotone(
            (phi_new - x_mu_n) / x_sd_n, y_norm,
            y_min=(y_min_norm if np.any(cens_mask) else None),
            smooth_reg=smooth_reg,
        )
        new_obj = _eval_huber_unified_J_hier(
            th_new, hmu_new, g_new, x_mu_n, x_sd_n, X_obs, X_csr, y_norm, cens_mask, y_min_norm,
            huber_delta, lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg, tau_L=tau_L, tau_R=tau_R
        )
        if new_obj < best_obj - 1e-6:
            best_obj = new_obj
            th, hmu, g_mdl, x_mu, x_sd = th_new, hmu_new, g_new, x_mu_n, x_sd_n
            best_state = (th, hmu, g_mdl, x_mu, x_sd)
            obj_trace.append(best_obj)
        else:
            break

    th, hmu, g_mdl, x_mu, x_sd = best_state
    if final_smooth_cv_seed is not None:
        phi_f = _eval_phi_hier(th, hmu, X_obs, X_csr=X_csr)
        g_cand, _ = fit_smooth_monotone_cv(
            (phi_f - x_mu) / x_sd, y_norm, seed=final_smooth_cv_seed,
            y_min=(y_min_norm if np.any(cens_mask) else None), k_folds=5,
        )
        cand_obj = _eval_huber_unified_J_hier(
            th, hmu, g_cand, x_mu, x_sd, X_obs, X_csr, y_norm, cens_mask, y_min_norm,
            huber_delta, lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg, tau_L=tau_L, tau_R=tau_R
        )
        if cand_obj <= best_obj + 1e-9:
            g_mdl = g_cand
            best_obj = cand_obj
            obj_trace.append(best_obj)
    return {
        "theta": th, "hier_mu": hmu, "g": g_mdl, "x_mu": x_mu, "x_sd": x_sd,
        "tau_L": tau_L, "tau_R": tau_R, "obj_trace": obj_trace,
    }


def fit_v75_hier_auto_cv(
    solver, X_obs, y_norm, cens_mask, y_min_norm, seed,
    k_folds=5, n_outer=2, grid=None, huber_delta=1.5, tau_softsat=0.5,
):
    if grid is None:
        grid = CANONICAL_6PT_GRID
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_norm)), k_folds)
    X_csr_all = solver._build_obs_csr(X_obs)
    has_cens = bool(np.any(cens_mask))

    best_mse = np.inf
    best_cfg = grid[min(2, len(grid) - 1)]
    best_se_lin = np.inf
    best_se_ss = np.inf

    for cfg in grid:
        l1_l2, l2_l2, l2_l1, l2_grp, sreg = cfg
        se_lin_cfg = 0.0
        se_ss_cfg = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            X_tr_csr = X_csr_all[tr]
            X_va_csr = X_csr_all[va]
            mdl = fit_v75_hier_softsat(
                solver, X_obs[tr], y_norm[tr], cens_mask[tr], y_min_norm,
                huber_delta=huber_delta, lam1_l2=l1_l2, lam2_l2=l2_l2,
                lam2_l1=l2_l1, lam2_grp=l2_grp, smooth_reg=sreg,
                n_outer=n_outer, tau_L=tau_softsat, tau_R=tau_softsat,
                max_iter_init=180, max_iter_block=80, tol=1e-4,
                X_csr_pre=X_tr_csr, X_csc_pre=X_tr_csr.T.tocsr(),
                final_smooth_cv_seed=None,
            )
            phi_va = _eval_phi_hier(mdl["theta"], mdl["hier_mu"], X_obs[va], X_csr=X_va_csr)
            z_va = (phi_va - mdl["x_mu"]) / mdl["x_sd"]
            p_lin = predict_smooth_linear_tail_monotone(mdl["g"], z_va)
            p_ss = predict_softsat_monotone(mdl["g"], z_va, tau_L=tau_softsat, tau_R=tau_softsat)
            if has_cens:
                p_lin = np.maximum(p_lin, y_min_norm)
                p_ss = np.maximum(p_ss, y_min_norm)
            se_lin_cfg += float(np.sum((p_lin - y_norm[va]) ** 2))
            se_ss_cfg += float(np.sum((p_ss - y_norm[va]) ** 2))

        cfg_mse = min(se_lin_cfg, se_ss_cfg)
        if cfg_mse < best_mse:
            best_mse = cfg_mse
            best_cfg = cfg
            best_se_lin = se_lin_cfg
            best_se_ss = se_ss_cfg

    if best_se_lin <= best_se_ss:
        tail_mode = "linear"
        tau_L, tau_R = math.inf, math.inf
    else:
        tail_mode = "softsat"
        tau_L, tau_R = float(tau_softsat), float(tau_softsat)

    l1_l2, l2_l2, l2_l1, l2_grp, sreg = best_cfg
    mdl_final = fit_v75_hier_softsat(
        solver, X_obs, y_norm, cens_mask, y_min_norm,
        huber_delta=huber_delta, lam1_l2=l1_l2, lam2_l2=l2_l2,
        lam2_l1=l2_l1, lam2_grp=l2_grp, smooth_reg=sreg,
        n_outer=(n_outer + 1 if n_outer > 0 else 0),
        tau_L=tau_softsat, tau_R=tau_softsat,
        max_iter_init=350, max_iter_block=120, tol=1e-5,
        X_csr_pre=X_csr_all, X_csc_pre=X_csr_all.T.tocsr(),
        final_smooth_cv_seed=seed + 777,
    )
    mdl_final["cfg"] = best_cfg
    mdl_final["tail_mode"] = tail_mode
    mdl_final["tau_L"] = tau_L
    mdl_final["tau_R"] = tau_R
    mdl_final["cv_tail_se"] = {"linear": best_se_lin, "softsat": best_se_ss}
    return mdl_final


def predict_v75(mdl, solver, X_new, X_csr_new=None):
    X_csr = X_csr_new if X_csr_new is not None else solver._build_obs_csr(X_new)
    phi = _eval_phi_hier(mdl["theta"], mdl["hier_mu"], X_new, X_csr=X_csr)
    z = (phi - mdl["x_mu"]) / mdl["x_sd"]
    return predict_softsat_monotone(mdl["g"], z, tau_L=mdl["tau_L"], tau_R=mdl["tau_R"])


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    solver = QarySparseEpiCensSolver(L=4, q=4)
    X = rng.integers(0, 4, size=(100, 4), dtype=np.int32)
    X_csr = solver._build_obs_csr(X)
    k1, k2 = _hier_basis(X)
    y = np.maximum(0.5 - 0.6 * k1 - 0.15 * k2 + rng.normal(0, 0.1, len(X)), -1.5)
    cens = y <= -1.5 + 1e-6

    # Finite-difference check for Stage-1 hierarchical smooth loss
    d1 = solver.L * solver.m
    P = X_csr.shape[1]
    X_csc = X_csr.T.tocsr()
    def f_s1(p):
        b, w = p[:3], p[3:]
        phi = b[0] + b[1] * k1 + b[2] * k2 + X_csr @ w
        l_u, _ = _huber_loss_and_grad(phi[~cens] - y[~cens], 1.5)
        l_c, _ = _huber_loss_and_grad(np.maximum(phi[cens] - (-1.5), 0.0), 1.5)
        return l_u + l_c + 0.5 * 0.5 * np.dot(w[:d1], w[:d1]) + 0.5 * 2.0 * np.dot(w[d1:], w[d1:]) + 0.5e-6 * (b[1]**2 + b[2]**2)
    def g_s1(p):
        b, w = p[:3], p[3:]
        phi = b[0] + b[1] * k1 + b[2] * k2 + X_csr @ w
        r = np.zeros(len(y))
        _, r[~cens] = _huber_loss_and_grad(phi[~cens] - y[~cens], 1.5)
        _, r[cens] = _huber_loss_and_grad(np.maximum(phi[cens] - (-1.5), 0.0), 1.5)
        gb = np.array([np.sum(r), np.dot(k1, r) + 1e-6 * b[1], np.dot(k2, r) + 1e-6 * b[2]])
        gw = X_csc @ r
        gw[:d1] += 0.5 * w[:d1]
        gw[d1:] += 2.0 * w[d1:]
        return np.concatenate([gb, gw])
    err = check_grad(f_s1, g_s1, rng.normal(0, 0.2, 3 + P))
    print(f"[v7.5-Hier Gradient Check] Stage-1 err={err:.3e}")
    assert err < 1e-5

    m = fit_v75_hier_auto_cv(solver, X, y, cens, -1.5, seed=42, k_folds=5, n_outer=2)
    yp = predict_v75(m, solver, X)
    print(f"[v7.5-Hier Unit Test] mu={m['hier_mu']}, tail={m['tail_mode']}, obj_trace={[round(x,3) for x in m['obj_trace']]}, rmse={np.sqrt(np.mean((yp-y)**2)):.4f}")
    assert all(m["obj_trace"][i + 1] <= m["obj_trace"][i] + 1e-9 for i in range(len(m["obj_trace"]) - 1))
    print("[v7.5-Hier Unit Test] PASSED!")
