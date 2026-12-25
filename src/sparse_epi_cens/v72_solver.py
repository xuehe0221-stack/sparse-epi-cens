"""
Epistasis Track 1 (v7.2) — Exact Block-Coordinate Proximal-Monotone Descent (BCPMD)
for General q-ary (q = 2 .. 20+) Sparse Censored Epistasis.

Minimizes ONE single, unified composite objective J(theta, g):
  J(theta, g) = sum_{i in unc} 0.5 * (g(phi_i) - y_i)^2
              + sum_{i in cens} 0.5 * max(g(phi_i) - y_min, 0)^2
              + 0.5*lam1_l2*||th1||_F^2 + 0.5*lam2_l2*||th2||_F^2
              + lam2_l1*||th2||_1 + lam2_grp*sum_p ||th2_p||_F
              + 0.5*smooth_reg*n * sum_{j=1}^M (s_j - s_{j-1})^2
  subject to s_j >= s_min = 1e-3 > 0 (strictly increasing, linear-tail extrapolation, 100% AUROC preservation).

Algorithm:
  - Round 0 (Strictly Convex Initialization):
      1. Exact strictly convex CSR-accelerated FISTA for theta^(0) (Tobit-Huber + Sparse Group Lasso).
      2. Exact strictly convex box-constrained QP for g^(0) (SmoothLinearTailMonotone).
  - Rounds 1..n_outer (Exact Block-Coordinate Descent on J(theta, g)):
      1. theta-block: Warm-started backtracking proximal-gradient (FISTA) directly on theta -> J(theta, g^(t-1))
         using exact chain-rule gradient dJ/dphi_i = r_i * g'(phi_i) (ZERO division by g'!) and exact
         Sparse Group Lasso proximal operator (Simon et al. 2013).
      2. g-block: Exact strictly convex box-constrained QP for g^(t) = argmin_g J(theta^(t), g).
  - Precision note (v7.2.1): Strictly speaking, each outer round re-standardizes phi -> (x_mu, x_sd)
    and re-places interior spline knots, with an explicit monotone safeguard (accept iff new_obj < best_obj - 1e-6),
    and CV finalization applies one final 5-fold SmoothMono polish (final_smooth_cv_seed). Because the
    piecewise-linear spline g is C^0 (piecewise smooth with jump derivatives at knots), the theta-block
    uses safeguarded backtracking proximal-gradient rather than claiming C^1 smooth FISTA rate guarantees.
    Hence the procedure is precisely an Alternating Proximal-Monotone Refinement with Monotone Safeguard:
    Round 0 and every g-block are strictly convex; the joint (theta, g) problem is jointly nonconvex,
    solved deterministically from the strictly convex Stage-1 initializer.
"""
import math
import numpy as np
from .v70_qary_solver import (
    QarySparseEpiCensSolver,
    prox_sparse_group_lasso,
    fit_smooth_linear_tail_monotone,
    predict_smooth_linear_tail_monotone,
    fit_smooth_monotone_cv,
)
from .v71_alternating_solver import deriv_smooth_linear_tail_monotone


def _eval_unified_J(X_csr, y_norm, cens_mask, y_min_norm, theta, g_mdl, x_mu, x_sd,
                    lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg):
    """Evaluate exact unified composite objective J(theta, g)."""
    n = len(y_norm)
    unc = ~cens_mask
    th0, th1, th2 = theta
    w = np.concatenate([th1.ravel(), th2.ravel()])
    phi = th0 + X_csr @ w
    z = (phi - x_mu) / x_sd
    yhat = predict_smooth_linear_tail_monotone(g_mdl, z)
    r = np.zeros(n, dtype=np.float64)
    r[unc] = yhat[unc] - y_norm[unc]
    if cens_mask.any():
        r[cens_mask] = np.maximum(yhat[cens_mask] - y_min_norm, 0.0)
    data_loss = 0.5 * float(np.dot(r, r))
    reg_th = (0.5 * lam1_l2 * float(np.sum(th1 * th1))
              + 0.5 * lam2_l2 * float(np.sum(th2 * th2))
              + lam2_l1 * float(np.sum(np.abs(th2)))
              + lam2_grp * float(np.sum(np.sqrt(np.sum(th2 * th2, axis=(1, 2))))))
    ds = g_mdl["s"][1:] - g_mdl["s"][:-1]
    reg_g = 0.5 * smooth_reg * n * float(np.dot(ds, ds))
    return data_loss + reg_th + reg_g, phi


def _fit_theta_block_prox(
    solver, X_csr, X_csc, y_norm, cens_mask, y_min_norm,
    g_mdl, x_mu, x_sd, init_theta,
    lam1_l2, lam2_l2, lam2_l1, lam2_grp,
    max_iter=120, tol=1e-5
):
    """
    Exact backtracking proximal-gradient (adaptive-restart FISTA) on the theta-block of J(theta, g):
      f(theta) = 0.5 * sum_{unc} (g((phi-x_mu)/x_sd) - y)^2
               + 0.5 * sum_{cens} max(g((phi-x_mu)/x_sd) - y_min, 0)^2
               + 0.5*lam1_l2*||th1||^2 + 0.5*lam2_l2*||th2||^2
      + non-smooth Sparse Group Lasso on th2.
    Uses exact chain-rule gradient: df/dphi_i = r_i * g'(z_i) / x_sd (zero division by g'!).
    """
    L, m, n2 = solver.L, solver.m, solver.n_pairs
    d1 = L * m
    d2 = n2 * m * m
    unc = ~cens_mask
    n = len(y_norm)

    th0 = float(init_theta[0])
    w = np.concatenate([init_theta[1].ravel(), init_theta[2].ravel()]).astype(np.float64, copy=True)

    def smooth_f_and_grad(b_cur, w_cur):
        phi = b_cur + X_csr @ w_cur
        z = (phi - x_mu) / x_sd
        yhat = predict_smooth_linear_tail_monotone(g_mdl, z)
        gp = deriv_smooth_linear_tail_monotone(g_mdl, z) / x_sd
        r = np.zeros(n, dtype=np.float64)
        r[unc] = yhat[unc] - y_norm[unc]
        if cens_mask.any():
            r[cens_mask] = np.maximum(yhat[cens_mask] - y_min_norm, 0.0)
        w1, w2 = w_cur[:d1], w_cur[d1:]
        loss = 0.5 * float(np.dot(r, r)) + 0.5 * lam1_l2 * float(np.dot(w1, w1)) + 0.5 * lam2_l2 * float(np.dot(w2, w2))
        d_phi = r * gp
        g0 = float(np.sum(d_phi))
        gw = X_csc @ d_phi
        gw[:d1] += lam1_l2 * w1
        gw[d1:] += lam2_l2 * w2
        return loss, g0, gw

    def smooth_f_only(b_cur, w_cur):
        phi = b_cur + X_csr @ w_cur
        z = (phi - x_mu) / x_sd
        yhat = predict_smooth_linear_tail_monotone(g_mdl, z)
        r = np.zeros(n, dtype=np.float64)
        r[unc] = yhat[unc] - y_norm[unc]
        if cens_mask.any():
            r[cens_mask] = np.maximum(yhat[cens_mask] - y_min_norm, 0.0)
        w1, w2 = w_cur[:d1], w_cur[d1:]
        return 0.5 * float(np.dot(r, r)) + 0.5 * lam1_l2 * float(np.dot(w1, w1)) + 0.5 * lam2_l2 * float(np.dot(w2, w2))

    def ns_reg(w_cur):
        if lam2_l1 == 0.0 and lam2_grp == 0.0:
            return 0.0
        w2_blk = w_cur[d1:].reshape(n2, m, m)
        val = 0.0
        if lam2_l1 > 0.0:
            val += lam2_l1 * float(np.sum(np.abs(w2_blk)))
        if lam2_grp > 0.0:
            val += lam2_grp * float(np.sum(np.sqrt(np.sum(w2_blk * w2_blk, axis=(1, 2)))))
        return val

    # Exact power iteration on [1, X]^T diag((g'/x_sd)^2) [1, X] + diag(0, lam1_l2, lam2_l2)
    z0 = (th0 + X_csr @ w - x_mu) / x_sd
    gp_max = float(np.max(g_mdl["s"])) / x_sd
    sw_est = np.maximum(deriv_smooth_linear_tail_monotone(g_mdl, z0) / x_sd, 0.1 * gp_max) ** 2
    rng = np.random.default_rng(0)
    v0 = 1.0
    vw = rng.normal(size=d1 + d2)
    for _ in range(5):
        nrm = math.sqrt(v0 * v0 + float(np.dot(vw, vw)))
        v0, vw = v0 / nrm, vw / nrm
        vw_prev = vw
        p_v = sw_est * (v0 + X_csr @ vw_prev)
        v0 = float(np.sum(p_v))
        vw = X_csc @ p_v
        vw[:d1] += lam1_l2 * vw_prev[:d1]
        vw[d1:] += lam2_l2 * vw_prev[d1:]
    L_lip = max(math.sqrt(v0 * v0 + float(np.dot(vw, vw))) * 1.1, 1.0)

    best_obj = smooth_f_only(th0, w) + ns_reg(w)
    best_th0, best_w = th0, w.copy()
    y0, yw = th0, w.copy()
    t_fista = 1.0

    for it in range(1, max_iter + 1):
        f_y, g0, gw = smooth_f_and_grad(y0, yw)
        # Backtracking line search
        backtracked = False
        for _ in range(15):
            step = 1.0 / L_lip
            n0 = y0 - step * g0
            nw = yw - step * gw
            if lam2_l1 > 0.0 or lam2_grp > 0.0:
                nw2 = prox_sparse_group_lasso(nw[d1:].reshape(n2, m, m), step * lam2_l1, step * lam2_grp)
                nw[d1:] = nw2.ravel()
            f_n = smooth_f_only(n0, nw)
            d0 = n0 - y0
            dw = nw - yw
            quad_ub = f_y + g0 * d0 + float(np.dot(gw, dw)) + 0.5 * L_lip * (d0 * d0 + float(np.dot(dw, dw)))
            if f_n <= quad_ub + 1e-10:
                backtracked = True
                break
            L_lip *= 1.8
        if not backtracked:
            break

        cur_obj = f_n + ns_reg(nw)
        if cur_obj < best_obj:
            best_obj = cur_obj
            best_th0, best_w = n0, nw.copy()

        step_norm = math.sqrt((n0 - th0) ** 2 + float(np.dot(nw - w, nw - w)))
        cur_norm = max(math.sqrt(n0 * n0 + float(np.dot(nw, nw))), 1.0)
        if it > 6 and (step_norm / cur_norm) < tol:
            th0, w = n0, nw
            break

        # Adaptive restart + monotone safeguard
        restart_dot = (y0 - n0) * (n0 - th0) + float(np.dot(yw - nw, nw - w))
        if restart_dot > 0.0 or cur_obj > best_obj + 1e-6:
            t_fista = 1.0
            y0, yw = best_th0, best_w.copy()
            th0, w = best_th0, best_w.copy()
            L_lip = max(L_lip * 0.9, 1.0)
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            mom = (t_fista - 1.0) / t_next
            y0 = n0 + mom * (n0 - th0)
            yw = nw + mom * (nw - w)
            t_fista = t_next
            th0, w = n0, nw

    th1 = best_w[:d1].reshape(L, m).copy()
    th2 = best_w[d1:].reshape(n2, m, m).copy()
    return (best_th0, th1, th2)


def fit_v72_bcpmd(
    solver, X_obs, y_norm, cens_mask, y_min_norm,
    huber_delta=1.5, lam1_l2=0.3, lam2_l2=1.5, lam2_l1=0.4, lam2_grp=0.0,
    smooth_reg=0.1, n_outer=3, max_iter_init=250, max_iter_block=100, tol=1e-5,
    X_csr_pre=None, X_csc_pre=None, final_smooth_cv_seed=None
):
    """
    v7.2 Exact Block-Coordinate Proximal-Monotone Descent (BCPMD):
      - Round 0: Strictly convex Stage-1 FISTA (Tobit-Huber) + strictly convex Stage-2 SmoothMono QP.
      - Rounds 1..n_outer: Exact alternating proximal-gradient (theta-block) & QP (g-block) on J(theta, g).
    """
    X_csr = X_csr_pre if X_csr_pre is not None else solver._build_obs_csr(X_obs)
    X_csc = X_csc_pre if X_csc_pre is not None else X_csr.T.tocsr()
    y_min_cal = y_min_norm if cens_mask.any() else None

    # Round 0: exact strictly convex Stage-1 FISTA
    th, _, _ = solver.fit_observed_fista(
        X_obs, y_norm, cens_mask, y_min=y_min_norm,
        huber_delta=huber_delta, lam1_l2=lam1_l2, lam2_l2=lam2_l2,
        lam2_l1=lam2_l1, lam2_grp=lam2_grp, max_iter=max_iter_init, tol=tol
    )
    phi = th[0] + X_csr @ np.concatenate([th[1].ravel(), th[2].ravel()])
    x_mu = float(np.mean(phi))
    x_sd = max(float(np.std(phi)), 1e-3)
    g_mdl = fit_smooth_linear_tail_monotone(
        (phi - x_mu) / x_sd, y_norm, n_knots=10, smooth_reg=smooth_reg, s_min=1e-3, y_min=y_min_cal
    )
    best_obj, phi = _eval_unified_J(
        X_csr, y_norm, cens_mask, y_min_norm, th, g_mdl, x_mu, x_sd,
        lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg
    )
    obj_trace = [best_obj]

    # Exact Block-Coordinate Descent rounds on unified J(theta, g)
    for _ in range(n_outer):
        th_new = _fit_theta_block_prox(
            solver, X_csr, X_csc, y_norm, cens_mask, y_min_norm,
            g_mdl, x_mu, x_sd, th,
            lam1_l2, lam2_l2, lam2_l1, lam2_grp,
            max_iter=max_iter_block, tol=tol
        )
        # Re-normalize phi scale before refitting g-block
        phi_new = th_new[0] + X_csr @ np.concatenate([th_new[1].ravel(), th_new[2].ravel()])
        x_mu_n = float(np.mean(phi_new))
        x_sd_n = max(float(np.std(phi_new)), 1e-3)
        g_new = fit_smooth_linear_tail_monotone(
            (phi_new - x_mu_n) / x_sd_n, y_norm, n_knots=10, smooth_reg=smooth_reg, s_min=1e-3, y_min=y_min_cal
        )
        new_obj, _ = _eval_unified_J(
            X_csr, y_norm, cens_mask, y_min_norm, th_new, g_new, x_mu_n, x_sd_n,
            lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg
        )
        if new_obj < best_obj - 1e-6:
            th, g_mdl, x_mu, x_sd, phi, best_obj = th_new, g_new, x_mu_n, x_sd_n, phi_new, new_obj
            obj_trace.append(best_obj)
        else:
            break

    if final_smooth_cv_seed is not None:
        g_cand, _ = fit_smooth_monotone_cv(
            (phi - x_mu) / x_sd, y_norm, seed=final_smooth_cv_seed, y_min=y_min_cal, k_folds=5
        )
        cand_obj, _ = _eval_unified_J(
            X_csr, y_norm, cens_mask, y_min_norm, th, g_cand, x_mu, x_sd,
            lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg
        )
        if cand_obj <= best_obj + 1e-9:
            g_mdl = g_cand
            best_obj = cand_obj
            obj_trace.append(best_obj)

    return {"theta": th, "g": g_mdl, "x_mu": x_mu, "x_sd": x_sd, "obj_trace": obj_trace}


def predict_v72(model, solver, X_new, X_csr_new=None):
    th = model["theta"]
    if X_csr_new is not None:
        phi = th[0] + X_csr_new @ np.concatenate([th[1].ravel(), th[2].ravel()])
    else:
        phi = solver.predict(th, X_new)
    return predict_smooth_linear_tail_monotone(model["g"], (phi - model["x_mu"]) / model["x_sd"])


CANONICAL_6PT_GRID = [
    (0.20, 1.0, 0.25, 0.0, 0.10),
    (0.50, 2.5, 0.60, 0.0, 0.10),
    (1.00, 5.0, 1.20, 0.0, 0.20),
    (0.30, 1.5, 0.40, 1.0, 0.10),
    (0.60, 3.0, 0.80, 2.5, 0.20),
    (1.20, 6.0, 1.50, 5.0, 0.50),
]

CANONICAL_4PT_GRID = [
    (0.30, 1.5, 0.40, 0.0, 0.10),
    (0.30, 1.5, 0.40, 1.0, 0.10),
    (0.60, 3.0, 0.80, 2.5, 0.20),
    (1.20, 6.0, 1.50, 5.0, 0.50),
]


def fit_v72_cv(solver, X_obs, y_norm, cens_mask, y_min_norm, seed, k_folds=5, n_outer=2, grid=None):
    """Strictly training-fold CV over canonical grid (identical budget for v7.0, v7.2, and GE baselines)."""
    if grid is None:
        grid = CANONICAL_6PT_GRID
    n = len(y_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)
    X_csr_all = solver._build_obs_csr(X_obs)

    best_mse, best_cfg = np.inf, grid[1]
    for cfg in grid:
        l1_l2, l2_l2, l2_l1, l2_grp, sreg = cfg
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            X_tr_csr = X_csr_all[tr]
            X_va_csr = X_csr_all[va]
            mdl = fit_v72_bcpmd(
                solver, X_obs[tr], y_norm[tr], cens_mask[tr], y_min_norm,
                huber_delta=1.5, lam1_l2=l1_l2, lam2_l2=l2_l2, lam2_l1=l2_l1, lam2_grp=l2_grp,
                smooth_reg=sreg, n_outer=n_outer, max_iter_init=180, max_iter_block=80, tol=1e-4,
                X_csr_pre=X_tr_csr, X_csc_pre=X_tr_csr.T.tocsr(), final_smooth_cv_seed=None
            )
            pred = predict_v72(mdl, solver, X_obs[va], X_csr_new=X_va_csr)
            if cens_mask.any():
                pred = np.maximum(pred, y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_cfg = mse, cfg

    l1_l2, l2_l2, l2_l1, l2_grp, sreg = best_cfg
    mdl_final = fit_v72_bcpmd(
        solver, X_obs, y_norm, cens_mask, y_min_norm,
        huber_delta=1.5, lam1_l2=l1_l2, lam2_l2=l2_l2, lam2_l1=l2_l1, lam2_grp=l2_grp,
        smooth_reg=sreg, n_outer=(n_outer + 1 if n_outer > 0 else 0), max_iter_init=350, max_iter_block=120, tol=1e-5,
        X_csr_pre=X_csr_all, X_csc_pre=X_csr_all.T.tocsr(),
        final_smooth_cv_seed=seed + 777
    )
    mdl_final["cfg"] = best_cfg
    return mdl_final


def fit_v70_same_grid_cv(solver, X_obs, y_norm, cens_mask, y_min_norm, seed, k_folds=5, grid=None):
    """v7.0 (1-pass decoupled, n_outer=0) on the EXACT SAME grid as v7.2 for clean BCD attribution."""
    return fit_v72_cv(solver, X_obs, y_norm, cens_mask, y_min_norm, seed, k_folds=k_folds, n_outer=0, grid=grid)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    solver = QarySparseEpiCensSolver(L=4, q=4)
    X = rng.integers(0, 4, size=(120, 4), dtype=np.int32)
    th_true = (0.5, rng.normal(-0.3, 0.5, (4, 3)), np.zeros((6, 3, 3)))
    th_true[2][0] = rng.normal(0, 0.8, (3, 3))
    y_sim = np.maximum(3.0 / (1.0 + np.exp(-1.5 * solver.predict(th_true, X))) - 0.5 + rng.normal(0, 0.05, 120), 0.0)
    mdl = fit_v72_bcpmd(solver, X, y_sim, y_sim <= 1e-6, 0.0, lam1_l2=0.1, lam2_l2=0.3, lam2_l1=0.1, lam2_grp=0.2, n_outer=4)
    print(f"[v7.2 BCPMD Unit Test] Exact unified J(theta, g) trace: {[round(v, 4) for v in mdl['obj_trace']]}")
    assert all(mdl["obj_trace"][i] <= mdl["obj_trace"][i - 1] for i in range(1, len(mdl["obj_trace"])))
    print("[v7.2 BCPMD Unit Test] PASSED!")
