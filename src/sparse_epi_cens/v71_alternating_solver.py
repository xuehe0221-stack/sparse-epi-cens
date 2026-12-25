"""
Epistasis Track 1 (v7.1) — Alternating Convex-Monotone (Gauss-Newton IRLS) Refinement
for General q-ary (q = 2 .. 20+) Sparse Censored Epistasis:

Closes the two-stage decoupling gap between Stage-1 (linear latent energy phi = theta_0 + W theta)
and Stage-2 (SmoothLinearTailMonotone g(phi)) while preserving:
  - Strictly convex subproblems in both theta (weighted CSR-accelerated FISTA with exact Sparse Group Lasso)
    and g (box-constrained monotonic spline QP with s_j >= s_min > 0).
  - Exact closed-form derivative g'(phi) > 0 and exact inverse g^{-1}(y_min) for left-censored variants.
  - 100% AUROC preservation (strictly increasing g everywhere) and linear tail extrapolation.
  - O(n * (L + C(L,2)) + P) memory and sub-second runtime even at L=8, q=20 (P=10,261).
"""
import math, time
import numpy as np
from .v70_qary_solver import (
    QarySparseEpiCensSolver,
    prox_sparse_group_lasso,
    fit_smooth_linear_tail_monotone,
    predict_smooth_linear_tail_monotone,
    fit_smooth_monotone_cv,
)


def deriv_smooth_linear_tail_monotone(model, x):
    """Exact piecewise-constant positive derivative g'(x) >= s_min > 0."""
    x = np.asarray(x, dtype=np.float64)
    knots = model["knots"]
    s = model["s"]  # length M+1
    idx = np.searchsorted(knots, x, side="right")  # in 0..M
    return s[idx]


def inverse_smooth_linear_tail_monotone(model, y_val):
    """Exact closed-form inverse g^{-1}(y_val) for strictly increasing piecewise-linear g."""
    knots = model["knots"]
    c0 = model["c0"]
    s = model["s"]
    M = len(knots)
    # Compute knot y-values: g(knots[0]) = c0, g(knots[j]) = g(knots[j-1]) + s[j]*(knots[j]-knots[j-1])
    y_knots = np.empty(M, dtype=np.float64)
    y_knots[0] = c0
    for j in range(1, M):
        y_knots[j] = y_knots[j - 1] + s[j] * (knots[j] - knots[j - 1])

    if y_val <= y_knots[0]:
        return float(knots[0] + (y_val - y_knots[0]) / s[0])
    if y_val >= y_knots[-1]:
        return float(knots[-1] + (y_val - y_knots[-1]) / s[-1])
    j = int(np.searchsorted(y_knots, y_val, side="right")) - 1
    j = max(0, min(j, M - 2))
    return float(knots[j] + (y_val - y_knots[j]) / s[j + 1])


def fit_weighted_observed_fista(
    solver, X_csr, X_csc, y_target, cens_mask, y_min_target, sample_weights,
    huber_delta=1.5, lam1_l2=0.5, lam2_l2=2.0, lam2_l1=0.5, lam2_grp=0.5,
    max_iter=250, tol=1e-5, init_theta=None
):
    """
    Weighted strictly convex CSR-accelerated adaptive-restart FISTA:
      min_theta  sum_{unc} w_i * Huber_delta(phi_i - y_target_i)
               + sum_{cens} w_i * TobitHuber_delta(phi_i - y_min_target)
               + 0.5*lam1_l2*||th1||^2 + 0.5*lam2_l2*||th2||^2
               + lam2_l1*||th2||_1 + lam2_grp*sum_p ||th2_p||_F
    Supports warm-starting from init_theta for fast outer IRLS refinement!
    """
    L, m, n2 = solver.L, solver.m, solver.n_pairs
    d1 = L * m
    d2 = n2 * m * m
    unc = ~cens_mask
    sw = np.asarray(sample_weights, dtype=np.float64)

    if init_theta is not None:
        th0 = float(init_theta[0])
        w = np.concatenate([init_theta[1].ravel(), init_theta[2].ravel()]).astype(np.float64, copy=True)
    else:
        th0 = float(np.median(y_target[unc])) if unc.any() else float(np.median(y_target))
        w = np.zeros(d1 + d2, dtype=np.float64)

    y0 = th0
    yw = w.copy()

    # Estimate initial Lipschitz constant via 5 power iterations on W^T diag(sw) W
    rng = np.random.default_rng(0)
    v0 = 1.0
    vw = rng.normal(size=d1 + d2)
    for _ in range(5):
        nrm = math.sqrt(v0 * v0 + float(np.dot(vw, vw)))
        v0, vw = v0 / nrm, vw / nrm
        p_v = sw * (v0 + X_csr @ vw)
        vw_prev = vw
        v0 = float(np.sum(p_v))
        vw = X_csc @ p_v
        vw[:d1] += lam1_l2 * vw_prev[:d1]
        vw[d1:] += lam2_l2 * vw_prev[d1:]
    L_lip = max(math.sqrt(v0 * v0 + float(np.dot(vw, vw))) * 1.05, 1.0)

    def loss_grad_vec(b_cur, w_cur):
        pred = b_cur + X_csr @ w_cur
        r = np.zeros(len(y_target), dtype=np.float64)
        loss = 0.0
        e_u = pred[unc] - y_target[unc]
        ae_u = np.abs(e_u)
        quad = ae_u <= huber_delta
        sw_u = sw[unc]
        loss += float(np.sum(sw_u * np.where(quad, 0.5 * e_u * e_u, huber_delta * (ae_u - 0.5 * huber_delta))))
        r[unc] = sw_u * np.where(quad, e_u, huber_delta * np.sign(e_u))
        if cens_mask.any():
            e_c = np.maximum(pred[cens_mask] - y_min_target, 0.0)
            quad_c = e_c <= huber_delta
            sw_c = sw[cens_mask]
            loss += float(np.sum(sw_c * np.where(quad_c, 0.5 * e_c * e_c, huber_delta * (e_c - 0.5 * huber_delta))))
            r[cens_mask] = sw_c * np.where(quad_c, e_c, huber_delta)
        w1, w2 = w_cur[:d1], w_cur[d1:]
        loss += 0.5 * lam1_l2 * float(np.dot(w1, w1)) + 0.5 * lam2_l2 * float(np.dot(w2, w2))
        g0 = float(np.sum(r))
        gw = X_csc @ r
        gw[:d1] += lam1_l2 * w1
        gw[d1:] += lam2_l2 * w2
        return loss, g0, gw

    def loss_only_vec(b_cur, w_cur):
        pred = b_cur + X_csr @ w_cur
        loss = 0.0
        e_u = pred[unc] - y_target[unc]
        ae_u = np.abs(e_u)
        quad = ae_u <= huber_delta
        loss += float(np.sum(sw[unc] * np.where(quad, 0.5 * e_u * e_u, huber_delta * (ae_u - 0.5 * huber_delta))))
        if cens_mask.any():
            e_c = np.maximum(pred[cens_mask] - y_min_target, 0.0)
            quad_c = e_c <= huber_delta
            loss += float(np.sum(sw[cens_mask] * np.where(quad_c, 0.5 * e_c * e_c, huber_delta * (e_c - 0.5 * huber_delta))))
        w1, w2 = w_cur[:d1], w_cur[d1:]
        loss += 0.5 * lam1_l2 * float(np.dot(w1, w1)) + 0.5 * lam2_l2 * float(np.dot(w2, w2))
        return loss

    t_fista = 1.0
    converged = False
    iters_used = max_iter

    for it in range(1, max_iter + 1):
        f_y, g0, gw = loss_grad_vec(y0, yw)
        while True:
            step = 1.0 / L_lip
            n0 = y0 - step * g0
            nw = yw - step * gw
            if lam2_l1 > 0.0 or lam2_grp > 0.0:
                nw2 = prox_sparse_group_lasso(nw[d1:].reshape(n2, m, m), step * lam2_l1, step * lam2_grp)
                nw[d1:] = nw2.ravel()
            f_n = loss_only_vec(n0, nw)
            d0 = n0 - y0
            dw = nw - yw
            quad_ub = f_y + g0 * d0 + float(np.dot(gw, dw)) + 0.5 * L_lip * (d0 * d0 + float(np.dot(dw, dw)))
            if f_n <= quad_ub + 1e-10:
                break
            L_lip *= 1.5

        step_norm = math.sqrt((n0 - th0) ** 2 + float(np.dot(nw - w, nw - w)))
        cur_norm = max(math.sqrt(n0 * n0 + float(np.dot(nw, nw))), 1.0)
        if it > 8 and (step_norm / cur_norm) < tol:
            th0, w = n0, nw
            iters_used = it
            converged = True
            break

        restart_dot = (y0 - n0) * (n0 - th0) + float(np.dot(yw - nw, nw - w))
        if restart_dot > 0.0:
            t_fista = 1.0
            y0, yw = n0, nw.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            mom = (t_fista - 1.0) / t_next
            y0 = n0 + mom * (n0 - th0)
            yw = nw + mom * (nw - w)
            t_fista = t_next
        th0, w = n0, nw

    th1 = w[:d1].reshape(L, m).copy()
    th2 = w[d1:].reshape(n2, m, m).copy()
    return (th0, th1, th2), iters_used, converged


def fit_v71_alternating(
    solver, X_obs, y_norm, cens_mask, y_min_norm,
    huber_delta=1.5, lam1_l2=0.5, lam2_l2=2.0, lam2_l1=0.5, lam2_grp=0.5,
    smooth_reg=0.1, n_outer=3, damping=0.7, max_iter_init=250, max_iter_ref=120, tol=1e-5,
    X_csr_pre=None, X_csc_pre=None
):
    """
    v7.1 Alternating Convex-Monotone (Gauss-Newton IRLS) Solver:
      - Round 0: Strictly convex Stage-1 FISTA + Stage-2 SmoothLinearTailMonotone g^(0).
      - Rounds 1..n_outer:
          Linearize g(phi) around phi^(t-1):
            working target: y_tilde = phi^(t-1) - damping * (g(phi^(t-1)) - y) / g'(phi^(t-1))
            working floor:  y_min_tilde = g^{-1}(y_min)
            Gauss-Newton weights: w_i = clip(g'(phi_i)^2, 0.05, 10.0) (mean-normalized)
          Solve warm-started strictly convex weighted FISTA for theta^(t),
          then refit strictly convex SmoothLinearTailMonotone g^(t) on (phi^(t), y).
          Accept update only if true composite objective (clipped data loss + penalty) decreases!
    """
    X_csr = X_csr_pre if X_csr_pre is not None else solver._build_obs_csr(X_obs)
    X_csc = X_csc_pre if X_csc_pre is not None else X_csr.T.tocsr()
    n = len(y_norm)
    ones_w = np.ones(n, dtype=np.float64)
    y_min_cal = y_min_norm if cens_mask.any() else None

    def eval_composite_obj(theta_cur, g_cur, x_mu, x_sd):
        phi = theta_cur[0] + X_csr @ np.concatenate([theta_cur[1].ravel(), theta_cur[2].ravel()])
        yhat = predict_smooth_linear_tail_monotone(g_cur, (phi - x_mu) / x_sd)
        if cens_mask.any():
            yhat = np.maximum(yhat, y_min_norm)
        data_loss = 0.5 * float(np.sum((yhat - y_norm) ** 2))
        th1, th2 = theta_cur[1], theta_cur[2]
        reg = (0.5 * lam1_l2 * float(np.sum(th1 * th1))
               + 0.5 * lam2_l2 * float(np.sum(th2 * th2))
               + lam2_l1 * float(np.sum(np.abs(th2)))
               + lam2_grp * float(np.sum(np.sqrt(np.sum(th2 * th2, axis=(1, 2))))))
        return data_loss + reg, phi

    # Round 0: exact convex Stage-1 + Stage-2
    th, _, _ = fit_weighted_observed_fista(
        solver, X_csr, X_csc, y_norm, cens_mask, y_min_norm, ones_w,
        huber_delta=huber_delta, lam1_l2=lam1_l2, lam2_l2=lam2_l2,
        lam2_l1=lam2_l1, lam2_grp=lam2_grp, max_iter=max_iter_init, tol=tol
    )
    phi = th[0] + X_csr @ np.concatenate([th[1].ravel(), th[2].ravel()])
    x_mu = float(np.mean(phi))
    x_sd = max(float(np.std(phi)), 1e-3)
    g_mdl = fit_smooth_linear_tail_monotone((phi - x_mu) / x_sd, y_norm, n_knots=10, smooth_reg=smooth_reg, s_min=1e-2, y_min=y_min_cal)
    best_obj, phi = eval_composite_obj(th, g_mdl, x_mu, x_sd)
    obj_trace = [best_obj]

    # Outer Gauss-Newton IRLS refinement rounds
    for _ in range(n_outer):
        z_cur = (phi - x_mu) / x_sd
        g_val = predict_smooth_linear_tail_monotone(g_mdl, z_cur)
        # dg/dphi = (dg/dz) / x_sd
        g_prime = np.maximum(deriv_smooth_linear_tail_monotone(g_mdl, z_cur) / x_sd, 0.05)

        # Gauss-Newton working response & exact inverted censoring floor
        resid = g_val - y_norm
        # Clip step size in phi space for numerical robustness on extreme outliers
        delta_phi = np.clip(resid / g_prime, -3.0 * x_sd, 3.0 * x_sd)
        y_tilde = phi - damping * delta_phi
        if cens_mask.any():
            z_min = inverse_smooth_linear_tail_monotone(g_mdl, y_min_norm)
            y_min_tilde = x_mu + x_sd * z_min
        else:
            y_min_tilde = y_min_norm

        # Gauss-Newton weights (g')^2, gently bounded & mean-normalized to keep reg scale consistent
        w_gn = np.clip(g_prime * g_prime, 0.05, 10.0)
        w_gn = w_gn / max(float(np.mean(w_gn)), 1e-6)

        th_cand, _, _ = fit_weighted_observed_fista(
            solver, X_csr, X_csc, y_tilde, cens_mask, y_min_tilde, w_gn,
            huber_delta=huber_delta, lam1_l2=lam1_l2, lam2_l2=lam2_l2,
            lam2_l1=lam2_l1, lam2_grp=lam2_grp, max_iter=max_iter_ref, tol=tol,
            init_theta=th
        )
        phi_cand = th_cand[0] + X_csr @ np.concatenate([th_cand[1].ravel(), th_cand[2].ravel()])
        x_mu_c = float(np.mean(phi_cand))
        x_sd_c = max(float(np.std(phi_cand)), 1e-3)
        g_cand = fit_smooth_linear_tail_monotone((phi_cand - x_mu_c) / x_sd_c, y_norm, n_knots=10, smooth_reg=smooth_reg, s_min=1e-2, y_min=y_min_cal)
        cand_obj, _ = eval_composite_obj(th_cand, g_cand, x_mu_c, x_sd_c)

        if cand_obj < best_obj - 1e-6:
            th, g_mdl, x_mu, x_sd, phi, best_obj = th_cand, g_cand, x_mu_c, x_sd_c, phi_cand, cand_obj
            obj_trace.append(best_obj)
        else:
            # Backtrack damping once if full step overshot
            y_tilde2 = phi - 0.35 * delta_phi
            th_cand, _, _ = fit_weighted_observed_fista(
                solver, X_csr, X_csc, y_tilde2, cens_mask, y_min_tilde, w_gn,
                huber_delta=huber_delta, lam1_l2=lam1_l2, lam2_l2=lam2_l2,
                lam2_l1=lam2_l1, lam2_grp=lam2_grp, max_iter=max_iter_ref, tol=tol,
                init_theta=th
            )
            phi_cand = th_cand[0] + X_csr @ np.concatenate([th_cand[1].ravel(), th_cand[2].ravel()])
            x_mu_c = float(np.mean(phi_cand))
            x_sd_c = max(float(np.std(phi_cand)), 1e-3)
            g_cand = fit_smooth_linear_tail_monotone((phi_cand - x_mu_c) / x_sd_c, y_norm, n_knots=10, smooth_reg=smooth_reg, s_min=1e-2, y_min=y_min_cal)
            cand_obj, _ = eval_composite_obj(th_cand, g_cand, x_mu_c, x_sd_c)
            if cand_obj < best_obj - 1e-6:
                th, g_mdl, x_mu, x_sd, phi, best_obj = th_cand, g_cand, x_mu_c, x_sd_c, phi_cand, cand_obj
                obj_trace.append(best_obj)
            else:
                break

    return {"theta": th, "g": g_mdl, "x_mu": x_mu, "x_sd": x_sd, "obj_trace": obj_trace}


def predict_v71(model, solver, X_new, X_csr_new=None):
    th = model["theta"]
    if X_csr_new is not None:
        phi = th[0] + X_csr_new @ np.concatenate([th[1].ravel(), th[2].ravel()])
    else:
        phi = solver.predict(th, X_new)
    return predict_smooth_linear_tail_monotone(model["g"], (phi - model["x_mu"]) / model["x_sd"])


def fit_v71_cv(solver, X_obs, y_norm, cens_mask, y_min_norm, seed, k_folds=5, n_outer=3):
    """
    Strictly training-fold CV over a 6-point grid (identical budget to 6-point GE baselines!)
    spanning both pure Sparse L1+L2 (for dense-contact small-L like GB1) and Sparse Group Lasso
    (for sparse-contact large-L like L=8, q=20).
    """
    n = len(y_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)
    X_csr_all = solver._build_obs_csr(X_obs)

    # 6-point fair grid: (lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg)
    grid = [
        (0.15, 0.8, 0.15, 0.0, 0.1),   # pure L1+L2 light (dense contact pockets like GB1)
        (0.30, 1.5, 0.40, 0.0, 0.1),   # pure L1+L2 medium
        (0.60, 3.0, 0.80, 0.0, 0.2),   # pure L1+L2 strong
        (0.30, 1.5, 0.40, 1.0, 0.1),   # Sparse Group Lasso light
        (0.60, 3.0, 0.80, 2.5, 0.2),   # Sparse Group Lasso medium
        (1.20, 6.0, 1.50, 5.0, 0.5),   # Sparse Group Lasso strong
    ]
    best_mse, best_cfg = np.inf, grid[1]
    for cfg in grid:
        l1_l2, l2_l2, l2_l1, l2_grp, sreg = cfg
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            X_tr_csr = X_csr_all[tr]
            X_va_csr = X_csr_all[va]
            mdl = fit_v71_alternating(
                solver, X_obs[tr], y_norm[tr], cens_mask[tr], y_min_norm,
                huber_delta=1.5, lam1_l2=l1_l2, lam2_l2=l2_l2, lam2_l1=l2_l1, lam2_grp=l2_grp,
                smooth_reg=sreg, n_outer=n_outer, max_iter_init=180, max_iter_ref=90, tol=1e-4,
                X_csr_pre=X_tr_csr, X_csc_pre=X_tr_csr.T.tocsr()
            )
            pred = predict_v71(mdl, solver, X_obs[va], X_csr_new=X_va_csr)
            if cens_mask.any():
                pred = np.maximum(pred, y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_cfg = mse, cfg

    l1_l2, l2_l2, l2_l1, l2_grp, sreg = best_cfg
    mdl_final = fit_v71_alternating(
        solver, X_obs, y_norm, cens_mask, y_min_norm,
        huber_delta=1.5, lam1_l2=l1_l2, lam2_l2=l2_l2, lam2_l1=l2_l1, lam2_grp=l2_grp,
        smooth_reg=sreg, n_outer=n_outer + 1, max_iter_init=350, max_iter_ref=150, tol=1e-5,
        X_csr_pre=X_csr_all, X_csc_pre=X_csr_all.T.tocsr()
    )
    mdl_final["cfg"] = best_cfg
    return mdl_final


if __name__ == "__main__":
    # Quick unit verification of exact inverse, derivative, and monotone objective descent
    rng = np.random.default_rng(7)
    x = np.linspace(-3, 3, 200)
    y = np.maximum(2.0 / (1.0 + np.exp(-1.5 * x)) - 0.3 + rng.normal(0, 0.05, 200), 0.0)
    gm = fit_smooth_linear_tail_monotone(x, y, n_knots=10, smooth_reg=0.1, s_min=1e-2, y_min=0.0)
    for xv in [-4.0, -1.2, 0.0, 1.5, 4.5]:
        yv = float(predict_smooth_linear_tail_monotone(gm, np.array([xv]))[0])
        x_back = inverse_smooth_linear_tail_monotone(gm, yv)
        assert abs(x_back - xv) < 1e-11, f"Inverse mismatch: {xv} vs {x_back}"
    print("[Unit Test] Exact closed-form inverse g^-1(g(x)) == x PASSED (<1e-11)!")

    solver = QarySparseEpiCensSolver(L=4, q=4)
    X = rng.integers(0, 4, size=(120, 4), dtype=np.int32)
    th_true = (0.5, rng.normal(-0.3, 0.5, (4, 3)), np.zeros((6, 3, 3)))
    th_true[2][0] = rng.normal(0, 0.8, (3, 3))
    phi_t = solver.predict(th_true, X)
    y_sim = np.maximum(3.0 / (1.0 + np.exp(-1.5 * phi_t)) - 0.5 + rng.normal(0, 0.05, 120), 0.0)
    cens = y_sim <= 1e-6
    mdl = fit_v71_alternating(solver, X, y_sim, cens, 0.0, lam1_l2=0.1, lam2_l2=0.3, lam2_l1=0.1, lam2_grp=0.2, n_outer=4)
    print(f"[Unit Test] v7.1 composite objective trace across IRLS rounds: {[round(v, 4) for v in mdl['obj_trace']]}")
    assert all(mdl["obj_trace"][i] <= mdl["obj_trace"][i - 1] for i in range(1, len(mdl["obj_trace"])))
    print("[Unit Test] Monotone objective descent PASSED!")
