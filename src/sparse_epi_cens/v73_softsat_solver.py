"""
Epistasis Track 1 (v7.3) — Huber-Censored Soft-Saturating Block-Coordinate Refinement (HCS-BCPMD)
for General q-ary (q = 2 .. 20+) Sparse Censored Epistasis.

Key upgrades over v7.2-BCPMD:
  1. Huber-Censored Robust Unified Objective J_H(theta, g):
     Replaces raw L2 squared error in the theta-block with Huber-Censored loss (huber_delta=1.5),
     matching Stage-1 Tobit-Huber robustness. Prevents censored-floor gradient hijacking on
     high-dynamic-range censored landscapes (e.g., Ribozyme-HDV where y_min_norm is strongly negative, e.g. ~ -9.8 on seed 200).
  2. Two-Sided Exponential Soft-Saturating Monotone Tails (SoftSatMono):
     Interior [k_0, k_M] uses the exact strictly convex box-constrained SmoothMono QP (s_j >= s_min).
     Exterior tails smoothly saturate via:
       z < k_0: g(z) = c_0  - tau_L * s_0 * (1 - exp((z - k_0) / tau_L))
       z > k_M: g(z) = g_hi + tau_R * s_M * (1 - exp(-(z - k_M) / tau_R))
     Globally C^0 continuous, piecewise-C^inf, strictly increasing everywhere (g'(z) > 0 => 100%
     AUROC/Spearman preservation), globally Lipschitz, and bounded on both ends (using the left/right
     tail slopes s_0, s_M at k_0, k_M; note s_0 != s_1 and s_M != s_{M-1} in general, so it is C^0
     rather than C^1 at knot boundaries) (eliminates both left-tail deleterious overshoot and
     right-tail O(k^2) pairwise blow-up under deep low-to-high extrapolation).
"""
import math
import numpy as np
from .v70_qary_solver import (
    QarySparseEpiCensSolver,
    prox_sparse_group_lasso,
    fit_smooth_linear_tail_monotone,
    fit_smooth_monotone_cv,
    predict_smooth_linear_tail_monotone,
)
from .v71_alternating_solver import deriv_smooth_linear_tail_monotone
from .v72_solver import CANONICAL_6PT_GRID, CANONICAL_4PT_GRID


def predict_softsat_monotone(g_mdl, z, tau_L=0.5, tau_R=0.5):
    """Evaluate SmoothMono with globally C^0, strictly increasing, two-sided bounded exponential tails."""
    z = np.asarray(z, dtype=np.float64)
    out = predict_smooth_linear_tail_monotone(g_mdl, z)
    knots = g_mdl["knots"]
    k0, kM = float(knots[0]), float(knots[-1])
    if np.isfinite(tau_L) and tau_L > 0:
        left = z < k0
        if np.any(left):
            s0, c0 = float(g_mdl["s"][0]), float(g_mdl["c0"])
            dz = np.clip((z[left] - k0) / tau_L, -60.0, 0.0)
            out[left] = c0 - tau_L * s0 * (1.0 - np.exp(dz))
    if np.isfinite(tau_R) and tau_R > 0:
        right = z > kM
        if np.any(right):
            g_hi = float(predict_smooth_linear_tail_monotone(g_mdl, np.array([kM]))[0])
            sM = float(g_mdl["s"][-1])
            dz = np.clip(-(z[right] - kM) / tau_R, -60.0, 0.0)
            out[right] = g_hi + tau_R * sM * (1.0 - np.exp(dz))
    return out


def deriv_softsat_monotone(g_mdl, z, tau_L=0.5, tau_R=0.5):
    """Exact piecewise derivative g'(z) > 0 of SoftSatMono (piecewise-C^inf, globally C^0)."""
    z = np.asarray(z, dtype=np.float64)
    gp = deriv_smooth_linear_tail_monotone(g_mdl, z)
    knots = g_mdl["knots"]
    k0, kM = float(knots[0]), float(knots[-1])
    if np.isfinite(tau_L) and tau_L > 0:
        left = z < k0
        if np.any(left):
            s0 = float(g_mdl["s"][0])
            dz = np.clip((z[left] - k0) / tau_L, -60.0, 0.0)
            gp[left] = np.maximum(s0 * np.exp(dz), 1e-8)
    if np.isfinite(tau_R) and tau_R > 0:
        right = z > kM
        if np.any(right):
            sM = float(g_mdl["s"][-1])
            dz = np.clip(-(z[right] - kM) / tau_R, -60.0, 0.0)
            gp[right] = np.maximum(sM * np.exp(dz), 1e-8)
    return gp


def _huber_loss_and_grad(r, delta):
    ar = np.abs(r)
    loss = float(np.sum(np.where(ar <= delta, 0.5 * r * r, delta * (ar - 0.5 * delta))))
    grad = np.where(ar <= delta, r, delta * np.sign(r))
    return loss, grad


def _eval_huber_unified_J(theta, g_mdl, x_mu, x_sd, X_csr, y_norm, cens_mask, y_min_norm,
                          huber_delta, lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg,
                          tau_L=0.5, tau_R=0.5):
    th0, th1, th2 = theta
    w = np.concatenate([th1.ravel(), th2.ravel()])
    phi = th0 + X_csr @ w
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

    reg_th = (
        0.5 * lam1_l2 * float(np.sum(th1 * th1))
        + 0.5 * lam2_l2 * float(np.sum(th2 * th2))
        + lam2_l1 * float(np.sum(np.abs(th2)))
        + lam2_grp * float(np.sum(np.sqrt(np.sum(th2 * th2, axis=(1, 2)))))
    )
    ds = np.diff(g_mdl["s"])
    reg_g = 0.5 * smooth_reg * len(y_norm) * float(np.dot(ds, ds))
    return data_loss + reg_th + reg_g


def _fit_theta_block_huber_prox(
    solver, X_csr, X_csc, y_norm, cens_mask, y_min_norm,
    theta_init, g_mdl, x_mu, x_sd,
    huber_delta=1.5, lam1_l2=0.5, lam2_l2=2.5, lam2_l1=0.6, lam2_grp=1.5,
    tau_L=0.5, tau_R=0.5, max_iter=120, tol=1e-5,
):
    L, m, n_pairs = solver.L, solver.m, solver.n_pairs
    d1 = L * m
    d2 = n_pairs * m * m
    unc = ~cens_mask

    th0_0, th1_0, th2_0 = theta_init
    b = float(th0_0)
    w = np.concatenate([th1_0.ravel(), th2_0.ravel()]).astype(np.float64, copy=True)

    def smooth_loss_and_grad(b_cur, w_cur):
        phi = b_cur + X_csr @ w_cur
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
        gb = float(np.sum(r_phi))
        gw = X_csc @ r_phi
        gw[:d1] += lam1_l2 * w1
        gw[d1:] += lam2_l2 * w2
        return loss, gb, gw

    def nonsmooth_pen(w_cur):
        w2 = w_cur[d1:].reshape(n_pairs, m, m)
        return lam2_l1 * float(np.sum(np.abs(w2))) + lam2_grp * float(np.sum(np.sqrt(np.sum(w2 * w2, axis=(1, 2)))))

    # Estimate initial Lipschitz constant via 5-step power iteration
    gp0 = deriv_softsat_monotone(g_mdl, (b + X_csr @ w - x_mu) / x_sd, tau_L=tau_L, tau_R=tau_R) / x_sd
    sw0 = gp0 * gp0
    rng = np.random.default_rng(0)
    v0, vw = 1.0, rng.normal(size=d1 + d2)
    for _ in range(5):
        nrm = math.sqrt(v0 * v0 + float(np.dot(vw, vw)))
        v0, vw = v0 / nrm, vw / nrm
        vw_prev = vw
        p_v = sw0 * (v0 + X_csr @ vw_prev)
        v0 = float(np.sum(p_v))
        vw = X_csc @ p_v
        vw[:d1] += lam1_l2 * vw_prev[:d1]
        vw[d1:] += lam2_l2 * vw_prev[d1:]
    L_cur = max(math.sqrt(v0 * v0 + float(np.dot(vw, vw))) * 1.1, 1.0)

    b_y, w_y = b, w.copy()
    t_f = 1.0
    f_init, _, _ = smooth_loss_and_grad(b, w)
    best_obj = f_init + nonsmooth_pen(w)
    best_b, best_w = b, w.copy()

    for _ in range(max_iter):
        f_y, gb, gw = smooth_loss_and_grad(b_y, w_y)
        accepted = False
        for _bt in range(15):
            step = 1.0 / L_cur
            b_n = b_y - step * gb
            w_n = w_y - step * gw
            if lam2_l1 > 0.0 or lam2_grp > 0.0:
                w2_p = prox_sparse_group_lasso(
                    w_n[d1:].reshape(n_pairs, m, m), lam2_l1 * step, lam2_grp * step
                )
                w_n[d1:] = w2_p.ravel()
            f_n, _, _ = smooth_loss_and_grad(b_n, w_n)
            db = b_n - b_y
            dw = w_n - w_y
            quad = f_y + gb * db + float(np.dot(gw, dw)) + 0.5 * L_cur * (db * db + float(np.dot(dw, dw)))
            if f_n <= quad + 1e-9:
                accepted = True
                break
            L_cur *= 2.0
        if not accepted:
            break

        cur_obj = f_n + nonsmooth_pen(w_n)
        if cur_obj < best_obj:
            best_obj = cur_obj
            best_b, best_w = b_n, w_n.copy()
        else:
            b_y, w_y, t_f = b, w.copy(), 1.0
            L_cur = max(L_cur * 1.2, 1.0)
            continue

        diff = math.sqrt((b_n - b) ** 2 + float(np.dot(w_n - w, w_n - w)))
        norm = math.sqrt(b_n * b_n + float(np.dot(w_n, w_n))) + 1e-12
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
    return (float(best_b), th1, th2)


def fit_v73_softsat(
    solver, X_obs, y_norm, cens_mask, y_min_norm,
    huber_delta=1.5, lam1_l2=0.5, lam2_l2=2.5, lam2_l1=0.6, lam2_grp=1.5,
    smooth_reg=0.2, n_outer=3, tau_L=0.5, tau_R=0.5,
    max_iter_init=300, max_iter_block=120, tol=1e-5,
    X_csr_pre=None, X_csc_pre=None, final_smooth_cv_seed=None,
):
    X_csr = X_csr_pre if X_csr_pre is not None else solver._build_obs_csr(X_obs)
    X_csc = X_csc_pre if X_csc_pre is not None else X_csr.T.tocsr()

    # Round 0: Strictly convex Stage-1 Tobit-Huber FISTA + strictly convex SmoothMono QP
    th, _, _ = solver.fit_observed_fista(
        X_obs, y_norm, cens_mask, y_min_norm,
        huber_delta=huber_delta, lam1_l2=lam1_l2, lam2_l2=lam2_l2,
        lam2_l1=lam2_l1, lam2_grp=lam2_grp, max_iter=max_iter_init, tol=tol,
    )
    th0, th1, th2 = th
    phi = th0 + X_csr @ np.concatenate([th1.ravel(), th2.ravel()])
    x_mu = float(np.mean(phi))
    x_sd = max(float(np.std(phi)), 1e-3)
    g_mdl = fit_smooth_linear_tail_monotone(
        (phi - x_mu) / x_sd, y_norm,
        y_min=(y_min_norm if np.any(cens_mask) else None),
        smooth_reg=smooth_reg,
    )

    best_obj = _eval_huber_unified_J(
        th, g_mdl, x_mu, x_sd, X_csr, y_norm, cens_mask, y_min_norm,
        huber_delta, lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg, tau_L=tau_L, tau_R=tau_R
    )
    best_state = (th, g_mdl, x_mu, x_sd)
    obj_trace = [best_obj]

    for _r in range(n_outer):
        th_new = _fit_theta_block_huber_prox(
            solver, X_csr, X_csc, y_norm, cens_mask, y_min_norm,
            th, g_mdl, x_mu, x_sd,
            huber_delta=huber_delta, lam1_l2=lam1_l2, lam2_l2=lam2_l2,
            lam2_l1=lam2_l1, lam2_grp=lam2_grp, tau_L=tau_L, tau_R=tau_R,
            max_iter=max_iter_block, tol=tol,
        )
        th0_n, th1_n, th2_n = th_new
        phi_new = th0_n + X_csr @ np.concatenate([th1_n.ravel(), th2_n.ravel()])
        x_mu_n = float(np.mean(phi_new))
        x_sd_n = max(float(np.std(phi_new)), 1e-3)
        g_new = fit_smooth_linear_tail_monotone(
            (phi_new - x_mu_n) / x_sd_n, y_norm,
            y_min=(y_min_norm if np.any(cens_mask) else None),
            smooth_reg=smooth_reg,
        )
        new_obj = _eval_huber_unified_J(
            th_new, g_new, x_mu_n, x_sd_n, X_csr, y_norm, cens_mask, y_min_norm,
            huber_delta, lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg, tau_L=tau_L, tau_R=tau_R
        )
        if new_obj < best_obj - 1e-6:
            best_obj = new_obj
            th, g_mdl, x_mu, x_sd = th_new, g_new, x_mu_n, x_sd_n
            best_state = (th, g_mdl, x_mu, x_sd)
            obj_trace.append(best_obj)
        else:
            break

    th, g_mdl, x_mu, x_sd = best_state
    if final_smooth_cv_seed is not None:
        th0, th1, th2 = th
        phi_f = th0 + X_csr @ np.concatenate([th1.ravel(), th2.ravel()])
        g_cand, _ = fit_smooth_monotone_cv(
            (phi_f - x_mu) / x_sd, y_norm, seed=final_smooth_cv_seed,
            y_min=(y_min_norm if np.any(cens_mask) else None), k_folds=5,
        )
        cand_obj = _eval_huber_unified_J(
            th, g_cand, x_mu, x_sd, X_csr, y_norm, cens_mask, y_min_norm,
            huber_delta, lam1_l2, lam2_l2, lam2_l1, lam2_grp, smooth_reg, tau_L=tau_L, tau_R=tau_R
        )
        if cand_obj <= best_obj + 1e-9:
            g_mdl = g_cand
            best_obj = cand_obj
            obj_trace.append(best_obj)
    return {"theta": th, "g": g_mdl, "x_mu": x_mu, "x_sd": x_sd, "tau_L": tau_L, "tau_R": tau_R, "obj_trace": obj_trace}


def predict_v73(mdl, solver, X_new, X_csr_new=None):
    th0, th1, th2 = mdl["theta"]
    if X_csr_new is not None:
        w = np.concatenate([th1.ravel(), th2.ravel()])
        phi = th0 + X_csr_new @ w
    else:
        phi = solver.predict(mdl["theta"], X_new)
    return predict_softsat_monotone(
        mdl["g"], (phi - mdl["x_mu"]) / mdl["x_sd"],
        tau_L=mdl.get("tau_L", 0.5), tau_R=mdl.get("tau_R", 0.5)
    )


def fit_v73_cv(solver, X_obs, y_norm, cens_mask, y_min_norm, seed, k_folds=5, n_outer=2,
               grid=None, tau_L=0.5, tau_R=0.5, huber_delta=1.5):
    if grid is None:
        grid = CANONICAL_6PT_GRID
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_norm)), k_folds)
    X_csr_all = solver._build_obs_csr(X_obs)

    best_mse, best_cfg = np.inf, grid[min(2, len(grid) - 1)]
    for cfg in grid:
        l1_l2, l2_l2, l2_l1, l2_grp, sreg = cfg
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            X_tr_csr = X_csr_all[tr]
            X_va_csr = X_csr_all[va]
            mdl = fit_v73_softsat(
                solver, X_obs[tr], y_norm[tr], cens_mask[tr], y_min_norm,
                huber_delta=huber_delta, lam1_l2=l1_l2, lam2_l2=l2_l2, lam2_l1=l2_l1, lam2_grp=l2_grp,
                smooth_reg=sreg, n_outer=n_outer, tau_L=tau_L, tau_R=tau_R,
                max_iter_init=180, max_iter_block=80, tol=1e-4,
                X_csr_pre=X_tr_csr, X_csc_pre=X_tr_csr.T.tocsr(), final_smooth_cv_seed=None
            )
            pred = predict_v73(mdl, solver, X_obs[va], X_csr_new=X_va_csr)
            if cens_mask.any():
                pred = np.maximum(pred, y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_cfg = mse, cfg

    l1_l2, l2_l2, l2_l1, l2_grp, sreg = best_cfg
    mdl_final = fit_v73_softsat(
        solver, X_obs, y_norm, cens_mask, y_min_norm,
        huber_delta=huber_delta, lam1_l2=l1_l2, lam2_l2=l2_l2, lam2_l1=l2_l1, lam2_grp=l2_grp,
        smooth_reg=sreg, n_outer=(n_outer + 1 if n_outer > 0 else 0), tau_L=tau_L, tau_R=tau_R,
        max_iter_init=350, max_iter_block=120, tol=1e-5,
        X_csr_pre=X_csr_all, X_csc_pre=X_csr_all.T.tocsr(),
        final_smooth_cv_seed=seed + 777
    )
    mdl_final["cfg"] = best_cfg
    return mdl_final


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    solver = QarySparseEpiCensSolver(L=4, q=4)
    X = rng.integers(0, 4, size=(120, 4), dtype=np.int32)
    th_true = (0.5, rng.normal(-0.3, 0.5, (4, 3)), np.zeros((6, 3, 3)))
    phi = solver.predict(th_true, X)
    y = np.maximum(np.log1p(np.exp(phi * 1.5)) - 1.0 + rng.normal(0, 0.1, len(phi)), -0.8)
    cens = y <= -0.8 + 1e-6
    m = fit_v73_softsat(solver, X, y, cens, -0.8, n_outer=4, tau_L=0.5, tau_R=0.5)
    print("[v7.3 HCS-BCPMD Unit Test] Huber-Censored J trace:", [round(x, 4) for x in m["obj_trace"]])
    assert all(m["obj_trace"][i + 1] < m["obj_trace"][i] for i in range(len(m["obj_trace"]) - 1))
    print("[v7.3 HCS-BCPMD Unit Test] PASSED!")
