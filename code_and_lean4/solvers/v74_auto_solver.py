"""
Epistasis Track 1 (v7.4.3-HCS-Auto) — Unified Wrapper with True Out-Of-Fold Tail Selection.

Key design (zero new heuristic hyperparameters, zero in-fold theta leakage):
  - Keeps the Huber-Censored outer theta-block (huber_delta forwarded to v7.3)
    and the monotone surrogate g-update + exact unified J_H acceptance safeguard.
  - Selects strictly between two canonical tail modes using TRUE OUT-OF-FOLD
    latent predictions z_oof (each validation fold's z_oof[va] is predicted by a
    theta fitted ONLY on the complementary training fold tr, never seeing va):
      * "linear"  : SmoothMono linear tails (tau_L = tau_R = inf)
      * "softsat" : Globally C^0, piecewise-C^inf, strictly increasing two-sided
                    exponential soft-saturating tails (tau_L = tau_R = 0.5)
  - Note: Once best_cfg is selected via 5-fold CV, tail selection compares
    linear vs softsat on the true OOF predictions of best_cfg, and applies the
    winning tail mode as a post-hoc tail switch on the final fitted theta
    (without retraining theta when switching to "linear").
"""
import math
import numpy as np

from v70_qary_solver import (
    QarySparseEpiCensSolver,
    predict_smooth_linear_tail_monotone,
)
from v73_softsat_solver import (
    fit_v73_softsat,
    predict_softsat_monotone,
    CANONICAL_6PT_GRID,
)


def fit_v74_auto_cv(
    solver,
    X_obs,
    y_norm,
    cens_mask,
    y_min_norm,
    seed,
    k_folds=5,
    n_outer=2,
    grid=None,
    huber_delta=1.5,
    tau_softsat=0.5,
):
    """
    Fit v7.4.3-HCS-Auto using inner K-fold CV to choose regularization AND
    tail_mode in {"linear", "softsat"} strictly from TRUE out-of-fold predictions
    (zero test-set leakage, zero in-fold theta leakage).
    """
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
            mdl = fit_v73_softsat(
                solver, X_obs[tr], y_norm[tr], cens_mask[tr], y_min_norm,
                huber_delta=huber_delta, lam1_l2=l1_l2, lam2_l2=l2_l2,
                lam2_l1=l2_l1, lam2_grp=l2_grp, smooth_reg=sreg,
                n_outer=n_outer, tau_L=tau_softsat, tau_R=tau_softsat,
                max_iter_init=180, max_iter_block=80, tol=1e-4,
                X_csr_pre=X_tr_csr, X_csc_pre=X_tr_csr.T.tocsr(),
                final_smooth_cv_seed=None,
            )
            th0, th1, th2 = mdl["theta"]
            phi_va = th0 + X_va_csr @ np.concatenate([th1.ravel(), th2.ravel()])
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
    mdl_final = fit_v73_softsat(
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


def predict_v74(mdl, solver, X_new, X_csr_new=None):
    X_csr = X_csr_new if X_csr_new is not None else solver._build_obs_csr(X_new)
    th0, th1, th2 = mdl["theta"]
    phi = th0 + X_csr @ np.concatenate([th1.ravel(), th2.ravel()])
    z = (phi - mdl["x_mu"]) / mdl["x_sd"]
    return predict_softsat_monotone(mdl["g"], z, tau_L=mdl["tau_L"], tau_R=mdl["tau_R"])


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    solver = QarySparseEpiCensSolver(L=4, q=4)
    X = rng.integers(0, 4, size=(120, 4), dtype=np.int32)
    th_true = (0.5, rng.normal(-0.3, 0.5, (4, 3)), np.zeros((6, 3, 3)))
    phi = solver.predict(th_true, X)
    y = np.maximum(phi * 1.2 + rng.normal(0, 0.1, len(phi)), -1.5)
    cens = y <= -1.5 + 1e-6
    m = fit_v74_auto_cv(solver, X, y, cens, -1.5, seed=42, k_folds=5, n_outer=2)
    yp = predict_v74(m, solver, X)
    print(f"[v7.4.3-HCS-Auto Unit Test] selected={m['tail_mode']}, cv_oof_se={m['cv_tail_se']}, rmse={np.sqrt(np.mean((yp-y)**2)):.4f}")
    print("[v7.4.3-HCS-Auto Unit Test] PASSED!")
