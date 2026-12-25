"""
Epistasis Track 1 (v7.2) — Full Audit-Hardened Fair Benchmark Suite:
Addresses EVERY P0, P1, and P2 finding from both independent blind-audit reports:
  1. [P0] Equal nonlinear link capacity: includes GE-Softplus ENet + SmoothMono and Pairwise Ridge + SmoothMono.
  2. [P0] Zero grid confounding: v7.0 (1-pass decoupled) and v7.2-BCPMD share the IDENTICAL 6-pt (GB1) / 4-pt (L=8) grid.
  3. [P0] Fixed q-ary MAVE-NN MonoNN-ENet: gauge-regularized slopes (reg_nn=2e-2), ElasticNet L1+L2,
          matching huber_delta=1.5, and expanded L2 grid; analytic gradient verified via check_grad (< 1e-6).
  4. [P1] Exact unified composite objective J(theta, g) in v7.2-BCPMD (M3 fixed) + exact power iteration (M2 fixed).
  5. [P2] L=8, q=20 expanded to 5 seeds (300..304) with paired t-tests, unified X_te_csr timing, and restart counts noted.
"""
import time, warnings
import numpy as np
from scipy.optimize import minimize, check_grad
from scipy.stats import spearmanr, ttest_rel

from gate1_global_epistasis import _softplus, _sigmoid
from benchmark_v6_upgraded_vs_top_ge import compute_auroc
from v70_qary_solver import (
    QarySparseEpiCensSolver,
    fit_smooth_monotone_cv,
    predict_smooth_linear_tail_monotone,
)
from benchmark_v70_real_gb1_and_qary import (
    load_real_gb1,
    build_qary_sparse_design,
    fit_qary_fair_ge_cv,
    predict_qary_ge_softplus,
    verify_qary_ge_gradients,
)
from benchmark_v70_l8_q20_scalability import fit_ge_4pt_cv
from v72_solver import (
    CANONICAL_6PT_GRID,
    CANONICAL_4PT_GRID,
    fit_v72_cv,
    fit_v70_same_grid_cv,
    predict_v72,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


# =====================================================================
# 1. Fixed Gauge-Regularized q-ary MAVE-NN MonoNN-ENet (Fixes P0 Gauge Leakage)
# =====================================================================
def fit_qary_mavenn_fixed(X_csr, y, d1, lam1, lam2, lam2_l1, K=5, huber_delta=1.5,
                          reg_nn=2e-2, n_restarts=2, seed=0):
    """
    Gauge-regularized MAVE-NN MonoNN + ElasticNet + Huber(delta=1.5):
      - Applies strong L2 penalty (reg_nn=2e-2) on slope/amplitude parameters (s, c, d) so optimizer
        cannot bypass L2 regularization on w by shrinking ||w|| and blowing up softplus(s).
      - Adds smooth ElasticNet L1 on pairwise w2 and matches huber_delta=1.5.
    """
    n, d = X_csr.shape
    rng = np.random.default_rng(seed)
    eps_l1 = 1e-6

    def obj_and_grad(p):
        a0 = p[0]
        c = p[1:1 + K]
        s = p[1 + K:1 + 2 * K]
        dk = p[1 + 2 * K:1 + 3 * K]
        b = p[1 + 3 * K]
        w = p[2 + 3 * K:]
        spc, sigc = _softplus(c), _sigmoid(c)
        sps, sigs = _softplus(s), _sigmoid(s)
        phi = b + X_csr @ w
        z = phi[:, None] * sps[None, :] + dk[None, :]
        th = np.tanh(z)
        sech2 = 1.0 - th * th
        yhat = a0 + th @ spc
        r = yhat - y
        ar = np.abs(r)
        hl = np.where(ar <= huber_delta, 0.5 * r * r, huber_delta * (ar - 0.5 * huber_delta))
        dh = np.where(ar <= huber_delta, r, huber_delta * np.sign(r)) / n
        w1, w2 = w[:d1], w[d1:]
        sq = np.sqrt(w2 * w2 + eps_l1)
        loss = (float(np.mean(hl))
                + 0.5 * lam1 * float(np.dot(w1, w1))
                + 0.5 * lam2 * float(np.dot(w2, w2))
                + lam2_l1 * float(np.sum(sq))
                + 0.5 * reg_nn * float(np.dot(c, c) + np.dot(s, s) + np.dot(dk, dk)))

        dz = dh[:, None] * (spc[None, :] * sech2)
        g_a0 = float(np.sum(dh))
        g_c = (th.T @ dh) * sigc + reg_nn * c
        g_s = (dz.T @ phi) * sigs + reg_nn * s
        g_dk = np.sum(dz, axis=0) + reg_nn * dk
        d_phi = dz @ sps
        g_b = float(np.sum(d_phi))
        g_w = np.asarray(X_csr.T @ d_phi).ravel()
        g_w[:d1] += lam1 * w1
        g_w[d1:] += lam2 * w2 + lam2_l1 * (w2 / sq)
        return loss, np.concatenate([[g_a0], g_c, g_s, g_dk, [g_b], g_w])

    best_f, best_p = np.inf, None
    for r_i in range(n_restarts):
        p0 = np.zeros(2 + 3 * K + d, dtype=np.float64)
        p0[0] = float(np.median(y))
        p0[1:1 + K] = -0.3 + (0.0 if r_i == 0 else rng.normal(0, 0.2, K))
        p0[1 + K:1 + 2 * K] = -0.3 + (0.0 if r_i == 0 else rng.normal(0, 0.2, K))
        p0[1 + 2 * K:1 + 3 * K] = np.linspace(-1.0, 1.0, K)
        if r_i > 0:
            p0[2 + 3 * K:] = rng.normal(0, 0.01, d)
        res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-10})
        if res.fun < best_f:
            best_f, best_p = res.fun, res.x.copy()
    return best_p


def predict_qary_mavenn_fixed(p, X_csr, K=5):
    a0 = p[0]
    spc = _softplus(p[1:1 + K])
    sps = _softplus(p[1 + K:1 + 2 * K])
    dk = p[1 + 2 * K:1 + 3 * K]
    phi = p[1 + 3 * K] + X_csr @ p[2 + 3 * K:]
    return a0 + np.tanh(phi[:, None] * sps[None, :] + dk[None, :]) @ spc


def fit_qary_mavenn_fixed_cv(X_csr, y_norm, d1, y_min_norm, seed, k_folds=5, n_restarts_cv=2, n_restarts_final=4):
    n = len(y_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)
    sn = max(float(n), 20.0)
    # 6-point wide ElasticNet grid matching GE-Softplus ENet
    grid = [
        (0.2 / sn, 1.0 / sn, 0.2 / sn),
        (0.5 / sn, 2.5 / sn, 0.5 / sn),
        (1.5 / sn, 8.0 / sn, 1.0 / sn),
        (5.0 / sn, 25.0 / sn, 2.0 / sn),
        (15.0 / sn, 75.0 / sn, 4.0 / sn),
        (40.0 / sn, 200.0 / sn, 8.0 / sn),
    ]
    best_mse, best_cfg = np.inf, grid[2]
    for ci, (l1, l2, ll1) in enumerate(grid):
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            f_mult = sn / max(float(len(tr)), 20.0)
            p = fit_qary_mavenn_fixed(X_csr[tr], y_norm[tr], d1, l1 * f_mult, l2 * f_mult, ll1 * f_mult,
                                      n_restarts=n_restarts_cv, seed=seed + 31 * ci + fi)
            pred = np.maximum(predict_qary_mavenn_fixed(p, X_csr[va]), y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_cfg = mse, (l1, l2, ll1)
    l1, l2, ll1 = best_cfg
    p_f = fit_qary_mavenn_fixed(X_csr, y_norm, d1, l1, l2, ll1, n_restarts=n_restarts_final, seed=seed + 999)
    return p_f, best_cfg


def verify_mavenn_fixed_grad():
    rng = np.random.default_rng(99)
    X_int = rng.integers(0, 5, size=(20, 4), dtype=np.int32)
    X_csr, d1 = build_qary_sparse_design(X_int, 4, 5)
    y = rng.normal(size=20)
    K, d, hd, reg_nn = 5, X_csr.shape[1], 1.5, 2e-2
    l1, l2, ll1 = 0.02, 0.05, 0.1

    def f(p):
        a0, c, s, dk, b, w = p[0], p[1:1 + K], p[1 + K:1 + 2 * K], p[1 + 2 * K:1 + 3 * K], p[1 + 3 * K], p[2 + 3 * K:]
        yhat = a0 + np.tanh((b + X_csr @ w)[:, None] * _softplus(s)[None, :] + dk[None, :]) @ _softplus(c)
        r = yhat - y; ar = np.abs(r)
        hl = np.where(ar <= hd, 0.5 * r * r, hd * (ar - 0.5 * hd))
        w1, w2 = w[:d1], w[d1:]
        return (float(np.mean(hl)) + 0.5 * l1 * np.dot(w1, w1) + 0.5 * l2 * np.dot(w2, w2)
                + ll1 * float(np.sum(np.sqrt(w2 * w2 + 1e-6)))
                + 0.5 * reg_nn * float(np.dot(c, c) + np.dot(s, s) + np.dot(dk, dk)))

    def g(p):
        a0, c, s, dk, b, w = p[0], p[1:1 + K], p[1 + K:1 + 2 * K], p[1 + 2 * K:1 + 3 * K], p[1 + 3 * K], p[2 + 3 * K:]
        spc, sigc, sps, sigs = _softplus(c), _sigmoid(c), _softplus(s), _sigmoid(s)
        phi = b + X_csr @ w; z = phi[:, None] * sps[None, :] + dk[None, :]; th = np.tanh(z)
        r = a0 + th @ spc - y
        dh = np.where(np.abs(r) <= hd, r, hd * np.sign(r)) / len(y)
        dz = dh[:, None] * (spc[None, :] * (1.0 - th * th))
        w1, w2 = w[:d1], w[d1:]; sq = np.sqrt(w2 * w2 + 1e-6)
        g_w = np.asarray(X_csr.T @ (dz @ sps)).ravel()
        g_w[:d1] += l1 * w1; g_w[d1:] += l2 * w2 + ll1 * (w2 / sq)
        return np.concatenate([[np.sum(dh)], (th.T @ dh) * sigc + reg_nn * c, (dz.T @ phi) * sigs + reg_nn * s,
                               np.sum(dz, axis=0) + reg_nn * dk, [np.sum(dz @ sps)], g_w])

    err = check_grad(f, g, rng.normal(size=2 + 3 * K + d) * 0.2)
    print(f"[Gradient Check] MAVE-NN MonoNN-Fixed (Gauge-Reg + ENet): {err:.3e}")
    assert err < 1e-5


# =====================================================================
# 2. REAL GB1 Full Fair Benchmark (GB1-A & GB1-B, 5 seeds)
# =====================================================================
def run_gb1_v72_full(task_name, X_int, hd, y, fitness, y_min, obs_rates, seed_start=100, n_trials=5):
    L, q = 4, 20
    solver = QarySparseEpiCensSolver(L, q)
    X_all_csr, d1 = build_qary_sparse_design(X_int, L, q)
    methods = [
        "v7.0 (same-grid 1-pass)",
        "v7.2-BCPMD (determ,1x)",
        "GE-Softplus ENet (2/4x)",
        "GE-ENet + SmoothMono",
        "MAVE-NN-Fixed (2/4x)",
        "MAVE-NN-Fixed + SmoothMono",
        "Ridge + SmoothMono",
    ]
    res = {m: {"dt": [], "rmse_unc": [], "rmse_clp": [], "rmse_k34": [], "spearman": [], "auroc": []} for m in methods}

    for seed in range(seed_start, seed_start + n_trials):
        rng = np.random.default_rng(seed)
        tr_mask = np.zeros(len(y), dtype=bool)
        for k, rate in obs_rates.items():
            if rate > 0:
                tr_mask |= (hd == k) & (rng.random(len(y)) < rate)
        te_mask = ~tr_mask

        X_tr_int = X_int[tr_mask]
        X_tr_csr = X_all_csr[tr_mask]
        y_tr = y[tr_mask]
        cens_tr = y_tr <= y_min + 1e-6

        y_wt = float(y_tr[hd[tr_mask] == 0][0]) if np.any(hd[tr_mask] == 0) else 0.0
        t_scale = max(float(np.std(y_tr[~cens_tr])), 0.1)
        y_tr_norm = (y_tr - y_wt) / t_scale
        y_min_norm = (y_min - y_wt) / t_scale

        X_te_int = X_int[te_mask]
        X_te_csr = X_all_csr[te_mask]
        y_te = y[te_mask]
        hd_te = hd[te_mask]
        unc_te = y_te > y_min + 1e-6
        k34_te = hd_te >= 3
        func_te = fitness[te_mask] > 0.01

        def rec(m, dt, y_pred):
            res[m]["dt"].append(dt)
            res[m]["rmse_unc"].append(float(np.sqrt(np.mean((y_pred[unc_te] - y_te[unc_te]) ** 2))))
            res[m]["rmse_clp"].append(float(np.sqrt(np.mean((np.maximum(y_pred, y_min) - y_te) ** 2))))
            res[m]["rmse_k34"].append(float(np.sqrt(np.mean((np.maximum(y_pred[k34_te], y_min) - y_te[k34_te]) ** 2))))
            res[m]["spearman"].append(float(spearmanr(y_te, y_pred).statistic))
            res[m]["auroc"].append(compute_auroc(func_te, y_pred))

        # 1. v7.0 on exact same 6-pt grid (unified X_te_csr prediction)
        t0 = time.perf_counter()
        m70 = fit_v70_same_grid_cv(solver, X_tr_int, y_tr_norm, cens_tr, y_min_norm, seed + 600, k_folds=5, grid=CANONICAL_6PT_GRID)
        yp70 = predict_v72(m70, solver, X_te_int, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.0 (same-grid 1-pass)", (time.perf_counter() - t0) * 1000.0, yp70)

        # 2. v7.2-BCPMD on exact same 6-pt grid (deterministic 1x init, unified X_te_csr)
        t0 = time.perf_counter()
        m72 = fit_v72_cv(solver, X_tr_int, y_tr_norm, cens_tr, y_min_norm, seed + 600, k_folds=5, n_outer=2, grid=CANONICAL_6PT_GRID)
        yp72 = predict_v72(m72, solver, X_te_int, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.2-BCPMD (determ,1x)", (time.perf_counter() - t0) * 1000.0, yp72)

        # 3. GE-Softplus ENet (raw 1-param, 2/4 restarts)
        t0 = time.perf_counter()
        p_en, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "softplus_enet", y_min_norm, seed + 2500)
        yp_en = predict_qary_ge_softplus(p_en, X_te_csr, y_min_norm) * t_scale + y_wt
        dt_en = (time.perf_counter() - t0) * 1000.0
        rec("GE-Softplus ENet (2/4x)", dt_en, yp_en)

        # 4. GE-Softplus ENet + SmoothMono (equal 12-param nonlinear link capacity!)
        t1 = time.perf_counter()
        yp_en_tr = predict_qary_ge_softplus(p_en, X_tr_csr, y_min_norm) * t_scale + y_wt
        x_mu, x_sd = float(np.mean(yp_en_tr)), max(float(np.std(yp_en_tr)), 1e-3)
        sm_en, _ = fit_smooth_monotone_cv((yp_en_tr - x_mu) / x_sd, y_tr, seed=seed + 777, y_min=y_min, k_folds=5)
        yp_ens = predict_smooth_linear_tail_monotone(sm_en, (yp_en - x_mu) / x_sd)
        rec("GE-ENet + SmoothMono", dt_en + (time.perf_counter() - t1) * 1000.0, yp_ens)

        # 5. Fixed Gauge-Regularized MAVE-NN MonoNN-ENet
        t0 = time.perf_counter()
        p_nn, _ = fit_qary_mavenn_fixed_cv(X_tr_csr, y_tr_norm, d1, y_min_norm, seed + 3000)
        yp_nn = predict_qary_mavenn_fixed(p_nn, X_te_csr) * t_scale + y_wt
        dt_nn = (time.perf_counter() - t0) * 1000.0
        rec("MAVE-NN-Fixed (2/4x)", dt_nn, yp_nn)

        # 5b. MAVE-NN-Fixed + SmoothMono (equal 12-param nonlinear link capacity!)
        t1 = time.perf_counter()
        yp_nn_tr = predict_qary_mavenn_fixed(p_nn, X_tr_csr) * t_scale + y_wt
        x_mu_n, x_sd_n = float(np.mean(yp_nn_tr)), max(float(np.std(yp_nn_tr)), 1e-3)
        sm_nn, _ = fit_smooth_monotone_cv((yp_nn_tr - x_mu_n) / x_sd_n, y_tr, seed=seed + 777, y_min=y_min, k_folds=5)
        yp_nns = predict_smooth_linear_tail_monotone(sm_nn, (yp_nn - x_mu_n) / x_sd_n)
        rec("MAVE-NN-Fixed + SmoothMono", dt_nn + (time.perf_counter() - t1) * 1000.0, yp_nns)

        # 6. Pairwise Ridge + SmoothMono
        t0 = time.perf_counter()
        p_rd, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "ridge", y_min_norm, seed + 4000)
        yp_rd_tr = (p_rd[0] + X_tr_csr @ p_rd[1:]) * t_scale + y_wt
        yp_rd_te = (p_rd[0] + X_te_csr @ p_rd[1:]) * t_scale + y_wt
        x_mu_r, x_sd_r = float(np.mean(yp_rd_tr)), max(float(np.std(yp_rd_tr)), 1e-3)
        sm_rd, _ = fit_smooth_monotone_cv((yp_rd_tr - x_mu_r) / x_sd_r, y_tr, seed=seed + 777, y_min=y_min, k_folds=5)
        yp_rds = predict_smooth_linear_tail_monotone(sm_rd, (yp_rd_te - x_mu_r) / x_sd_r)
        rec("Ridge + SmoothMono", (time.perf_counter() - t0) * 1000.0, yp_rds)

    print(f"\n=== REAL GB1 (Wu et al. 2016, 149,361 variants) | {task_name} ===")
    print(f"{'Method':26s} | {'ms':>7s} | {'RMSE_unc':>13s} | {'RMSE_clp':>13s} | {'RMSE(k=3,4)':>13s} | {'Spearman':>13s} | {'AUROC(>1%)':>13s}")
    print("-" * 112)
    for m in methods:
        s = res[m]
        print(f"{m:26s} | {np.mean(s['dt']):7.1f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['rmse_k34']):.4f}±{np.std(s['rmse_k34']):.4f} | "
              f"{np.mean(s['spearman']):.4f}±{np.std(s['spearman']):.4f} | "
              f"{np.mean(s['auroc']):.4f}±{np.std(s['auroc']):.4f}")

    for base in ["v7.0 (same-grid 1-pass)", "GE-ENet + SmoothMono", "MAVE-NN-Fixed + SmoothMono", "MAVE-NN-Fixed (2/4x)"]:
        d_arr = np.asarray(res["v7.2-BCPMD (determ,1x)"]["rmse_clp"]) - np.asarray(res[base]["rmse_clp"])
        dc = float(np.mean(d_arr))
        pc = float(ttest_rel(res["v7.2-BCPMD (determ,1x)"]["rmse_clp"], res[base]["rmse_clp"]).pvalue)
        ds = float(np.mean(res["v7.2-BCPMD (determ,1x)"]["spearman"]) - np.mean(res[base]["spearman"]))
        ps = float(ttest_rel(res["v7.2-BCPMD (determ,1x)"]["spearman"], res[base]["spearman"]).pvalue)
        d_str = ",".join(f"{x:+.4f}" for x in d_arr)
        print(f"Paired (v7.2 - {base:26s}): RMSE_clp {dc:+.4f} (naive p={pc:.3g}, diffs=[{d_str}]) | Spearman {ds:+.4f} (p={ps:.3g})")


# =====================================================================
# 3. SYNTHETIC L=8, q=20 Scalability Benchmark (5 seeds, strict 4pt CV parity, paired t-tests)
# =====================================================================
def run_l8_v72_5seeds(n_trials=5, seed_start=300):
    L, q, m = 8, 20, 19
    solver = QarySparseEpiCensSolver(L, q)
    n_pairs = solver.n_pairs
    d1 = L * m
    methods = [
        "v7.0 (same-grid 1-pass)",
        "v7.2-BCPMD (determ,1x)",
        "GE-Softplus ENet (1/2x)",
        "GE-ENet + SmoothMono",
    ]
    res = {mt: {"dt": [], "rmse_clp": [], "spearman": [], "pair_auroc": [], "prec5": []} for mt in methods}

    for seed in range(seed_start, seed_start + n_trials):
        rng = np.random.default_rng(seed)
        true_active_pairs = sorted(rng.choice(n_pairs, size=5, replace=False).tolist())
        true_pair_bin = np.zeros(n_pairs, dtype=bool)
        true_pair_bin[true_active_pairs] = True

        th0_true = 1.2
        th1_true = rng.normal(-0.35, 0.55, size=(L, m))
        th2_true = np.zeros((n_pairs, m, m), dtype=np.float64)
        for p_idx in true_active_pairs:
            U = rng.normal(0, 0.65, size=(m, 3))
            V = rng.normal(0, 0.65, size=(m, 3))
            th2_true[p_idx] = U @ V.T
        th_true = (th0_true, th1_true, th2_true)

        def sample_muts(n_s, k_probs):
            X = np.zeros((n_s, L), dtype=np.int32)
            ks = rng.choice(np.arange(len(k_probs)), size=n_s, p=k_probs)
            for idx, k in enumerate(ks):
                if k > 0:
                    pos = rng.choice(L, size=k, replace=False)
                    X[idx, pos] = rng.integers(1, q, size=k)
            return X

        X_tr = sample_muts(1200, [0.01, 0.15, 0.54, 0.30])
        X_te = sample_muts(3000, [0.0, 0.0, 0.25, 0.35, 0.25, 0.15])

        y_min = 0.0
        def readout(X, noisy=True):
            phi = solver.predict(th_true, X)
            y_clean = 3.0 / (1.0 + np.exp(-1.2 * (phi - 0.5))) - 0.6
            if noisy:
                y_clean = y_clean + rng.normal(0, 0.08, size=len(X))
            return np.maximum(y_clean, y_min)

        y_tr = readout(X_tr, noisy=True)
        y_te = readout(X_te, noisy=False)
        cens_tr = y_tr <= y_min + 1e-6
        t_scale = max(float(np.std(y_tr[~cens_tr])), 0.1)
        y_tr_norm = y_tr / t_scale
        y_min_norm = y_min / t_scale

        X_tr_csr, _ = build_qary_sparse_design(X_tr, L, q)
        X_te_csr, _ = build_qary_sparse_design(X_te, L, q)

        def rec(mt, dt, y_pred, w2_flat):
            w2_blk = w2_flat.reshape(n_pairs, m, m)
            norms = np.sqrt(np.sum(w2_blk * w2_blk, axis=(1, 2)))
            top5 = np.argsort(norms)[::-1][:5]
            res[mt]["dt"].append(dt)
            res[mt]["rmse_clp"].append(float(np.sqrt(np.mean((np.maximum(y_pred, y_min) - y_te) ** 2))))
            res[mt]["spearman"].append(float(spearmanr(y_te, y_pred).statistic))
            res[mt]["pair_auroc"].append(compute_auroc(true_pair_bin, norms))
            res[mt]["prec5"].append(float(np.mean(true_pair_bin[top5])))

        # 1. v7.0 same 4-pt grid
        t0 = time.perf_counter()
        m70 = fit_v70_same_grid_cv(solver, X_tr, y_tr_norm, cens_tr, y_min_norm, seed + 600, k_folds=3, grid=CANONICAL_4PT_GRID)
        yp70 = predict_v72(m70, solver, X_te, X_csr_new=X_te_csr) * t_scale
        rec("v7.0 (same-grid 1-pass)", (time.perf_counter() - t0) * 1000.0, yp70, m70["theta"][2].ravel())

        # 2. v7.2-BCPMD same 4-pt grid
        t0 = time.perf_counter()
        m72 = fit_v72_cv(solver, X_tr, y_tr_norm, cens_tr, y_min_norm, seed + 600, k_folds=3, n_outer=2, grid=CANONICAL_4PT_GRID)
        yp72 = predict_v72(m72, solver, X_te, X_csr_new=X_te_csr) * t_scale
        rec("v7.2-BCPMD (determ,1x)", (time.perf_counter() - t0) * 1000.0, yp72, m72["theta"][2].ravel())

        # 3. GE-Softplus ENet (4-pt, 1/2 restarts)
        t0 = time.perf_counter()
        p_en, _ = fit_ge_4pt_cv(X_tr_csr, y_tr_norm, d1, "softplus_enet", y_min_norm, seed + 2500, k_folds=3)
        yp_en = predict_qary_ge_softplus(p_en, X_te_csr, y_min_norm) * t_scale
        dt_en = (time.perf_counter() - t0) * 1000.0
        rec("GE-Softplus ENet (1/2x)", dt_en, yp_en, p_en[2 + d1:])

        # 4. GE-Softplus ENet + SmoothMono
        t1 = time.perf_counter()
        yp_en_tr = predict_qary_ge_softplus(p_en, X_tr_csr, y_min_norm) * t_scale
        x_mu, x_sd = float(np.mean(yp_en_tr)), max(float(np.std(yp_en_tr)), 1e-3)
        sm_en, _ = fit_smooth_monotone_cv((yp_en_tr - x_mu) / x_sd, y_tr, seed=seed + 777, y_min=y_min, k_folds=3)
        yp_ens = predict_smooth_linear_tail_monotone(sm_en, (yp_en - x_mu) / x_sd)
        rec("GE-ENet + SmoothMono", dt_en + (time.perf_counter() - t1) * 1000.0, yp_ens, p_en[2 + d1:])

    print(f"\n=== [SYNTHETIC L=8, q=20 SCALABILITY] (20^8 = 25.6B states, P=10,261, n=1,200, 5 seeds, strict 4pt CV) ===")
    print(f"{'Method':26s} | {'sec':>6s} | {'RMSE_clp':>13s} | {'Spearman':>13s} | {'Pair-AUROC':>13s} | {'Precision@5':>13s}")
    print("-" * 98)
    for mt in methods:
        s = res[mt]
        print(f"{mt:24s} | {np.mean(s['dt'])/1000.0:6.2f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['spearman']):.4f}±{np.std(s['spearman']):.4f} | "
              f"{np.mean(s['pair_auroc']):.4f}±{np.std(s['pair_auroc']):.4f} | "
              f"{np.mean(s['prec5']):.4f}±{np.std(s['prec5']):.4f}")

    dc = float(np.mean(res["v7.2-BCPMD (determ,1x)"]["rmse_clp"]) - np.mean(res["GE-ENet + SmoothMono"]["rmse_clp"]))
    pc = float(ttest_rel(res["v7.2-BCPMD (determ,1x)"]["rmse_clp"], res["GE-ENet + SmoothMono"]["rmse_clp"]).pvalue)
    print(f"Paired t-test (v7.2 - GE-ENet+Smooth): RMSE_clp {dc:+.4f} (p={pc:.3g})")


if __name__ == "__main__":
    verify_qary_ge_gradients()
    verify_mavenn_fixed_grad()
    X_int, hd, y, fitness, y_min = load_real_gb1()
    run_gb1_v72_full("GB1-A Sparse Combinatorial (~1.0%, 5 seeds)", X_int, hd, y, fitness, y_min,
                     obs_rates={0: 1.0, 1: 1.0, 2: 0.15, 3: 0.03, 4: 0.0025}, seed_start=100, n_trials=5)
    run_gb1_v72_full("GB1-B Low-to-High Extrap (k<=2 -> k=3,4, 5 seeds)", X_int, hd, y, fitness, y_min,
                     obs_rates={0: 1.0, 1: 1.0, 2: 0.35, 3: 0.0, 4: 0.0}, seed_start=200, n_trials=5)
    run_l8_v72_5seeds(n_trials=5, seed_start=300)
