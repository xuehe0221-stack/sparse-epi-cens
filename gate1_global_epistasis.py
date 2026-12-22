"""
Hard Gate 1: Head-to-Head Fair Benchmark against Global Epistasis (GE) & Sparse Pairwise Lasso.
Protocol:
  - Identical 10 leak-free random seeds (range(100, 110)) as V3.
  - Strictly leak-free centering/scaling (train uncensored only) & strict 5-fold inner CV on train only.
  - Non-convex GE models run 5 independent random restarts per fit; we log prediction std across restarts
    (restart_std) and pick the lowest-training-objective solution.
  - Part 1A: 5 real landscapes (CR9114-H3, CR6261-H9, CR6261-H1, Omicron ACE2, Poelwijk GFP).
  - Part 1B: CR9114-H3 sample-efficiency curve across 0.2%, 0.6%, 1.5%, and 5.0% of the full landscape.
  - Paired per-seed Delta +/- std and two-sided Wilcoxon signed-rank p-values.
"""
import itertools, math, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr, wilcoxon

from run_all_real_benchmarks import SparseMultiLayerBooleanSolver, build_layer_arrays, flip_geno

warnings.filterwarnings("ignore", category=RuntimeWarning)


def build_pairwise_features(X_bin):
    """Build [X_1, X_2] design matrix of shape (N, L + L*(L-1)//2)."""
    N, L = X_bin.shape
    n2 = L * (L - 1) // 2
    X2 = np.empty((N, n2), dtype=np.float64)
    idx = 0
    for i in range(L):
        xi = X_bin[:, i]
        for j in range(i + 1, L):
            X2[:, idx] = xi * X_bin[:, j]
            idx += 1
    return np.hstack([X_bin, X2])


def _softplus(z):
    return np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0))))


def _sigmoid(z):
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def fit_ge_sigmoid_single(X, y, n1, lam1, lam2, y_min_init, y_span_init, rng):
    """
    Monotonic 4-parameter Sigmoid Global Epistasis:
        phi = b + X @ w
        g(phi) = y_low + softplus(a_span) * sigmoid(phi)
    Minimizes 0.5 * mean((g(phi) - y)^2) + 0.5 * (lam1 ||w1||^2 + lam2 ||w2||^2)
    with analytic gradient via L-BFGS-B.
    """
    n, p = X.shape
    n2 = p - n1

    def obj_and_grad(params):
        y_low = params[0]
        a_span = params[1]
        b = params[2]
        w = params[3:]

        span = float(_softplus(a_span))
        dspan = float(_sigmoid(a_span))

        phi = b + X @ w
        s = _sigmoid(phi)
        yhat = y_low + span * s
        resid = yhat - y

        loss = 0.5 * float(np.mean(resid * resid))
        loss += 0.5 * lam1 * float(np.dot(w[:n1], w[:n1]))
        if n2 > 0:
            loss += 0.5 * lam2 * float(np.dot(w[n1:], w[n1:]))

        d_yhat = resid / n
        g_ylow = float(np.sum(d_yhat))
        g_aspan = float(np.sum(d_yhat * s)) * dspan
        d_phi = d_yhat * (span * s * (1.0 - s))
        g_b = float(np.sum(d_phi))
        g_w = X.T @ d_phi
        g_w[:n1] += lam1 * w[:n1]
        if n2 > 0:
            g_w[n1:] += lam2 * w[n1:]

        grad = np.empty_like(params)
        grad[0] = g_ylow
        grad[1] = g_aspan
        grad[2] = g_b
        grad[3:] = g_w
        return loss, grad

    p0 = np.zeros(3 + p, dtype=np.float64)
    p0[0] = y_min_init + rng.normal(0.0, 0.1)
    p0[1] = max(y_span_init, 0.5) + rng.normal(0.0, 0.2)
    p0[2] = rng.normal(0.0, 0.3)
    p0[3:3 + n1] = rng.normal(0.0, 0.2, size=n1)
    if n2 > 0:
        p0[3 + n1:] = rng.normal(0.0, 0.05, size=n2)

    res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1e-10})
    return res.x, float(res.fun)


def predict_ge_sigmoid(params, X):
    y_low, a_span, b = params[0], params[1], params[2]
    w = params[3:]
    span = float(_softplus(a_span))
    return y_low + span * _sigmoid(b + X @ w)


def fit_ge_softplus_single(X, y, n1, lam1, lam2, y_min_norm, rng):
    """
    Thermodynamic Lower-Clamp Global Epistasis (MoCHI-style lower bound):
        phi = b + X @ w
        tau = softplus(a_tau) + 0.02
        g(phi) = y_min_norm + tau * softplus((phi - y_min_norm) / tau)
    Approaches y_min_norm as phi -> -inf, and approaches phi linearly as phi -> +inf.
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
        loss += 0.5 * lam1 * float(np.dot(w[:n1], w[:n1]))
        if n2 > 0:
            loss += 0.5 * lam2 * float(np.dot(w[n1:], w[n1:]))

        d_yhat = resid / n
        # d(tau * sp(z))/dtau = sp(z) - z * sig(z)
        g_atau = float(np.sum(d_yhat * (sp_z - z * sig_z))) * dtau_da
        d_phi = d_yhat * sig_z
        g_b = float(np.sum(d_phi))
        g_w = X.T @ d_phi
        g_w[:n1] += lam1 * w[:n1]
        if n2 > 0:
            g_w[n1:] += lam2 * w[n1:]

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


def predict_ge_softplus(params, X, y_min_norm):
    a_tau, b = params[0], params[1]
    w = params[2:]
    tau = float(_softplus(a_tau)) + 0.02
    phi = b + X @ w
    return y_min_norm + tau * _softplus((phi - y_min_norm) / tau)


def fit_ge_cv_multirestart(X_tr, y_tr, n1, mode, y_min_norm, seed, n_restarts=5, k_folds=5):
    """
    Strictly leak-free inner K-fold CV for (lam1, lam2) on training set only,
    followed by n_restarts independent random restarts on full training set.
    Returns (best_params, all_restart_params).
    """
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)

    y_span_init = max(float(np.percentile(y_tr, 95) - y_min_norm), 1.0)
    if mode == "add_sig":
        grid = [(1e-4, 0.0), (1e-3, 0.0), (1e-2, 0.0), (1e-1, 0.0)]
    else:
        grid = [(1e-3, 1e-2), (5e-3, 3e-2), (1e-2, 1e-1), (3e-2, 3e-1)]

    best_cv = np.inf
    best_lams = grid[1]
    for lam1, lam2 in grid:
        fold_mse = 0.0
        for fi in range(k_folds):
            va_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            if mode in ("add_sig", "pair_sig"):
                p_f, _ = fit_ge_sigmoid_single(X_tr[tr_idx], y_tr[tr_idx], n1, lam1, lam2, y_min_norm, y_span_init, rng)
                pred_va = predict_ge_sigmoid(p_f, X_tr[va_idx])
            else:
                p_f, _ = fit_ge_softplus_single(X_tr[tr_idx], y_tr[tr_idx], n1, lam1, lam2, y_min_norm, rng)
                pred_va = predict_ge_softplus(p_f, X_tr[va_idx], y_min_norm)
            fold_mse += float(np.sum((pred_va - y_tr[va_idx]) ** 2))
        if fold_mse < best_cv:
            best_cv = fold_mse
            best_lams = (lam1, lam2)

    lam1, lam2 = best_lams
    all_params = []
    best_obj = np.inf
    best_params = None
    for r in range(n_restarts):
        if mode in ("add_sig", "pair_sig"):
            pr, obj = fit_ge_sigmoid_single(X_tr, y_tr, n1, lam1, lam2, y_min_norm, y_span_init, rng)
        else:
            pr, obj = fit_ge_softplus_single(X_tr, y_tr, n1, lam1, lam2, y_min_norm, rng)
        all_params.append(pr)
        if obj < best_obj:
            best_obj = obj
            best_params = pr
    return best_params, all_params


def fit_lasso_fista(X, y, lam, max_iter=600, tol=1e-6):
    """Exact convex L1-regularized pairwise regression (unpenalized intercept) via FISTA."""
    n, p = X.shape
    Xm = X.mean(axis=0)
    ym = y.mean()
    Xc = X - Xm
    yc = y - ym
    # Spectral norm estimate via power iteration
    v = np.ones(p) / math.sqrt(p)
    for _ in range(15):
        v = Xc.T @ (Xc @ v)
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            break
        v /= nv
    L_lip = max(float(np.linalg.norm(Xc @ v) ** 2) / n, 1e-6)
    step = 1.0 / L_lip

    w = np.zeros(p)
    z = np.zeros(p)
    t = 1.0
    for _ in range(max_iter):
        grad = (Xc.T @ (Xc @ z - yc)) / n
        u = z - step * grad
        w_new = np.sign(u) * np.maximum(np.abs(u) - step * lam, 0.0)
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        z = w_new + ((t - 1.0) / t_new) * (w_new - w)
        if np.linalg.norm(w_new - w) <= tol * (1.0 + np.linalg.norm(w)):
            w = w_new
            break
        w = w_new
        t = t_new
    b = ym - float(Xm @ w)
    return b, w


def fit_lasso_cv(X_tr, y_tr, seed, k_folds=5):
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)
    grid = [1e-3, 5e-3, 1e-2, 3e-2, 1e-1]
    best_cv, best_lam = np.inf, 1e-2
    for lam in grid:
        mse = 0.0
        for fi in range(k_folds):
            va_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            b, w = fit_lasso_fista(X_tr[tr_idx], y_tr[tr_idx], lam)
            mse += float(np.sum((b + X_tr[va_idx] @ w - y_tr[va_idx]) ** 2))
        if mse < best_cv:
            best_cv = mse
            best_lam = lam
    return fit_lasso_fista(X_tr, y_tr, best_lam)


def eval_gate1_landscape(name, L, geno_to_y_raw, y_min_raw, floor_tol=1e-6, flip_bits=False,
                         layers=(0, 1, 2, 3, 4), obs_rates=None, n_trials=10, eval_layers=(2, 3, 4)):
    if obs_rates is None:
        obs_rates = {0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}
    if flip_bits:
        geno_to_y_raw = {flip_geno(k): v for k, v in geno_to_y_raw.items()}
    geno_to_y_clean = {k: v for k, v in geno_to_y_raw.items() if not np.isnan(v)}

    solver = SparseMultiLayerBooleanSolver(L, 2, layers)
    y_full_raw, valid_mask, layer_keys = build_layer_arrays(L, layers, geno_to_y_clean)

    all_keys = list(geno_to_y_clean.keys())
    X_all = np.array([[int(c) for c in s] for s in all_keys], dtype=np.float64)
    X_all_pair = build_pairwise_features(X_all)
    y_all_raw = np.array([geno_to_y_clean[s] for s in all_keys], dtype=np.float64)
    wt_all = X_all.sum(axis=1).astype(int)
    key_to_allidx = {s: i for i, s in enumerate(all_keys)}

    # Precompute binary matrices for each layer
    layer_X = {}
    layer_X_pair = {}
    for k in layers:
        Xk = np.array([[int(c) for c in s] for s in layer_keys[k]], dtype=np.float64)
        layer_X[k] = Xk
        layer_X_pair[k] = build_pairwise_features(Xk)

    method_names = [
        "Epi-Cens Sym-H (Ours)",
        "Epi-Cens Asym-H (Ours)",
        "GE-Additive Sigmoid",
        "GE-Pairwise Sigmoid",
        "GE-Pairwise Softplus",
        "Sparse Pairwise Lasso",
        "Multi-Layer LS (Ridge)",
        "Naive Hard-Tobit + L1",
    ]
    res = {m: {"dt": [], "rstd": [], "rmse_unc": [], "rmse_clip": [], "rho_held": [], "rho_unseen": []} for m in method_names}
    obs_cnts, cens_cnts = [], []

    for seed in range(100, 100 + n_trials):
        rng = np.random.default_rng(seed)
        mask_obs, cens_mask = {}, {}
        train_all_mask = np.zeros(len(all_keys), dtype=bool)
        train_unc_vals = []
        X_tr_list, X_tr_pair_list, y_tr_raw_list = [], [], []
        n_obs, n_cens = 0, 0

        for k in layers:
            n_k = len(y_full_raw[k])
            mk = valid_mask[k] & (rng.random(n_k) < obs_rates[k])
            ck = mk & (y_full_raw[k] <= y_min_raw + floor_tol)
            mask_obs[k] = mk
            cens_mask[k] = ck
            n_obs += int(mk.sum())
            n_cens += int(ck.sum())
            unc_k = mk & (~ck)
            if unc_k.any():
                train_unc_vals.append(y_full_raw[k][unc_k])
            if mk.any():
                X_tr_list.append(layer_X[k][mk])
                X_tr_pair_list.append(layer_X_pair[k][mk])
                y_tr_raw_list.append(y_full_raw[k][mk])
            for idx in np.where(mk)[0]:
                s = layer_keys[k][idx]
                if s in key_to_allidx:
                    train_all_mask[key_to_allidx[s]] = True

        obs_cnts.append(n_obs)
        cens_cnts.append(n_cens)

        if valid_mask[0][0] and mask_obs[0][0]:
            y_wt = float(y_full_raw[0][0])
        else:
            y_wt = float(np.median(np.concatenate(train_unc_vals)))
        train_unc_concat = np.concatenate(train_unc_vals)
        train_scale = max(float(np.std(train_unc_concat)) if len(train_unc_concat) > 5 else 1.0, 0.1)

        y_obs_norm = {k: np.where(valid_mask[k], (y_full_raw[k] - y_wt) / train_scale, 0.0) for k in layers}
        y_min_norm = (y_min_raw - y_wt) / train_scale

        X_tr_1 = np.vstack(X_tr_list)
        X_tr_2 = np.vstack(X_tr_pair_list)
        y_tr_norm = (np.concatenate(y_tr_raw_list) - y_wt) / train_scale

        # Held-out sets
        X_h1_list, X_h2_list, y_true_h_list = [], [], []
        for k in eval_layers:
            if k in layers:
                held = valid_mask[k] & (~mask_obs[k])
                X_h1_list.append(layer_X[k][held])
                X_h2_list.append(layer_X_pair[k][held])
                y_true_h_list.append(y_full_raw[k][held])
        X_h1 = np.vstack(X_h1_list)
        X_h2 = np.vstack(X_h2_list)
        y_true_h = np.concatenate(y_true_h_list)
        unc_h = y_true_h > y_min_raw + floor_tol

        unseen_ge2 = (wt_all >= 2) & (~train_all_mask)
        X_u1 = X_all[unseen_ge2]
        X_u2 = X_all_pair[unseen_ge2]
        y_u_true = y_all_raw[unseen_ge2]

        def record(mname, dt, rstd, y_pred_h, y_pred_u):
            rmse_unc = float(np.sqrt(np.mean((y_pred_h[unc_h] - y_true_h[unc_h]) ** 2))) if unc_h.sum() > 2 else np.nan
            rmse_clp = float(np.sqrt(np.mean((np.maximum(y_pred_h, y_min_raw) - y_true_h) ** 2)))
            rho_h = float(spearmanr(y_pred_h, y_true_h).statistic)
            rho_u = float(spearmanr(y_pred_u, y_u_true).statistic)
            res[mname]["dt"].append(dt)
            res[mname]["rstd"].append(rstd)
            res[mname]["rmse_unc"].append(rmse_unc)
            res[mname]["rmse_clip"].append(rmse_clp)
            res[mname]["rho_held"].append(rho_h)
            res[mname]["rho_unseen"].append(rho_u)

        # 1. Convex ADMM methods
        for mname, loss in [
            ("Epi-Cens Sym-H (Ours)", "epi_cens_symh"),
            ("Epi-Cens Asym-H (Ours)", "epi_cens_asym"),
            ("Multi-Layer LS (Ridge)", "ls"),
            ("Naive Hard-Tobit + L1", "naive_tobit_l1"),
        ]:
            t0 = time.perf_counter()
            th_norm, _, _ = solver.fit_admm(
                y_obs_norm, mask_obs, cens_mask, y_min=y_min_norm, loss=loss,
                beta_h=3.0, base_lams=(0.0, 0.02, 0.15), rho=2.0,
                max_iter=2000, eps_abs=1e-4, eps_rel=1e-3
            )
            dt = (time.perf_counter() - t0) * 1000.0
            preds_norm = solver.forward(th_norm)
            y_ph = np.concatenate([preds_norm[k][valid_mask[k] & (~mask_obs[k])] * train_scale + y_wt for k in eval_layers if k in layers])
            y_pu = solver.predict_binary_matrix(th_norm, X_u1) * train_scale + y_wt
            record(mname, dt, 0.0, y_ph, y_pu)

        # 2. GE-Additive Sigmoid (5 restarts + 5-fold inner CV)
        t0 = time.perf_counter()
        bp, allp = fit_ge_cv_multirestart(X_tr_1, y_tr_norm, L, "add_sig", y_min_norm, seed + 1000, n_restarts=5)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = predict_ge_sigmoid(bp, X_h1) * train_scale + y_wt
        y_pu = predict_ge_sigmoid(bp, X_u1) * train_scale + y_wt
        r_preds = np.array([predict_ge_sigmoid(p, X_h1) * train_scale + y_wt for p in allp])
        rstd = float(np.mean(np.std(r_preds, axis=0)))
        record("GE-Additive Sigmoid", dt, rstd, y_ph, y_pu)

        # 3. GE-Pairwise Sigmoid (5 restarts + 5-fold inner CV)
        t0 = time.perf_counter()
        bp, allp = fit_ge_cv_multirestart(X_tr_2, y_tr_norm, L, "pair_sig", y_min_norm, seed + 2000, n_restarts=5)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = predict_ge_sigmoid(bp, X_h2) * train_scale + y_wt
        y_pu = predict_ge_sigmoid(bp, X_u2) * train_scale + y_wt
        r_preds = np.array([predict_ge_sigmoid(p, X_h2) * train_scale + y_wt for p in allp])
        rstd = float(np.mean(np.std(r_preds, axis=0)))
        record("GE-Pairwise Sigmoid", dt, rstd, y_ph, y_pu)

        # 4. GE-Pairwise Softplus-Clamp (5 restarts + 5-fold inner CV)
        t0 = time.perf_counter()
        bp, allp = fit_ge_cv_multirestart(X_tr_2, y_tr_norm, L, "pair_sp", y_min_norm, seed + 3000, n_restarts=5)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = predict_ge_softplus(bp, X_h2, y_min_norm) * train_scale + y_wt
        y_pu = predict_ge_softplus(bp, X_u2, y_min_norm) * train_scale + y_wt
        r_preds = np.array([predict_ge_softplus(p, X_h2, y_min_norm) * train_scale + y_wt for p in allp])
        rstd = float(np.mean(np.std(r_preds, axis=0)))
        record("GE-Pairwise Softplus", dt, rstd, y_ph, y_pu)

        # 5. Sparse Pairwise Lasso (convex, 5-fold inner CV)
        t0 = time.perf_counter()
        b_l, w_l = fit_lasso_cv(X_tr_2, y_tr_norm, seed + 4000)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = (b_l + X_h2 @ w_l) * train_scale + y_wt
        y_pu = (b_l + X_u2 @ w_l) * train_scale + y_wt
        record("Sparse Pairwise Lasso", dt, 0.0, y_ph, y_pu)

    tot_floor = np.mean(y_all_raw <= y_min_raw + floor_tol) * 100
    print(f"\n=== {name} (L={L}, N={len(all_keys)}, floor={tot_floor:.1f}%, avg_obs={np.mean(obs_cnts):.0f} [{100*np.mean(obs_cnts)/len(all_keys):.2f}%], obs_cens={100*np.mean(cens_cnts)/max(np.mean(obs_cnts),1):.1f}%, {n_trials} seeds) ===")
    print(f"{'Method':24s} | {'ms':>6s} | {'rst_sd':>6s} | {'RMSE_unc':>13s} | {'RMSE_clp':>13s} | {'rho_234':>13s} | {'rho_unseen':>13s}")
    print("-" * 108)
    for m in method_names:
        s = res[m]
        print(f"{m:24s} | {np.mean(s['dt']):6.1f} | {np.mean(s['rstd']):6.4f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['rmse_clip']):.4f}±{np.std(s['rmse_clip']):.4f} | "
              f"{np.mean(s['rho_held']):.4f}±{np.std(s['rho_held']):.4f} | "
              f"{np.mean(s['rho_unseen']):.4f}±{np.std(s['rho_unseen']):.4f}")

    ours = res["Epi-Cens Sym-H (Ours)"]
    print("  Paired Delta (Epi-Cens Sym-H minus GE/Lasso; negative RMSE & positive rho = Ours better; Wilcoxon p):")
    for base in ["GE-Additive Sigmoid", "GE-Pairwise Sigmoid", "GE-Pairwise Softplus", "Sparse Pairwise Lasso"]:
        b = res[base]
        parts = []
        for key, lbl in [("rmse_unc", "dRMSE_unc"), ("rmse_clip", "dRMSE_clp"), ("rho_unseen", "drho_unseen")]:
            diff = np.array(ours[key]) - np.array(b[key])
            try:
                p_val = float(wilcoxon(diff).pvalue)
            except Exception:
                p_val = 1.0
            parts.append(f"{lbl}={np.mean(diff):+.4f}±{np.std(diff):.4f} (p={p_val:.3g})")
        print(f"    vs {base:22s}: " + " | ".join(parts))


if __name__ == "__main__":
    df1 = pd.read_csv("data/cr9114.csv", dtype={"genotype": str})
    cr9114_h3 = dict(zip(df1["genotype"], df1["h3_mean"]))

    df2 = pd.read_csv("data/cr6261.csv", dtype={"genotype": str})
    cr6261_h1 = dict(zip(df2["genotype"], df2["h1_mean"]))
    cr6261_h9 = dict(zip(df2["genotype"], df2["h9_mean"]))

    df3 = pd.read_csv("data/omicron_ace2.tsv", sep="\t", dtype={"geno": str})
    df3["geno_pad"] = df3["geno"].str.zfill(15)
    omicron = dict(zip(df3["geno_pad"], df3["log10Kd"]))

    df4 = pd.read_excel("data/poelwijk_gfp.xlsx", sheet_name="genodata").iloc[1:].copy()
    g4 = df4.iloc[:, 0].astype(str).str.replace("'", "", regex=False).str.strip()
    y4 = pd.to_numeric(df4.iloc[:, 2], errors="coerce")
    gfp = dict(zip(g4, y4))

    print("######################################################################")
    print("# PART 1A: 5 REAL BIOLOGICAL LANDSCAPES (HEAD-TO-HEAD VS GLOBAL EPISTASIS)")
    print("######################################################################")
    eval_gate1_landscape("1. CR9114-H3 (L=16, 89% floor)", 16, cr9114_h3, y_min_raw=6.0, flip_bits=True,
                         layers=(0, 1, 2, 3, 4), obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, n_trials=10)
    eval_gate1_landscape("2. CR6261-H9 (L=11, 20% floor)", 11, cr6261_h9, y_min_raw=7.0, flip_bits=True,
                         layers=(0, 1, 2, 3, 4), obs_rates={0: 1.0, 1: 1.0, 2: 0.60, 3: 0.30, 4: 0.15}, n_trials=10)
    eval_gate1_landscape("3. CR6261-H1 (L=11, 11% floor)", 11, cr6261_h1, y_min_raw=7.0, flip_bits=True,
                         layers=(0, 1, 2, 3, 4), obs_rates={0: 1.0, 1: 1.0, 2: 0.60, 3: 0.30, 4: 0.15}, n_trials=10)
    eval_gate1_landscape("4. Omicron BA.1 ACE2 (L=15, 0% floor)", 15, omicron, y_min_raw=6.87, flip_bits=False,
                         layers=(0, 1, 2, 3, 4), obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, n_trials=10)
    eval_gate1_landscape("5. Poelwijk GFP (L=13, 54% fuzzy dark)", 13, gfp, y_min_raw=0.32, floor_tol=0.0, flip_bits=False,
                         layers=(0, 1, 2, 3, 4), obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.30, 4: 0.15}, n_trials=10)

    print("\n######################################################################")
    print("# PART 1B: CR9114-H3 SAMPLE-EFFICIENCY CURVE (0.2% / 0.6% / 1.5% / 5.0%)")
    print("######################################################################")
    # Layers 0..5 contain 1 + 16 + 120 + 560 + 1820 + 4368 = 6885 variants (10.5% of 65536).
    regimes = [
        ("CR9114-H3 @ ~0.2% obs", (0, 1, 2, 3, 4), {0: 1.0, 1: 1.0, 2: 0.35, 3: 0.10, 4: 0.01}),
        ("CR9114-H3 @ ~0.6% obs", (0, 1, 2, 3, 4), {0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}),
        ("CR9114-H3 @ ~1.5% obs", (0, 1, 2, 3, 4), {0: 1.0, 1: 1.0, 2: 0.80, 3: 0.50, 4: 0.33}),
        ("CR9114-H3 @ ~5.0% obs", (0, 1, 2, 3, 4, 5), {0: 1.0, 1: 1.0, 2: 0.90, 3: 0.70, 4: 0.55, 5: 0.40}),
    ]
    for label, lay, rates in regimes:
        eval_gate1_landscape(label, 16, cr9114_h3, y_min_raw=6.0, flip_bits=True,
                             layers=lay, obs_rates=rates, n_trials=10, eval_layers=(2, 3, 4))
