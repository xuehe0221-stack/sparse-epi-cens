"""
Epistasis Track 1 (v6.2) — Unified, Audit-Hardened Benchmark Suite (All 7 Real Biological Assays):
  Addresses all P0/P1/P2 blind-audit findings:
    - Calls scipy.optimize.check_grad on both MAVE-NN MonoNN+Huber and GE-Softplus ElasticNet.
    - Uses SparseEpiCensSolverV62 (exact Boyd et al. W^T dual residual, post-update eps_dual, exact sparse w2).
    - Logs ADMM CV convergence rates and final iteration counts.
    - Gives ALL GE baselines (GE-Softplus, GE-Softplus ElasticNet, MAVE-NN MonoNN+Huber) an identical
      6-point wide 1/n-scaled CV grid, multi-start inner CV (n_restarts_cv=2), and floor-aligned CV MSE.
    - Includes Epi-Cens Sym-H (V5) in every single table (no selective omission).
    - Reports both same-order held-out RMSE (k=2..4) AND higher-order extrapolation RMSE (k>=5).
    - Reports two-sided paired t-test p-values and signed mean differences Delta = mean(v6.2+Iso - best_GE).
"""
import math, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from scipy.stats import ttest_rel

from run_all_real_benchmarks import build_layer_arrays, flip_geno
from gate1_global_epistasis import (
    build_pairwise_features, _softplus, _sigmoid,
    predict_ge_softplus, fit_lasso_cv
)
from benchmark_v6_upgraded_vs_top_ge import (
    compute_auroc, fit_isotonic_pava, predict_isotonic, predict_mavenn_mono_nn
)
from v62_solver import (
    SparseEpiCensSolverV62, fit_sparse_epicens_cv_v62, fit_fair_ge_cv_v62
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def verify_all_analytic_gradients():
    rng0 = np.random.default_rng(0)
    X0 = rng0.integers(0, 2, size=(15, 8)).astype(float)
    y0 = rng0.normal(size=15)

    # 1. MAVE-NN MonoNN+Huber
    def _f_nn(p):
        a0, c, s, d, b, w = p[0], p[1:6], p[6:11], p[11:16], p[16], p[17:]
        z = (b + X0 @ w)[:, None] * _softplus(s)[None, :] + d[None, :]
        r = a0 + np.tanh(z) @ _softplus(c) - y0
        ar = np.abs(r)
        hl = np.where(ar <= 0.5, 0.5 * r * r, 0.5 * (ar - 0.25))
        return float(np.mean(hl)) + 0.5 * 0.01 * np.dot(w[:4], w[:4]) + 0.5 * 0.05 * np.dot(w[4:], w[4:]) + 5e-5 * (np.dot(c, c) + np.dot(s, s) + np.dot(d, d))

    def _g_nn(p):
        a0, c, s, d, b, w = p[0], p[1:6], p[6:11], p[11:16], p[16], p[17:]
        spc, sigc, sps, sigs = _softplus(c), _sigmoid(c), _softplus(s), _sigmoid(s)
        phi = b + X0 @ w
        z = phi[:, None] * sps[None, :] + d[None, :]
        th = np.tanh(z); sech2 = 1.0 - th * th
        r = a0 + th @ spc - y0
        dh = np.where(np.abs(r) <= 0.5, r, 0.5 * np.sign(r)) / len(y0)
        dz = dh[:, None] * (spc[None, :] * sech2)
        gw = X0.T @ (dz @ sps); gw[:4] += 0.01 * w[:4]; gw[4:] += 0.05 * w[4:]
        return np.concatenate([[np.sum(dh)], (th.T @ dh) * sigc + 1e-4 * c, (dz.T @ phi) * sigs + 1e-4 * s, np.sum(dz, axis=0) + 1e-4 * d, [np.sum(dz @ sps)], gw])

    # 2. GE-Softplus ElasticNet (matching fit_ge_softplus_enet_single)
    def _f_en(p):
        tau = float(_softplus(p[0])) + 0.02
        b, w = p[1], p[2:]
        yhat = -1.5 + tau * _softplus(((b + X0 @ w) - (-1.5)) / tau)
        w2 = w[4:]
        return 0.5 * float(np.mean((yhat - y0) ** 2)) + 0.5 * 0.02 * float(np.dot(w[:4], w[:4])) + 0.5 * 0.05 * float(np.dot(w2, w2)) + 0.1 * float(np.sum(np.sqrt(w2 * w2 + 1e-6)))

    def _g_en(p):
        tau = float(_softplus(p[0])) + 0.02; dtau = float(_sigmoid(p[0]))
        b, w = p[1], p[2:]
        phi = b + X0 @ w; z = (phi - (-1.5)) / tau; sp = _softplus(z); sig = _sigmoid(z)
        yhat = -1.5 + tau * sp; r = (yhat - y0) / len(y0)
        w2 = w[4:]; sq = np.sqrt(w2 * w2 + 1e-6)
        g_atau = float(np.sum(r * (sp - z * sig))) * dtau
        d_phi = r * sig; g_b = float(np.sum(d_phi)); g_w = X0.T @ d_phi
        g_w[:4] += 0.02 * w[:4]; g_w[4:] += 0.05 * w2 + 0.1 * (w2 / sq)
        return np.concatenate([[g_atau, g_b], g_w])

    err_nn = check_grad(_f_nn, _g_nn, rng0.normal(size=25))
    err_en = check_grad(_f_en, _g_en, rng0.normal(size=10))
    print(f"[Gradient Check] MAVE-NN MonoNN+Huber: {err_nn:.3e} | GE-Softplus ElasticNet: {err_en:.3e}")


def run_dataset_v62(name, L, geno_to_y_raw, y_min_raw, floor_tol=1e-6, flip_bits=False,
                    layers=(0, 1, 2, 3, 4), obs_rates=None, seed_start=100, n_trials=5, has_floor_auroc=True):
    if flip_bits:
        geno_to_y_raw = {flip_geno(k): v for k, v in geno_to_y_raw.items()}
    geno_to_y_clean = {k: v for k, v in geno_to_y_raw.items() if not np.isnan(v)}

    solver = SparseEpiCensSolverV62(L, 2, layers)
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
        "Sparse Epi-Cens (v6.2)",
        "Sparse Epi-Cens+Iso(v6.2)",
        "GE-Softplus (6pt-CV)",
        "GE-Softplus ENet (6pt-CV)",
        "MAVE-NN MonoNN (6pt-CV)",
        "Sparse Pairwise Lasso",
    ]
    res = {m: {"dt": [], "rmse_unc": [], "rmse_clp": [], "rmse_ge5": [], "auroc": []} for m in methods}
    v62_infos = []
    obs_pcts = []

    for seed in range(seed_start, seed_start + n_trials):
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

        obs_pcts.append(100.0 * float(train_all_mask.sum()) / len(all_keys))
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
        ge5_in_u = wt_all[unseen_ge2] >= 5

        def rec(m, dt, y_ph, y_pu):
            ru = float(np.sqrt(np.mean((y_ph[unc_h] - y_true_h[unc_h]) ** 2))) if unc_h.sum() > 2 else np.nan
            rc = float(np.sqrt(np.mean((np.maximum(y_ph, y_min_raw) - y_true_h) ** 2)))
            r5 = float(np.sqrt(np.mean((np.maximum(y_pu[ge5_in_u], y_min_raw) - y_u_true[ge5_in_u]) ** 2))) if ge5_in_u.sum() > 2 else np.nan
            au = compute_auroc(y_u_bin, y_pu) if has_floor_auroc else np.nan
            res[m]["dt"].append(dt)
            res[m]["rmse_unc"].append(ru)
            res[m]["rmse_clp"].append(rc)
            res[m]["rmse_ge5"].append(r5)
            res[m]["auroc"].append(au)

        # 1. V5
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

        # 2. v6.2 Sparse Epi-Cens
        t0 = time.perf_counter()
        th_sp, info = fit_sparse_epicens_cv_v62(solver, y_obs_norm, mask_obs, cens_mask, y_min_norm, seed + 500)
        dt_sp = (time.perf_counter() - t0) * 1000.0
        v62_infos.append(info)
        pr_sp = solver.forward(th_sp)
        y_ph_sp = np.concatenate([pr_sp[k][valid_mask[k] & (~mask_obs[k])] * train_scale + y_wt for k in (2, 3, 4)])
        y_pu_sp = solver.predict_binary_matrix(th_sp, X_u1) * train_scale + y_wt
        rec("Sparse Epi-Cens (v6.2)", dt_sp, y_ph_sp, y_pu_sp)

        # 3. v6.2 + Iso
        t1 = time.perf_counter()
        y_tr_pred_sp = np.concatenate([pr_sp[k][mask_obs[k]] * train_scale + y_wt for k in layers if mask_obs[k].any()])
        kx, ky = fit_isotonic_pava(y_tr_pred_sp, y_tr_raw)
        y_ph_iso = predict_isotonic(kx, ky, y_ph_sp)
        y_pu_iso = predict_isotonic(kx, ky, y_pu_sp)
        dt_iso = dt_sp + (time.perf_counter() - t1) * 1000.0
        rec("Sparse Epi-Cens+Iso(v6.2)", dt_iso, y_ph_iso, y_pu_iso)

        # 4. GE-Softplus (6pt, 2-restart inner CV)
        t0 = time.perf_counter()
        bp_sp, _ = fit_fair_ge_cv_v62(X_tr_2, y_tr_norm, L, "softplus", y_min_norm, seed + 2000, n_restarts_cv=2, n_restarts_final=5)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = predict_ge_softplus(bp_sp, X_h2, y_min_norm) * train_scale + y_wt
        y_pu = predict_ge_softplus(bp_sp, X_u2, y_min_norm) * train_scale + y_wt
        rec("GE-Softplus (6pt-CV)", dt, y_ph, y_pu)

        # 5. GE-Softplus ElasticNet (P2 L1+L2 ablation)
        t0 = time.perf_counter()
        bp_en, _ = fit_fair_ge_cv_v62(X_tr_2, y_tr_norm, L, "softplus_enet", y_min_norm, seed + 2500, n_restarts_cv=2, n_restarts_final=5)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = predict_ge_softplus(bp_en, X_h2, y_min_norm) * train_scale + y_wt
        y_pu = predict_ge_softplus(bp_en, X_u2, y_min_norm) * train_scale + y_wt
        rec("GE-Softplus ENet (6pt-CV)", dt, y_ph, y_pu)

        # 6. MAVE-NN MonoNN+Huber (6pt, 2-restart inner CV, floor-aligned CV MSE)
        t0 = time.perf_counter()
        bp_nn, _ = fit_fair_ge_cv_v62(X_tr_2, y_tr_norm, L, "mavenn", y_min_norm, seed + 3000, n_restarts_cv=2, n_restarts_final=5)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = predict_mavenn_mono_nn(bp_nn, X_h2) * train_scale + y_wt
        y_pu = predict_mavenn_mono_nn(bp_nn, X_u2) * train_scale + y_wt
        rec("MAVE-NN MonoNN (6pt-CV)", dt, y_ph, y_pu)

        # 7. Sparse Pairwise Lasso
        t0 = time.perf_counter()
        b_l, w_l = fit_lasso_cv(X_tr_2, y_tr_norm, seed + 4000)
        dt = (time.perf_counter() - t0) * 1000.0
        y_ph = (b_l + X_h2 @ w_l) * train_scale + y_wt
        y_pu = (b_l + X_u2 @ w_l) * train_scale + y_wt
        rec("Sparse Pairwise Lasso", dt, y_ph, y_pu)

    avg_cv_conv = 100.0 * np.mean([x["cv_conv_rate"] for x in v62_infos])
    full_conv = sum(1 for x in v62_infos if x["full_conv"])
    print(f"\n=== {name} | obs={np.mean(obs_pcts):.2f}% | seeds={seed_start}..{seed_start+n_trials-1} ===")
    print(f"v6.2 ADMM convergence: CV={avg_cv_conv:.1f}%, Full={full_conv}/{n_trials} | cfgs={[x['cfg'] for x in v62_infos]}")
    print(f"{'Method':26s} | {'ms':>6s} | {'RMSE_unc(2-4)':>13s} | {'RMSE_clp(2-4)':>13s} | {'RMSE_clp(>=5)':>13s} | {'AUROC(bind)':>13s}")
    print("-" * 98)
    for m in methods:
        s = res[m]
        au_str = f"{np.nanmean(s['auroc']):.4f}±{np.nanstd(s['auroc']):.4f}" if not np.all(np.isnan(s['auroc'])) else "     N/A     "
        r5_str = f"{np.nanmean(s['rmse_ge5']):.4f}±{np.nanstd(s['rmse_ge5']):.4f}" if not np.all(np.isnan(s['rmse_ge5'])) else "     N/A     "
        print(f"{m:26s} | {np.mean(s['dt']):6.1f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{r5_str:>13s} | {au_str:>13s}")

    # Paired t-test: v6.2+Iso vs best GE baseline on RMSE_clp(2-4) & RMSE_clp(>=5)
    ge_list = ["GE-Softplus (6pt-CV)", "GE-Softplus ENet (6pt-CV)", "MAVE-NN MonoNN (6pt-CV)"]
    best_ge_c = min(ge_list, key=lambda m: np.mean(res[m]["rmse_clp"]))
    d_c = float(np.mean(res["Sparse Epi-Cens+Iso(v6.2)"]["rmse_clp"]) - np.mean(res[best_ge_c]["rmse_clp"]))
    p_t_c = float(ttest_rel(res["Sparse Epi-Cens+Iso(v6.2)"]["rmse_clp"], res[best_ge_c]["rmse_clp"]).pvalue)
    best_ge_5 = min(ge_list, key=lambda m: np.nanmean(res[m]["rmse_ge5"]))
    d_5 = float(np.nanmean(res["Sparse Epi-Cens+Iso(v6.2)"]["rmse_ge5"]) - np.nanmean(res[best_ge_5]["rmse_ge5"]))
    p_t_5 = float(ttest_rel(res["Sparse Epi-Cens+Iso(v6.2)"]["rmse_ge5"], res[best_ge_5]["rmse_ge5"]).pvalue)
    print(f"Paired t-test (v6.2+Iso - best GE): k=2..4 vs {best_ge_c} Delta={d_c:+.4f} (p={p_t_c:.4g}) | k>=5 vs {best_ge_5} Delta={d_5:+.4f} (p={p_t_5:.4g})")


if __name__ == "__main__":
    verify_all_analytic_gradients()

    df1 = pd.read_csv("data/cr9114.csv", dtype={"genotype": str})
    cr9114_h3 = dict(zip(df1["genotype"], df1["h3_mean"]))
    cr9114_h1 = dict(zip(df1["genotype"], df1["h1_mean"]))
    df2 = pd.read_csv("data/cr6261.csv", dtype={"genotype": str})
    cr6261_h1 = dict(zip(df2["genotype"], df2["h1_mean"]))
    cr6261_h9 = dict(zip(df2["genotype"], df2["h9_mean"]))
    df3 = pd.read_csv("data/omicron_ace2.tsv", sep="\t", dtype={"geno": str})
    df3["geno_pad"] = df3["geno"].str.zfill(15)
    omicron = dict(zip(df3["geno_pad"], df3["log10Kd"]))
    dfg = pd.read_excel("data/poelwijk_gfp.xlsx")
    gfp = dict(zip(dfg["binary"].iloc[1:].astype(str).str.strip("'"), pd.to_numeric(dfg["brightness"].iloc[1:], errors="coerce")))

    # Part A: 4 Core Benchmarks
    run_dataset_v62("CORE 1. CR9114-H3 @ 0.2% (89% floor)", 16, cr9114_h3, 6.0, flip_bits=True,
                    obs_rates={0: 1.0, 1: 1.0, 2: 0.35, 3: 0.10, 4: 0.01}, seed_start=100, n_trials=5, has_floor_auroc=True)
    run_dataset_v62("CORE 2. CR9114-H3 @ 0.6% (89% floor)", 16, cr9114_h3, 6.0, flip_bits=True,
                    obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, seed_start=100, n_trials=5, has_floor_auroc=True)
    run_dataset_v62("CORE 3. CR6261-H1 (11% floor, double-sat)", 11, cr6261_h1, 7.0, flip_bits=True,
                    obs_rates={0: 1.0, 1: 1.0, 2: 0.60, 3: 0.30, 4: 0.15}, seed_start=100, n_trials=5, has_floor_auroc=True)
    run_dataset_v62("CORE 4. Omicron BA.1 ACE2 (0% floor)", 15, omicron, 6.87, flip_bits=False,
                    obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, seed_start=100, n_trials=5, has_floor_auroc=False)

    # Part B: 3 Held-Out Assays Excluded from v6.0/v6.1 Grid Design
    run_dataset_v62("HELDOUT A. Poelwijk GFP (strong nonlinear GE)", 13, gfp, 0.15, flip_bits=False,
                    obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, seed_start=200, n_trials=5, has_floor_auroc=False)
    run_dataset_v62("HELDOUT B. CR9114-H1 (2.6% floor)", 16, cr9114_h1, 7.0, flip_bits=True,
                    obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, seed_start=200, n_trials=5, has_floor_auroc=True)
    run_dataset_v62("HELDOUT C. CR6261-H9 (20.2% floor, double-sat)", 11, cr6261_h9, 7.0, flip_bits=True,
                    obs_rates={0: 1.0, 1: 1.0, 2: 0.60, 3: 0.30, 4: 0.15}, seed_start=200, n_trials=5, has_floor_auroc=True)
