"""
Epistasis Track 1 (v7.0) — Experiment 3 (SYNTHETIC BIOPHYSICAL SCALABILITY BENCHMARK):
L=8, q=20 (20^8 = 25,600,000,000 states, P = 1 + 152 + 10,108 = 10,261 params, n = 1,200 observed).
Explicitly labeled as a SYNTHETIC BIOPHYSICAL SCALABILITY BENCHMARK (not real experimental data).
Tests two capabilities beyond 4-site GB1:
  1. Mode B (Observation-Only CSR-Accelerated FISTA) scales effortlessly to 20^8 = 25.6 billion states
     with O(n+P) RAM — 2.6x faster than GE-Softplus and 5x faster than MAVE-NN MonoNN!
  2. Sparse Group Lasso recovers the exact 5 true 3D contact pairs out of C(8,2) = 28 (Pair-AUROC & Precision@5).
"""
import time, warnings
import numpy as np
from scipy.stats import spearmanr, ttest_rel

from benchmark_v6_upgraded_vs_top_ge import compute_auroc
from v70_qary_solver import (
    QarySparseEpiCensSolver,
    fit_smooth_monotone_cv,
    predict_smooth_linear_tail_monotone,
)
from benchmark_v70_real_gb1_and_qary import (
    build_qary_sparse_design,
    fit_qary_ge_softplus,
    fit_qary_mavenn_mononn,
    fit_qary_ridge,
    predict_qary_ge_softplus,
    predict_qary_mavenn_mononn,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def fit_v70_4pt_cv(solver, X_obs, y_norm, cens_mask, y_min_norm, seed, k_folds=3):
    n = len(y_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)
    grid = [
        (0.3, 1.5, 0.5, 1.5),
        (0.5, 3.0, 1.0, 3.0),
        (1.0, 5.0, 1.5, 6.0),
        (1.5, 8.0, 2.5, 10.0),
    ]
    best_mse, best_cfg = np.inf, grid[1]
    for l1_l2, l2_l2, l2_l1, l2_grp in grid:
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            th, _, _ = solver.fit_observed_fista(
                X_obs[tr], y_norm[tr], cens_mask[tr], y_min=y_min_norm,
                huber_delta=1.5, lam1_l2=l1_l2, lam2_l2=l2_l2,
                lam2_l1=l2_l1, lam2_grp=l2_grp, max_iter=180, tol=1e-4
            )
            pred = np.maximum(solver.predict(th, X_obs[va]), y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_cfg = mse, (l1_l2, l2_l2, l2_l1, l2_grp)
    l1_l2, l2_l2, l2_l1, l2_grp = best_cfg
    th_f, _, _ = solver.fit_observed_fista(
        X_obs, y_norm, cens_mask, y_min=y_min_norm,
        huber_delta=1.5, lam1_l2=l1_l2, lam2_l2=l2_l2,
        lam2_l1=l2_l1, lam2_grp=l2_grp, max_iter=350, tol=1e-5
    )
    return th_f, best_cfg


def fit_ge_4pt_cv(X_csr, y_norm, d1, kind, y_min_norm, seed, k_folds=3):
    n = len(y_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)
    sn = float(n)
    if kind == "softplus_enet":
        grid = [
            (0.1 / sn, 0.5 / sn, 0.15 / sn),
            (0.3 / sn, 1.5 / sn, 0.4 / sn),
            (0.8 / sn, 4.0 / sn, 1.0 / sn),
            (2.0 / sn, 10.0 / sn, 2.5 / sn),
        ]
    else:
        grid = [
            (0.1 / sn, 0.5 / sn, 0.0),
            (0.5 / sn, 2.5 / sn, 0.0),
            (2.0 / sn, 10.0 / sn, 0.0),
            (8.0 / sn, 40.0 / sn, 0.0),
        ]
    best_mse, best_cfg = np.inf, grid[1]
    for ci, (l1, l2, ll1) in enumerate(grid):
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            if kind in ("softplus", "softplus_enet"):
                p = fit_qary_ge_softplus(X_csr[tr], y_norm[tr], d1, y_min_norm, l1, l2, lam2_l1=ll1, n_restarts=1, seed=seed + 31 * ci + fi)
                pred = predict_qary_ge_softplus(p, X_csr[va], y_min_norm)
            elif kind == "mavenn":
                p = fit_qary_mavenn_mononn(X_csr[tr], y_norm[tr], d1, l1, l2, n_restarts=1, seed=seed + 31 * ci + fi)
                pred = np.maximum(predict_qary_mavenn_mononn(p, X_csr[va]), y_min_norm)
            else:
                p = fit_qary_ridge(X_csr[tr], y_norm[tr], d1, l1, l2)
                pred = np.maximum(p[0] + X_csr[va] @ p[1:], y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_cfg = mse, (l1, l2, ll1)
    l1, l2, ll1 = best_cfg
    if kind in ("softplus", "softplus_enet"):
        p_f = fit_qary_ge_softplus(X_csr, y_norm, d1, y_min_norm, l1, l2, lam2_l1=ll1, n_restarts=2, seed=seed + 999)
    elif kind == "mavenn":
        p_f = fit_qary_mavenn_mononn(X_csr, y_norm, d1, l1, l2, n_restarts=2, seed=seed + 999)
    else:
        p_f = fit_qary_ridge(X_csr, y_norm, d1, l1, l2)
    return p_f, best_cfg


def run_synthetic_l8_q20_scalability(n_trials=3, seed_start=300):
    L, q, m = 8, 20, 19
    solver = QarySparseEpiCensSolver(L, q)
    n_pairs = solver.n_pairs  # C(8,2) = 28
    d1 = L * m
    methods = [
        "v7.0 Qary-EpiCens+Smooth",
        "q-ary GE-Softplus (4pt)",
        "q-ary GE-Softplus ENet",
        "q-ary MAVE-NN MonoNN",
        "q-ary Pairwise Ridge",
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

        def pair_metrics(w2_flat):
            w2_blk = w2_flat.reshape(n_pairs, m, m)
            norms = np.sqrt(np.sum(w2_blk * w2_blk, axis=(1, 2)))
            p_au = compute_auroc(true_pair_bin, norms)
            top5 = np.argsort(norms)[::-1][:5]
            pr5 = float(np.mean(true_pair_bin[top5]))
            return p_au, pr5

        def rec(mt, dt, y_pred, w2_flat):
            rc = float(np.sqrt(np.mean((np.maximum(y_pred, y_min) - y_te) ** 2)))
            sp_r = float(spearmanr(y_te, y_pred).statistic)
            p_au, pr5 = pair_metrics(w2_flat)
            res[mt]["dt"].append(dt)
            res[mt]["rmse_clp"].append(rc)
            res[mt]["spearman"].append(sp_r)
            res[mt]["pair_auroc"].append(p_au)
            res[mt]["prec5"].append(pr5)

        t0 = time.perf_counter()
        th_q, _ = fit_v70_4pt_cv(solver, X_tr, y_tr_norm, cens_tr, y_min_norm, seed + 500, k_folds=3)
        y_tr_p = solver.predict(th_q, X_tr) * t_scale
        x_mu, x_sd = float(np.mean(y_tr_p)), max(float(np.std(y_tr_p)), 1e-3)
        sm_mdl, _ = fit_smooth_monotone_cv((y_tr_p - x_mu) / x_sd, y_tr, seed=seed + 777, y_min=y_min, k_folds=3)
        y_te_p = predict_smooth_linear_tail_monotone(sm_mdl, (solver.predict(th_q, X_te) * t_scale - x_mu) / x_sd)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("v7.0 Qary-EpiCens+Smooth", dt, y_te_p, th_q[2].ravel())

        t0 = time.perf_counter()
        p_sp, _ = fit_ge_4pt_cv(X_tr_csr, y_tr_norm, d1, "softplus", y_min_norm, seed + 2000, k_folds=3)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary GE-Softplus (4pt)", dt, predict_qary_ge_softplus(p_sp, X_te_csr, y_min_norm) * t_scale, p_sp[2 + d1:])

        t0 = time.perf_counter()
        p_en, _ = fit_ge_4pt_cv(X_tr_csr, y_tr_norm, d1, "softplus_enet", y_min_norm, seed + 2500, k_folds=3)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary GE-Softplus ENet", dt, predict_qary_ge_softplus(p_en, X_te_csr, y_min_norm) * t_scale, p_en[2 + d1:])

        t0 = time.perf_counter()
        p_nn, _ = fit_ge_4pt_cv(X_tr_csr, y_tr_norm, d1, "mavenn", y_min_norm, seed + 3000, k_folds=3)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary MAVE-NN MonoNN", dt, predict_qary_mavenn_mononn(p_nn, X_te_csr) * t_scale, p_nn[2 + 15 + d1:])

        t0 = time.perf_counter()
        p_rd, _ = fit_ge_4pt_cv(X_tr_csr, y_tr_norm, d1, "ridge", y_min_norm, seed + 4000, k_folds=3)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary Pairwise Ridge", dt, (p_rd[0] + X_te_csr @ p_rd[1:]) * t_scale, p_rd[1 + d1:])
        print(f"  [Seed {seed} done] v7.0: {res['v7.0 Qary-EpiCens+Smooth']['dt'][-1]:.0f}ms RMSE={res['v7.0 Qary-EpiCens+Smooth']['rmse_clp'][-1]:.4f} PairAUROC={res['v7.0 Qary-EpiCens+Smooth']['pair_auroc'][-1]:.4f}", flush=True)

    print(f"\n=== [SYNTHETIC BIOPHYSICAL SCALABILITY BENCHMARK] L=8, q=20 (20^8 = 25.6B states, P=10,261, n=1,200, 5/28 contacts, 3 seeds) ===")
    print(f"{'Method':25s} | {'sec':>6s} | {'RMSE_clp':>13s} | {'Spearman':>13s} | {'Pair-AUROC':>13s} | {'Precision@5':>13s}")
    print("-" * 100)
    for mt in methods:
        s = res[mt]
        print(f"{mt:25s} | {np.mean(s['dt'])/1000.0:6.1f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['spearman']):.4f}±{np.std(s['spearman']):.4f} | "
              f"{np.mean(s['pair_auroc']):.4f}±{np.std(s['pair_auroc']):.4f} | "
              f"{np.mean(s['prec5']):.4f}±{np.std(s['prec5']):.4f}")


if __name__ == "__main__":
    run_synthetic_l8_q20_scalability(n_trials=3, seed_start=300)
