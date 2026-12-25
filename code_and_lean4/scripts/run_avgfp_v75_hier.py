"""
Full-Length avGFP (L=233, q=20, 51,715 variants; Sarkisyan et al. 2016)
Active-Set Exact Pruning + Hierarchical Mean-Centered Prior (v7.5-Hier, mu2 <= 0) Benchmark.
"""
import os
import sys
import time
import warnings
from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PACK_ROOT / "scripts"), str(PACK_ROOT / "solvers")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0):
    import numpy as np
    from scipy.optimize import minimize
    from v70_qary_solver import fit_smooth_monotone_cv, predict_smooth_linear_tail_monotone
    from v73_softsat_solver import predict_softsat_monotone
    from benchmark_v743_unified_fair import _tobit_huber_vec

    P = X_tr_csr.shape[1]
    X_T = X_tr_csr.T.tocsr()
    k1_tr = hd_tr.astype(np.float64)
    k2_tr = 0.5 * k1_tr * (k1_tr - 1.0)
    k1_te = hd_te.astype(np.float64)
    k2_te = 0.5 * k1_te * (k1_te - 1.0)

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_tr_n)), k_folds)

    def _solve_sub(X_sub, XT_sub, k1_s, k2_s, y_s, c_s, lam1, lam2):
        lam_vec = np.empty(P, dtype=np.float64)
        lam_vec[:n1] = lam1
        lam_vec[n1:] = lam2
        bounds = [(None, None), (None, None), (None, 0.0)] + [(None, None)] * P

        def obj_grad(p):
            th0, mu1, mu2 = p[0], p[1], p[2]
            w = p[3:]
            phi = th0 + mu1 * k1_s + mu2 * k2_s + X_sub @ w
            loss_v, g_phi = _tobit_huber_vec(phi, y_s, c_s, y_min_n, delta=1.5)
            loss = float(np.sum(loss_v)) + 0.5 * float(np.dot(lam_vec, w * w)) + 0.5 * mu2_ridge * (mu2 * mu2)
            g = np.empty_like(p)
            g[0] = float(np.sum(g_phi))
            g[1] = float(np.dot(g_phi, k1_s))
            g[2] = float(np.dot(g_phi, k2_s)) + mu2_ridge * mu2
            g[3:] = XT_sub @ g_phi + lam_vec * w
            return loss, g

        res = minimize(obj_grad, np.zeros(P + 3), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
        return res.x

    grid = [(0.5, 2.0), (1.0, 5.0), (2.0, 10.0), (5.0, 20.0)]
    best_score, best_cfg, best_oof, best_tail = float("inf"), grid[0], None, "linear"
    for lam1, lam2 in grid:
        oof = np.zeros(len(y_tr_n), dtype=np.float64)
        for va in folds:
            tr_m = np.ones(len(y_tr_n), dtype=bool)
            tr_m[va] = False
            X_s = X_tr_csr[tr_m]
            XT_s = X_s.T.tocsr()
            p = _solve_sub(X_s, XT_s, k1_tr[tr_m], k2_tr[tr_m], y_tr_n[tr_m], cens_tr[tr_m], lam1, lam2)
            oof[va] = p[0] + p[1] * k1_tr[va] + p[2] * k2_tr[va] + X_tr_csr[va] @ p[3:]
        se_l, se_s = 0.0, 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            mu_f, sd_f = float(np.mean(oof[tr])), max(float(np.std(oof[tr])), 1e-3)
            gm, _ = fit_smooth_monotone_cv((oof[tr] - mu_f) / sd_f, y_tr_n[tr], seed=seed + 10 + fi, y_min=y_min_n, k_folds=3)
            pl = np.maximum(predict_smooth_linear_tail_monotone(gm, (oof[va] - mu_f) / sd_f), y_min_n)
            ps = np.maximum(predict_softsat_monotone(gm, (oof[va] - mu_f) / sd_f, 0.5, 0.5), y_min_n)
            se_l += float(np.sum((pl - y_tr_n[va]) ** 2))
            se_s += float(np.sum((ps - y_tr_n[va]) ** 2))
        sc, tl = (se_l, "linear") if se_l <= se_s else (se_s, "softsat")
        if sc < best_score:
            best_score, best_cfg, best_oof, best_tail = sc, (lam1, lam2), oof, tl

    p_full = _solve_sub(X_tr_csr, X_T, k1_tr, k2_tr, y_tr_n, cens_tr, best_cfg[0], best_cfg[1])
    phi_te = p_full[0] + p_full[1] * k1_te + p_full[2] * k2_te + X_te_csr @ p_full[3:]
    mu, sd = float(np.mean(best_oof)), max(float(np.std(best_oof)), 1e-3)
    gm, _ = fit_smooth_monotone_cv((best_oof - mu) / sd, y_tr_n, seed=seed + 777, y_min=y_min_n, k_folds=5)
    z_te = (phi_te - mu) / sd
    yp = predict_softsat_monotone(gm, z_te, 0.5, 0.5) if best_tail == "softsat" else predict_smooth_linear_tail_monotone(gm, z_te)
    return yp, best_tail, (float(p_full[1]), float(p_full[2]))


def _score_predictions(yp_n, ym, ys, y_te, y_min, act_te):
    import numpy as np
    from scipy.stats import spearmanr
    from benchmark_v6_upgraded_vs_top_ge import compute_auroc
    from benchmark_v743_unified_fair import compute_ndcg_at_k

    yp = np.maximum(yp_n * ys + ym, y_min)
    rmse_clp = float(np.sqrt(np.mean((yp - y_te) ** 2)))
    unc = y_te > y_min + 1e-6
    rmse_unc = float(np.sqrt(np.mean((yp[unc] - y_te[unc]) ** 2)))
    sp = float(spearmanr(yp, y_te).statistic)
    au = float(compute_auroc(act_te, yp))
    nd = float(compute_ndcg_at_k(y_te, yp, k=100))
    return dict(rmse_clp=rmse_clp, rmse_unc=rmse_unc, sp=sp, auroc=au, ndcg=nd)


def main():
    warnings.filterwarnings("ignore")
    import numpy as np
    from benchmark_v743_avgfp_active_set import load_avgfp_full, build_active_design, fit_active_tobit_cv

    os.environ.setdefault("EPISTASIS_DATA_DIR", str(PACK_ROOT / "data"))
    t0 = time.time()
    X, hd, y, L = load_avgfp_full()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5

    res = {m: {k: [] for k in ("rmse_clp", "rmse_unc", "sp", "auroc", "ndcg")}
           for m in ("Active-GE-2nd (old)", "Active-GE-2nd-Hier (ridge=0)", "Active-GE-2nd-Hier (ridge=1e-3)")}
    mus = []
    for seed in (200, 201, 202):
        rng = np.random.default_rng(seed)
        wt = np.where(hd == 0)[0]
        mut12 = np.where((hd >= 1) & (hd <= 2))[0]
        tr_idx = np.concatenate([wt, rng.choice(mut12, 1499, replace=False)])
        te_idx = np.where(hd >= 3)[0]
        X_tr, X_te = X[tr_idx], X[te_idx]
        hd_tr, hd_te = hd[tr_idx], hd[te_idx]
        y_tr, y_te = y_clp[tr_idx], y_clp[te_idx]
        act_te = act[te_idx]
        cens_tr = y_tr <= y_min + 1e-6
        ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
        y_tr_n = (y_tr - ym) / ys
        y_min_n = (y_min - ym) / ys

        X_tr_csr, X_te_csr, n1, n2 = build_active_design(X_tr, X_te, order=2)

        yp0, _ = fit_active_tobit_cv(X_tr_csr, X_te_csr, y_tr_n, cens_tr, y_min_n, n1, seed)
        m0 = _score_predictions(yp0, ym, ys, y_te, y_min, act_te)

        yp1, tl1, mu1 = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, mu2_ridge=0.0)
        m1 = _score_predictions(yp1, ym, ys, y_te, y_min, act_te)

        yp2, _, _ = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, mu2_ridge=1e-3)
        m2 = _score_predictions(yp2, ym, ys, y_te, y_min, act_te)
        mus.append((round(mu1[0], 3), round(mu1[1], 3), tl1))

        for name, md in [("Active-GE-2nd (old)", m0), ("Active-GE-2nd-Hier (ridge=0)", m1), ("Active-GE-2nd-Hier (ridge=1e-3)", m2)]:
            for k in ("rmse_clp", "rmse_unc", "sp", "auroc", "ndcg"):
                res[name][k].append(md[k])

    print(f"\n=== Full-Length avGFP (L=233, q=20, n_tr=1500, k<=2 -> 37,853 k>=3) | hier_mu={mus} | {time.time()-t0:.1f}s ===", flush=True)
    print(f"{'Method':32s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
    print("-" * 108, flush=True)
    for name, d in res.items():
        print(
            f"{name:32s} | {np.mean(d['rmse_clp']):.4f}±{np.std(d['rmse_clp']):.4f} | "
            f"{np.mean(d['rmse_unc']):.4f}±{np.std(d['rmse_unc']):.4f} | "
            f"{np.mean(d['sp']):.4f}±{np.std(d['sp']):.4f} | "
            f"{np.mean(d['auroc']):.4f}±{np.std(d['auroc']):.4f} | "
            f"{np.mean(d['ndcg']):.4f}±{np.std(d['ndcg']):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
