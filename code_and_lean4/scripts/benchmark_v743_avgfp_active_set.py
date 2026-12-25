"""
Full-Length avGFP (L=233, q=20, 51,715 variants; Sarkisyan et al. 2016 Nature)
Exact Active-Set Pruning Benchmark & Second-Order Expressivity Ceiling Verification.
Directly resolves P0 finding F4 (missing avGFP script & raw log in pack):
  - Demonstrates exact zero-observation active-set pruning (from P = 9,761,535
    down to ~2,180 active columns) with Tobit-Huber + SmoothMono/SoftSat AutoTail.
  - Compares Active-GE-1st, Active-GE-2nd, and KRR-RBF-Hamming + AutoTail on
    k <= 2 (n_tr = 1,500) -> all 37,853 k >= 3 variants across 3 seeds (200..202).
"""
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

_ROOT = Path(__file__).resolve().parent
for _p in [str(_ROOT), str(_ROOT.parent / "solvers"), str(_ROOT.parent / "scripts"),
]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from scipy.stats import spearmanr

from v70_qary_solver import fit_smooth_monotone_cv, predict_smooth_linear_tail_monotone
from v73_softsat_solver import predict_softsat_monotone
from benchmark_v6_upgraded_vs_top_ge import compute_auroc
from benchmark_v743_unified_fair import compute_ndcg_at_k, _tobit_huber_vec


def load_avgfp_full():
    """Load full-length Sarkisyan 2016 avGFP (51,715 non-stop variants, L=233 mutated sites, q=20)."""
    import re
    tsv_path = None
    for d in [Path(os.environ.get("EPISTASIS_DATA_DIR", "data")), Path("data"), Path("data_extra")]:
        if (d / "amino_acid_genotypes_to_brightness.tsv").exists():
            tsv_path = d / "amino_acid_genotypes_to_brightness.tsv"
            break
    if tsv_path is None:
        raise FileNotFoundError("amino_acid_genotypes_to_brightness.tsv not found in DATA_DIR")

    df = pd.read_csv(tsv_path, sep="\t")
    aa = "ACDEFGHIKLMNPQRSTVWY"
    wt_by_pos = {}
    parsed = []
    ys = []
    pat = re.compile(r"^S([A-Z])(\d+)([A-Z\*])$")
    for muts, bright in zip(df["aaMutations"].fillna("").astype(str), df["medianBrightness"].to_numpy(dtype=np.float64)):
        if "*" in muts:
            continue
        if muts == "":
            parsed.append([])
            ys.append(bright)
            continue
        mlist = []
        ok = True
        for tok in muts.split(":"):
            m = pat.match(tok.strip())
            if not m or m.group(3) not in aa:
                ok = False
                break
            w, p, mut_aa = m.group(1), int(m.group(2)), m.group(3)
            wt_by_pos.setdefault(p, w)
            mlist.append((p, mut_aa))
        if ok:
            parsed.append(mlist)
            ys.append(bright)

    sorted_pos = sorted(wt_by_pos.keys())
    pos_to_col = {p: i for i, p in enumerate(sorted_pos)}
    L = len(sorted_pos)
    pos_maps = []
    for p in sorted_pos:
        w = wt_by_pos[p]
        mp = {w: 0}
        idx = 1
        for ch in aa:
            if ch != w:
                mp[ch] = idx
                idx += 1
        pos_maps.append(mp)

    X = np.zeros((len(parsed), L), dtype=np.int16)
    hd = np.zeros(len(parsed), dtype=np.int32)
    for r, mlist in enumerate(parsed):
        for p, mut_aa in mlist:
            c = pos_to_col[p]
            X[r, c] = pos_maps[c][mut_aa]
        hd[r] = len(mlist)
    y = np.asarray(ys, dtype=np.float64)
    return X, hd, y, L


def build_active_design(X_tr, X_te, order=2):
    """Exact zero-observation active-set feature map (zero approximation)."""
    # 1st-order active features: (pos, allele) observed in X_tr
    act1 = {}
    r1, c1 = [], []
    for i in range(X_tr.shape[0]):
        nz = np.nonzero(X_tr[i])[0]
        for p in nz:
            key = (int(p), int(X_tr[i, p]))
            if key not in act1:
                act1[key] = len(act1)
            r1.append(i); c1.append(act1[key])
    n1 = len(act1)
    act2 = {}
    r2, c2 = [], []
    if order >= 2:
        for i in range(X_tr.shape[0]):
            nz = np.nonzero(X_tr[i])[0]
            m = len(nz)
            for a in range(m):
                pa, va = int(nz[a]), int(X_tr[i, nz[a]])
                for b in range(a + 1, m):
                    pb, vb = int(nz[b]), int(X_tr[i, nz[b]])
                    key = (pa, va, pb, vb)
                    if key not in act2:
                        act2[key] = n1 + len(act2)
                    r2.append(i); c2.append(act2[key])
    P_act = n1 + len(act2)
    X_tr_csr = csr_matrix((np.ones(len(r1) + len(r2)), (r1 + r2, c1 + c2)), shape=(X_tr.shape[0], P_act))

    # Map X_te onto ONLY active columns (all other columns have exact optimal w*=0)
    rt, ct = [], []
    for i in range(X_te.shape[0]):
        nz = np.nonzero(X_te[i])[0]
        for p in nz:
            k1 = (int(p), int(X_te[i, p]))
            j = act1.get(k1)
            if j is not None:
                rt.append(i); ct.append(j)
        if order >= 2 and len(act2) > 0:
            m = len(nz)
            for a in range(m):
                pa, va = int(nz[a]), int(X_te[i, nz[a]])
                for b in range(a + 1, m):
                    pb, vb = int(nz[b]), int(X_te[i, nz[b]])
                    j = act2.get((pa, va, pb, vb))
                    if j is not None:
                        rt.append(i); ct.append(j)
    X_te_csr = csr_matrix((np.ones(len(rt)), (rt, ct)), shape=(X_te.shape[0], P_act))
    return X_tr_csr, X_te_csr, n1, len(act2)


def fit_active_tobit_cv(X_tr_csr, X_te_csr, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5):
    P = X_tr_csr.shape[1]
    X_T = X_tr_csr.T.tocsr()
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_tr_n)), k_folds)
    grid = [(0.5, 2.0), (1.5, 6.0), (4.0, 16.0), (12.0, 48.0)]

    def fit_one(Xc, yc, cc, l1, l2):
        XT = Xc.T.tocsr()
        def fg(p):
            b, w = p[0], p[1:]
            yhat = b + Xc @ w
            dl, gy = _tobit_huber_vec(yhat, yc, cc, y_min_n, 1.5)
            w1, w2 = w[:n1], w[n1:]
            reg = 0.5 * l1 * float(np.dot(w1, w1)) + 0.5 * l2 * float(np.dot(w2, w2))
            gw = np.asarray(XT @ gy).ravel()
            gw[:n1] += l1 * w1
            gw[n1:] += l2 * w2
            return dl + reg, np.concatenate([[float(np.sum(gy))], gw])
        p0 = np.zeros(1 + P); p0[0] = float(np.mean(yc))
        res = minimize(fg, p0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
        return res.x

    best_mse, best_hp, best_oof, best_tail = np.inf, grid[1], None, "linear"
    for l1, l2 in grid:
        oof = np.zeros(len(y_tr_n))
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            f_m = len(tr) / float(len(y_tr_n))
            pf = fit_one(X_tr_csr[tr], y_tr_n[tr], cens_tr[tr], l1 * f_m, l2 * f_m)
            oof[va] = pf[0] + X_tr_csr[va] @ pf[1:]
        mu, sd = float(np.mean(oof)), max(float(np.std(oof)), 1e-3)
        # True OOF tail selection
        se_l, se_s = 0.0, 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            gm, _ = fit_smooth_monotone_cv((oof[tr] - mu) / sd, y_tr_n[tr], seed=seed + 10 + fi, y_min=y_min_n, k_folds=3)
            pl = np.maximum(predict_smooth_linear_tail_monotone(gm, (oof[va] - mu) / sd), y_min_n)
            ps = np.maximum(predict_softsat_monotone(gm, (oof[va] - mu) / sd, 0.5, 0.5), y_min_n)
            se_l += float(np.sum((pl - y_tr_n[va]) ** 2))
            se_s += float(np.sum((ps - y_tr_n[va]) ** 2))
        c_mse = min(se_l, se_s)
        if c_mse < best_mse:
            best_mse, best_hp, best_oof = c_mse, (l1, l2), oof
            best_tail = "linear" if se_l <= se_s else "softsat"

    pf = fit_one(X_tr_csr, y_tr_n, cens_tr, best_hp[0], best_hp[1])
    phi_te = pf[0] + X_te_csr @ pf[1:]
    mu, sd = float(np.mean(best_oof)), max(float(np.std(best_oof)), 1e-3)
    gm, _ = fit_smooth_monotone_cv((best_oof - mu) / sd, y_tr_n, seed=seed + 777, y_min=y_min_n, k_folds=5)
    z_te = (phi_te - mu) / sd
    if best_tail == "softsat":
        return predict_softsat_monotone(gm, z_te, 0.5, 0.5), best_tail
    return predict_smooth_linear_tail_monotone(gm, z_te), best_tail


def fit_krr_hamming_autotail(X_tr, X_te, y_tr_n, y_min_n, seed, k_folds=5):
    """Fast vectorized Hamming RBF kernel ridge with extended gamma grid + AutoTail."""
    # Hamming distance via one-hot dot product: d(x,y) = L - <oh_x, oh_y>
    n_tr, L = X_tr.shape
    # Build sparse binary indicator matrix over (pos, val) for exact Hamming distance
    rows_tr, cols_tr = [], []
    for i in range(n_tr):
        for p in range(L):
            rows_tr.append(i); cols_tr.append(p * 20 + int(X_tr[i, p]))
    B_tr = csr_matrix((np.ones(len(rows_tr)), (rows_tr, cols_tr)), shape=(n_tr, L * 20))
    D_tr = L - (B_tr @ B_tr.T).toarray()

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n_tr), k_folds)
    gammas = [0.005, 0.015, 0.05, 0.15]
    alphas = [1e-3, 1e-2, 1e-1, 1.0]
    best_mse, best_ga, best_oof = np.inf, (0.015, 0.01), None

    for g in gammas:
        K = np.exp(-g * D_tr)
        for a in alphas:
            oof = np.zeros(n_tr)
            for fi in range(k_folds):
                va = folds[fi]
                tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
                K_tt = K[np.ix_(tr, tr)].copy()
                K_tt[np.diag_indices_from(K_tt)] += a
                coef = np.linalg.solve(K_tt, y_tr_n[tr])
                oof[va] = K[np.ix_(va, tr)] @ coef
            mse = float(np.sum((np.maximum(oof, y_min_n) - y_tr_n) ** 2))
            if mse < best_mse:
                best_mse, best_ga, best_oof = mse, (g, a), oof

    g, a = best_ga
    K_full = np.exp(-g * D_tr)
    K_full[np.diag_indices_from(K_full)] += a
    coef = np.linalg.solve(K_full, y_tr_n)

    # Batch predict X_te
    n_te = X_te.shape[0]
    raw_te = np.empty(n_te, dtype=np.float64)
    bs = 4096
    for s in range(0, n_te, bs):
        e = min(s + bs, n_te)
        blk = X_te[s:e]
        r_b, c_b = [], []
        for i in range(e - s):
            for p in range(L):
                r_b.append(i); c_b.append(p * 20 + int(blk[i, p]))
        B_te = csr_matrix((np.ones(len(r_b)), (r_b, c_b)), shape=(e - s, L * 20))
        D_te = L - (B_te @ B_tr.T).toarray()
        raw_te[s:e] = np.exp(-g * D_te) @ coef

    mu, sd = float(np.mean(best_oof)), max(float(np.std(best_oof)), 1e-3)
    gm, _ = fit_smooth_monotone_cv((best_oof - mu) / sd, y_tr_n, seed=seed + 777, y_min=y_min_n, k_folds=5)
    z_te = (raw_te - mu) / sd
    # OOF tail selection
    se_l, se_s = 0.0, 0.0
    for fi in range(k_folds):
        va = folds[fi]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
        gf, _ = fit_smooth_monotone_cv((best_oof[tr] - mu) / sd, y_tr_n[tr], seed=seed + 20 + fi, y_min=y_min_n, k_folds=3)
        se_l += float(np.sum((np.maximum(predict_smooth_linear_tail_monotone(gf, (best_oof[va] - mu) / sd), y_min_n) - y_tr_n[va]) ** 2))
        se_s += float(np.sum((np.maximum(predict_softsat_monotone(gf, (best_oof[va] - mu) / sd, 0.5, 0.5), y_min_n) - y_tr_n[va]) ** 2))
    tail = "linear" if se_l <= se_s else "softsat"
    yp = predict_softsat_monotone(gm, z_te, 0.5, 0.5) if tail == "softsat" else predict_smooth_linear_tail_monotone(gm, z_te)
    return yp, tail, best_ga


if __name__ == "__main__":
    X, hd, y, L = load_avgfp_full()
    P_dense = L * 19 + (L * (L - 1) // 2) * 19 * 19
    print(f"Loaded avGFP: N={len(y)}, L={L}, q=20, P_dense={P_dense:,}, k<=2={np.sum(hd<=2)}, k>=3={np.sum(hd>=3)}", flush=True)
    y_min = 1.30
    act_mask = y >= 2.50

    methods = ["Active-GE-1st+AutoTail", "Active-GE-2nd+AutoTail", "KRR-RBF-Hamming+AutoTail"]
    res = {m: {"dt": [], "rmse_clp": [], "rmse_unc": [], "sp": [], "auroc": [], "ndcg": []} for m in methods}

    for seed in (200, 201, 202):
        rng = np.random.default_rng(seed)
        pool = np.where(hd <= 2)[0]
        tr_idx = rng.choice(pool, size=1500, replace=False)
        te_idx = np.where(hd >= 3)[0]
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        y_mu = float(np.mean(y_tr))
        y_sd = max(float(np.std(y_tr)), 0.1)
        y_tr_n = (y_tr - y_mu) / y_sd
        y_min_n = (y_min - y_mu) / y_sd
        cens_tr = y_tr <= y_min + 0.20  # dark floor < 1.50
        unc_te = y_te > 1.50
        f_te = act_mask[te_idx]

        def rec(m, dt, yp):
            res[m]["dt"].append(dt)
            res[m]["rmse_unc"].append(float(np.sqrt(np.mean((yp[unc_te] - y_te[unc_te]) ** 2))))
            res[m]["rmse_clp"].append(float(np.sqrt(np.mean((np.maximum(yp, y_min) - y_te) ** 2))))
            res[m]["sp"].append(float(spearmanr(y_te, yp).statistic))
            res[m]["auroc"].append(compute_auroc(f_te, yp))
            res[m]["ndcg"].append(compute_ndcg_at_k(y_te, yp, k=100))

        t0 = time.perf_counter()
        X1_tr, X1_te, n1, _ = build_active_design(X_tr, X_te, order=1)
        yp1, t1 = fit_active_tobit_cv(X1_tr, X1_te, y_tr_n, cens_tr, y_min_n, n1, seed + 100)
        rec("Active-GE-1st+AutoTail", time.perf_counter() - t0, yp1 * y_sd + y_mu)

        t0 = time.perf_counter()
        X2_tr, X2_te, n1_2, n2_2 = build_active_design(X_tr, X_te, order=2)
        yp2, t2 = fit_active_tobit_cv(X2_tr, X2_te, y_tr_n, cens_tr, y_min_n, n1_2, seed + 200)
        rec("Active-GE-2nd+AutoTail", time.perf_counter() - t0, yp2 * y_sd + y_mu)

        t0 = time.perf_counter()
        ypk, tk, ga = fit_krr_hamming_autotail(X_tr, X_te, y_tr_n, y_min_n, seed + 300)
        rec("KRR-RBF-Hamming+AutoTail", time.perf_counter() - t0, ypk * y_sd + y_mu)
        print(f"  seed={seed}: active_cols(1st={n1_2}, 2nd={n2_2}, total={n1_2+n2_2} vs {P_dense:,}) | tails=({t1},{t2},{tk}) | krr_ga={ga}", flush=True)

    print(f"\n=== FULL-LENGTH avGFP (L={L}, q=20, k<=2 [n=1500] -> all k>=3 [n={len(te_idx)}], 3 seeds 200..202) ===", flush=True)
    print(f"{'Method':26s} | {'sec':>6s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
    print("-" * 111, flush=True)
    for m in methods:
        s = res[m]
        print(f"{m:26s} | {np.mean(s['dt']):6.2f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['sp']):.4f}±{np.std(s['sp']):.4f} | "
              f"{np.mean(s['auroc']):.4f}±{np.std(s['auroc']):.4f} | "
              f"{np.mean(s['ndcg']):.4f}±{np.std(s['ndcg']):.4f}", flush=True)
    print("\nDONE avGFP ACTIVE-SET BENCHMARK.", flush=True)
