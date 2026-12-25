"""
Epistasis Track 1 (v7.0) — Experiment 2:
Full 20-Amino-Acid (q=20) Head-to-Head Benchmark Suite:
  Part 1 (REAL DATA): Wu et al. (2016) eLife GB1 4-site x 20-AA combinatorial landscape
                      (149,361 real experimental protein variants, 20^4 = 160,000 space).
                      - Task GB1-A: Sparse Combinatorial Sampling (~1.0%, n~1,470, 5 seeds)
                      - Task GB1-B: Low-Order-to-High-Order Extrapolation (k<=2 -> k=3,4, n~800, 5 seeds)
                      - Mode A (Generalized Theorem A S_19 wr S_4 ADMM) vs Mode B (FISTA) equivalence check on real GB1.
  Part 2 (SYNTHETIC BIOPHYSICAL SCALABILITY BENCHMARK — explicitly labeled):
                      - Task Q2: L=8, q=20 (20^8 = 25.6 billion states, P=10,261 params, n=1,200 observed,
                        5 sparse 3D contact pairs out of 28, double saturation + floor censoring, 5 seeds).
                        Tests both O(n+P) scalability and 3D contact-pair recovery (Pair-AUROC & Precision@5).

Fairness & Zero-Leakage Protocol:
  - Every q-ary GE baseline (GE-Softplus, GE-Softplus ElasticNet, MAVE-NN MonoNN+Huber, Pairwise Ridge)
    gets a 6-point wide 1/n-scaled regularization grid with 5-fold inner CV, multi-start inner CV
    (n_restarts_cv=2, n_restarts_final=4), and floor-aligned CV MSE.
  - Analytic gradients of all q-ary GE baselines verified via scipy.optimize.check_grad before running.
  - v7.0 QarySparseEpiCens + SmoothLinearTailMonotone uses strictly training-fold 5-fold inner CV.
"""
import itertools, math, time, warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.optimize import minimize, check_grad
from scipy.stats import spearmanr, ttest_rel

from gate1_global_epistasis import _softplus, _sigmoid
from benchmark_v6_upgraded_vs_top_ge import compute_auroc
from v70_qary_solver import (
    QarySparseEpiCensSolver,
    fit_smooth_monotone_cv,
    predict_smooth_linear_tail_monotone,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")


# =====================================================================
# 1. Sparse q-ary Pairwise Design Matrix (for fast exact GE baselines)
# =====================================================================
def build_qary_sparse_design(X_int, L, q):
    """
    Build CSR sparse feature matrix of shape (N, d1 + d2) where:
      - d1 = L * (q - 1) additive mutant indicators
      - d2 = C(L, 2) * (q - 1)^2 pairwise mutant indicators
    Wild-type allele 0 is reference (zero features), matching QarySparseEpiCensSolver exactly!
    """
    X = np.asarray(X_int, dtype=np.int32)
    N = X.shape[0]
    m = q - 1
    d1 = L * m
    pairs = list(itertools.combinations(range(L), 2))
    d2 = len(pairs) * m * m
    rows, cols = [], []

    for i in range(L):
        nz = np.where(X[:, i] > 0)[0]
        if len(nz):
            rows.append(nz)
            cols.append(i * m + (X[nz, i] - 1))

    for p_idx, (i, j) in enumerate(pairs):
        nz = np.where((X[:, i] > 0) & (X[:, j] > 0))[0]
        if len(nz):
            rows.append(nz)
            cols.append(d1 + p_idx * (m * m) + (X[nz, i] - 1) * m + (X[nz, j] - 1))

    if rows:
        r_all = np.concatenate(rows)
        c_all = np.concatenate(cols)
        data = np.ones(len(r_all), dtype=np.float64)
        return csr_matrix((data, (r_all, c_all)), shape=(N, d1 + d2)), d1
    return csr_matrix((N, d1 + d2), dtype=np.float64), d1


# =====================================================================
# 2. Fair q-ary GE Baselines (Sparse-matrix accelerated + exact gradients)
# =====================================================================
def fit_qary_ge_softplus(X_csr, y, d1, y_min, lam1, lam2, lam2_l1=0.0, n_restarts=2, seed=0):
    n, d = X_csr.shape
    rng = np.random.default_rng(seed)
    eps_l1 = 1e-6

    def obj_and_grad(p):
        tau = float(_softplus(p[0])) + 0.02
        dtau = float(_sigmoid(p[0]))
        b = p[1]
        w = p[2:]
        phi = b + X_csr @ w
        z = (phi - y_min) / tau
        sp = _softplus(z)
        sig = _sigmoid(z)
        yhat = y_min + tau * sp
        r = (yhat - y) / n
        w1, w2 = w[:d1], w[d1:]
        loss = 0.5 * float(np.mean((yhat - y) ** 2))
        loss += 0.5 * lam1 * float(np.dot(w1, w1)) + 0.5 * lam2 * float(np.dot(w2, w2))
        if lam2_l1 > 0.0:
            sq = np.sqrt(w2 * w2 + eps_l1)
            loss += lam2_l1 * float(np.sum(sq))

        g_atau = float(np.sum(r * (sp - z * sig))) * dtau
        d_phi = r * sig
        g_b = float(np.sum(d_phi))
        g_w = np.asarray(X_csr.T @ d_phi).ravel()
        g_w[:d1] += lam1 * w1
        g_w[d1:] += lam2 * w2
        if lam2_l1 > 0.0:
            g_w[d1:] += lam2_l1 * (w2 / sq)
        return loss, np.concatenate([[g_atau, g_b], g_w])

    best_f, best_p = np.inf, None
    for r_i in range(n_restarts):
        p0 = np.zeros(d + 2, dtype=np.float64)
        p0[0] = -1.0 if r_i == 0 else rng.normal(-0.5, 0.7)
        p0[1] = float(np.median(y)) if r_i == 0 else float(np.median(y)) + rng.normal(0, 0.3)
        if r_i > 0:
            p0[2:] = rng.normal(0, 0.02, size=d)
        res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-10})
        if res.fun < best_f:
            best_f, best_p = res.fun, res.x.copy()
    return best_p


def predict_qary_ge_softplus(p, X_csr, y_min):
    tau = float(_softplus(p[0])) + 0.02
    phi = p[1] + X_csr @ p[2:]
    return y_min + tau * _softplus((phi - y_min) / tau)


def fit_qary_mavenn_mononn(X_csr, y, d1, lam1, lam2, K=5, huber_delta=0.5, n_restarts=2, seed=0):
    n, d = X_csr.shape
    rng = np.random.default_rng(seed)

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
        loss = (float(np.mean(hl))
                + 0.5 * lam1 * float(np.dot(w1, w1))
                + 0.5 * lam2 * float(np.dot(w2, w2))
                + 5e-5 * float(np.dot(c, c) + np.dot(s, s) + np.dot(dk, dk)))

        dz = dh[:, None] * (spc[None, :] * sech2)
        g_a0 = float(np.sum(dh))
        g_c = (th.T @ dh) * sigc + 1e-4 * c
        g_s = (dz.T @ phi) * sigs + 1e-4 * s
        g_dk = np.sum(dz, axis=0) + 1e-4 * dk
        d_phi = dz @ sps
        g_b = float(np.sum(d_phi))
        g_w = np.asarray(X_csr.T @ d_phi).ravel()
        g_w[:d1] += lam1 * w1
        g_w[d1:] += lam2 * w2
        return loss, np.concatenate([[g_a0], g_c, g_s, g_dk, [g_b], g_w])

    best_f, best_p = np.inf, None
    for r_i in range(n_restarts):
        p0 = np.zeros(2 + 3 * K + d, dtype=np.float64)
        p0[0] = float(np.median(y))
        p0[1:1 + K] = -0.5 + (0.0 if r_i == 0 else rng.normal(0, 0.3, K))
        p0[1 + K:1 + 2 * K] = 0.0 + (0.0 if r_i == 0 else rng.normal(0, 0.3, K))
        p0[1 + 2 * K:1 + 3 * K] = np.linspace(-1.5, 1.5, K)
        if r_i > 0:
            p0[2 + 3 * K:] = rng.normal(0, 0.02, d)
        res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-10})
        if res.fun < best_f:
            best_f, best_p = res.fun, res.x.copy()
    return best_p


def predict_qary_mavenn_mononn(p, X_csr, K=5):
    a0 = p[0]
    spc = _softplus(p[1:1 + K])
    sps = _softplus(p[1 + K:1 + 2 * K])
    dk = p[1 + 2 * K:1 + 3 * K]
    phi = p[1 + 3 * K] + X_csr @ p[2 + 3 * K:]
    return a0 + np.tanh(phi[:, None] * sps[None, :] + dk[None, :]) @ spc


def fit_qary_ridge(X_csr, y, d1, lam1, lam2):
    n, d = X_csr.shape
    def obj_and_grad(p):
        b, w = p[0], p[1:]
        r = (b + X_csr @ w - y) / n
        w1, w2 = w[:d1], w[d1:]
        loss = 0.5 * float(np.mean((b + X_csr @ w - y) ** 2)) + 0.5 * lam1 * float(np.dot(w1, w1)) + 0.5 * lam2 * float(np.dot(w2, w2))
        g_b = float(np.sum(r))
        g_w = np.asarray(X_csr.T @ r).ravel()
        g_w[:d1] += lam1 * w1
        g_w[d1:] += lam2 * w2
        return loss, np.concatenate([[g_b], g_w])
    p0 = np.zeros(d + 1, dtype=np.float64)
    p0[0] = float(np.mean(y))
    res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-11})
    return res.x


def fit_qary_fair_ge_cv(X_csr, y_norm, d1, kind, y_min_norm, seed, k_folds=5, n_restarts_cv=2, n_restarts_final=4):
    """6-point wide 1/n-scaled fair CV matching v6.2 protocol."""
    n = len(y_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)
    scale_n = max(float(n), 20.0)

    if kind == "softplus_enet":
        grid = [
            (0.05 / scale_n, 0.2 / scale_n, 0.05 / scale_n),
            (0.1 / scale_n, 0.5 / scale_n, 0.15 / scale_n),
            (0.2 / scale_n, 1.0 / scale_n, 0.3 / scale_n),
            (0.5 / scale_n, 2.5 / scale_n, 0.6 / scale_n),
            (1.0 / scale_n, 5.0 / scale_n, 1.2 / scale_n),
            (2.0 / scale_n, 10.0 / scale_n, 2.5 / scale_n),
        ]
    else:
        grid = [
            (0.05 / scale_n, 0.2 / scale_n, 0.0),
            (0.15 / scale_n, 0.8 / scale_n, 0.0),
            (0.5 / scale_n, 2.5 / scale_n, 0.0),
            (1.5 / scale_n, 8.0 / scale_n, 0.0),
            (4.0 / scale_n, 20.0 / scale_n, 0.0),
            (10.0 / scale_n, 50.0 / scale_n, 0.0),
        ]

    best_mse, best_cfg = np.inf, grid[2]
    for ci, (l1, l2, ll1) in enumerate(grid):
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            f_mult = scale_n / max(float(len(tr)), 20.0)
            l1_f, l2_f, ll1_f = l1 * f_mult, l2 * f_mult, ll1 * f_mult
            if kind in ("softplus", "softplus_enet"):
                p = fit_qary_ge_softplus(X_csr[tr], y_norm[tr], d1, y_min_norm, l1_f, l2_f, lam2_l1=ll1_f,
                                         n_restarts=n_restarts_cv, seed=seed + 31 * ci + fi)
                pred = predict_qary_ge_softplus(p, X_csr[va], y_min_norm)
            elif kind == "mavenn":
                p = fit_qary_mavenn_mononn(X_csr[tr], y_norm[tr], d1, l1_f, l2_f,
                                           n_restarts=n_restarts_cv, seed=seed + 31 * ci + fi)
                pred = np.maximum(predict_qary_mavenn_mononn(p, X_csr[va]), y_min_norm)
            else:
                p = fit_qary_ridge(X_csr[tr], y_norm[tr], d1, l1_f, l2_f)
                pred = np.maximum(p[0] + X_csr[va] @ p[1:], y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_cfg = mse, (l1, l2, ll1)

    l1, l2, ll1 = best_cfg
    if kind in ("softplus", "softplus_enet"):
        p_f = fit_qary_ge_softplus(X_csr, y_norm, d1, y_min_norm, l1, l2, lam2_l1=ll1, n_restarts=n_restarts_final, seed=seed + 999)
    elif kind == "mavenn":
        p_f = fit_qary_mavenn_mononn(X_csr, y_norm, d1, l1, l2, n_restarts=n_restarts_final, seed=seed + 999)
    else:
        p_f = fit_qary_ridge(X_csr, y_norm, d1, l1, l2)
    return p_f, best_cfg


def fit_qary_sparse_epicens_cv(solver, X_obs, y_norm, cens_mask, y_min_norm, seed, k_folds=5):
    """5-fold inner CV strictly on training fold for v7.0 QarySparseEpiCensSolver (Mode B FISTA)."""
    n = len(y_norm)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k_folds)
    # 6-point grid spanning weak-to-strong Sparse Group Lasso (l1 + group + l2)
    grid = [
        (0.2, 0.5, 0.2, 0.5),
        (0.3, 1.5, 0.5, 1.5),
        (0.5, 3.0, 1.0, 3.0),
        (1.0, 5.0, 1.5, 6.0),
        (1.5, 8.0, 2.5, 10.0),
        (0.5, 2.0, 0.0, 0.0),  # pure ridge + Tobit censored baseline inside grid
    ]
    best_mse, best_cfg = np.inf, grid[2]
    for l1_l2, l2_l2, l2_l1, l2_grp in grid:
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            th, _, _ = solver.fit_observed_fista(
                X_obs[tr], y_norm[tr], cens_mask[tr], y_min=y_min_norm,
                huber_delta=1.5, lam1_l2=l1_l2, lam2_l2=l2_l2,
                lam2_l1=l2_l1, lam2_grp=l2_grp, max_iter=250, tol=1e-5
            )
            pred = np.maximum(solver.predict(th, X_obs[va]), y_min_norm)
            mse += float(np.sum((pred - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_cfg = mse, (l1_l2, l2_l2, l2_l1, l2_grp)

    l1_l2, l2_l2, l2_l1, l2_grp = best_cfg
    th_f, it_f, info = solver.fit_observed_fista(
        X_obs, y_norm, cens_mask, y_min=y_min_norm,
        huber_delta=1.5, lam1_l2=l1_l2, lam2_l2=l2_l2,
        lam2_l1=l2_l1, lam2_grp=l2_grp, max_iter=500, tol=1e-6
    )
    info["cfg"] = best_cfg
    return th_f, info


def verify_qary_ge_gradients():
    rng = np.random.default_rng(42)
    L, q = 4, 5
    X_int = rng.integers(0, q, size=(20, L), dtype=np.int32)
    X_csr, d1 = build_qary_sparse_design(X_int, L, q)
    y = rng.normal(size=20)
    y_min = -1.5
    d = X_csr.shape[1]

    # Check GE-Softplus ElasticNet
    def f_sp(p):
        tau = float(_softplus(p[0])) + 0.02
        phi = p[1] + X_csr @ p[2:]
        yhat = y_min + tau * _softplus((phi - y_min) / tau)
        w1, w2 = p[2:2 + d1], p[2 + d1:]
        return 0.5 * float(np.mean((yhat - y) ** 2)) + 0.01 * float(np.dot(w1, w1)) + 0.025 * float(np.dot(w2, w2)) + 0.1 * float(np.sum(np.sqrt(w2 * w2 + 1e-6)))

    def g_sp(p):
        tau = float(_softplus(p[0])) + 0.02; dtau = float(_sigmoid(p[0]))
        phi = p[1] + X_csr @ p[2:]
        z = (phi - y_min) / tau; sp = _softplus(z); sig = _sigmoid(z)
        r = (y_min + tau * sp - y) / len(y)
        w1, w2 = p[2:2 + d1], p[2 + d1:]; sq = np.sqrt(w2 * w2 + 1e-6)
        g_w = np.asarray(X_csr.T @ (r * sig)).ravel()
        g_w[:d1] += 0.02 * w1; g_w[d1:] += 0.05 * w2 + 0.1 * (w2 / sq)
        return np.concatenate([[float(np.sum(r * (sp - z * sig))) * dtau, float(np.sum(r * sig))], g_w])

    err_sp = check_grad(f_sp, g_sp, rng.normal(size=d + 2) * 0.2)

    # Check MAVE-NN MonoNN
    K = 5
    def f_nn(p):
        a0, c, s, dk, b, w = p[0], p[1:1 + K], p[1 + K:1 + 2 * K], p[1 + 2 * K:1 + 3 * K], p[1 + 3 * K], p[2 + 3 * K:]
        yhat = a0 + np.tanh((b + X_csr @ w)[:, None] * _softplus(s)[None, :] + dk[None, :]) @ _softplus(c)
        r = yhat - y; ar = np.abs(r)
        hl = np.where(ar <= 0.5, 0.5 * r * r, 0.5 * (ar - 0.25))
        return float(np.mean(hl)) + 0.01 * np.dot(w[:d1], w[:d1]) + 0.025 * np.dot(w[d1:], w[d1:]) + 5e-5 * (np.dot(c, c) + np.dot(s, s) + np.dot(dk, dk))

    def g_nn(p):
        a0, c, s, dk, b, w = p[0], p[1:1 + K], p[1 + K:1 + 2 * K], p[1 + 2 * K:1 + 3 * K], p[1 + 3 * K], p[2 + 3 * K:]
        spc, sigc, sps, sigs = _softplus(c), _sigmoid(c), _softplus(s), _sigmoid(s)
        phi = b + X_csr @ w; z = phi[:, None] * sps[None, :] + dk[None, :]; th = np.tanh(z)
        r = a0 + th @ spc - y
        dh = np.where(np.abs(r) <= 0.5, r, 0.5 * np.sign(r)) / len(y)
        dz = dh[:, None] * (spc[None, :] * (1.0 - th * th))
        g_w = np.asarray(X_csr.T @ (dz @ sps)).ravel()
        g_w[:d1] += 0.02 * w[:d1]; g_w[d1:] += 0.05 * w[d1:]
        return np.concatenate([[np.sum(dh)], (th.T @ dh) * sigc + 1e-4 * c, (dz.T @ phi) * sigs + 1e-4 * s, np.sum(dz, axis=0) + 1e-4 * dk, [np.sum(dz @ sps)], g_w])

    err_nn = check_grad(f_nn, g_nn, rng.normal(size=2 + 3 * K + d) * 0.2)
    print(f"[Gradient Check q-ary] GE-Softplus ENet: {err_sp:.3e} | MAVE-NN MonoNN: {err_nn:.3e}")
    assert err_sp < 1e-5 and err_nn < 1e-5


# =====================================================================
# 3. REAL DATA: Wu et al. (2016) eLife GB1 20-AA Benchmark
# =====================================================================
def load_real_gb1():
    df = pd.read_csv("data/gb1_wu2016.csv")
    wt = "VDGV"
    # Map WT allele at each site -> 0, remaining 19 AAs -> 1..19
    maps = []
    for pos in range(4):
        others = [a for a in AA_LIST if a != wt[pos]]
        mp = {wt[pos]: 0}
        for idx, a in enumerate(others, start=1):
            mp[a] = idx
        maps.append(mp)

    seqs = df["Variants"].values
    X_int = np.empty((len(seqs), 4), dtype=np.int32)
    for pos in range(4):
        mp = maps[pos]
        X_int[:, pos] = [mp[s[pos]] for s in seqs]

    hd = df["HD"].values.astype(np.int32)
    fitness = df["Fitness"].values.astype(np.float64)
    # Log10 fitness with exact experimental floor at 1e-3 (y_min = -3.0)
    y_min = -3.0
    y = np.log10(np.maximum(fitness, 1e-3))
    return X_int, hd, y, fitness, y_min


def verify_mode_a_vs_mode_b_on_real_gb1(X_int, hd, y, y_min):
    """
    Verify Mode A (Generalized Theorem A S_19 wr S_4 ADMM on 29,679 states, layers k=0..3)
    matches Mode B (Observation-only FISTA) on REAL Wu et al. 2016 GB1 data!
    """
    print("\n--- [Verification] Mode A (Gen-Thm-A S_19 wr S_4 ADMM, 29,679 states layers k=0..3) vs Mode B (FISTA) on REAL GB1 ---")
    rng = np.random.default_rng(100)
    tr_mask = (hd == 0) | (hd == 1) | ((hd == 2) & (rng.random(len(hd)) < 0.25)) | ((hd == 3) & (rng.random(len(hd)) < 0.02))
    X_tr = X_int[tr_mask]
    y_tr = y[tr_mask]
    cens_tr = y_tr <= y_min + 1e-6

    # Build full-layer dicts for layers (0, 1, 2, 3) on GB1 (note: layer 4 has 130,321 states; we include 0,1,2,3 = 29,679 states for fast verification)
    solver = QarySparseEpiCensSolver(L=4, q=20)
    t_b0 = time.perf_counter()
    th_b, it_b, info_b = solver.fit_observed_fista(
        X_tr, y_tr, cens_tr, y_min=y_min, huber_delta=1.5,
        lam1_l2=0.5, lam2_l2=2.0, lam2_l1=0.5, lam2_grp=1.0, max_iter=800, tol=1e-7
    )
    dt_b = (time.perf_counter() - t_b0) * 1000.0

    # Build full-layer arrays X_layers for layers (0, 1, 2, 3) on GB1 (29,679 states)
    layers = (0, 1, 2, 3)
    X_layers, y_layers, mask_layers, cens_layers = {}, {}, {}, {}
    layer_idx_maps = {}
    for k in layers:
        combos = list(itertools.combinations(range(4), k))
        block = 19 ** k
        n_k = len(combos) * block
        Xk = np.zeros((n_k, 4), dtype=np.int32)
        if k > 0:
            grid = np.array(list(itertools.product(range(1, 20), repeat=k)), dtype=np.int32)
            for ci, comb in enumerate(combos):
                for j_pos, site in enumerate(comb):
                    Xk[ci * block:(ci + 1) * block, site] = grid[:, j_pos]
        X_layers[k] = Xk
        y_layers[k] = np.zeros(n_k, dtype=np.float64)
        mask_layers[k] = np.zeros(n_k, dtype=bool)
        cens_layers[k] = np.zeros(n_k, dtype=bool)
        layer_idx_maps[k] = ({c: ci for ci, c in enumerate(combos)}, block)

    for row_i in range(len(X_tr)):
        x = X_tr[row_i]
        nz = tuple(int(p) for p in range(4) if x[p] > 0)
        k = len(nz)
        combo_map, block = layer_idx_maps[k]
        ci = combo_map[nz]
        sub = 0
        for p in nz:
            sub = sub * 19 + int(x[p] - 1)
        idx = ci * block + sub
        y_layers[k][idx] = y_tr[row_i]
        mask_layers[k][idx] = True
        cens_layers[k][idx] = cens_tr[row_i]

    t_a0 = time.perf_counter()
    th_a, it_a, info_a = solver.fit_admm_full_layers(
        X_layers, y_layers, mask_layers, cens_layers, y_min=y_min,
        huber_delta=1.5, lam1_l2=0.5, lam2_l2=2.0, lam2_l1=0.5, lam2_grp=1.0,
        rho=0.25, max_iter=300, eps_abs=1e-4, eps_rel=1e-3
    )
    dt_a = (time.perf_counter() - t_a0) * 1000.0

    te_idx = np.where(~tr_mask)[0][:5000]
    pa = solver.predict(th_a, X_int[te_idx])
    pb = solver.predict(th_b, X_int[te_idx])
    corr = float(np.corrcoef(pa, pb)[0, 1])
    max_pred_diff = float(np.max(np.abs(pa - pb)))
    print(f"Real GB1 (n_obs={len(X_tr)}, P=2243): Mode A (Gen-Thm-A ADMM, 29,679 full-layer states): it={it_a}, conv={info_a['converged']}, {dt_a:.0f}ms")
    print(f"Real GB1 (n_obs={len(X_tr)}, P=2243): Mode B (Obs-only FISTA):                            it={it_b}, conv={info_b['converged']}, {dt_b:.0f}ms")
    print(f"Prediction agreement on 5,000 unseen GB1 variants: Pearson r={corr:.6f}, max|diff|={max_pred_diff:.3e}")


def run_real_gb1_task(task_name, X_int, hd, y, fitness, y_min, obs_rates, seed_start=100, n_trials=5):
    L, q = 4, 20
    solver = QarySparseEpiCensSolver(L, q)
    X_all_csr, d1 = build_qary_sparse_design(X_int, L, q)

    methods = [
        "v7.0 Qary-EpiCens (raw)",
        "v7.0 Qary-EpiCens+Smooth",
        "q-ary GE-Softplus (6pt)",
        "q-ary GE-Softplus ENet",
        "q-ary MAVE-NN MonoNN",
        "q-ary Pairwise Ridge",
    ]
    res = {m: {"dt": [], "rmse_unc": [], "rmse_clp": [], "rmse_k34": [], "spearman": [], "auroc": []} for m in methods}
    n_obs_list = []

    for seed in range(seed_start, seed_start + n_trials):
        rng = np.random.default_rng(seed)
        tr_mask = np.zeros(len(y), dtype=bool)
        for k, rate in obs_rates.items():
            if rate > 0:
                tr_mask |= (hd == k) & (rng.random(len(y)) < rate)
        te_mask = ~tr_mask
        n_obs_list.append(int(tr_mask.sum()))

        X_tr_int = X_int[tr_mask]
        X_tr_csr = X_all_csr[tr_mask]
        y_tr = y[tr_mask]
        cens_tr = y_tr <= y_min + 1e-6

        # Train-only normalization
        y_wt = float(y_tr[hd[tr_mask] == 0][0]) if np.any(hd[tr_mask] == 0) else 0.0
        unc_tr = y_tr[~cens_tr]
        t_scale = max(float(np.std(unc_tr)), 0.1)
        y_tr_norm = (y_tr - y_wt) / t_scale
        y_min_norm = (y_min - y_wt) / t_scale

        # Test sets (ALL ~148,000 unseen real GB1 variants!)
        X_te_int = X_int[te_mask]
        X_te_csr = X_all_csr[te_mask]
        y_te = y[te_mask]
        hd_te = hd[te_mask]
        unc_te = y_te > y_min + 1e-6
        k34_te = hd_te >= 3
        func_te = fitness[te_mask] > 0.01  # functional variants (>1% WT binding)

        def rec(m, dt, y_pred):
            ru = float(np.sqrt(np.mean((y_pred[unc_te] - y_te[unc_te]) ** 2)))
            rc = float(np.sqrt(np.mean((np.maximum(y_pred, y_min) - y_te) ** 2)))
            r34 = float(np.sqrt(np.mean((np.maximum(y_pred[k34_te], y_min) - y_te[k34_te]) ** 2)))
            sp_r = float(spearmanr(y_te, y_pred).statistic)
            au = compute_auroc(func_te, y_pred)
            res[m]["dt"].append(dt)
            res[m]["rmse_unc"].append(ru)
            res[m]["rmse_clp"].append(rc)
            res[m]["rmse_k34"].append(r34)
            res[m]["spearman"].append(sp_r)
            res[m]["auroc"].append(au)

        # 1. v7.0 QarySparseEpiCens (raw)
        t0 = time.perf_counter()
        th_q, _ = fit_qary_sparse_epicens_cv(solver, X_tr_int, y_tr_norm, cens_tr, y_min_norm, seed + 500)
        dt_q = (time.perf_counter() - t0) * 1000.0
        y_pred_q = solver.predict(th_q, X_te_int) * t_scale + y_wt
        rec("v7.0 Qary-EpiCens (raw)", dt_q, y_pred_q)

        # 2. v7.0 QarySparseEpiCens + SmoothLinearTailMonotone
        t1 = time.perf_counter()
        y_tr_pred_q = solver.predict(th_q, X_tr_int) * t_scale + y_wt
        x_mu, x_sd = float(np.mean(y_tr_pred_q)), max(float(np.std(y_tr_pred_q)), 1e-3)
        sm_mdl, _ = fit_smooth_monotone_cv((y_tr_pred_q - x_mu) / x_sd, y_tr, seed=seed + 777, y_min=y_min, k_folds=5)
        y_pred_sm = predict_smooth_linear_tail_monotone(sm_mdl, (y_pred_q - x_mu) / x_sd)
        dt_sm = dt_q + (time.perf_counter() - t1) * 1000.0
        rec("v7.0 Qary-EpiCens+Smooth", dt_sm, y_pred_sm)

        # 3. q-ary GE-Softplus
        t0 = time.perf_counter()
        p_sp, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "softplus", y_min_norm, seed + 2000)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary GE-Softplus (6pt)", dt, predict_qary_ge_softplus(p_sp, X_te_csr, y_min_norm) * t_scale + y_wt)

        # 4. q-ary GE-Softplus ENet
        t0 = time.perf_counter()
        p_en, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "softplus_enet", y_min_norm, seed + 2500)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary GE-Softplus ENet", dt, predict_qary_ge_softplus(p_en, X_te_csr, y_min_norm) * t_scale + y_wt)

        # 5. q-ary MAVE-NN MonoNN
        t0 = time.perf_counter()
        p_nn, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "mavenn", y_min_norm, seed + 3000)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary MAVE-NN MonoNN", dt, predict_qary_mavenn_mononn(p_nn, X_te_csr) * t_scale + y_wt)

        # 6. q-ary Pairwise Ridge
        t0 = time.perf_counter()
        p_rd, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "ridge", y_min_norm, seed + 4000)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary Pairwise Ridge", dt, (p_rd[0] + X_te_csr @ p_rd[1:]) * t_scale + y_wt)

    obs_pct = 100.0 * np.mean(n_obs_list) / len(y)
    print(f"\n=== REAL GB1 (Wu et al. 2016, 149,361 variants, q=20, L=4) | {task_name} | n_obs={np.mean(n_obs_list):.0f} ({obs_pct:.2f}%) ===")
    print(f"{'Method':25s} | {'ms':>7s} | {'RMSE_unc':>13s} | {'RMSE_clp':>13s} | {'RMSE(k=3,4)':>13s} | {'Spearman':>13s} | {'AUROC(>1%)':>13s}")
    print("-" * 114)
    for m in methods:
        s = res[m]
        print(f"{m:25s} | {np.mean(s['dt']):7.1f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['rmse_k34']):.4f}±{np.std(s['rmse_k34']):.4f} | "
              f"{np.mean(s['spearman']):.4f}±{np.std(s['spearman']):.4f} | "
              f"{np.mean(s['auroc']):.4f}±{np.std(s['auroc']):.4f}")

    ge_list = ["q-ary GE-Softplus (6pt)", "q-ary GE-Softplus ENet", "q-ary MAVE-NN MonoNN", "q-ary Pairwise Ridge"]
    best_ge = min(ge_list, key=lambda m: np.mean(res[m]["rmse_clp"]))
    d_c = float(np.mean(res["v7.0 Qary-EpiCens+Smooth"]["rmse_clp"]) - np.mean(res[best_ge]["rmse_clp"]))
    p_c = float(ttest_rel(res["v7.0 Qary-EpiCens+Smooth"]["rmse_clp"], res[best_ge]["rmse_clp"]).pvalue)
    best_sp = max(ge_list, key=lambda m: np.mean(res[m]["spearman"]))
    d_sp = float(np.mean(res["v7.0 Qary-EpiCens+Smooth"]["spearman"]) - np.mean(res[best_sp]["spearman"]))
    p_sp = float(ttest_rel(res["v7.0 Qary-EpiCens+Smooth"]["spearman"], res[best_sp]["spearman"]).pvalue)
    print(f"Paired t-test (v7.0+Smooth vs best baseline): RMSE_clp vs {best_ge} Delta={d_c:+.4f} (p={p_c:.3g}) | Spearman vs {best_sp} Delta={d_sp:+.4f} (p={p_sp:.3g})")


# =====================================================================
# 4. SYNTHETIC BIOPHYSICAL SCALABILITY BENCHMARK: L=8, q=20 (20^8 = 25.6B states!)
# =====================================================================
def run_synthetic_l8_q20_scalability(n_trials=5, seed_start=300):
    L, q, m = 8, 20, 19
    solver = QarySparseEpiCensSolver(L, q)
    n_pairs = solver.n_pairs  # C(8,2) = 28
    d1 = L * m
    methods = [
        "v7.0 Qary-EpiCens+Smooth",
        "q-ary GE-Softplus (6pt)",
        "q-ary GE-Softplus ENet",
        "q-ary MAVE-NN MonoNN",
        "q-ary Pairwise Ridge",
    ]
    res = {mt: {"dt": [], "rmse_clp": [], "spearman": [], "pair_auroc": [], "prec5": []} for mt in methods}

    for seed in range(seed_start, seed_start + n_trials):
        rng = np.random.default_rng(seed)
        # Ground truth: additive + 5 sparse 3D contact pairs out of 28 + double saturation (sigmoid) + floor censoring
        true_active_pairs = sorted(rng.choice(n_pairs, size=5, replace=False).tolist())
        true_pair_bin = np.zeros(n_pairs, dtype=bool)
        true_pair_bin[true_active_pairs] = True

        th0_true = 1.2
        th1_true = rng.normal(-0.35, 0.55, size=(L, m))
        th2_true = np.zeros((n_pairs, m, m), dtype=np.float64)
        for p_idx in true_active_pairs:
            # Rank-3 biophysical contact matrix (electrostatic/hydrophobic coupling)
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

        # Train: n=1,200 variants (k=0..3); Test: n=3,000 variants (k=2..5)
        X_tr = sample_muts(1200, [0.01, 0.15, 0.54, 0.30])
        X_te = sample_muts(3000, [0.0, 0.0, 0.25, 0.35, 0.25, 0.15])

        # Double-saturated biophysical readout + left censoring at y_min = 0.0
        y_min = 0.0
        def readout(X, noisy=True):
            phi = solver.predict(th_true, X)
            # Sigmoid double saturation in [0, 3.0] with hard floor at 0.0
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

        # 1. v7.0 QarySparseEpiCens + SmoothMono
        t0 = time.perf_counter()
        th_q, _ = fit_qary_sparse_epicens_cv(solver, X_tr, y_tr_norm, cens_tr, y_min_norm, seed + 500)
        y_tr_p = solver.predict(th_q, X_tr) * t_scale
        x_mu, x_sd = float(np.mean(y_tr_p)), max(float(np.std(y_tr_p)), 1e-3)
        sm_mdl, _ = fit_smooth_monotone_cv((y_tr_p - x_mu) / x_sd, y_tr, seed=seed + 777, y_min=y_min, k_folds=5)
        y_te_p = predict_smooth_linear_tail_monotone(sm_mdl, (solver.predict(th_q, X_te) * t_scale - x_mu) / x_sd)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("v7.0 Qary-EpiCens+Smooth", dt, y_te_p, th_q[2].ravel())

        # 2. GE-Softplus
        t0 = time.perf_counter()
        p_sp, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "softplus", y_min_norm, seed + 2000)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary GE-Softplus (6pt)", dt, predict_qary_ge_softplus(p_sp, X_te_csr, y_min_norm) * t_scale, p_sp[2 + d1:])

        # 3. GE-Softplus ENet
        t0 = time.perf_counter()
        p_en, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "softplus_enet", y_min_norm, seed + 2500)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary GE-Softplus ENet", dt, predict_qary_ge_softplus(p_en, X_te_csr, y_min_norm) * t_scale, p_en[2 + d1:])

        # 4. MAVE-NN MonoNN
        t0 = time.perf_counter()
        p_nn, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "mavenn", y_min_norm, seed + 3000)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary MAVE-NN MonoNN", dt, predict_qary_mavenn_mononn(p_nn, X_te_csr) * t_scale, p_nn[2 + 15 + d1:])

        # 5. Pairwise Ridge
        t0 = time.perf_counter()
        p_rd, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_norm, d1, "ridge", y_min_norm, seed + 4000)
        dt = (time.perf_counter() - t0) * 1000.0
        rec("q-ary Pairwise Ridge", dt, (p_rd[0] + X_te_csr @ p_rd[1:]) * t_scale, p_rd[1 + d1:])

    print(f"\n=== [SYNTHETIC BIOPHYSICAL SCALABILITY BENCHMARK] L=8, q=20 (20^8 = 25.6B states, P=10,261, n=1,200, 5/28 contacts) ===")
    print(f"{'Method':25s} | {'ms':>7s} | {'RMSE_clp':>13s} | {'Spearman':>13s} | {'Pair-AUROC':>13s} | {'Precision@5':>13s}")
    print("-" * 100)
    for mt in methods:
        s = res[mt]
        print(f"{mt:25s} | {np.mean(s['dt']):7.1f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['spearman']):.4f}±{np.std(s['spearman']):.4f} | "
              f"{np.mean(s['pair_auroc']):.4f}±{np.std(s['pair_auroc']):.4f} | "
              f"{np.mean(s['prec5']):.4f}±{np.std(s['prec5']):.4f}")


if __name__ == "__main__":
    verify_qary_ge_gradients()
    X_int, hd, y, fitness, y_min = load_real_gb1()

    # 0. Verify Generalized Theorem A Mode A vs Mode B on real GB1
    verify_mode_a_vs_mode_b_on_real_gb1(X_int, hd, y, y_min)

    # 1. REAL GB1 Task A: Sparse Combinatorial Sampling (~1.0%, n~1,470, 5 seeds)
    run_real_gb1_task(
        "GB1-A Sparse Combinatorial (~1.0%)", X_int, hd, y, fitness, y_min,
        obs_rates={0: 1.0, 1: 1.0, 2: 0.15, 3: 0.03, 4: 0.0025},
        seed_start=100, n_trials=5
    )

    # 2. REAL GB1 Task B: Low-Order -> High-Order Extrapolation (k<=2 -> k=3,4, ZERO k>=3 in train!)
    run_real_gb1_task(
        "GB1-B Low-to-High Extrap (k<=2 -> k=3,4)", X_int, hd, y, fitness, y_min,
        obs_rates={0: 1.0, 1: 1.0, 2: 0.35, 3: 0.0, 4: 0.0},
        seed_start=200, n_trials=5
    )

    # Note: L=8, q=20 scalability benchmark is in benchmark_v70_l8_q20_scalability.py
