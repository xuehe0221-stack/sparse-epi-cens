"""
Epistasis Track 1 (v7.0) — General q-ary (2..20+ Alphabet) Strictly Convex Epistasis Solver
with:
  1. Generalized Theorem A (S_m wr S_L) matrix-free O(P) exact inverse.
  2. Exact Sparse Group Lasso proximal operator on pairwise m x m interaction blocks (Simon et al. 2013).
  3. Dual Solver Architecture:
       - Mode A (Full-Layer Exact ADMM): uses Generalized Theorem A for full-landscape layers (e.g. GB1 L=4 q=20, RNA L<=6 q=4, Binary L<=16).
       - Mode B (Observation-Only Accelerated FISTA): O(n + P) memory for arbitrary large L, q=20 (e.g. L=16 q=20 where q^L = 20^16).
  4. Stage-2 Smooth Linear-Tail Monotonic Calibration (Strictly Convex Box-Constrained QP):
       - Fixes PAVA flat-tail extrapolation on k>=5 AND eliminates PAVA step-function AUROC ties!
"""
import itertools, math, time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from .verify_qary_theorem_a import QaryTheoremAOperator


# =====================================================================
# 1. Stage-2 Smooth Linear-Tail Monotonic Calibration (Strictly Convex QP)
# =====================================================================
def _spline_basis(x, knots):
    """
    Piecewise-linear monotonic basis parameterized by intercept c0 and segment slopes s_0..s_M:
      g(x) = c0 + sum_{j=0}^{M} s_j * B_j(x)
    where knots = [t_0 < t_1 < ... < t_{M-1}]:
      - j=0 (left tail, x < t_0):       B_0(x) = min(x - t_0, 0)
      - 1 <= j <= M-1 (interior):       B_j(x) = clip(x - t_{j-1}, 0, t_j - t_{j-1})
      - j=M (right tail, x > t_{M-1}):  B_M(x) = max(x - t_{M-1}, 0)
    Strictly monotonic (g'(x) = s_j >= s_min > 0 everywhere) whenever all s_j >= s_min!
    Extrapolates linearly with slope s_M on x > t_{M-1} and slope s_0 on x < t_0!
    """
    x = np.asarray(x, dtype=np.float64)
    M = len(knots)
    B = np.empty((len(x), M + 1), dtype=np.float64)
    B[:, 0] = np.minimum(x - knots[0], 0.0)
    for j in range(1, M):
        B[:, j] = np.clip(x - knots[j - 1], 0.0, knots[j] - knots[j - 1])
    B[:, M] = np.maximum(x - knots[-1], 0.0)
    return B


def fit_smooth_linear_tail_monotone(x_tr, y_tr, n_knots=10, smooth_reg=0.5, s_min=1e-3, y_min=None):
    """
    Fit strictly convex smooth linear-tail monotonic calibration on training fold ONLY.
    Minimizes:
      0.5 * mean((c0 + B @ s - y_tr)^2) + 0.5 * smooth_reg * sum_{j=1}^M (s_j - s_{j-1})^2
      subject to s_j >= s_min > 0 (strictly increasing -> preserves 100% of Stage-1 AUROC!).
    If y_min is provided (censored assay), uses left-censored Tobit/squared-hinge loss on
    observations at y_min so the calibration respects the assay floor while keeping smooth linear tails.
    """
    x_tr = np.asarray(x_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    # Build strictly increasing unique quantile knots strictly from training x_tr
    qs = np.linspace(0.05, 0.95, n_knots)
    knots = np.unique(np.quantile(x_tr, qs))
    if len(knots) < 2:
        knots = np.array([float(np.min(x_tr)), float(np.max(x_tr)) + 1e-6])

    B = _spline_basis(x_tr, knots)
    M = len(knots)
    n = len(x_tr)
    cens = (y_tr <= y_min + 1e-6) if y_min is not None else np.zeros(n, dtype=bool)
    unc = ~cens

    # Second-order difference penalty on adjacent slopes (encourages smooth linear extrapolation)
    def obj_and_grad(params):
        c0 = params[0]
        s = params[1:]
        yhat = c0 + B @ s
        resid = np.zeros(n, dtype=np.float64)
        resid[unc] = yhat[unc] - y_tr[unc]
        if cens.any():
            # Left-censored squared hinge: penalize only yhat > y_min
            resid[cens] = np.maximum(yhat[cens] - y_min, 0.0)

        loss = 0.5 * float(np.mean(resid * resid))
        ds = s[1:] - s[:-1]
        loss += 0.5 * smooth_reg * float(np.dot(ds, ds))

        g_y = resid / n
        g_c0 = float(np.sum(g_y))
        g_s = B.T @ g_y
        # Gradient of 0.5 * smooth_reg * sum (s_j - s_{j-1})^2
        g_s[:-1] -= smooth_reg * ds
        g_s[1:] += smooth_reg * ds
        return loss, np.concatenate([[g_c0], g_s])

    p0 = np.ones(M + 2, dtype=np.float64)
    p0[0] = float(np.median(y_tr[unc])) if unc.any() else float(np.median(y_tr))
    bounds = [(None, None)] + [(s_min, None)] * (M + 1)
    res = minimize(obj_and_grad, p0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 300, "ftol": 1e-12})
    return {"knots": knots, "c0": float(res.x[0]), "s": res.x[1:].copy()}


def predict_smooth_linear_tail_monotone(model, x_new):
    B = _spline_basis(x_new, model["knots"])
    return model["c0"] + B @ model["s"]


def fit_smooth_monotone_cv(x_tr, y_tr, seed, y_min=None, k_folds=5):
    """5-fold inner CV over smoothness regularization smooth_reg (strictly on training fold)."""
    rng = np.random.default_rng(seed)
    n = len(x_tr)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k_folds)
    reg_grid = [0.02, 0.1, 0.5, 2.0, 10.0]
    best_mse = np.inf
    best_reg = 0.5
    for reg in reg_grid:
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            mdl = fit_smooth_linear_tail_monotone(x_tr[tr], y_tr[tr], n_knots=10, smooth_reg=reg, s_min=1e-3, y_min=y_min)
            pred = predict_smooth_linear_tail_monotone(mdl, x_tr[va])
            if y_min is not None:
                pred = np.maximum(pred, y_min)
            mse += float(np.sum((pred - y_tr[va]) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_reg = reg
    return fit_smooth_linear_tail_monotone(x_tr, y_tr, n_knots=10, smooth_reg=best_reg, s_min=1e-3, y_min=y_min), best_reg


# =====================================================================
# 2. Exact Sparse Group Lasso Proximal Operator (Simon et al. 2013)
# =====================================================================
def prox_sparse_group_lasso(V, tau_l1, tau_grp):
    """
    Exact closed-form proximal operator for:
      min_W  0.5 * ||W - V||_F^2 + tau_l1 * ||W||_1 + tau_grp * sum_{p} ||W[p]||_F
    where V has shape (n_pairs, m, m).
    Step 1: elementwise soft-thresholding by tau_l1.
    Step 2: pair-block Frobenius shrinkage by tau_grp.
    """
    if tau_l1 > 0.0:
        W = np.sign(V) * np.maximum(np.abs(V) - tau_l1, 0.0)
    else:
        W = V.copy()
    if tau_grp > 0.0:
        norms = np.sqrt(np.sum(W * W, axis=(1, 2)))  # (n_pairs,)
        scale = np.where(norms > tau_grp, (norms - tau_grp) / np.maximum(norms, 1e-30), 0.0)
        W = W * scale[:, None, None]
    return W


# =====================================================================
# 3. General q-ary Strictly Convex Solver (Mode A: ADMM + Mode B: FISTA)
# =====================================================================
class QarySparseEpiCensSolver:
    """
    Strictly convex q-ary (alphabet {0, 1, ..., q-1} with 0=WT, 1..q-1=mutant alleles)
    epistasis solver supporting:
      - Mode A (fit_admm_full_layers): Full-layer exact ADMM using Generalized Theorem A (S_m wr S_L).
        Ideal when full layers fit in RAM (e.g. GB1 L=4 q=20, RNA L<=6 q=4, Binary L<=16).
      - Mode B (fit_observed_fista): Observation-only adaptive-restart FISTA with O(n + P) memory.
        Works for arbitrary large L and q=20 (e.g. L=20, q=20 where 20^20 cannot fit in RAM!).
    """
    def __init__(self, L, q):
        self.L = L
        self.q = q
        self.m = q - 1
        self.pairs = list(itertools.combinations(range(L), 2))
        self.n_pairs = len(self.pairs)
        self.pair_to_idx = {p: idx for idx, p in enumerate(self.pairs)}
        self.pair_i = np.array([p[0] for p in self.pairs], dtype=np.int32)
        self.pair_j = np.array([p[1] for p in self.pairs], dtype=np.int32)

    def predict(self, theta, X_int):
        """
        Evaluate phi(x) on arbitrary integer genotype matrix X_int of shape (N, L)
        with entries in {0, 1, ..., q-1} (0 = WT, 1..m = mutant allele index + 1).
        Vectorized O(N * (L + n_pairs)) with zero one-hot expansion!
        """
        th0, th1, th2 = theta
        X = np.asarray(X_int, dtype=np.int32)
        N = X.shape[0]
        out = np.full(N, float(th0), dtype=np.float64)

        # Additive effects
        for i in range(self.L):
            xi = X[:, i]
            nz = xi > 0
            if nz.any():
                out[nz] += th1[i, xi[nz] - 1]

        # Pairwise effects
        for p_idx, (i, j) in enumerate(self.pairs):
            xi = X[:, i]
            xj = X[:, j]
            nz = (xi > 0) & (xj > 0)
            if nz.any():
                out[nz] += th2[p_idx, xi[nz] - 1, xj[nz] - 1]
        return out

    def _adjoint_obs(self, r, X_int):
        """Compute W_obs^T r for observed genotypes X_int (N, L) in O(N * (L + n_pairs))."""
        L, m, n2 = self.L, self.m, self.n_pairs
        X = np.asarray(X_int, dtype=np.int32)
        g0 = float(np.sum(r))
        g1 = np.zeros((L, m), dtype=np.float64)
        for i in range(L):
            xi = X[:, i]
            nz = xi > 0
            if nz.any():
                np.add.at(g1[i], xi[nz] - 1, r[nz])

        g2 = np.zeros((n2, m, m), dtype=np.float64)
        for p_idx, (i, j) in enumerate(self.pairs):
            xi = X[:, i]
            xj = X[:, j]
            nz = (xi > 0) & (xj > 0)
            if nz.any():
                np.add.at(g2[p_idx], (xi[nz] - 1, xj[nz] - 1), r[nz])
        return g0, g1, g2

    def _loss_and_smooth_grad(self, theta, X_obs, y_obs, cens_mask, y_min,
                              huber_delta, lam1_l2, lam2_l2):
        """
        Strictly convex smooth part of objective (sum over observed genotypes, matching v6.2 scaling):
          - Uncensored k<=2: 0.5 * (pred - y)^2
          - Uncensored k>2:  Huber_delta(pred - y) (or uniform Huber_delta across all uncensored if huber_delta>0)
          - Censored:        0.5 * max(pred - y_min, 0)^2 (Tobit squared-hinge)
          - Smooth reg:      0.5 * lam1_l2 * ||th1||_F^2 + 0.5 * lam2_l2 * ||th2||_F^2
        """
        th0, th1, th2 = theta
        pred = self.predict(theta, X_obs)
        unc = ~cens_mask
        r = np.zeros(len(y_obs), dtype=np.float64)
        loss = 0.0

        # Uncensored Huber loss (reduces to quadratic when |e| <= huber_delta)
        e_u = pred[unc] - y_obs[unc]
        ae_u = np.abs(e_u)
        quad = ae_u <= huber_delta
        loss += float(np.sum(np.where(quad, 0.5 * e_u * e_u, huber_delta * (ae_u - 0.5 * huber_delta))))
        r[unc] = np.where(quad, e_u, huber_delta * np.sign(e_u))

        # Censored Tobit squared-hinge (with Huber tail above huber_delta)
        if cens_mask.any():
            e_c = np.maximum(pred[cens_mask] - y_min, 0.0)
            quad_c = e_c <= huber_delta
            loss += float(np.sum(np.where(quad_c, 0.5 * e_c * e_c, huber_delta * (e_c - 0.5 * huber_delta))))
            r[cens_mask] = np.where(quad_c, e_c, huber_delta)

        loss += 0.5 * lam1_l2 * float(np.sum(th1 * th1)) + 0.5 * lam2_l2 * float(np.sum(th2 * th2))
        g0, g1, g2 = self._adjoint_obs(r, X_obs)
        g1 += lam1_l2 * th1
        g2 += lam2_l2 * th2
        return loss, (g0, g1, g2)

    def _build_obs_csr(self, X_obs):
        """Build CSR matrix of shape (n, L*m + n_pairs*m*m) for C-speed FISTA matvecs."""
        X = np.asarray(X_obs, dtype=np.int32)
        n = X.shape[0]
        L, m, n2 = self.L, self.m, self.n_pairs
        d1 = L * m
        d2 = n2 * m * m
        rows, cols = [], []
        for i in range(L):
            nz = np.where(X[:, i] > 0)[0]
            if len(nz):
                rows.append(nz)
                cols.append(i * m + (X[nz, i] - 1))
        for p_idx, (i, j) in enumerate(self.pairs):
            nz = np.where((X[:, i] > 0) & (X[:, j] > 0))[0]
            if len(nz):
                rows.append(nz)
                cols.append(d1 + p_idx * (m * m) + (X[nz, i] - 1) * m + (X[nz, j] - 1))
        if rows:
            r_all = np.concatenate(rows)
            c_all = np.concatenate(cols)
            return csr_matrix((np.ones(len(r_all), dtype=np.float64), (r_all, c_all)), shape=(n, d1 + d2))
        return csr_matrix((n, d1 + d2), dtype=np.float64)

    def fit_observed_fista(self, X_obs, y_obs, cens_mask, y_min,
                           huber_delta=1.0, lam1_l2=0.05, lam2_l2=0.1, lam2_l1=0.1, lam2_grp=0.1,
                           max_iter=1000, tol=1e-6):
        """
        Mode B: Observation-only Adaptive-Restart FISTA (O'Donoghue & Candes 2015),
        accelerated via C-level scipy.sparse.csr_matrix matvecs.
        Memory: O(n * (L + C(L,2)) + P). Works for arbitrary large L and q=20 (zero q^L allocation!).
        Exact Sparse Group Lasso on pairwise blocks theta_2[p] in R^{m x m}.
        """
        X_obs = np.asarray(X_obs, dtype=np.int32)
        y_obs = np.asarray(y_obs, dtype=np.float64)
        cens_mask = np.asarray(cens_mask, dtype=bool)
        unc = ~cens_mask
        L, m, n2 = self.L, self.m, self.n_pairs
        d1 = L * m
        d2 = n2 * m * m
        X_csr = self._build_obs_csr(X_obs)
        X_csc = X_csr.T.tocsr()

        th0 = float(np.median(y_obs[unc])) if unc.any() else float(np.median(y_obs))
        w = np.zeros(d1 + d2, dtype=np.float64)
        y0 = th0
        yw = w.copy()

        # Estimate initial Lipschitz constant via 5 power iterations
        rng = np.random.default_rng(0)
        v0 = 1.0
        vw = rng.normal(size=d1 + d2)
        for _ in range(5):
            nrm = math.sqrt(v0 * v0 + float(np.dot(vw, vw)))
            v0, vw = v0 / nrm, vw / nrm
            p_v = v0 + X_csr @ vw
            vw_prev = vw
            v0 = float(np.sum(p_v))
            vw = X_csc @ p_v
            vw[:d1] += lam1_l2 * vw_prev[:d1]
            vw[d1:] += lam2_l2 * vw_prev[d1:]
        L_lip = max(math.sqrt(v0 * v0 + float(np.dot(vw, vw))) * 1.05, 1.0)

        def loss_grad_vec(b_cur, w_cur):
            pred = b_cur + X_csr @ w_cur
            r = np.zeros(len(y_obs), dtype=np.float64)
            loss = 0.0
            e_u = pred[unc] - y_obs[unc]
            ae_u = np.abs(e_u)
            quad = ae_u <= huber_delta
            loss += float(np.sum(np.where(quad, 0.5 * e_u * e_u, huber_delta * (ae_u - 0.5 * huber_delta))))
            r[unc] = np.where(quad, e_u, huber_delta * np.sign(e_u))
            if cens_mask.any():
                e_c = np.maximum(pred[cens_mask] - y_min, 0.0)
                quad_c = e_c <= huber_delta
                loss += float(np.sum(np.where(quad_c, 0.5 * e_c * e_c, huber_delta * (e_c - 0.5 * huber_delta))))
                r[cens_mask] = np.where(quad_c, e_c, huber_delta)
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
            e_u = pred[unc] - y_obs[unc]
            ae_u = np.abs(e_u)
            quad = ae_u <= huber_delta
            loss += float(np.sum(np.where(quad, 0.5 * e_u * e_u, huber_delta * (ae_u - 0.5 * huber_delta))))
            if cens_mask.any():
                e_c = np.maximum(pred[cens_mask] - y_min, 0.0)
                quad_c = e_c <= huber_delta
                loss += float(np.sum(np.where(quad_c, 0.5 * e_c * e_c, huber_delta * (e_c - 0.5 * huber_delta))))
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
            if it > 10 and (step_norm / cur_norm) < tol:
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
        return (th0, th1, th2), iters_used, {"converged": converged, "L_lip": L_lip}

    def fit_admm_full_layers(self, X_layers, y_layers, mask_layers, cens_layers, y_min,
                             huber_delta=1.0, lam1_l2=0.05, lam2_l2=0.1, lam2_l1=0.1, lam2_grp=0.1,
                             rho=0.5, alpha_relax=1.6, max_iter=1500, eps_abs=1e-4, eps_rel=1e-3):
        """
        Mode A: Full-Layer Exact ADMM powered by Generalized Theorem A (S_m wr S_L).
        Uses O(P) exact matrix-free Gram inverse in every iteration!
        Ideal for full-layer landscapes like GB1 (L=4, q=20 -> 160,000 states) or RNA (L<=6, q=4).
        """
        layers = tuple(sorted(X_layers.keys()))
        op = QaryTheoremAOperator(self.L, self.q, layers)
        has_ns = (lam2_l1 > 0.0) or (lam2_grp > 0.0)
        rho_w = rho if has_ns else 0.0
        blocks = op.build_blocks([rho] * len(layers), (0.0, lam1_l2, lam2_l2 + rho_w))

        z = {k: np.zeros(len(X_layers[k]), dtype=np.float64) for k in layers}
        u = {k: np.zeros(len(X_layers[k]), dtype=np.float64) for k in layers}
        w2 = np.zeros((self.n_pairs, self.m, self.m), dtype=np.float64)
        uw = np.zeros((self.n_pairs, self.m, self.m), dtype=np.float64)
        th0, th1, th2 = 0.0, np.zeros((self.L, self.m)), np.zeros((self.n_pairs, self.m, self.m))

        n_pri = sum(len(X_layers[k]) for k in layers) + (self.n_pairs * self.m * self.m if has_ns else 0)
        n_dual = 1 + self.L * self.m + self.n_pairs * self.m * self.m
        sqrt_pri = math.sqrt(n_pri)
        sqrt_dual = math.sqrt(n_dual)
        thr = huber_delta + huber_delta / rho
        tau_l1 = lam2_l1 / rho_w if has_ns else 0.0
        tau_grp = lam2_grp / rho_w if has_ns else 0.0

        converged = False
        iters_used = max_iter

        for it in range(1, max_iter + 1):
            rhs0 = 0.0
            rhs1 = np.zeros((self.L, self.m), dtype=np.float64)
            rhs2 = np.zeros((self.n_pairs, self.m, self.m), dtype=np.float64)
            for k in layers:
                g0, g1, g2 = self._adjoint_obs(rho * (z[k] - u[k]), X_layers[k])
                rhs0 += g0; rhs1 += g1; rhs2 += g2
            if has_ns:
                rhs2 += rho_w * (w2 - uw)
            th0, th1, th2 = op.apply_G_inv(rhs0, rhs1, rhs2, blocks)

            check = (it % 25 == 0)
            r_sq = p_sq = z_sq = 0.0
            if check:
                s0 = 0.0; s1 = np.zeros_like(th1); s2 = np.zeros_like(th2)
                u0 = 0.0; u1 = np.zeros_like(th1); u2 = np.zeros_like(th2)

            for k in layers:
                pk = self.predict((th0, th1, th2), X_layers[k])
                p_hat = alpha_relax * pk + (1.0 - alpha_relax) * z[k]
                v = p_hat + u[k]
                zk = v.copy()
                obs = mask_layers[k]
                cens = cens_layers[k]
                unc = obs & (~cens)

                # Proximal Huber on uncensored entries: min 0.5*rho*(z-v)^2 + Huber_delta(z-y)
                if unc.any():
                    d = v[unc] - y_layers[k][unc]
                    ad = np.abs(d)
                    zk[unc] = y_layers[k][unc] + np.where(
                        ad <= thr,
                        (rho / (rho + 1.0)) * d,
                        d - (huber_delta / rho) * np.sign(d)
                    )
                # Proximal left-censored Tobit-Huber on censored entries
                if cens.any():
                    dc = v[cens] - y_min
                    zk[cens] = y_min + np.where(
                        dc <= 0.0, dc,
                        np.where(dc <= thr, (rho / (rho + 1.0)) * dc, dc - huber_delta / rho)
                    )

                dz = zk - z[k]
                z[k] = zk
                u[k] = u[k] + p_hat - zk
                if check:
                    r_sq += float(np.sum((pk - zk) ** 2))
                    p_sq += float(np.sum(pk ** 2))
                    z_sq += float(np.sum(zk ** 2))
                    ds0, ds1, ds2 = self._adjoint_obs(rho * dz, X_layers[k])
                    s0 += ds0; s1 += ds1; s2 += ds2
                    du0, du1, du2 = self._adjoint_obs(rho * u[k], X_layers[k])
                    u0 += du0; u1 += du1; u2 += du2

            if has_ns:
                t2_hat = alpha_relax * th2 + (1.0 - alpha_relax) * w2
                vw = t2_hat + uw
                w2_new = prox_sparse_group_lasso(vw, tau_l1, tau_grp)
                dw = w2_new - w2
                w2 = w2_new
                uw = uw + t2_hat - w2
                if check:
                    r_sq += float(np.sum((th2 - w2) ** 2))
                    p_sq += float(np.sum(th2 ** 2))
                    z_sq += float(np.sum(w2 ** 2))
                    s2 += rho_w * dw
                    u2 += rho_w * uw

            if check:
                s_norm = math.sqrt(s0 * s0 + float(np.sum(s1 * s1)) + float(np.sum(s2 * s2)))
                u_norm = math.sqrt(u0 * u0 + float(np.sum(u1 * u1)) + float(np.sum(u2 * u2)))
                eps_pri = sqrt_pri * eps_abs + eps_rel * max(math.sqrt(p_sq), math.sqrt(z_sq))
                eps_dual = sqrt_dual * eps_abs + eps_rel * u_norm
                if math.sqrt(r_sq) < eps_pri and s_norm < eps_dual:
                    iters_used = it
                    converged = True
                    break

        theta_out = (th0, th1, w2.copy() if has_ns else th2.copy())
        return theta_out, iters_used, {"converged": converged}
