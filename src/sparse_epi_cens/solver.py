"""
Core strictly convex solvers for Sparse Epi-Cens (v6.2):
  - build_W_sparse: Sparse layer incidence matrix W_{r, k} on the Boolean lattice.
  - SparseMultiLayerBooleanSolver: Matrix-free S_L-isotypic block-diagonal inverse (Theorem A).
  - SparseEpiCensSolver: v6.2 over-relaxed ADMM with L1 pairwise sparsity and exact
    Boyd et al. (2011) primal-dual stopping.
  - fit_sparse_epicens_cv: Strictly leak-free K-fold inner CV with density-scaled rho.
  - fit_isotonic_pava / predict_isotonic: O(n log n) Pool Adjacent Violators Algorithm (PAVA)
    1D monotonic calibration for global epistasis & double-sided assay saturation.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp


def build_W_sparse(L: int, r: int, k: int) -> sp.csr_matrix:
    """Build sparse Boolean-lattice subset incidence matrix W_{r, k} of shape (C(L, k), C(L, r))."""
    R_list = list(itertools.combinations(range(L), r))
    K_list = list(itertools.combinations(range(L), k))
    R_idx = {R: i for i, R in enumerate(R_list)}
    n_k, n_r = len(K_list), len(R_list)
    nnz_per_row = math.comb(k, r)
    rows = np.repeat(np.arange(n_k, dtype=np.int32), nnz_per_row)
    cols = np.empty(n_k * nnz_per_row, dtype=np.int32)
    pos = 0
    for K in K_list:
        for R in itertools.combinations(K, r):
            cols[pos] = R_idx[R]
            pos += 1
    data = np.ones(len(rows), dtype=np.float64)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_k, n_r))


class SparseMultiLayerBooleanSolver:
    """Matrix-free S_L-isotypic multi-layer Boolean-lattice solver (Theorem A)."""

    def __init__(self, L: int, R: int, layers: Iterable[int]):
        if R > L // 2:
            raise ValueError(f"Theorem A requires R <= floor(L/2); got R={R}, L={L}.")
        self.L = int(L)
        self.R = int(R)
        self.layers = tuple(int(k) for k in layers)
        self.W: Dict[Tuple[int, int], sp.csr_matrix] = {}
        self.WT: Dict[Tuple[int, int], sp.csr_matrix] = {}
        max_layer = max(max(self.layers), self.R)
        for a in range(self.R + 1):
            for b in range(a, max_layer + 1):
                Wab = build_W_sparse(self.L, a, b)
                self.W[(a, b)] = Wab
                self.WT[(a, b)] = Wab.T.tocsr()
        self.dims = [math.comb(self.L, r) for r in range(self.R + 1)]
        self.n_split = sum(math.comb(self.L, k) for k in self.layers)

    def _build_B_inv(self, rhos: Sequence[float], lams: Sequence[float]) -> Dict[int, np.ndarray]:
        L, R = self.L, self.R
        B_inv: Dict[int, np.ndarray] = {}
        for i in range(R + 1):
            sz = R + 1 - i
            B_i = np.zeros((sz, sz), dtype=np.float64)
            for a, r in enumerate(range(i, R + 1)):
                B_i[a, a] += lams[r]
                for b, rp in enumerate(range(i, R + 1)):
                    val = 0.0
                    for k, rho_k in zip(self.layers, rhos):
                        if k >= max(r, rp):
                            val += (
                                rho_k
                                * math.comb(k - i, r - i)
                                * math.comb(k - i, rp - i)
                                * math.comb(L - 2 * i, k - i)
                                / math.sqrt(math.comb(L - 2 * i, r - i) * math.comb(L - 2 * i, rp - i))
                            )
                    B_i[a, b] += val
            if float(np.linalg.eigvalsh(B_i).min()) <= 1e-12:
                raise np.linalg.LinAlgError(f"Block B_{i} is not positive definite.")
            B_inv[i] = np.linalg.inv(B_i)
        return B_inv

    def apply_G_inv(self, rhs_parts: Sequence[np.ndarray], B_inv: Dict[int, np.ndarray]) -> List[np.ndarray]:
        """Exact matrix-free inverse of the multi-layer Gram operator G via S_L-isotypic blocks."""
        L, R = self.L, self.R
        u: Dict[Tuple[int, int], np.ndarray] = {}
        for r in range(R + 1):
            rem = rhs_parts[r].copy()
            for i in range(r + 1):
                v_i = self.WT[(i, r)] @ rem
                u_ri = v_i / math.comb(L - 2 * i, r - i)
                u[(r, i)] = u_ri
                rem = rem - self.W[(i, r)] @ u_ri
        x_u: Dict[Tuple[int, int], np.ndarray] = {}
        for i in range(R + 1):
            alpha = np.vstack(
                [math.sqrt(math.comb(L - 2 * i, r - i)) * u[(r, i)] for r in range(i, R + 1)]
            )
            beta = B_inv[i] @ alpha
            for a, r in enumerate(range(i, R + 1)):
                x_u[(r, i)] = beta[a] / math.sqrt(math.comb(L - 2 * i, r - i))
        x_parts: List[np.ndarray] = []
        for r in range(R + 1):
            xr = np.zeros(self.dims[r], dtype=np.float64)
            for i in range(r + 1):
                xr += self.W[(i, r)] @ x_u[(r, i)]
            x_parts.append(xr)
        return x_parts

    def forward(self, theta_parts: Sequence[np.ndarray]) -> Dict[int, np.ndarray]:
        """Evaluate layer predictions for all configured Hamming-weight layers."""
        preds: Dict[int, np.ndarray] = {}
        for k in self.layers:
            yk = np.zeros(math.comb(self.L, k), dtype=np.float64)
            for r in range(min(self.R, k) + 1):
                yk += self.W[(r, k)] @ theta_parts[r]
            preds[k] = yk
        return preds

    def predict_binary_matrix(self, theta_parts: Sequence[np.ndarray], X_bin: np.ndarray) -> np.ndarray:
        """Predict latent fitness for arbitrary binary mutation matrix X_bin of shape (N, L)."""
        X_bin = np.asarray(X_bin, dtype=np.float64)
        N, L = X_bin.shape
        if L != self.L:
            raise ValueError(f"Expected X_bin with {self.L} columns; got {L}.")
        y = np.full(N, float(theta_parts[0][0]), dtype=np.float64)
        if self.R >= 1:
            y += X_bin @ theta_parts[1]
        if self.R >= 2:
            T2 = np.zeros((L, L), dtype=np.float64)
            idx = 0
            for i in range(L):
                for j in range(i + 1, L):
                    T2[i, j] = theta_parts[2][idx]
                    idx += 1
            y += np.sum((X_bin @ T2) * X_bin, axis=1)
        return y

    @staticmethod
    def prox_onesided_l1(v: np.ndarray, y_min: float, rho: float) -> np.ndarray:
        step = 1.0 / rho
        return np.where(v <= y_min, v, np.where(v <= y_min + step, y_min, v - step))

    @staticmethod
    def prox_tobit_quad(v: np.ndarray, y_min: float, rho: float, beta: float) -> np.ndarray:
        return np.where(v <= y_min, v, (beta * y_min + rho * v) / (beta + rho))

    @staticmethod
    def prox_sym_huber(v: np.ndarray, y: np.ndarray, rho: float, beta: float) -> np.ndarray:
        s_v = v - y
        thr = 1.0 / beta + 1.0 / rho
        s_new = np.where(
            np.abs(s_v) <= thr,
            (rho / (rho + beta)) * s_v,
            s_v - np.sign(s_v) / rho,
        )
        return y + s_new


class SparseEpiCensSolver(SparseMultiLayerBooleanSolver):
    """
    Sparse Epi-Cens v6.2 Solver:
      - Over-relaxed ADMM with exact Boyd et al. (2011) dual residual ||rho * W^T (z^{t+1} - z^t)||_2.
      - Computes eps_dual using post-update dual variables u^{t+1} mapped through W^T.
      - Returns exact soft-thresholded sparse variable w2 for theta[2] when lam2_l1 > 0.
      - Tracks explicit convergence flag in returned state dict.
    """

    def fit_admm_sparse(
        self,
        y_obs: Dict[int, np.ndarray],
        mask_obs: Dict[int, np.ndarray],
        censored_mask: Optional[Dict[int, np.ndarray]] = None,
        y_min: float = -3.0,
        beta_h: float = 3.0,
        lam1_l2: float = 0.02,
        lam2_l2: float = 0.05,
        lam2_l1: float = 0.05,
        rho: float = 0.5,
        alpha_relax: float = 1.6,
        max_iter: int = 1500,
        eps_abs: float = 1e-4,
        eps_rel: float = 1e-3,
        warm_state: Optional[Dict[str, object]] = None,
    ) -> Tuple[List[np.ndarray], int, Dict[str, object]]:
        if self.R < 2:
            raise ValueError("SparseEpiCensSolver.fit_admm_sparse requires R >= 2.")
        rho_w = rho if lam2_l1 > 0.0 else 0.0
        lams = [0.0, lam1_l2 * beta_h, lam2_l2 * beta_h + rho_w]
        rhos = [rho] * len(self.layers)
        B_inv = self._build_B_inv(rhos, lams)

        if warm_state is not None:
            z = {k: v.copy() for k, v in warm_state["z"].items()}  # type: ignore[union-attr]
            u = {k: v.copy() for k, v in warm_state["u"].items()}  # type: ignore[union-attr]
            w2 = warm_state["w2"].copy()  # type: ignore[union-attr]
            uw = warm_state["uw"].copy()  # type: ignore[union-attr]
        else:
            z = {k: np.zeros(math.comb(self.L, k), dtype=np.float64) for k in self.layers}
            u = {k: np.zeros(math.comb(self.L, k), dtype=np.float64) for k in self.layers}
            w2 = np.zeros(self.dims[2], dtype=np.float64)
            uw = np.zeros(self.dims[2], dtype=np.float64)

        theta = [np.zeros(d, dtype=np.float64) for d in self.dims]
        thr = 1.0 / beta_h + 1.0 / rho
        n_pri = sum(math.comb(self.L, k) for k in self.layers) + (self.dims[2] if rho_w > 0 else 0)
        n_dual = sum(self.dims)
        sqrt_pri = math.sqrt(n_pri)
        sqrt_dual = math.sqrt(n_dual)
        l1_step = (lam2_l1 * beta_h) / rho_w if rho_w > 0 else 0.0

        iters_used = max_iter
        converged = False

        for it in range(1, max_iter + 1):
            rhs = [np.zeros(d, dtype=np.float64) for d in self.dims]
            for k in self.layers:
                target = z[k] - u[k]
                for r in range(min(self.R, k) + 1):
                    rhs[r] += rho * (self.WT[(r, k)] @ target)
            if rho_w > 0.0:
                rhs[2] += rho_w * (w2 - uw)
            theta = self.apply_G_inv(rhs, B_inv)

            preds = self.forward(theta)
            check = (it % 25 == 0)
            r_sq = p_sq = z_sq = 0.0
            if check:
                s_vec = [np.zeros(d, dtype=np.float64) for d in self.dims]
                ut_vec = [np.zeros(d, dtype=np.float64) for d in self.dims]

            for k in self.layers:
                p_hat = alpha_relax * preds[k] + (1.0 - alpha_relax) * z[k]
                v = p_hat + u[k]
                zk = v.copy()
                obs = mask_obs[k]
                cens = (
                    censored_mask[k]
                    if censored_mask is not None
                    else np.zeros_like(obs, dtype=bool)
                )
                unc = obs & (~cens)

                if k <= self.R:
                    zk[unc] = (beta_h * y_obs[k][unc] + rho * v[unc]) / (beta_h + rho)
                    zk[cens] = self.prox_tobit_quad(v[cens], y_min, rho, beta_h)
                else:
                    zk[unc] = self.prox_sym_huber(v[unc], y_obs[k][unc], rho, beta_h)
                    sc_v = v[cens] - y_min
                    sc_new = np.where(
                        sc_v <= 0.0,
                        sc_v,
                        np.where(sc_v < thr, (rho / (rho + beta_h)) * sc_v, sc_v - 1.0 / rho),
                    )
                    zk[cens] = y_min + sc_new

                dz = zk - z[k]
                z[k] = zk
                u[k] = u[k] + p_hat - zk  # post-update dual variable

                if check:
                    r_sq += float(np.sum((preds[k] - zk) ** 2))
                    p_sq += float(np.sum(preds[k] ** 2))
                    z_sq += float(np.sum(zk ** 2))
                    for r in range(min(self.R, k) + 1):
                        s_vec[r] += rho * (self.WT[(r, k)] @ dz)
                        ut_vec[r] += rho * (self.WT[(r, k)] @ u[k])

            if rho_w > 0.0:
                t2_hat = alpha_relax * theta[2] + (1.0 - alpha_relax) * w2
                vw = t2_hat + uw
                w2_new = np.sign(vw) * np.maximum(np.abs(vw) - l1_step, 0.0)
                dw = w2_new - w2
                w2 = w2_new
                uw = uw + t2_hat - w2  # post-update dual variable
                if check:
                    r_sq += float(np.sum((theta[2] - w2) ** 2))
                    p_sq += float(np.sum(theta[2] ** 2))
                    z_sq += float(np.sum(w2 ** 2))
                    s_vec[2] += rho_w * dw
                    ut_vec[2] += rho_w * uw

            if check:
                s_norm = math.sqrt(sum(float(np.sum(v * v)) for v in s_vec))
                ut_norm = math.sqrt(sum(float(np.sum(v * v)) for v in ut_vec))
                eps_pri = sqrt_pri * eps_abs + eps_rel * max(math.sqrt(p_sq), math.sqrt(z_sq))
                eps_dual = sqrt_dual * eps_abs + eps_rel * ut_norm
                if math.sqrt(r_sq) < eps_pri and s_norm < eps_dual:
                    iters_used = it
                    converged = True
                    break

        theta_out = [
            theta[0].copy(),
            theta[1].copy(),
            w2.copy() if rho_w > 0.0 else theta[2].copy(),
        ]
        state: Dict[str, object] = {
            "z": z,
            "u": u,
            "w2": w2,
            "uw": uw,
            "converged": converged,
        }
        return theta_out, iters_used, state


def fit_sparse_epicens_cv(
    solver: SparseEpiCensSolver,
    y_obs_norm: Dict[int, np.ndarray],
    mask_obs: Dict[int, np.ndarray],
    cens_mask: Dict[int, np.ndarray],
    y_min_norm: float,
    seed: int = 0,
    k_folds: int = 5,
) -> Tuple[List[np.ndarray], Dict[str, object]]:
    """Strictly leak-free K-fold inner CV with density-scaled rho and exact Boyd et al. stopping."""
    rng = np.random.default_rng(seed)
    obs_entries: List[Tuple[int, int]] = []
    total_slots = 0
    for k in solver.layers:
        total_slots += len(mask_obs[k])
        for idx in np.where(mask_obs[k])[0]:
            obs_entries.append((k, int(idx)))
    perm = rng.permutation(len(obs_entries))
    folds = np.array_split(perm, k_folds)

    obs_frac = len(obs_entries) / max(total_slots, 1)
    rho_cv = float(np.clip(2.5 * obs_frac * (k_folds - 1) / k_folds, 0.20, 1.50))
    rho_full = float(np.clip(2.5 * obs_frac, 0.25, 1.50))

    grid = [
        (0.15, 0.20),
        (0.10, 0.15),
        (0.05, 0.10),
        (0.02, 0.05),
        (0.01, 0.02),
        (0.10, 0.00),
    ]
    best_cv = np.inf
    best_cfg = grid[0]

    fold_tr_masks, fold_va_entries = [], []
    for fi in range(k_folds):
        va_set = set(folds[fi].tolist())
        m_tr = {k: mask_obs[k].copy() for k in solver.layers}
        va_list = []
        for pos in va_set:
            k, idx = obs_entries[pos]
            m_tr[k][idx] = False
            va_list.append((k, idx))
        fold_tr_masks.append(m_tr)
        fold_va_entries.append(va_list)

    cv_total = 0
    cv_conv = 0
    for l2, l1 in grid:
        cv_err = 0.0
        for fi in range(k_folds):
            m_tr = fold_tr_masks[fi]
            c_tr = {k: cens_mask[k] & m_tr[k] for k in solver.layers}
            th, _, st = solver.fit_admm_sparse(
                y_obs_norm,
                m_tr,
                c_tr,
                y_min=y_min_norm,
                beta_h=3.0,
                lam1_l2=0.02,
                lam2_l2=l2,
                lam2_l1=l1,
                rho=rho_cv,
                alpha_relax=1.6,
                max_iter=1000,
                eps_abs=1e-4,
                eps_rel=1e-3,
                warm_state=None,
            )
            cv_total += 1
            if st["converged"]:
                cv_conv += 1
            preds = solver.forward(th)
            for k, idx in fold_va_entries[fi]:
                yp = max(float(preds[k][idx]), y_min_norm)
                cv_err += (yp - float(y_obs_norm[k][idx])) ** 2
        if cv_err < best_cv:
            best_cv = cv_err
            best_cfg = (l2, l1)

    l2, l1 = best_cfg
    th, iters, st_full = solver.fit_admm_sparse(
        y_obs_norm,
        mask_obs,
        cens_mask,
        y_min=y_min_norm,
        beta_h=3.0,
        lam1_l2=0.02,
        lam2_l2=l2,
        lam2_l1=l1,
        rho=rho_full,
        alpha_relax=1.6,
        max_iter=2000,
        eps_abs=1e-5,
        eps_rel=1e-4,
        warm_state=None,
    )
    info: Dict[str, object] = {
        "cfg": best_cfg,
        "iters": iters,
        "rho": round(rho_full, 2),
        "full_conv": st_full["converged"],
        "cv_conv_rate": cv_conv / max(cv_total, 1),
    }
    return th, info


def fit_isotonic_pava(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pool Adjacent Violators Algorithm (strictly convex O(n log n) non-decreasing 1D calibration)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    blocks: List[List[float]] = []
    for xi, yi in zip(xs, ys):
        blocks.append([float(yi), 1.0, float(xi), float(xi)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[3] = b2[3]
    knots_x = np.array([0.5 * (b[2] + b[3]) for b in blocks], dtype=np.float64)
    knots_y = np.array([b[0] / b[1] for b in blocks], dtype=np.float64)
    return knots_x, knots_y


def predict_isotonic(knots_x: np.ndarray, knots_y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Evaluate fitted PAVA 1D monotonic map via piecewise-linear interpolation with constant tails."""
    return np.interp(x_new, knots_x, knots_y)
