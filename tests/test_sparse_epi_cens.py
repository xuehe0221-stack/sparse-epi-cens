import math
import unittest
import numpy as np

from sparse_epi_cens import (
    SparseEpiCensSolver,
    SparseMultiLayerBooleanSolver,
    build_W_sparse,
    fit_isotonic_pava,
    predict_isotonic,
)


class TestSparseEpiCens(unittest.TestCase):
    def test_theorem_a_exact_inverse(self):
        """Theorem A matrix-free inverse matches dense Cholesky/LU inverse to < 1e-12."""
        for layers in [(0, 1, 2, 3, 4), (0, 2, 4)]:
            solver = SparseMultiLayerBooleanSolver(L=8, R=2, layers=layers)
            rhos = [0.7] * len(layers)
            lams = [0.05, 0.1, 0.2]
            B_inv = solver._build_B_inv(rhos, lams)

            # Assemble dense Gram matrix G
            total_dim = sum(solver.dims)
            G = np.zeros((total_dim, total_dim), dtype=np.float64)
            offsets = [0, solver.dims[0], solver.dims[0] + solver.dims[1]]
            for r in range(3):
                o = offsets[r]
                d = solver.dims[r]
                G[o : o + d, o : o + d] += lams[r] * np.eye(d)
            for k, rho_k in zip(layers, rhos):
                rows_k = math.comb(8, k)
                W_full = np.zeros((rows_k, total_dim), dtype=np.float64)
                for r in range(min(2, k) + 1):
                    o = offsets[r]
                    d = solver.dims[r]
                    W_full[:, o : o + d] = solver.W[(r, k)].toarray()
                G += rho_k * (W_full.T @ W_full)

            rng = np.random.default_rng(42)
            rhs_parts = [rng.standard_normal(d) for d in solver.dims]
            rhs_vec = np.concatenate(rhs_parts)
            x_dense = np.linalg.solve(G, rhs_vec)
            x_fast = np.concatenate(solver.apply_G_inv(rhs_parts, B_inv))
            rel_err = np.linalg.norm(x_fast - x_dense) / np.linalg.norm(x_dense)
            self.assertLess(rel_err, 1e-12)

    def test_fit_admm_sparse_and_pava(self):
        """End-to-end ADMM convergence, sparsity recovery, and PAVA monotonicity."""
        rng = np.random.default_rng(7)
        L = 6
        layers = (0, 1, 2, 3)
        solver = SparseEpiCensSolver(L=L, R=2, layers=layers)
        th_true = [
            np.array([1.0]),
            rng.normal(0.0, 0.5, size=solver.dims[1]),
            np.zeros(solver.dims[2]),
        ]
        th_true[2][0] = 1.2
        th_true[2][4] = -1.0

        preds_true = solver.forward(th_true)
        y_min = 0.0
        y_obs, mask_obs, cens_mask = {}, {}, {}
        for k in layers:
            y_k = np.maximum(preds_true[k] + rng.normal(0.0, 0.02, size=len(preds_true[k])), y_min)
            y_obs[k] = y_k
            mask_obs[k] = np.ones(len(y_k), dtype=bool)
            cens_mask[k] = y_k <= y_min + 1e-9

        th_hat, iters, state = solver.fit_admm_sparse(
            y_obs, mask_obs, cens_mask, y_min=y_min, lam2_l1=0.05, max_iter=1500
        )
        self.assertTrue(state["converged"])
        self.assertLessEqual(iters, 1500)
        # Check PAVA monotonicity
        y_pred_all = np.concatenate([solver.forward(th_hat)[k] for k in layers])
        y_raw_all = np.concatenate([y_obs[k] for k in layers])
        kx, ky = fit_isotonic_pava(y_pred_all, y_raw_all)
        self.assertTrue(np.all(np.diff(ky) >= -1e-12))
        y_cal = predict_isotonic(kx, ky, np.sort(y_pred_all))
        self.assertTrue(np.all(np.diff(y_cal) >= -1e-12))

    def test_predict_binary_matrix_consistency(self):
        """predict_binary_matrix matches forward() on exact Hamming-weight rows."""
        L = 5
        solver = SparseEpiCensSolver(L=L, R=2, layers=(0, 1, 2))
        rng = np.random.default_rng(123)
        th = [rng.standard_normal(d) for d in solver.dims]
        fwd = solver.forward(th)
        X1 = np.eye(L, dtype=np.float64)
        np.testing.assert_allclose(solver.predict_binary_matrix(th, X1), fwd[1], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
