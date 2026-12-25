import numpy as np
from scipy.optimize import check_grad

import sparse_epi_cens
from sparse_epi_cens import (
    QarySparseEpiCensSolver,
    fit_v75_hier_auto_cv,
    fit_v75_hier_softsat,
    predict_v75,
)
from sparse_epi_cens.v75_hier_solver import _hier_basis
from sparse_epi_cens.v73_softsat_solver import _huber_loss_and_grad


def test_version_and_exports():
    assert sparse_epi_cens.__version__ == "7.5.0"
    for name in ("QarySparseEpiCensSolver", "fit_v75_hier_auto_cv", "fit_v75_hier_softsat", "predict_v75"):
        assert hasattr(sparse_epi_cens, name)


def test_v75_stage1_gradient_and_auto_cv():
    rng = np.random.default_rng(42)
    solver = QarySparseEpiCensSolver(L=4, q=4)
    X = rng.integers(0, 4, size=(100, 4), dtype=np.int32)
    X_csr = solver._build_obs_csr(X)
    k1, k2 = _hier_basis(X)
    y_floor = -1.5
    y = np.maximum(0.5 - 0.6 * k1 - 0.15 * k2 + rng.normal(0.0, 0.1, len(X)), y_floor)
    cens = y <= y_floor + 1e-6

    d1 = solver.L * solver.m
    P = X_csr.shape[1]
    X_csc = X_csr.T.tocsr()

    def f_s1(p):
        b, w = p[:3], p[3:]
        phi = b[0] + b[1] * k1 + b[2] * k2 + X_csr @ w
        l_u, _ = _huber_loss_and_grad(phi[~cens] - y[~cens], 1.5)
        l_c, _ = _huber_loss_and_grad(np.maximum(phi[cens] - y_floor, 0.0), 1.5)
        return (
            l_u + l_c
            + 0.5 * 0.5 * np.dot(w[:d1], w[:d1])
            + 0.5 * 2.0 * np.dot(w[d1:], w[d1:])
            + 0.5e-6 * (b[1] ** 2 + b[2] ** 2)
        )

    def g_s1(p):
        b, w = p[:3], p[3:]
        phi = b[0] + b[1] * k1 + b[2] * k2 + X_csr @ w
        r = np.zeros(len(y))
        _, r[~cens] = _huber_loss_and_grad(phi[~cens] - y[~cens], 1.5)
        _, r[cens] = _huber_loss_and_grad(np.maximum(phi[cens] - y_floor, 0.0), 1.5)
        gb = np.array([np.sum(r), np.dot(k1, r) + 1e-6 * b[1], np.dot(k2, r) + 1e-6 * b[2]])
        gw = X_csc @ r
        gw[:d1] += 0.5 * w[:d1]
        gw[d1:] += 2.0 * w[d1:]
        return np.concatenate([gb, gw])

    err = check_grad(f_s1, g_s1, rng.normal(0.0, 0.2, 3 + P))
    assert err < 1e-5

    mdl = fit_v75_hier_auto_cv(solver, X, y, cens, y_floor, seed=42, k_folds=5, n_outer=2)
    yp = predict_v75(mdl, solver, X)
    assert yp.shape == y.shape
    assert np.all(np.isfinite(yp))
    # Monotone objective descent
    trace = mdl["obj_trace"]
    assert all(trace[i + 1] <= trace[i] + 1e-9 for i in range(len(trace) - 1))
    # Half-space projection mu2 <= 0
    assert float(mdl["hier_mu"][1]) <= 1e-12
    assert float(np.sqrt(np.mean((np.maximum(yp, y_floor) - y) ** 2))) < 0.25
