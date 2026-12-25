"""
Long-Chain mu2_ridge Stability Ablation for v7.5-Hier-Auto (mu2 <= 0).
Verifies real shrinkage sensitivity across mu2_ridge in {0.0, 1e-3, 1e-2, 1.0, 10.0}
on CR9114-H3 (L=16), CR6261-H9 (L=11), and eqFP611-Red (L=13).
"""
import os
import sys
import warnings
from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PACK_ROOT / "scripts"), str(PACK_ROOT / "solvers")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def get_data_dir() -> Path:
    return Path(os.environ.get("EPISTASIS_DATA_DIR", str(PACK_ROOT / "data")))


def test_long_chain(name, solver, X, hd, y, act, ymin, sp_fn, seeds, ridges=(0.0, 1e-3, 1e-2, 1.0, 10.0)):
    import numpy as np
    from scipy.stats import spearmanr
    from v72_solver import CANONICAL_6PT_GRID as BIN_GRID
    import v75_hier_solver as v75
    from benchmark_v6_upgraded_vs_top_ge import compute_auroc

    print(f"\n=== Long-Chain mu2_ridge Ablation: {name} ===", flush=True)
    for ridge in ridges:
        v75.MU2_RIDGE = float(ridge)
        rmses, sps, aus, mus = [], [], [], []
        for s in seeds:
            tr, te = sp_fn(s, hd, y)
            y_tr = y[tr]
            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = (ymin - ym) / ys
            cens_tr = y_tr <= ymin + 1e-6
            mdl = v75.fit_v75_hier_auto_cv(
                solver, X[tr], y_tr_n, cens_tr, y_min_n, s + 600,
                k_folds=5, n_outer=2, grid=BIN_GRID, tau_softsat=0.5
            )
            yp = np.maximum(v75.predict_v75(mdl, solver, X[te]) * ys + ym, ymin)
            rmses.append(float(np.sqrt(np.mean((yp - y[te]) ** 2))))
            sps.append(float(spearmanr(yp, y[te]).statistic))
            aus.append(float(compute_auroc(act[te], yp)))
            mus.append(round(float(mdl["hier_mu"][1]), 5))
        print(
            f"  mu2_ridge={ridge:<6g} | RMSE_clp={np.mean(rmses):.4f}±{np.std(rmses):.4f} | "
            f"Sp={np.mean(sps):.4f}±{np.std(sps):.4f} | AUROC={np.mean(aus):.4f} | mu2={mus}",
            flush=True,
        )
    v75.MU2_RIDGE = 0.0


def main():
    warnings.filterwarnings("ignore")
    import numpy as np
    from v70_qary_solver import QarySparseEpiCensSolver
    import run_new_5datasets_fair_benchmark as _r5

    _r5.DATA_DIR = get_data_dir()

    X, hd, y, act, ymin = _r5.load_cr9114_h3()
    def sp1(seed, hd, y):
        rng = np.random.default_rng(seed)
        tr = np.zeros(len(y), dtype=bool)
        tr[np.concatenate([np.where(hd == 0)[0], rng.choice(np.where((hd >= 1) & (hd <= 4))[0], 799, replace=False)])] = True
        return tr, hd >= 5
    test_long_chain("CR9114-H3 (L=16,q=2)", QarySparseEpiCensSolver(16, 2), X, hd, y, act, ymin, sp1, (100, 101, 102))

    X, hd, y, act, ymin = _r5.load_cr6261_h9()
    def sp2(seed, hd, y):
        rng = np.random.default_rng(seed)
        tr = np.zeros(len(y), dtype=bool)
        pool = np.where((hd >= 1) & (hd <= 4))[0]
        tr[np.concatenate([np.where(hd == 0)[0], rng.choice(pool, min(399, len(pool)), replace=False)])] = True
        return tr, hd >= 5
    test_long_chain("CR6261-H9 (L=11,q=2)", QarySparseEpiCensSolver(11, 2), X, hd, y, act, ymin, sp2, (100, 101, 102))

    X, hd, y, act, ymin = _r5.load_eqfp611_red()
    def sp6(seed, hd, y):
        rng = np.random.default_rng(seed)
        tr = np.zeros(len(y), dtype=bool)
        tr[np.concatenate([np.where(hd == 0)[0], rng.choice(np.where((hd >= 1) & (hd <= 4))[0], 599, replace=False)])] = True
        return tr, hd >= 5
    test_long_chain("eqFP611-Red (L=13,q=2)", QarySparseEpiCensSolver(13, 2), X, hd, y, act, ymin, sp6, (200, 201, 202))


if __name__ == "__main__":
    main()
