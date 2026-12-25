"""
Original 6-Task Unified Fair Benchmark Regression for v7.5-Hier-Auto (mu2 <= 0):
  1. PhoQ-A (L=4, q=20, log1p, 63.7% exact-0 floor)
  2. Ribozyme-HDV-B (L=14, q=2, log10, 42.9% floor, k<=4 -> k>=5)
  3. TrpB-B (L=4, q=20, log10, active 6.15%, k<=2 -> 3,4)
  4. GB1-B (L=4, q=20, log10, k<=2 -> 3,4)
  5. MPSA 5'ss RNA (L=8, q=4, log10 PSI, unseen uncensored holdout)
  6. Ligase Ribozyme (L=14, q=2, log10, unseen uncensored holdout)
Compares v7.4.3-Auto vs v7.5-Hier-Auto head-to-head on identical splits & grids.
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PACK_ROOT / "scripts"), str(PACK_ROOT / "solvers")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def eval_orig_task(label, solver, X_int, hd, y, act, y_min, split_fn, grid, seeds):
    import numpy as np
    from scipy.stats import spearmanr
    from v74_auto_solver import fit_v74_auto_cv, predict_v74
    from v75_hier_solver import fit_v75_hier_auto_cv, predict_v75
    from benchmark_v6_upgraded_vs_top_ge import compute_auroc
    from benchmark_v743_unified_fair import compute_ndcg_at_k

    t0 = time.time()
    out = {m: {k: [] for k in ("rmse_clp", "rmse_unc", "sp", "auroc", "ndcg")}
           for m in ("v7.4.3-Auto", "v7.5-Hier-Auto")}
    mus = []
    for seed in seeds:
        tr = split_fn(seed, hd, y)
        te = ~tr
        X_tr, X_te = X_int[tr], X_int[te]
        y_tr, y_te = y[tr], y[te]
        act_te = act[te]
        cens_tr = y_tr <= y_min + 1e-6
        unc_te = y_te > y_min + 1e-6
        ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
        y_tr_n = (y_tr - ym) / ys
        y_min_n = (y_min - ym) / ys

        m74 = fit_v74_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 500, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        p74 = np.maximum(predict_v74(m74, solver, X_te) * ys + ym, y_min)

        m75 = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        p75 = np.maximum(predict_v75(m75, solver, X_te) * ys + ym, y_min)
        mus.append((round(float(m75["hier_mu"][0]), 3), round(float(m75["hier_mu"][1]), 3), m75["tail_mode"]))

        for name, yp in (("v7.4.3-Auto", p74), ("v7.5-Hier-Auto", p75)):
            out[name]["rmse_clp"].append(float(np.sqrt(np.mean((yp - y_te) ** 2))))
            out[name]["rmse_unc"].append(float(np.sqrt(np.mean((yp[unc_te] - y_te[unc_te]) ** 2))) if np.any(unc_te) else 0.0)
            out[name]["sp"].append(float(spearmanr(yp, y_te).statistic))
            out[name]["auroc"].append(float(compute_auroc(act_te, yp)))
            out[name]["ndcg"].append(float(compute_ndcg_at_k(y_te, yp, k=100)))

    print(f"\n=== {label} | hier_mu={mus} | {time.time()-t0:.1f}s ===", flush=True)
    print(f"{'Method':18s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
    print("-" * 96, flush=True)
    for nm in ("v7.4.3-Auto", "v7.5-Hier-Auto"):
        d = out[nm]
        print(
            f"{nm:18s} | {np.mean(d['rmse_clp']):.4f}±{np.std(d['rmse_clp']):.4f} | "
            f"{np.mean(d['rmse_unc']):.4f}±{np.std(d['rmse_unc']):.4f} | "
            f"{np.mean(d['sp']):.4f}±{np.std(d['sp']):.4f} | "
            f"{np.mean(d['auroc']):.4f}±{np.std(d['auroc']):.4f} | "
            f"{np.mean(d['ndcg']):.4f}±{np.std(d['ndcg']):.4f}",
            flush=True,
        )


def main():
    warnings.filterwarnings("ignore")
    import numpy as np
    from v70_qary_solver import QarySparseEpiCensSolver
    from v72_solver import CANONICAL_6PT_GRID
    import benchmark_v743_unified_fair as bf
    from benchmark_v70_real_gb1_and_qary import load_real_gb1

    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="1,2,3,4,5,6")
    sel = set(int(x) for x in ap.parse_args().tasks.split(",") if x.strip())

    RIBO_GRID = [
        (0.5, 2.5, 0.5, 0.0, 0.10), (1.5, 7.5, 1.5, 0.5, 0.20), (4.0, 20.0, 3.0, 1.5, 0.20),
        (10.0, 50.0, 6.0, 3.0, 0.30), (25.0, 125.0, 12.0, 6.0, 0.50), (60.0, 300.0, 25.0, 12.0, 0.50),
    ]
    PHOQ_A_GRID = list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]

    def rand_split(n_tr):
        def _fn(seed, hd, y):
            rng = np.random.default_rng(seed)
            m = np.zeros(len(y), dtype=bool)
            m[rng.choice(len(y), size=n_tr, replace=False)] = True
            return m
        return _fn

    def split_4site_b(seed, hd, y):
        rng = np.random.default_rng(seed)
        return (hd == 0) | (hd == 1) | ((hd == 2) & (rng.random(len(y)) < 0.28))

    if 1 in sel:
        X_p, hd_p, y_p, act_p, ymin_p = bf.load_phoq_log1p()
        eval_orig_task("ORIG-1: PhoQ-A (L=4,q=20, 63.7% floor)", QarySparseEpiCensSolver(4, 20), X_p, hd_p, y_p, act_p, ymin_p, rand_split(1400), PHOQ_A_GRID, (100, 101, 102))
    if 2 in sel:
        X_r, hd_r, y_r, act_r, ymin_r, ref_r = bf.load_ribo_hdv()
        def split_ribo_b(seed, hd, y):
            rng = np.random.default_rng(seed)
            pool = np.where(hd <= 4)[0]; rest = pool[pool != ref_r]
            idx = np.concatenate([[ref_r], rng.choice(rest, size=799, replace=False)])
            m = np.zeros(len(y), dtype=bool); m[idx] = True; return m
        eval_orig_task("ORIG-2: Ribozyme-HDV-B (L=14,q=2, k<=4->k>=5)", QarySparseEpiCensSolver(14, 2), X_r, hd_r, y_r, act_r, ymin_r, split_ribo_b, RIBO_GRID, (200, 201, 202))
    if 3 in sel:
        X_t, hd_t, y_t, act_t, ymin_t = bf.load_trpb_log10()
        eval_orig_task("ORIG-3: TrpB-B (L=4,q=20, k<=2->3,4)", QarySparseEpiCensSolver(4, 20), X_t, hd_t, y_t, act_t, ymin_t, split_4site_b, CANONICAL_6PT_GRID, (200, 201, 202))
    if 4 in sel:
        X_g, hd_g, y_g, fit_g, _ = load_real_gb1()
        eval_orig_task("ORIG-4: GB1-B (L=4,q=20, k<=2->3,4)", QarySparseEpiCensSolver(4, 20), X_g, hd_g, y_g, fit_g > 0.01, -3.0, split_4site_b, CANONICAL_6PT_GRID, (200, 201, 202))
    if 5 in sel:
        X_m, hd_m, y_m, act_m, ymin_m, Lm = bf.load_mpsa()
        eval_orig_task("ORIG-5: MPSA 5'ss RNA (L=8,q=4, uncensored)", QarySparseEpiCensSolver(Lm, 4), X_m, hd_m, y_m, act_m, ymin_m, rand_split(1500), CANONICAL_6PT_GRID, (100, 101, 102))
    if 6 in sel:
        X_l, hd_l, y_l, act_l, ymin_l = bf.load_ribo_ligase()
        eval_orig_task("ORIG-6: Ligase Ribozyme (L=14,q=2, uncensored)", QarySparseEpiCensSolver(14, 2), X_l, hd_l, y_l, act_l, ymin_l, rand_split(820), RIBO_GRID, (100, 101, 102))


if __name__ == "__main__":
    main()
