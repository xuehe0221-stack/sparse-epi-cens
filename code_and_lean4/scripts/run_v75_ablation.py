import sys, json, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

PACK_ROOT = Path(__file__).resolve().parent.parent
ROOT = PACK_ROOT
for _p in [str(PACK_ROOT / "solvers"), str(PACK_ROOT / "scripts")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy.stats import spearmanr
from v70_qary_solver import QarySparseEpiCensSolver
from v72_solver import CANONICAL_6PT_GRID
from v75_hier_solver import fit_v75_hier_auto_cv, predict_v75
from benchmark_v6_upgraded_vs_top_ge import compute_auroc
from benchmark_v743_unified_fair import compute_ndcg_at_k, fit_mavenn_oof_cv, _mavenn_predict_latent_phi
from run_new_5datasets_fair_benchmark import (
    calibrate_oof_auto, load_cr9114_h3, load_cr6261_h9, load_ancsr1_11p, load_pard3_pare2, load_eqfp611_red, load_dhfr_folA_9nt
)

BIN_GRID = [
    (0.05, 0.25, 0.05, 0.0, 0.05), (0.15, 0.75, 0.15, 0.0, 0.10),
    (0.5, 2.5, 0.5, 0.0, 0.10), (1.5, 7.5, 1.5, 0.5, 0.20), (4.0, 20.0, 3.0, 1.5, 0.20),
    (10.0, 50.0, 6.0, 3.0, 0.30), (25.0, 125.0, 12.0, 6.0, 0.50), (60.0, 300.0, 25.0, 12.0, 0.50),
]
QARY_GRID = [(0.15, 0.75, 0.15, 0.0, 0.10), (0.4, 2.0, 0.4, 0.0, 0.10)] + list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]

def eval_ablation(task_id, label, solver, X_int, hd, y, act, y_min, split_fn, grid, seeds):
    X_csr = solver._build_obs_csr(X_int)
    d1 = solver.L * (solver.q - 1)
    prev = json.load(open(ROOT / f"result_task_{task_id}.json"))

    out = {m: {"rmse_clp": [], "rmse_unc": [], "sp": [], "auroc": [], "ndcg": [], "dt": []}
           for m in ["v7.5-Hier-Auto", "MAVE-NN-Fixed", "MAVE-NN-Tobit-Fixed"]}
    mus = []
    for seed in seeds:
        tr_mask, te_mask = split_fn(seed, hd, y)
        X_tr, y_tr = X_int[tr_mask], y[tr_mask]
        X_te, y_te = X_int[te_mask], y[te_mask]
        X_tr_csr, X_te_csr = X_csr[tr_mask], X_csr[te_mask]
        cens_tr = y_tr <= y_min + 1e-6
        has_cens = bool(np.any(cens_tr))
        unc_te = y_te > y_min + 1e-6
        f_te = act[te_mask]

        wt_in_tr = np.where(hd[tr_mask] == 0)[0]
        y_wt = float(y_tr[wt_in_tr[0]]) if len(wt_in_tr) > 0 else float(np.mean(y_tr))
        t_scale = max(float(np.std(y_tr[~cens_tr])) if np.sum(~cens_tr) > 5 else float(np.std(y_tr)), 0.1)
        y_tr_n = (y_tr - y_wt) / t_scale
        y_min_n = (y_min - y_wt) / t_scale

        def rec(m, dt, yp):
            out[m]["dt"].append(dt)
            out[m]["rmse_clp"].append(float(np.sqrt(np.mean((np.maximum(yp, y_min) - y_te) ** 2))))
            out[m]["rmse_unc"].append(float(np.sqrt(np.mean((yp[unc_te] - y_te[unc_te]) ** 2))))
            out[m]["sp"].append(float(spearmanr(y_te, yp).statistic))
            out[m]["auroc"].append(compute_auroc(f_te, yp))
            out[m]["ndcg"].append(compute_ndcg_at_k(y_te, yp, k=100))

        # 1. v7.5-Hier-Auto
        t0 = time.perf_counter()
        m75 = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        yp75 = predict_v75(m75, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.5-Hier-Auto", (time.perf_counter() - t0) * 1000.0, yp75)
        mus.append((round(m75["hier_mu"][0], 3), round(m75["hier_mu"][1], 3), m75["tail_mode"]))

        # 2. MAVE-NN (Gauge-Fixed)
        t0 = time.perf_counter()
        pm, oof_m, _ = fit_mavenn_oof_cv(X_tr_csr, y_tr_n, cens_tr, y_min_n, d1, grid, seed + 700, use_tobit=False)
        phi_tr_m = _mavenn_predict_latent_phi(pm, X_tr_csr)
        z_te_m = (_mavenn_predict_latent_phi(pm, X_te_csr) - float(np.mean(phi_tr_m))) / max(float(np.std(phi_tr_m)), 1e-3)
        yp_m_n, _ = calibrate_oof_auto(oof_m, z_te_m, y_tr_n, y_min_n, has_cens, seed)
        rec("MAVE-NN-Fixed", (time.perf_counter() - t0) * 1000.0, yp_m_n * t_scale + y_wt)

        # 3. MAVE-NN-Tobit (Gauge-Fixed)
        t0 = time.perf_counter()
        pmt, oof_mt, _ = fit_mavenn_oof_cv(X_tr_csr, y_tr_n, cens_tr, y_min_n, d1, grid, seed + 700, use_tobit=True)
        phi_tr_mt = _mavenn_predict_latent_phi(pmt, X_tr_csr)
        z_te_mt = (_mavenn_predict_latent_phi(pmt, X_te_csr) - float(np.mean(phi_tr_mt))) / max(float(np.std(phi_tr_mt)), 1e-3)
        yp_mt_n, _ = calibrate_oof_auto(oof_mt, z_te_mt, y_tr_n, y_min_n, has_cens, seed)
        rec("MAVE-NN-Tobit-Fixed", (time.perf_counter() - t0) * 1000.0, yp_mt_n * t_scale + y_wt)

    print(f"\n=== {label} | hier_mu={mus} ===", flush=True)
    # Print side-by-side comparison vs saved v7.4.3-Auto, KRR-RBF, MLP-2Layer, MLP-2Layer-Tobit
    rows = [
        ("v7.4.3-Auto (old)", prev["methods"]["v7.4.3-Auto"]),
        ("v7.5-Hier-Auto (NEW)", {k: {"mean": np.mean(v), "std": np.std(v)} for k, v in out["v7.5-Hier-Auto"].items()}),
        ("MAVE-NN-Fixed", {k: {"mean": np.mean(v), "std": np.std(v)} for k, v in out["MAVE-NN-Fixed"].items()}),
        ("MAVE-NN-Tobit-Fixed", {k: {"mean": np.mean(v), "std": np.std(v)} for k, v in out["MAVE-NN-Tobit-Fixed"].items()}),
        ("MLP-2Layer+AutoCal", prev["methods"]["MLP-2Layer+AutoCal"]),
        ("MLP-2Layer-Tobit+AutoCal", prev["methods"]["MLP-2Layer-Tobit+AutoCal"]),
        ("KRR-RBF+AutoCal", prev["methods"]["KRR-RBF+AutoCal"]),
    ]
    print(f"{'Method':26s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
    print("-" * 102, flush=True)
    for nm, d in rows:
        print(f"{nm:26s} | {d['rmse_clp']['mean']:.4f}±{d['rmse_clp']['std']:.4f} | "
              f"{d['rmse_unc']['mean']:.4f}±{d['rmse_unc']['std']:.4f} | "
              f"{d['sp']['mean']:.4f}±{d['sp']['std']:.4f} | "
              f"{d['auroc']['mean']:.4f}±{d['auroc']['std']:.4f} | "
              f"{d['ndcg']['mean']:.4f}±{d['ndcg']['std']:.4f}", flush=True)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="1,2,3,4,5")
    sel = set(int(x) for x in ap.parse_args().tasks.split(","))
    if 1 in sel:
        X, hd, y, act, ymin = load_cr9114_h3()
        def sp1(seed, hd, y):
            rng = np.random.default_rng(seed)
            tr = np.zeros(len(y), dtype=bool)
            tr[np.concatenate([np.where(hd==0)[0], rng.choice(np.where((hd>=1)&(hd<=4))[0], 799, replace=False)])] = True
            return tr, hd >= 5
        eval_ablation(1, "CR9114-H3 (L=16,q=2)", QarySparseEpiCensSolver(16, 2), X, hd, y, act, ymin, sp1, BIN_GRID, (100,101,102))
    if 2 in sel:
        X, hd, y, act, ymin = load_cr6261_h9()
        def sp2(seed, hd, y):
            rng = np.random.default_rng(seed)
            tr = np.zeros(len(y), dtype=bool)
            pool = np.where((hd>=1)&(hd<=4))[0]
            tr[np.concatenate([np.where(hd==0)[0], rng.choice(pool, min(399, len(pool)), replace=False)])] = True
            return tr, hd >= 5
        eval_ablation(2, "CR6261-H9 (L=11,q=2)", QarySparseEpiCensSolver(11, 2), X, hd, y, act, ymin, sp2, BIN_GRID, (100,101,102))
    if 3 in sel:
        X, hd, y, act, ymin = load_ancsr1_11p("ERE")
        def sp3(seed, hd, y):
            rng = np.random.default_rng(seed)
            tr = (hd==0)|(hd==1)|((hd==2)&(rng.random(len(y))<0.28))
            te = np.zeros(len(y), dtype=bool); te[rng.choice(np.where(hd>=3)[0], 30000, replace=False)] = True
            return tr, te
        eval_ablation(3, "AncSR1-ERE (L=4,q=20)", QarySparseEpiCensSolver(4, 20), X, hd, y, act, ymin, sp3, QARY_GRID, (200,201,202))
    if 4 in sel:
        X, hd, y, act, ymin = load_ancsr1_11p("SRE")
        def sp4(seed, hd, y):
            rng = np.random.default_rng(seed)
            tr = (hd==0)|(hd==1)|((hd==2)&(rng.random(len(y))<0.28))
            te = np.zeros(len(y), dtype=bool); te[rng.choice(np.where(hd>=3)[0], 30000, replace=False)] = True
            return tr, te
        eval_ablation(4, "AncSR1-SRE (L=4,q=20)", QarySparseEpiCensSolver(4, 20), X, hd, y, act, ymin, sp4, QARY_GRID, (200,201,202))
    if 5 in sel:
        X, hd, y, act, ymin = load_pard3_pare2()
        def sp5(seed, hd, y):
            rng = np.random.default_rng(seed)
            return (hd==0)|(hd==1)|((hd==2)&(rng.random(len(y))<0.35)), hd == 3
        eval_ablation(5, "ParD3-ParE2 (L=3,q=20)", QarySparseEpiCensSolver(3, 20), X, hd, y, act, ymin, sp5, QARY_GRID, (200,201,202))

    if 6 in sel:
        X, hd, y, act, ymin = load_eqfp611_red()
        def sp6(seed, hd, y):
            rng = np.random.default_rng(seed)
            wt_idx = np.where(hd == 0)[0]
            pool = np.where((hd >= 1) & (hd <= 4))[0]
            tr_idx = np.concatenate([wt_idx, rng.choice(pool, size=599, replace=False)])
            tr = np.zeros(len(y), dtype=bool); tr[tr_idx] = True
            return tr, hd >= 5
        eval_ablation(6, "eqFP611-Red (L=13,q=2)", QarySparseEpiCensSolver(13, 2), X, hd, y, act, ymin, sp6, BIN_GRID, (200,201,202))
    if 7 in sel:
        X, hd, y, act, ymin = load_dhfr_folA_9nt()
        def sp7(seed, hd, y):
            rng = np.random.default_rng(seed)
            low = np.where(hd <= 2)[0]
            k3 = np.where(hd == 3)[0]
            tr_idx = np.concatenate([low, rng.choice(k3, size=800, replace=False)])
            tr = np.zeros(len(y), dtype=bool); tr[tr_idx] = True
            te_pool = np.where(hd >= 4)[0]
            te = np.zeros(len(y), dtype=bool); te[rng.choice(te_pool, size=25000, replace=False)] = True
            return tr, te
        eval_ablation(7, "DHFR-folA-9nt (L=9,q=4)", QarySparseEpiCensSolver(9, 4), X, hd, y, act, ymin, sp7, QARY_GRID, (200,201,202))
