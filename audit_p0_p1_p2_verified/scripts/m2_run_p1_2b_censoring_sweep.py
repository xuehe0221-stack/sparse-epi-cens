"""P1-2B: Artificial Censoring Severity Sweep (0% / 20% / 50% / 80% training floor censoring).
Datasets: avGFP (n=1500, k<=2 -> k>=3, 3 seeds) and GB1-B (k<=2 -> {3,4}, 3 seeds).
Methods: Drop-Floor, Naive-Uncensored, KRR-RBF, HierEpi-Tobit (v7.5).
Outputs: p1_censoring_sweep.json & .csv
"""
import csv
import json
import os
import sys
import time
import platform
from pathlib import Path

PACK_ROOT = Path(os.environ.get("EPISTASIS_PACK_ROOT", str(Path(__file__).resolve().parents[2] / "code_and_lean4")))
DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
SPLITS_DIR = Path(os.environ.get("EPISTASIS_SPLITS_DIR", str(Path(__file__).resolve().parents[2] / "splits_and_predictions" / "splits")))
OUT_DIR = Path(os.environ.get("EPISTASIS_AUDIT_OUT_DIR", str(Path(__file__).resolve().parents[1] / "outputs")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
os.environ["EPISTASIS_PACK_ROOT"] = str(PACK_ROOT)
for sub in ("scripts", "solvers"):
    p = str(PACK_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from v70_qary_solver import QarySparseEpiCensSolver
from v72_solver import CANONICAL_6PT_GRID
from v75_hier_solver import fit_v75_hier_auto_cv, predict_v75
from benchmark_v70_real_gb1_and_qary import load_real_gb1
from benchmark_v743_unified_fair import compute_ndcg_at_k, calibrate_oof
from expanded_models import fit_predict_krr_hamming_cv, predict_krr_hamming
from benchmark_v743_avgfp_active_set import load_avgfp_full, build_active_design
from run_avgfp_v75_hier import fit_active_tobit_hier_cv
from run_avgfp_n5562_fair import fit_krr_hamming_5fold


def eval_metrics(y_te_clp, yp_raw, y_min_eval, act_te, has_cens):
    yp_clp = np.maximum(yp_raw, y_min_eval) if has_cens else yp_raw
    unc = y_te_clp > (y_min_eval + 1e-6) if has_cens else np.ones(len(y_te_clp), dtype=bool)
    rmse_clp = float(np.sqrt(np.mean((yp_clp - y_te_clp) ** 2)))
    rmse_unc = float(np.sqrt(np.mean((yp_clp[unc] - y_te_clp[unc]) ** 2))) if np.any(unc) else float("nan")
    sp_val = spearmanr(y_te_clp, yp_raw).statistic
    sp = float(sp_val) if np.isfinite(sp_val) else 0.0
    auroc = float(roc_auc_score(act_te, yp_raw))
    ndcg = float(compute_ndcg_at_k(y_te_clp, yp_clp, k=100))
    return {
        "rmse_clp": rmse_clp,
        "rmse_unc": rmse_unc,
        "spearman": sp,
        "auroc": auroc,
        "ndcg100": ndcg,
    }


def run_avgfp_sweep():
    X, hd, y_raw, L = load_avgfp_full()
    act_all = y_raw > 2.5
    seeds = [200, 201, 202]
    levels = [0.0, 0.20, 0.50, 0.80]
    rows = []
    print("\n=== P1-2B: avGFP (n=1500) Artificial Censoring Sweep ===", flush=True)

    for cens_target in levels:
        for seed in seeds:
            with open(SPLITS_DIR / f"avGFP_n1500_seed{seed}.json") as f:
                sp = json.load(f)
            tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
            te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
            X_tr, X_te = X[tr_idx], X[te_idx]
            hd_tr, hd_te = hd[tr_idx], hd[te_idx]
            act_te = act_all[te_idx]

            if cens_target == 0.0:
                has_cens = False
                y_min_s = -1e9
                y_tr = y_raw[tr_idx].copy()
                y_te = y_raw[te_idx].copy()
                cens_tr = np.zeros(len(tr_idx), dtype=bool)
                test_floor_frac = 0.0
            else:
                has_cens = True
                y_min_s = float(np.quantile(y_raw[tr_idx], cens_target))
                y_tr = np.maximum(y_raw[tr_idx], y_min_s)
                y_te = np.maximum(y_raw[te_idx], y_min_s)
                cens_tr = y_tr <= (y_min_s + 1e-9)
                test_floor_frac = float(np.mean(y_te <= (y_min_s + 1e-9)))

            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = ((y_min_s - ym) / ys) if has_cens else -1e9
            folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)
            X_tr_csr, X_te_csr, n1, _ = build_active_design(X_tr, X_te, order=2)

            # 1. Drop-Floor
            keep = ~cens_tr
            n_kept = int(np.sum(keep))
            X_tr_k, y_tr_k, hd_tr_k = X_tr[keep], y_tr[keep], hd_tr[keep]
            ym_k, ys_k = float(np.mean(y_tr_k)), float(np.std(y_tr_k)) + 1e-8
            y_tr_kn = (y_tr_k - ym_k) / ys_k
            X_trk_csr, X_tek_csr, n1_k, _ = build_active_design(X_tr_k, X_te, order=2)
            yp_df_n, _, _ = fit_active_tobit_hier_cv(X_trk_csr, X_tek_csr, hd_tr_k, hd_te, y_tr_kn, np.zeros(n_kept, dtype=bool), -1e9, n1_k, seed, k_folds=5, mu2_ridge=0.0)
            m_df = eval_metrics(y_te, yp_df_n * ys_k + ym_k, y_min_s, act_te, has_cens)
            rows.append({"dataset": "avGFP_n1500", "target_train_floor": cens_target, "actual_train_floor": float(np.mean(cens_tr)), "actual_test_floor": test_floor_frac, "y_min_synth": y_min_s if has_cens else None, "method": "Drop-Floor", "seed": seed, "n_train_kept": n_kept, **m_df})

            # 2. Naive-Uncensored
            yp_nv_n, _, _ = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, np.zeros(len(tr_idx), dtype=bool), -1e9, n1, seed, k_folds=5, mu2_ridge=0.0)
            m_nv = eval_metrics(y_te, yp_nv_n * ys + ym, y_min_s, act_te, has_cens)
            rows.append({"dataset": "avGFP_n1500", "target_train_floor": cens_target, "actual_train_floor": float(np.mean(cens_tr)), "actual_test_floor": test_floor_frac, "y_min_synth": y_min_s if has_cens else None, "method": "Naive-Uncensored", "seed": seed, "n_train_kept": len(tr_idx), **m_nv})

            # 3. KRR-RBF
            _, krr_cal, _, _ = fit_krr_hamming_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed)
            m_krr = eval_metrics(y_te, krr_cal * ys + ym, y_min_s, act_te, has_cens)
            rows.append({"dataset": "avGFP_n1500", "target_train_floor": cens_target, "actual_train_floor": float(np.mean(cens_tr)), "actual_test_floor": test_floor_frac, "y_min_synth": y_min_s if has_cens else None, "method": "KRR-RBF", "seed": seed, "n_train_kept": len(tr_idx), **m_krr})

            # 4. HierEpi-Tobit (v7.5)
            yp_v75_n, _, _ = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0)
            m_v75 = eval_metrics(y_te, yp_v75_n * ys + ym, y_min_s, act_te, has_cens)
            rows.append({"dataset": "avGFP_n1500", "target_train_floor": cens_target, "actual_train_floor": float(np.mean(cens_tr)), "actual_test_floor": test_floor_frac, "y_min_synth": y_min_s if has_cens else None, "method": "HierEpi-Tobit (v7.5)", "seed": seed, "n_train_kept": len(tr_idx), **m_v75})

            print(f"  [avGFP flr={int(cens_target*100):2d}% (te={test_floor_frac*100:4.1f}%) s={seed}] Drop={m_df['rmse_clp']:.4f} | Naive={m_nv['rmse_clp']:.4f} | KRR={m_krr['rmse_clp']:.4f} | HierEpi={m_v75['rmse_clp']:.4f}", flush=True)
    return rows


def run_gb1_sweep():
    X, hd, y_raw, fit, _ = load_real_gb1()
    act_all = fit > 0.01
    solver = QarySparseEpiCensSolver(4, 20)
    seeds = [200, 201, 202]
    levels = [0.0, 0.20, 0.50, 0.80]
    rows = []
    print("\n=== P1-2B: GB1-B Artificial Censoring Sweep ===", flush=True)

    for cens_target in levels:
        for seed in seeds:
            with open(SPLITS_DIR / f"GB1-B_seed{seed}.json") as f:
                sp = json.load(f)
            tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
            te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
            X_tr, X_te = X[tr_idx], X[te_idx]
            hd_tr = hd[tr_idx]
            act_te = act_all[te_idx]
            X_te_csr = solver._build_obs_csr(X_te)

            if cens_target == 0.0:
                has_cens = False
                y_min_s = -1e9
                y_tr = y_raw[tr_idx].copy()
                y_te = y_raw[te_idx].copy()
                cens_tr = np.zeros(len(tr_idx), dtype=bool)
                test_floor_frac = 0.0
            else:
                has_cens = True
                y_min_s = float(np.quantile(y_raw[tr_idx], cens_target))
                y_tr = np.maximum(y_raw[tr_idx], y_min_s)
                y_te = np.maximum(y_raw[te_idx], y_min_s)
                cens_tr = y_tr <= (y_min_s + 1e-9)
                test_floor_frac = float(np.mean(y_te <= (y_min_s + 1e-9)))

            y_wt = float(np.median(y_tr[hd_tr == 0])) if np.any(hd_tr == 0) else float(np.mean(y_tr))
            t_scale = max(float(np.std(y_tr)), 1e-6)
            y_tr_n = (y_tr - y_wt) / t_scale
            y_min_n = ((y_min_s - y_wt) / t_scale) if has_cens else -1e9

            # 1. Drop-Floor
            keep = ~cens_tr
            n_kept = int(np.sum(keep))
            X_tr_k, y_tr_k, hd_tr_k = X_tr[keep], y_tr[keep], hd_tr[keep]
            y_wt_k = float(np.median(y_tr_k[hd_tr_k == 0])) if np.any(hd_tr_k == 0) else float(np.mean(y_tr_k))
            t_scale_k = max(float(np.std(y_tr_k)), 1e-6)
            y_tr_kn = (y_tr_k - y_wt_k) / t_scale_k
            m_df_mdl = fit_v75_hier_auto_cv(solver, X_tr_k, y_tr_kn, np.zeros(n_kept, dtype=bool), -1e9, seed + 600, k_folds=5, n_outer=2, grid=CANONICAL_6PT_GRID, tau_softsat=0.5)
            yp_df = predict_v75(m_df_mdl, solver, X_te, X_csr_new=X_te_csr) * t_scale_k + y_wt_k
            m_df = eval_metrics(y_te, yp_df, y_min_s, act_te, has_cens)
            rows.append({"dataset": "GB1-B", "target_train_floor": cens_target, "actual_train_floor": float(np.mean(cens_tr)), "actual_test_floor": test_floor_frac, "y_min_synth": y_min_s if has_cens else None, "method": "Drop-Floor", "seed": seed, "n_train_kept": n_kept, **m_df})

            # 2. Naive-Uncensored
            m_nv_mdl = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, np.zeros(len(tr_idx), dtype=bool), -1e9, seed + 600, k_folds=5, n_outer=2, grid=CANONICAL_6PT_GRID, tau_softsat=0.5)
            yp_nv = predict_v75(m_nv_mdl, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
            m_nv = eval_metrics(y_te, yp_nv, y_min_s, act_te, has_cens)
            rows.append({"dataset": "GB1-B", "target_train_floor": cens_target, "actual_train_floor": float(np.mean(cens_tr)), "actual_test_floor": test_floor_frac, "y_min_synth": y_min_s if has_cens else None, "method": "Naive-Uncensored", "seed": seed, "n_train_kept": len(tr_idx), **m_nv})

            # 3. KRR-RBF
            krr_mdl = fit_predict_krr_hamming_cv(X_tr, y_tr_n, y_min_n if has_cens else -1e9, seed + 800, k_folds=5)
            raw_te_krr = predict_krr_hamming(krr_mdl, X_te)
            yp_krr = calibrate_oof(krr_mdl["oof_tr"], raw_te_krr, y_tr_n, y_min_n, has_cens, seed, "softsat") * t_scale + y_wt
            m_krr = eval_metrics(y_te, yp_krr, y_min_s, act_te, has_cens)
            rows.append({"dataset": "GB1-B", "target_train_floor": cens_target, "actual_train_floor": float(np.mean(cens_tr)), "actual_test_floor": test_floor_frac, "y_min_synth": y_min_s if has_cens else None, "method": "KRR-RBF", "seed": seed, "n_train_kept": len(tr_idx), **m_krr})

            # 4. HierEpi-Tobit (v7.5)
            m_v75_mdl = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=CANONICAL_6PT_GRID, tau_softsat=0.5)
            yp_v75 = predict_v75(m_v75_mdl, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
            m_v75 = eval_metrics(y_te, yp_v75, y_min_s, act_te, has_cens)
            rows.append({"dataset": "GB1-B", "target_train_floor": cens_target, "actual_train_floor": float(np.mean(cens_tr)), "actual_test_floor": test_floor_frac, "y_min_synth": y_min_s if has_cens else None, "method": "HierEpi-Tobit (v7.5)", "seed": seed, "n_train_kept": len(tr_idx), **m_v75})

            print(f"  [GB1-B flr={int(cens_target*100):2d}% (te={test_floor_frac*100:4.1f}%) s={seed}] Drop={m_df['rmse_clp']:.4f} | Naive={m_nv['rmse_clp']:.4f} | KRR={m_krr['rmse_clp']:.4f} | HierEpi={m_v75['rmse_clp']:.4f}", flush=True)
    return rows


def main():
    t0 = time.time()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"=== P1-2B: Artificial Censoring Severity Sweep (mode={which}) ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}")
    print(f"numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}", flush=True)

    cache_avgfp = OUT_DIR / "_cache_p1_2b_avgfp.json"
    cache_gb1 = OUT_DIR / "_cache_p1_2b_gb1.json"

    if which in ("all", "avgfp") or not cache_avgfp.exists():
        rows_avgfp = run_avgfp_sweep()
        cache_avgfp.write_text(json.dumps(rows_avgfp, indent=2))
    else:
        rows_avgfp = json.loads(cache_avgfp.read_text())

    if which == "avgfp":
        print(f"Cached avGFP sweep ({len(rows_avgfp)} rows) in {time.time()-t0:.1f}s")
        return

    if which in ("all", "gb1") or not cache_gb1.exists():
        rows_gb1 = run_gb1_sweep()
        cache_gb1.write_text(json.dumps(rows_gb1, indent=2))
    else:
        rows_gb1 = json.loads(cache_gb1.read_text())

    all_rows = rows_avgfp + rows_gb1

    summary = []
    print("\n=== P1-2B SUMMARY (3-seed mean ± std) ===")
    print(f"{'Dataset':12s} | {'TrFlr':>5s} | {'TeFlr':>5s} | {'Method':22s} | {'RMSE_clp':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}")
    print("-" * 114)
    for ds in ("avGFP_n1500", "GB1-B"):
        for lvl in (0.0, 0.20, 0.50, 0.80):
            for mdl in ("Drop-Floor", "Naive-Uncensored", "KRR-RBF", "HierEpi-Tobit (v7.5)"):
                sub = [r for r in all_rows if r["dataset"] == ds and r["target_train_floor"] == lvl and r["method"] == mdl]
                row = {
                    "dataset": ds,
                    "target_train_floor": lvl,
                    "actual_train_floor_mean": float(np.mean([r["actual_train_floor"] for r in sub])),
                    "actual_test_floor_mean": float(np.mean([r["actual_test_floor"] for r in sub])),
                    "method": mdl,
                    "n_train_kept_mean": float(np.mean([r["n_train_kept"] for r in sub])),
                }
                for m in ("rmse_clp", "rmse_unc", "spearman", "auroc", "ndcg100"):
                    vals = [r[m] for r in sub]
                    row[f"{m}_mean"] = float(np.mean(vals))
                    row[f"{m}_std"] = float(np.std(vals))
                summary.append(row)
                print(
                    f"{ds:12s} | {int(lvl*100):4d}% | {row['actual_test_floor_mean']*100:4.1f}% | {mdl:22s} | "
                    f"{row['rmse_clp_mean']:.4f}±{row['rmse_clp_std']:.4f} | "
                    f"{row['spearman_mean']:.4f}±{row['spearman_std']:.4f} | "
                    f"{row['auroc_mean']:.4f}±{row['auroc_std']:.4f} | "
                    f"{row['ndcg100_mean']:.4f}±{row['ndcg100_std']:.4f}"
                )

    json_path = OUT_DIR / "p1_censoring_sweep.json"
    with open(json_path, "w") as f:
        json.dump({"summary": summary, "per_seed": all_rows}, f, indent=2)

    csv_path = OUT_DIR / "p1_censoring_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\nSaved {json_path} and {csv_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
