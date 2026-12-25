"""P1-1: Explicit Drop-Floor vs Naive-Uncensored vs Floor-Only vs HierEpi-Tobit (v7.5) comparison.
Covers DHFR-folA-9nt, CR9114-H3, PhoQ-A, avGFP (n=1500), and avGFP (n=5562) across all 3 saved seeds.
Outputs: p1_drop_floor_comparison.json & .csv (plus per-k avGFP breakdown inside JSON and companion CSV).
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
from benchmark_v743_unified_fair import load_phoq_log1p, compute_ndcg_at_k
from run_new_5datasets_fair_benchmark import load_cr9114_h3, load_dhfr_folA_9nt
from benchmark_v743_avgfp_active_set import load_avgfp_full, build_active_design
from run_avgfp_v75_hier import fit_active_tobit_hier_cv

QARY_GRID = [(0.15, 0.75, 0.15, 0.0, 0.10), (0.4, 2.0, 0.4, 0.0, 0.10)] + list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]


def eval_metrics(y_te, yp_raw, y_min, act_te):
    yp_clp = np.maximum(yp_raw, y_min)
    y_te_clp = np.maximum(y_te, y_min)
    unc = y_te_clp > (y_min + 1e-6)
    rmse_clp = float(np.sqrt(np.mean((yp_clp - y_te_clp) ** 2)))
    rmse_unc = float(np.sqrt(np.mean((yp_clp[unc] - y_te_clp[unc]) ** 2))) if np.any(unc) else float("nan")
    if np.std(yp_raw) < 1e-12:
        sp = 0.0
        auroc = 0.5
    else:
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


def eval_by_order(y_te, yp_raw, y_min, hd_te):
    yp_clp = np.maximum(yp_raw, y_min)
    y_te_clp = np.maximum(y_te, y_min)
    out = {}
    for k in range(3, 11):
        m = (hd_te == k)
        bias = float(np.mean(yp_clp[m] - y_te_clp[m]))
        rmse = float(np.sqrt(np.mean((yp_clp[m] - y_te_clp[m]) ** 2)))
        if np.std(yp_raw[m]) < 1e-12:
            sp = 0.0
        else:
            sv = spearmanr(y_te_clp[m], yp_raw[m]).statistic
            sp = float(sv) if np.isfinite(sv) else 0.0
        out[str(k)] = {"n": int(np.sum(m)), "signed_bias": bias, "rmse_clp": rmse, "within_order_spearman": sp}
    return out


def run_comb_dataset(ds_name, solver, loader, seeds, grid):
    X, hd, y, act, y_min = loader()[:5]
    print(f"\n=== P1-1: {ds_name} (N={len(y)}, y_min={y_min}, seeds={seeds}) ===", flush=True)
    per_seed = []

    for seed in seeds:
        with open(SPLITS_DIR / f"{ds_name}_seed{seed}.json") as f:
            sp = json.load(f)
        tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
        te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
        X_tr, X_te = X[tr_idx], X[te_idx]
        hd_tr = hd[tr_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        act_te = act[te_idx]
        cens_tr = y_tr <= (y_min + 1e-6)
        n_tr = len(tr_idx)
        X_te_csr = solver._build_obs_csr(X_te)

        # Normalization on full training set (used by HierEpi-Tobit and Naive-Uncensored)
        y_wt = float(np.median(y_tr[hd_tr == 0])) if np.any(hd_tr == 0) else float(np.mean(y_tr))
        t_scale = max(float(np.std(y_tr)), 1e-6)
        y_tr_n = (y_tr - y_wt) / t_scale
        y_min_n = (y_min - y_wt) / t_scale

        # 1. Floor-Only (Trivial)
        t0 = time.perf_counter()
        yp_flr = np.full(len(te_idx), y_min, dtype=np.float64)
        dt_flr = time.perf_counter() - t0
        m_flr = eval_metrics(y_te, yp_flr, y_min, act_te)
        per_seed.append({"dataset": ds_name, "method": "Floor-Only (Trivial)", "seed": seed, "n_train_total": n_tr, "n_train_kept": n_tr, "fit_time_sec": dt_flr, **m_flr})

        # 2. Drop-Floor (exclude cens_tr == True from training)
        keep = ~cens_tr
        n_kept = int(np.sum(keep))
        X_tr_k, y_tr_k, hd_tr_k = X_tr[keep], y_tr[keep], hd_tr[keep]
        y_wt_k = float(np.median(y_tr_k[hd_tr_k == 0])) if np.any(hd_tr_k == 0) else float(np.mean(y_tr_k))
        t_scale_k = max(float(np.std(y_tr_k)), 1e-6)
        y_tr_kn = (y_tr_k - y_wt_k) / t_scale_k
        cens_k = np.zeros(n_kept, dtype=bool)
        t0 = time.perf_counter()
        m_df_mdl = fit_v75_hier_auto_cv(solver, X_tr_k, y_tr_kn, cens_k, -1e9, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        yp_df = predict_v75(m_df_mdl, solver, X_te, X_csr_new=X_te_csr) * t_scale_k + y_wt_k
        dt_df = time.perf_counter() - t0
        m_df = eval_metrics(y_te, yp_df, y_min, act_te)
        per_seed.append({"dataset": ds_name, "method": "Drop-Floor", "seed": seed, "n_train_total": n_tr, "n_train_kept": n_kept, "fit_time_sec": dt_df, **m_df})

        # 3. Naive-Uncensored (keep all samples, turn off Tobit censoring)
        cens_naive = np.zeros(n_tr, dtype=bool)
        t0 = time.perf_counter()
        m_nv_mdl = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, cens_naive, -1e9, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        yp_nv = predict_v75(m_nv_mdl, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        dt_nv = time.perf_counter() - t0
        m_nv = eval_metrics(y_te, yp_nv, y_min, act_te)
        per_seed.append({"dataset": ds_name, "method": "Naive-Uncensored", "seed": seed, "n_train_total": n_tr, "n_train_kept": n_tr, "fit_time_sec": dt_nv, **m_nv})

        # 4. HierEpi-Tobit (v7.5)
        t0 = time.perf_counter()
        m_v75_mdl = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        yp_v75 = predict_v75(m_v75_mdl, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        dt_v75 = time.perf_counter() - t0
        m_v75 = eval_metrics(y_te, yp_v75, y_min, act_te)
        per_seed.append({"dataset": ds_name, "method": "HierEpi-Tobit (v7.5)", "seed": seed, "n_train_total": n_tr, "n_train_kept": n_tr, "fit_time_sec": dt_v75, **m_v75})

        print(
            f"  [seed={seed}] kept={n_kept}/{n_tr} | "
            f"Floor={m_flr['rmse_clp']:.4f} | Drop={m_df['rmse_clp']:.4f} (Sp={m_df['spearman']:.4f}) | "
            f"Naive={m_nv['rmse_clp']:.4f} (Sp={m_nv['spearman']:.4f}) | "
            f"HierEpi-Tobit={m_v75['rmse_clp']:.4f} (Sp={m_v75['spearman']:.4f})",
            flush=True,
        )
    return per_seed


def run_avgfp_regime(ds_name, seeds):
    X, hd, y, L = load_avgfp_full()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5
    print(f"\n=== P1-1: {ds_name} (seeds={seeds}) ===", flush=True)
    per_seed = []
    by_order_records = []

    for seed in seeds:
        with open(SPLITS_DIR / f"{ds_name}_seed{seed}.json") as f:
            sp = json.load(f)
        tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
        te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
        X_tr, X_te = X[tr_idx], X[te_idx]
        hd_tr, hd_te = hd[tr_idx], hd[te_idx]
        y_tr, y_te = y_clp[tr_idx], y_clp[te_idx]
        act_te = act[te_idx]
        cens_tr = y_tr <= (y_min + 1e-6)
        n_tr = len(tr_idx)

        ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
        y_tr_n = (y_tr - ym) / ys
        y_min_n = (y_min - ym) / ys

        X_tr_csr, X_te_csr, n1, _ = build_active_design(X_tr, X_te, order=2)

        # 1. Floor-Only
        t0 = time.perf_counter()
        yp_flr = np.full(len(te_idx), y_min, dtype=np.float64)
        dt_flr = time.perf_counter() - t0
        m_flr = eval_metrics(y_te, yp_flr, y_min, act_te)
        bo_flr = eval_by_order(y_te, yp_flr, y_min, hd_te)
        per_seed.append({"dataset": ds_name, "method": "Floor-Only (Trivial)", "seed": seed, "n_train_total": n_tr, "n_train_kept": n_tr, "fit_time_sec": dt_flr, **m_flr})
        by_order_records.append({"dataset": ds_name, "method": "Floor-Only (Trivial)", "seed": seed, "by_order": bo_flr})

        # 2. Drop-Floor
        keep = ~cens_tr
        n_kept = int(np.sum(keep))
        X_tr_k, y_tr_k, hd_tr_k = X_tr[keep], y_tr[keep], hd_tr[keep]
        ym_k, ys_k = float(np.mean(y_tr_k)), float(np.std(y_tr_k)) + 1e-8
        y_tr_kn = (y_tr_k - ym_k) / ys_k
        X_trk_csr, X_tek_csr, n1_k, _ = build_active_design(X_tr_k, X_te, order=2)
        t0 = time.perf_counter()
        yp_df_n, _, _ = fit_active_tobit_hier_cv(X_trk_csr, X_tek_csr, hd_tr_k, hd_te, y_tr_kn, np.zeros(n_kept, dtype=bool), -1e9, n1_k, seed, k_folds=5, mu2_ridge=0.0)
        yp_df = yp_df_n * ys_k + ym_k
        dt_df = time.perf_counter() - t0
        m_df = eval_metrics(y_te, yp_df, y_min, act_te)
        bo_df = eval_by_order(y_te, yp_df, y_min, hd_te)
        per_seed.append({"dataset": ds_name, "method": "Drop-Floor", "seed": seed, "n_train_total": n_tr, "n_train_kept": n_kept, "fit_time_sec": dt_df, **m_df})
        by_order_records.append({"dataset": ds_name, "method": "Drop-Floor", "seed": seed, "by_order": bo_df})

        # 3. Naive-Uncensored
        t0 = time.perf_counter()
        yp_nv_n, _, _ = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, np.zeros(n_tr, dtype=bool), -1e9, n1, seed, k_folds=5, mu2_ridge=0.0)
        yp_nv = yp_nv_n * ys + ym
        dt_nv = time.perf_counter() - t0
        m_nv = eval_metrics(y_te, yp_nv, y_min, act_te)
        bo_nv = eval_by_order(y_te, yp_nv, y_min, hd_te)
        per_seed.append({"dataset": ds_name, "method": "Naive-Uncensored", "seed": seed, "n_train_total": n_tr, "n_train_kept": n_tr, "fit_time_sec": dt_nv, **m_nv})
        by_order_records.append({"dataset": ds_name, "method": "Naive-Uncensored", "seed": seed, "by_order": bo_nv})

        # 4. HierEpi-Tobit (v7.5)
        t0 = time.perf_counter()
        yp_v75_n, _, _ = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0)
        yp_v75 = yp_v75_n * ys + ym
        dt_v75 = time.perf_counter() - t0
        m_v75 = eval_metrics(y_te, yp_v75, y_min, act_te)
        bo_v75 = eval_by_order(y_te, yp_v75, y_min, hd_te)
        per_seed.append({"dataset": ds_name, "method": "HierEpi-Tobit (v7.5)", "seed": seed, "n_train_total": n_tr, "n_train_kept": n_tr, "fit_time_sec": dt_v75, **m_v75})
        by_order_records.append({"dataset": ds_name, "method": "HierEpi-Tobit (v7.5)", "seed": seed, "by_order": bo_v75})

        print(
            f"  [seed={seed}] kept={n_kept}/{n_tr} | "
            f"Floor={m_flr['rmse_clp']:.4f} | Drop={m_df['rmse_clp']:.4f} (Sp={m_df['spearman']:.4f}) | "
            f"Naive={m_nv['rmse_clp']:.4f} (Sp={m_nv['spearman']:.4f}) | "
            f"HierEpi-Tobit={m_v75['rmse_clp']:.4f} (Sp={m_v75['spearman']:.4f})",
            flush=True,
        )
    return per_seed, by_order_records


def main():
    t0 = time.time()
    print("=== P1-1: Drop-Floor vs Naive-Uncensored vs Floor-Only vs HierEpi-Tobit ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}")
    print(f"numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}", flush=True)

    all_seed_rows = []
    all_seed_rows.extend(run_comb_dataset("DHFR-folA-9nt", QarySparseEpiCensSolver(9, 4), load_dhfr_folA_9nt, (200, 201, 202), QARY_GRID))
    all_seed_rows.extend(run_comb_dataset("CR9114-H3", QarySparseEpiCensSolver(16, 2), load_cr9114_h3, (100, 101, 102), QARY_GRID))
    all_seed_rows.extend(run_comb_dataset("PhoQ-A", QarySparseEpiCensSolver(4, 20), load_phoq_log1p, (100, 101, 102), CANONICAL_6PT_GRID))

    avgfp_by_order = []
    rows_1500, bo_1500 = run_avgfp_regime("avGFP_n1500", (200, 201, 202))
    all_seed_rows.extend(rows_1500)
    avgfp_by_order.extend(bo_1500)
    rows_5562, bo_5562 = run_avgfp_regime("avGFP_n5562", (200, 201, 202))
    all_seed_rows.extend(rows_5562)
    avgfp_by_order.extend(bo_5562)

    # Aggregate 3-seed mean +/- std
    summary_rows = []
    datasets = ["DHFR-folA-9nt", "CR9114-H3", "PhoQ-A", "avGFP_n1500", "avGFP_n5562"]
    methods = ["Floor-Only (Trivial)", "Drop-Floor", "Naive-Uncensored", "HierEpi-Tobit (v7.5)"]
    print("\n=== P1-1 SUMMARY (3-seed mean ± std) ===")
    print(f"{'Dataset':14s} | {'Method':22s} | {'kept/tot':>10s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s} | {'sec':>6s}")
    print("-" * 134)
    for ds in datasets:
        for mdl in methods:
            sub = [r for r in all_seed_rows if r["dataset"] == ds and r["method"] == mdl]
            row = {
                "dataset": ds,
                "method": mdl,
                "n_seeds": len(sub),
                "n_train_total": int(np.mean([r["n_train_total"] for r in sub])),
                "n_train_kept_mean": float(np.mean([r["n_train_kept"] for r in sub])),
                "fit_time_sec_mean": float(np.mean([r["fit_time_sec"] for r in sub])),
            }
            for metric in ("rmse_clp", "rmse_unc", "spearman", "auroc", "ndcg100"):
                vals = [r[metric] for r in sub]
                row[f"{metric}_mean"] = float(np.mean(vals))
                row[f"{metric}_std"] = float(np.std(vals))
            summary_rows.append(row)
            print(
                f"{ds:14s} | {mdl:22s} | {row['n_train_kept_mean']:4.0f}/{row['n_train_total']:<5d} | "
                f"{row['rmse_clp_mean']:.4f}±{row['rmse_clp_std']:.4f} | "
                f"{row['rmse_unc_mean']:.4f}±{row['rmse_unc_std']:.4f} | "
                f"{row['spearman_mean']:.4f}±{row['spearman_std']:.4f} | "
                f"{row['auroc_mean']:.4f}±{row['auroc_std']:.4f} | "
                f"{row['ndcg100_mean']:.4f}±{row['ndcg100_std']:.4f} | "
                f"{row['fit_time_sec_mean']:6.2f}"
            )

    # Save JSON and CSV
    json_path = OUT_DIR / "p1_drop_floor_comparison.json"
    with open(json_path, "w") as f:
        json.dump({
            "summary": summary_rows,
            "per_seed": all_seed_rows,
            "avgfp_by_order": avgfp_by_order,
        }, f, indent=2)

    csv_path = OUT_DIR / "p1_drop_floor_comparison.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nSaved {json_path} and {csv_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
