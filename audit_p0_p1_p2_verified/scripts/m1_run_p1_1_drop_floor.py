"""P1-1: Explicit Drop-Floor, Naive-Uncensored, Floor-Only vs HierEpi-Tobit (v7.5) across 4 censored datasets (3 seeds)."""
import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PACK_ROOT = Path(os.environ.get("EPISTASIS_PACK_ROOT", str(Path(__file__).resolve().parents[2] / "code_and_lean4")))
OUT_ROOT = Path(os.environ.get("EPISTASIS_SPLITS_PREDS_DIR", str(Path(__file__).resolve().parents[2] / "splits_and_predictions")))
UPGRADE_DIR = Path(os.environ.get("EPISTASIS_AUDIT_OUT_DIR", str(Path(__file__).resolve().parents[1])))
DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
DATA_ORIG6 = Path(os.environ.get("EPISTASIS_DATA_ORIG6_DIR", str(DATA_DIR)))

for sub in ("scripts", "solvers"):
    sys.path.insert(0, str(PACK_ROOT / sub))

from v70_qary_solver import QarySparseEpiCensSolver
from v72_solver import CANONICAL_6PT_GRID
from v75_hier_solver import fit_v75_hier_auto_cv, predict_v75
import benchmark_v743_unified_fair as orig6
orig6.DATA_DIR = DATA_ORIG6
import run_new_5datasets_fair_benchmark as new7
new7.DATA_DIR = DATA_DIR
from benchmark_v743_avgfp_active_set import load_avgfp_full, build_active_design
from run_avgfp_v75_hier import fit_active_tobit_hier_cv


def eval_metrics(y_te, yp_raw, act_te, y_min):
    yp_c = np.maximum(yp_raw, y_min)
    rmse_clp = float(np.sqrt(np.mean((yp_c - y_te) ** 2)))
    unc = y_te > y_min + 1e-6
    rmse_unc = float(np.sqrt(np.mean((yp_c[unc] - y_te[unc]) ** 2))) if np.any(unc) else float("nan")
    sp_val = float(spearmanr(y_te, yp_raw).statistic) if np.std(yp_raw) > 1e-12 else 0.0
    au_val = float(roc_auc_score(act_te.astype(int), yp_raw)) if (len(np.unique(act_te)) > 1 and np.std(yp_raw) > 1e-12) else 0.5
    nd_val = float(orig6.compute_ndcg_at_k(y_te, yp_raw, k=100))
    return {
        "rmse_clp": round(rmse_clp, 6),
        "rmse_unc": round(rmse_unc, 6),
        "spearman": round(sp_val, 6),
        "auroc": round(au_val, 6),
        "ndcg100": round(nd_val, 6),
    }


def run_comb_dataset(ds_name, split_prefix, seeds, solver, X, hd, y, act, y_min, grid, orig6_scale=False):
    rows = []
    X_all_csr = solver._build_obs_csr(X)
    for seed in seeds:
        sp = json.load(open(OUT_ROOT / "splits" / f"{split_prefix}_seed{seed}.json"))
        tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
        te_idx = np.asarray(sp["test_indices"], dtype=np.int64)

        X_tr, X_te = X[tr_idx], X[te_idx]
        X_te_csr = X_all_csr[te_idx]
        y_tr_raw, y_te = y[tr_idx], np.maximum(y[te_idx], y_min)
        act_te = act[te_idx]
        cens_tr = y_tr_raw <= y_min + 1e-6

        if orig6_scale:
            wt_in = np.where(hd[tr_idx] == 0)[0]
            y_wt = float(y_tr_raw[wt_in[0]]) if len(wt_in) > 0 else float(np.mean(y_tr_raw))
            t_scale = max(float(np.std(y_tr_raw[~cens_tr])), 0.1)
        else:
            y_wt = float(np.mean(y_tr_raw))
            t_scale = float(np.std(y_tr_raw)) + 1e-8

        y_tr_n = (np.maximum(y_tr_raw, y_min) - y_wt) / t_scale
        y_min_n = (y_min - y_wt) / t_scale

        # 1. Floor-Only (Trivial)
        t0 = time.perf_counter()
        yp_fl = np.full(len(y_te), y_min, dtype=float)
        dt_fl = time.perf_counter() - t0
        rows.append({"dataset": ds_name, "method": "Floor-Only (Trivial)", "seed": seed,
                     "n_train_kept": int(len(tr_idx)), "fit_time_sec": round(dt_fl, 4),
                     **eval_metrics(y_te, yp_fl, act_te, y_min)})

        # 2. Drop-Floor (discard cens_tr, fit uncensored on remaining active/above-floor variants)
        t0 = time.perf_counter()
        keep = ~cens_tr
        X_tr_k = X_tr[keep]
        y_tr_k = y_tr_raw[keep]
        ym_k = float(np.mean(y_tr_k))
        ys_k = max(float(np.std(y_tr_k)), 1e-6)
        y_tr_kn = (y_tr_k - ym_k) / ys_k
        m_df = fit_v75_hier_auto_cv(
            solver, X_tr_k, y_tr_kn, np.zeros(len(y_tr_kn), dtype=bool), -1e9,
            seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5
        )
        yp_df = predict_v75(m_df, solver, X_te, X_csr_new=X_te_csr) * ys_k + ym_k
        dt_df = time.perf_counter() - t0
        rows.append({"dataset": ds_name, "method": "Drop-Floor", "seed": seed,
                     "n_train_kept": int(np.sum(keep)), "fit_time_sec": round(dt_df, 3),
                     **eval_metrics(y_te, yp_df, act_te, y_min)})

        # 3. Naive-Uncensored (keep all samples, turn OFF Tobit censoring likelihood)
        t0 = time.perf_counter()
        m_nu = fit_v75_hier_auto_cv(
            solver, X_tr, y_tr_n, np.zeros(len(y_tr_n), dtype=bool), -1e9,
            seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5
        )
        yp_nu = predict_v75(m_nu, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        dt_nu = time.perf_counter() - t0
        rows.append({"dataset": ds_name, "method": "Naive-Uncensored", "seed": seed,
                     "n_train_kept": int(len(tr_idx)), "fit_time_sec": round(dt_nu, 3),
                     **eval_metrics(y_te, yp_nu, act_te, y_min)})

        # 4. HierEpi-Tobit (v7.5)
        t0 = time.perf_counter()
        m_ht = fit_v75_hier_auto_cv(
            solver, X_tr, y_tr_n, cens_tr, y_min_n,
            seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5
        )
        yp_ht = predict_v75(m_ht, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        dt_ht = time.perf_counter() - t0
        rows.append({"dataset": ds_name, "method": "HierEpi-Tobit (v7.5)", "seed": seed,
                     "n_train_kept": int(len(tr_idx)), "fit_time_sec": round(dt_ht, 3),
                     **eval_metrics(y_te, yp_ht, act_te, y_min)})

        print(f"  [{ds_name} seed={seed}] FloorOnly={rows[-4]['rmse_clp']:.4f} | "
              f"DropFloor={rows[-3]['rmse_clp']:.4f} (n={rows[-3]['n_train_kept']}) | "
              f"NaiveUnc={rows[-2]['rmse_clp']:.4f} | HierEpi-Tobit={rows[-1]['rmse_clp']:.4f}", flush=True)
    return rows


def run_avgfp_p1_1():
    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
    X, hd, y, L = load_avgfp_full()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5

    rows = []
    by_order = []

    def record_order(ds_name, method, seed, y_te, yp_raw, hd_te):
        yp_c = np.maximum(yp_raw, y_min)
        for k in range(3, 11):
            mask = (hd_te == k) if k < 10 else (hd_te >= 10)
            if np.sum(mask) < 5:
                continue
            sp_k = float(spearmanr(yp_raw[mask], y_te[mask]).statistic) if np.std(yp_raw[mask]) > 1e-12 else 0.0
            by_order.append({
                "dataset": ds_name, "method": method, "seed": seed,
                "k_label": str(k) if k < 10 else "10+",
                "n_variants": int(np.sum(mask)),
                "rmse_clp": round(float(np.sqrt(np.mean((yp_c[mask] - y_te[mask]) ** 2))), 6),
                "signed_bias": round(float(np.mean(yp_c[mask] - y_te[mask])), 6),
                "within_order_spearman": round(sp_k, 6),
            })

    for n_tr_target in (1500, 5562):
        ds_name = f"avGFP_n{n_tr_target}"
        for seed in (200, 201, 202):
            sp = json.load(open(OUT_ROOT / "splits" / f"{ds_name}_seed{seed}.json"))
            tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
            te_idx = np.asarray(sp["test_indices"], dtype=np.int64)

            X_tr, X_te = X[tr_idx], X[te_idx]
            hd_tr, hd_te = hd[tr_idx], hd[te_idx]
            y_tr, y_te = y_clp[tr_idx], y_clp[te_idx]
            act_te = act[te_idx]
            cens_tr = y_tr <= y_min + 1e-6
            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = (y_min - ym) / ys

            # 1. Floor-Only
            yp_fl = np.full(len(y_te), y_min, dtype=float)
            rows.append({"dataset": ds_name, "method": "Floor-Only (Trivial)", "seed": seed,
                         "n_train_kept": int(len(tr_idx)), "fit_time_sec": 0.0,
                         **eval_metrics(y_te, yp_fl, act_te, y_min)})
            record_order(ds_name, "Floor-Only (Trivial)", seed, y_te, yp_fl, hd_te)

            # 2. Drop-Floor
            t0 = time.perf_counter()
            keep = ~cens_tr
            X_tr_k, hd_tr_k, y_tr_k = X_tr[keep], hd_tr[keep], y_tr[keep]
            ym_k, ys_k = float(np.mean(y_tr_k)), float(np.std(y_tr_k)) + 1e-8
            y_tr_kn = (y_tr_k - ym_k) / ys_k
            X_trk_csr, X_tek_csr, n1_k, _ = build_active_design(X_tr_k, X_te, order=2)
            yp_df_n, _, _ = fit_active_tobit_hier_cv(
                X_trk_csr, X_tek_csr, hd_tr_k, hd_te, y_tr_kn,
                np.zeros(len(y_tr_kn), dtype=bool), -1e9, n1_k, seed, k_folds=5, mu2_ridge=0.0
            )
            yp_df = yp_df_n * ys_k + ym_k
            dt_df = time.perf_counter() - t0
            rows.append({"dataset": ds_name, "method": "Drop-Floor", "seed": seed,
                         "n_train_kept": int(np.sum(keep)), "fit_time_sec": round(dt_df, 3),
                         **eval_metrics(y_te, yp_df, act_te, y_min)})
            record_order(ds_name, "Drop-Floor", seed, y_te, yp_df, hd_te)

            # 3. Naive-Uncensored
            X_tr_csr, X_te_csr, n1, _ = build_active_design(X_tr, X_te, order=2)
            t0 = time.perf_counter()
            yp_nu_n, _, _ = fit_active_tobit_hier_cv(
                X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n,
                np.zeros(len(y_tr_n), dtype=bool), -1e9, n1, seed, k_folds=5, mu2_ridge=0.0
            )
            yp_nu = yp_nu_n * ys + ym
            dt_nu = time.perf_counter() - t0
            rows.append({"dataset": ds_name, "method": "Naive-Uncensored", "seed": seed,
                         "n_train_kept": int(len(tr_idx)), "fit_time_sec": round(dt_nu, 3),
                         **eval_metrics(y_te, yp_nu, act_te, y_min)})
            record_order(ds_name, "Naive-Uncensored", seed, y_te, yp_nu, hd_te)

            # 4. HierEpi-Tobit (v7.5)
            t0 = time.perf_counter()
            yp_ht_n, _, _ = fit_active_tobit_hier_cv(
                X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n,
                cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0
            )
            yp_ht = yp_ht_n * ys + ym
            dt_ht = time.perf_counter() - t0
            rows.append({"dataset": ds_name, "method": "HierEpi-Tobit (v7.5)", "seed": seed,
                         "n_train_kept": int(len(tr_idx)), "fit_time_sec": round(dt_ht, 3),
                         **eval_metrics(y_te, yp_ht, act_te, y_min)})
            record_order(ds_name, "HierEpi-Tobit (v7.5)", seed, y_te, yp_ht, hd_te)

            print(f"  [{ds_name} seed={seed}] FloorOnly={rows[-4]['rmse_clp']:.4f} | "
                  f"DropFloor={rows[-3]['rmse_clp']:.4f} | NaiveUnc={rows[-2]['rmse_clp']:.4f} | "
                  f"HierEpi-Tobit={rows[-1]['rmse_clp']:.4f}", flush=True)

    return rows, by_order


def summarize(raw_rows):
    groups = {}
    for r in raw_rows:
        k = (r["dataset"], r["method"])
        groups.setdefault(k, []).append(r)
    summary = []
    for (ds, meth), items in groups.items():
        rec = {
            "dataset": ds,
            "method": meth,
            "n_seeds": len(items),
            "n_train_kept_mean": round(float(np.mean([x["n_train_kept"] for x in items])), 1),
            "fit_time_sec_mean": round(float(np.mean([x["fit_time_sec"] for x in items])), 3),
        }
        for col in ("rmse_clp", "rmse_unc", "spearman", "auroc", "ndcg100"):
            vals = [x[col] for x in items]
            rec[f"{col}_mean"] = round(float(np.nanmean(vals)), 6)
            rec[f"{col}_std"] = round(float(np.nanstd(vals)), 6)
        summary.append(rec)
    return summary


if __name__ == "__main__":
    t_all = time.time()
    print("=== P1-1: Drop-Floor & Naive-Uncensored Control Experiment ===", flush=True)
    BIN_GRID = [
        (0.05, 0.25, 0.05, 0.0, 0.05), (0.15, 0.75, 0.15, 0.0, 0.10),
        (0.5, 2.5, 0.5, 0.0, 0.10), (1.5, 7.5, 1.5, 0.5, 0.20), (4.0, 20.0, 3.0, 1.5, 0.20),
        (10.0, 50.0, 6.0, 3.0, 0.30), (25.0, 125.0, 12.0, 6.0, 0.50), (60.0, 300.0, 25.0, 12.0, 0.50),
    ]
    QARY_GRID = [(0.15, 0.75, 0.15, 0.0, 0.10), (0.4, 2.0, 0.4, 0.0, 0.10)] + list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]
    PHOQ_A_GRID = list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]

    all_rows = []

    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_ORIG6)
    X, hd, y, act, ym = orig6.load_phoq_log1p()
    all_rows += run_comb_dataset("PhoQ-A", "PhoQ-A", (100, 101, 102), QarySparseEpiCensSolver(4, 20), X, hd, y, act, ym, PHOQ_A_GRID, orig6_scale=True)

    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
    X, hd, y, act, ym = new7.load_cr9114_h3()
    all_rows += run_comb_dataset("CR9114-H3", "CR9114-H3", (100, 101, 102), QarySparseEpiCensSolver(16, 2), X, hd, y, act, ym, BIN_GRID, orig6_scale=False)

    X, hd, y, act, ym = new7.load_dhfr_folA_9nt()
    all_rows += run_comb_dataset("DHFR-folA-9nt", "DHFR-folA-9nt", (200, 201, 202), QarySparseEpiCensSolver(9, 4), X, hd, y, act, ym, QARY_GRID, orig6_scale=False)

    avgfp_rows, avgfp_order = run_avgfp_p1_1()
    all_rows += avgfp_rows

    summary = summarize(all_rows)
    out_json = UPGRADE_DIR / "p1_drop_floor_comparison.json"
    json.dump({"summary": summary, "per_seed": all_rows, "avgfp_by_order": avgfp_order}, open(out_json, "w"), indent=2)

    out_csv = UPGRADE_DIR / "p1_drop_floor_comparison.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    out_ord = UPGRADE_DIR / "p1_drop_floor_avgfp_by_order.csv"
    with open(out_ord, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(avgfp_order[0].keys()))
        w.writeheader()
        w.writerows(avgfp_order)

    print(f"=== P1-1 DONE in {time.time()-t_all:.1f}s ===", flush=True)
    for r in summary:
        print(f"  {r['dataset']:14s} | {r['method']:22s} | RMSE_clp={r['rmse_clp_mean']:.4f}±{r['rmse_clp_std']:.4f} | "
              f"Sp={r['spearman_mean']:.4f} | AU={r['auroc_mean']:.4f} | NDCG={r['ndcg100_mean']:.4f}", flush=True)
