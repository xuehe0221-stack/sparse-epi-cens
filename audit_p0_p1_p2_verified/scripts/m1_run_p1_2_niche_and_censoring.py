"""P1-2A (avGFP n x k niche slice) & P1-2B (Artificial Censoring Severity Sweep 0%/20%/50%/80%)."""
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

from benchmark_v743_avgfp_active_set import load_avgfp_full, build_active_design, fit_active_tobit_cv
from run_avgfp_v75_hier import fit_active_tobit_hier_cv
from run_avgfp_n5562_fair import fit_krr_hamming_5fold
from run_avgfp_blosum62_ref import load_avgfp_aa_indices, fit_blosum62_krr_5fold
from v70_qary_solver import QarySparseEpiCensSolver
from v72_solver import CANONICAL_6PT_GRID
from v75_hier_solver import fit_v75_hier_auto_cv, predict_v75
from expanded_models import fit_predict_krr_hamming_cv, predict_krr_hamming
import benchmark_v743_unified_fair as orig6
orig6.DATA_DIR = DATA_ORIG6


def eval_all_and_by_k(y_te, yp_raw, act_te, hd_te, y_min):
    yp_c = np.maximum(yp_raw, y_min)
    rmse_clp = float(np.sqrt(np.mean((yp_c - y_te) ** 2)))
    unc = y_te > y_min + 1e-6
    rmse_unc = float(np.sqrt(np.mean((yp_c[unc] - y_te[unc]) ** 2))) if np.any(unc) else float("nan")
    sp_val = float(spearmanr(y_te, yp_raw).statistic) if np.std(yp_raw) > 1e-12 else 0.0
    au_val = float(roc_auc_score(act_te.astype(int), yp_raw)) if (len(np.unique(act_te)) > 1 and np.std(yp_raw) > 1e-12) else 0.5
    nd_val = float(orig6.compute_ndcg_at_k(y_te, yp_raw, k=100))
    overall = {
        "rmse_clp": round(rmse_clp, 6),
        "rmse_unc": round(rmse_unc, 6),
        "spearman": round(sp_val, 6),
        "auroc": round(au_val, 6),
        "ndcg100": round(nd_val, 6),
    }
    by_k = []
    if hd_te is not None:
        for k in (3, 4, 5, 6, 7, 8):
            mask = (hd_te == k) if k < 8 else (hd_te >= 8)
            if np.sum(mask) < 5:
                continue
            sp_k = float(spearmanr(yp_raw[mask], y_te[mask]).statistic) if np.std(yp_raw[mask]) > 1e-12 else 0.0
            nd_k = float(orig6.compute_ndcg_at_k(y_te[mask], yp_raw[mask], k=min(100, int(np.sum(mask)))))
            by_k.append({
                "k_label": str(k) if k < 8 else "8+",
                "n_variants": int(np.sum(mask)),
                "rmse_clp": round(float(np.sqrt(np.mean((yp_c[mask] - y_te[mask]) ** 2))), 6),
                "signed_bias": round(float(np.mean(yp_c[mask] - y_te[mask])), 6),
                "within_order_spearman": round(sp_k, 6),
                "ndcg100": round(nd_k, 6),
            })
    return overall, by_k


def run_p1_2a_n_k_slice():
    print("=== P1-2A: avGFP n x k Niche Slice (n in {200, 500, 1000, 1500, 3000, 5562}, 3 seeds) ===", flush=True)
    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
    X, hd, y, L = load_avgfp_full()
    X_aa, _, _, _ = load_avgfp_aa_indices()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5
    te_idx = np.where(hd >= 3)[0]
    X_te = X[te_idx]
    X_aa_te = X_aa[te_idx]
    hd_te = hd[te_idx]
    y_te = y_clp[te_idx]
    act_te = act[te_idx]
    wt = np.where(hd == 0)[0]
    mut12 = np.where((hd >= 1) & (hd <= 2))[0]

    overall_rows = []
    by_k_rows = []

    def try_load_npz(ds_tag, model_tag, seed):
        p = OUT_ROOT / "predictions" / f"{ds_tag}_{model_tag}_seed{seed}.npz"
        if p.exists():
            d = np.load(p)
            return d["y_pred_raw"].astype(float)
        return None

    for n_tr in (200, 500, 1000, 1500, 3000, 5562):
        t_n = time.time()
        for seed in (200, 201, 202):
            rng = np.random.default_rng(seed)
            tr_idx = np.concatenate([wt, rng.choice(mut12, n_tr - 1, replace=False)])
            X_tr = X[tr_idx]
            X_aa_tr = X_aa[tr_idx]
            hd_tr = hd[tr_idx]
            y_tr = y_clp[tr_idx]
            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = (y_min - ym) / ys
            cens_tr = y_tr <= y_min + 1e-6
            folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)

            ds_tag = f"avGFP_n{n_tr}"
            X_tr_csr, X_te_csr, n1, _ = build_active_design(X_tr, X_te, order=2)

            preds = {}

            # 1. HierEpi-Tobit (v7.5)
            cached = try_load_npz(ds_tag, "Active-GE-2nd-Hier-v75", seed) if n_tr in (1500, 5562) else None
            if cached is not None:
                preds["HierEpi-Tobit (v7.5)"] = cached
            else:
                yp_n, _, _ = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0)
                preds["HierEpi-Tobit (v7.5)"] = yp_n * ys + ym

            # 2. Zero-Centered (old)
            cached = try_load_npz(ds_tag, "Active-GE-2nd-old", seed) if n_tr in (1500, 5562) else None
            if cached is not None:
                preds["Zero-Centered (old)"] = cached
            else:
                yp_n, _ = fit_active_tobit_cv(X_tr_csr, X_te_csr, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5)
                preds["Zero-Centered (old)"] = yp_n * ys + ym

            # 3. Drop-Floor (HierEpi uncensored on non-floor subset)
            keep = ~cens_tr
            ym_k, ys_k = float(np.mean(y_tr[keep])), float(np.std(y_tr[keep])) + 1e-8
            X_trk_csr, X_tek_csr, n1_k, _ = build_active_design(X_tr[keep], X_te, order=2)
            yp_df_n, _, _ = fit_active_tobit_hier_cv(
                X_trk_csr, X_tek_csr, hd_tr[keep], hd_te, (y_tr[keep] - ym_k) / ys_k,
                np.zeros(int(np.sum(keep)), dtype=bool), -1e9, n1_k, seed, k_folds=5, mu2_ridge=0.0
            )
            preds["Drop-Floor"] = yp_df_n * ys_k + ym_k

            # 4. KRR-RBF-Hamming
            cached = try_load_npz(ds_tag, "KRR-RBF-Hamming-AutoTail", seed) if n_tr == 5562 else None
            if cached is not None:
                preds["KRR-RBF-Hamming"] = cached
            else:
                _, yp_krr_n, _, _ = fit_krr_hamming_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed)
                preds["KRR-RBF-Hamming"] = yp_krr_n * ys + ym

            # 5. BLOSUM62-KRR
            cached = try_load_npz(ds_tag, "BLOSUM62-KRR-AutoTail", seed) if n_tr in (1500, 5562) else None
            if cached is not None:
                preds["BLOSUM62-KRR"] = cached
            else:
                _, yp_b62_n, _, _ = fit_blosum62_krr_5fold(X_aa_tr, X_aa_te, y_tr_n, y_min_n, folds, seed)
                preds["BLOSUM62-KRR"] = yp_b62_n * ys + ym

            for m_name, yp_raw in preds.items():
                ov, bk = eval_all_and_by_k(y_te, yp_raw, act_te, hd_te, y_min)
                overall_rows.append({"n_train": n_tr, "method": m_name, "seed": seed, **ov})
                for b in bk:
                    by_k_rows.append({"n_train": n_tr, "method": m_name, "seed": seed, **b})

        # Print n_tr summary
        print(f"  [n_tr={n_tr:4d}] done in {time.time()-t_n:.1f}s:", flush=True)
        for m_name in ("HierEpi-Tobit (v7.5)", "Zero-Centered (old)", "Drop-Floor", "KRR-RBF-Hamming", "BLOSUM62-KRR"):
            sub = [r for r in overall_rows if r["n_train"] == n_tr and r["method"] == m_name]
            print(f"    {m_name:22s}: RMSE_clp={np.mean([x['rmse_clp'] for x in sub]):.4f}±{np.std([x['rmse_clp'] for x in sub]):.4f} | "
                  f"Sp={np.mean([x['spearman'] for x in sub]):.4f} | NDCG={np.mean([x['ndcg100'] for x in sub]):.4f}", flush=True)

    # Aggregate 3-seed means for CSV
    agg_ov = []
    for n_tr in (200, 500, 1000, 1500, 3000, 5562):
        for m_name in ("HierEpi-Tobit (v7.5)", "Zero-Centered (old)", "Drop-Floor", "KRR-RBF-Hamming", "BLOSUM62-KRR"):
            sub = [r for r in overall_rows if r["n_train"] == n_tr and r["method"] == m_name]
            rec = {"n_train": n_tr, "method": m_name}
            for col in ("rmse_clp", "rmse_unc", "spearman", "auroc", "ndcg100"):
                rec[f"{col}_mean"] = round(float(np.mean([x[col] for x in sub])), 6)
                rec[f"{col}_std"] = round(float(np.std([x[col] for x in sub])), 6)
            agg_ov.append(rec)

    agg_k = []
    for n_tr in (200, 500, 1000, 1500, 3000, 5562):
        for m_name in ("HierEpi-Tobit (v7.5)", "Zero-Centered (old)", "Drop-Floor", "KRR-RBF-Hamming", "BLOSUM62-KRR"):
            for kl in ("3", "4", "5", "6", "7", "8+"):
                sub = [r for r in by_k_rows if r["n_train"] == n_tr and r["method"] == m_name and r["k_label"] == kl]
                if not sub:
                    continue
                rec = {"n_train": n_tr, "method": m_name, "k_label": kl, "n_variants": sub[0]["n_variants"]}
                for col in ("rmse_clp", "signed_bias", "within_order_spearman", "ndcg100"):
                    rec[f"{col}_mean"] = round(float(np.mean([x[col] for x in sub])), 6)
                    rec[f"{col}_std"] = round(float(np.std([x[col] for x in sub])), 6)
                agg_k.append(rec)

    json.dump({"overall_summary": agg_ov, "by_k_summary": agg_k, "overall_per_seed": overall_rows, "by_k_per_seed": by_k_rows},
              open(UPGRADE_DIR / "p1_n_k_niche_slice.json", "w"), indent=2)
    with open(UPGRADE_DIR / "p1_n_k_niche_slice.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_ov[0].keys()))
        w.writeheader(); w.writerows(agg_ov)
    with open(UPGRADE_DIR / "p1_n_k_niche_slice_by_k.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_k[0].keys()))
        w.writeheader(); w.writerows(agg_k)
    print("  [SAVED] p1_n_k_niche_slice.json / .csv / _by_k.csv", flush=True)


def run_p1_2b_censoring_sweep():
    print("=== P1-2B: Artificial Censoring Severity Sweep (0% / 20% / 50% / 80%) on avGFP (n=1500) & MPSA ===", flush=True)
    rows = []

    # 1. avGFP (n=1500, order extrapolation k<=2 -> k>=3)
    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
    X, hd, y_raw_all, _ = load_avgfp_full()
    wt = np.where(hd == 0)[0]
    mut12 = np.where((hd >= 1) & (hd <= 2))[0]
    te_idx = np.where(hd >= 3)[0]
    X_te, hd_te = X[te_idx], hd[te_idx]
    act_te = y_raw_all[te_idx] > 2.5

    for target_pct in (0, 20, 50, 80):
        if target_pct == 0:
            # No artificial floor (keep raw fluorescence, disable floor clipping)
            y_min_art = float(np.min(y_raw_all)) - 1.0
        else:
            # Set floor threshold so target_pct% of the training-order pool (k<=2) or full dataset is censored
            # Use full-dataset quantile so test floor matches target_pct closely
            y_min_art = float(np.quantile(y_raw_all, target_pct / 100.0))
        y_art = np.maximum(y_raw_all, y_min_art)
        y_te = y_art[te_idx]
        tr_floor_fracs, te_floor_fracs = [], []

        for seed in (200, 201, 202):
            rng = np.random.default_rng(seed)
            tr_idx = np.concatenate([wt, rng.choice(mut12, 1499, replace=False)])
            X_tr, hd_tr, y_tr = X[tr_idx], hd[tr_idx], y_art[tr_idx]
            cens_tr = y_tr <= y_min_art + 1e-6
            tr_floor_fracs.append(float(np.mean(cens_tr)))
            te_floor_fracs.append(float(np.mean(y_te <= y_min_art + 1e-6)))

            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = (y_min_art - ym) / ys
            folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)
            X_tr_csr, X_te_csr, n1, _ = build_active_design(X_tr, X_te, order=2)

            # HierEpi-Tobit
            yp_ht_n, _, _ = fit_active_tobit_hier_cv(
                X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n,
                cens_tr if target_pct > 0 else np.zeros(len(y_tr_n), dtype=bool),
                y_min_n if target_pct > 0 else -1e9, n1, seed, k_folds=5, mu2_ridge=0.0
            )
            yp_ht = yp_ht_n * ys + ym

            # Naive-Uncensored
            yp_nu_n, _, _ = fit_active_tobit_hier_cv(
                X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n,
                np.zeros(len(y_tr_n), dtype=bool), -1e9, n1, seed, k_folds=5, mu2_ridge=0.0
            )
            yp_nu = yp_nu_n * ys + ym

            # Drop-Floor
            keep = ~cens_tr if target_pct > 0 else np.ones(len(y_tr), dtype=bool)
            if np.sum(keep) >= 30:
                ym_k, ys_k = float(np.mean(y_tr[keep])), float(np.std(y_tr[keep])) + 1e-8
                X_trk_csr, X_tek_csr, n1_k, _ = build_active_design(X_tr[keep], X_te, order=2)
                yp_df_n, _, _ = fit_active_tobit_hier_cv(
                    X_trk_csr, X_tek_csr, hd_tr[keep], hd_te, (y_tr[keep] - ym_k) / ys_k,
                    np.zeros(int(np.sum(keep)), dtype=bool), -1e9, n1_k, seed, k_folds=5, mu2_ridge=0.0
                )
                yp_df = yp_df_n * ys_k + ym_k
            else:
                yp_df = np.full(len(y_te), float(np.mean(y_tr[keep])) if np.any(keep) else y_min_art)

            # KRR-RBF-Hamming
            _, yp_krr_n, _, _ = fit_krr_hamming_5fold(X_tr, X_te, y_tr_n, y_min_n if target_pct > 0 else -1e9, folds, seed)
            yp_krr = yp_krr_n * ys + ym

            for m_name, yp_raw in [
                ("HierEpi-Tobit (v7.5)", yp_ht),
                ("Naive-Uncensored", yp_nu),
                ("Drop-Floor", yp_df),
                ("KRR-RBF-Hamming", yp_krr),
            ]:
                ov, _ = eval_all_and_by_k(y_te, yp_raw, act_te, None, y_min_art)
                rows.append({
                    "dataset": "avGFP_n1500",
                    "target_floor_pct": target_pct,
                    "y_min_art": round(y_min_art, 4),
                    "actual_tr_floor": round(float(np.mean(cens_tr)), 4),
                    "actual_te_floor": round(float(np.mean(y_te <= y_min_art + 1e-6)), 4),
                    "method": m_name,
                    "seed": seed,
                    **ov,
                })
        print(f"  [avGFP_n1500 floor={target_pct:2d}% (tr={np.mean(tr_floor_fracs)*100:.1f}%, te={np.mean(te_floor_fracs)*100:.1f}%)]", flush=True)
        for m_name in ("HierEpi-Tobit (v7.5)", "Naive-Uncensored", "Drop-Floor", "KRR-RBF-Hamming"):
            sub = [r for r in rows if r["dataset"] == "avGFP_n1500" and r["target_floor_pct"] == target_pct and r["method"] == m_name]
            print(f"    {m_name:22s}: RMSE_clp={np.mean([x['rmse_clp'] for x in sub]):.4f} | Sp={np.mean([x['spearman'] for x in sub]):.4f}", flush=True)

    # 2. GB1-B (L=4, q=20, order extrapolation k<=2 -> k>=3) at native (~22%), 50%, 80%
    old_cwd = os.getcwd()
    os.chdir(str(DATA_ORIG6.parent))
    from benchmark_v70_real_gb1_and_qary import load_real_gb1
    X_g, hd_g, y_g_raw, act_g, _ = load_real_gb1()
    os.chdir(old_cwd)
    solver_g = QarySparseEpiCensSolver(4, 20)
    X_g_csr = solver_g._build_obs_csr(X_g)
    QARY_GRID = list(CANONICAL_6PT_GRID)

    for target_pct in (20, 50, 80):
        y_min_art = -3.0 if target_pct == 20 else float(np.quantile(y_g_raw, target_pct / 100.0))
        y_art = np.maximum(y_g_raw, y_min_art)
        for seed in (200, 201, 202):
            sp = json.load(open(OUT_ROOT / "splits" / f"GB1-B_seed{seed}.json"))
            tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
            te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
            X_tr, X_te = X_g[tr_idx], X_g[te_idx]
            X_te_csr = X_g_csr[te_idx]
            y_tr, y_te = y_art[tr_idx], y_art[te_idx]
            act_te = act_g[te_idx]
            cens_tr = y_tr <= y_min_art + 1e-6
            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = (y_min_art - ym) / ys

            m_ht = fit_v75_hier_auto_cv(solver_g, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=QARY_GRID, tau_softsat=0.5)
            yp_ht = predict_v75(m_ht, solver_g, X_te, X_csr_new=X_te_csr) * ys + ym

            m_nu = fit_v75_hier_auto_cv(solver_g, X_tr, y_tr_n, np.zeros(len(y_tr_n), dtype=bool), -1e9, seed + 600, k_folds=5, n_outer=2, grid=QARY_GRID, tau_softsat=0.5)
            yp_nu = predict_v75(m_nu, solver_g, X_te, X_csr_new=X_te_csr) * ys + ym

            keep = ~cens_tr
            ym_k, ys_k = float(np.mean(y_tr[keep])), max(float(np.std(y_tr[keep])), 1e-6)
            m_df = fit_v75_hier_auto_cv(solver_g, X_tr[keep], (y_tr[keep] - ym_k) / ys_k,
                                        np.zeros(int(np.sum(keep)), dtype=bool), -1e9, seed + 600, k_folds=5, n_outer=2, grid=QARY_GRID, tau_softsat=0.5)
            yp_df = predict_v75(m_df, solver_g, X_te, X_csr_new=X_te_csr) * ys_k + ym_k

            krr_m = fit_predict_krr_hamming_cv(X_tr, y_tr_n, y_min_n, seed + 800, k_folds=5)
            yp_krr = predict_krr_hamming(krr_m, X_te) * ys + ym

            for m_name, yp_raw in [
                ("HierEpi-Tobit (v7.5)", yp_ht),
                ("Naive-Uncensored", yp_nu),
                ("Drop-Floor", yp_df),
                ("KRR-RBF-Hamming", yp_krr),
            ]:
                ov, _ = eval_all_and_by_k(y_te, yp_raw, act_te, None, y_min_art)
                rows.append({
                    "dataset": "GB1-B",
                    "target_floor_pct": target_pct,
                    "y_min_art": round(y_min_art, 4),
                    "actual_tr_floor": round(float(np.mean(cens_tr)), 4),
                    "actual_te_floor": round(float(np.mean(y_te <= y_min_art + 1e-6)), 4),
                    "method": m_name,
                    "seed": seed,
                    **ov,
                })
        print(f"  [GB1-B floor={target_pct:2d}%]", flush=True)
        for m_name in ("HierEpi-Tobit (v7.5)", "Naive-Uncensored", "Drop-Floor", "KRR-RBF-Hamming"):
            sub = [r for r in rows if r["dataset"] == "GB1-B" and r["target_floor_pct"] == target_pct and r["method"] == m_name]
            print(f"    {m_name:22s}: RMSE_clp={np.mean([x['rmse_clp'] for x in sub]):.4f} | Sp={np.mean([x['spearman'] for x in sub]):.4f}", flush=True)

    # Summarize
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["target_floor_pct"], r["method"]), []).append(r)
    summary = []
    for (ds, tp, m_name), items in groups.items():
        rec = {
            "dataset": ds, "target_floor_pct": tp, "method": m_name,
            "actual_tr_floor_mean": round(float(np.mean([x["actual_tr_floor"] for x in items])), 4),
            "actual_te_floor_mean": round(float(np.mean([x["actual_te_floor"] for x in items])), 4),
        }
        for col in ("rmse_clp", "rmse_unc", "spearman", "auroc", "ndcg100"):
            rec[f"{col}_mean"] = round(float(np.mean([x[col] for x in items])), 6)
            rec[f"{col}_std"] = round(float(np.std([x[col] for x in items])), 6)
        summary.append(rec)

    json.dump({"summary": summary, "per_seed": rows}, open(UPGRADE_DIR / "p1_censoring_sweep.json", "w"), indent=2)
    with open(UPGRADE_DIR / "p1_censoring_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    print("  [SAVED] p1_censoring_sweep.json / .csv", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    run_p1_2a_n_k_slice()
    run_p1_2b_censoring_sweep()
    print(f"=== P1-2 DONE in {time.time()-t0:.1f}s ===", flush=True)
