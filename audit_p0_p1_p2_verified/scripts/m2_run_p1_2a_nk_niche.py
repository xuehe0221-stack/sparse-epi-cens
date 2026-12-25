"""P1-2A: avGFP sample-size n x mutation-order k niche boundary sweep.
n in {200, 500, 1000, 1500, 3000, 5562}, 3 seeds (200, 201, 202), same 37,853 k>=3 test set.
Methods: HierEpi-Tobit (v7.5), Zero-Centered (old), Drop-Floor, KRR-RBF-Hamming, BLOSUM62-KRR.
Outputs: p1_n_k_niche_slice.json & .csv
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
PREDS_DIR = Path(os.environ.get("EPISTASIS_PREDS_DIR", str(Path(__file__).resolve().parents[2] / "splits_and_predictions" / "predictions")))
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

from benchmark_v743_avgfp_active_set import load_avgfp_full, build_active_design, fit_active_tobit_cv
from benchmark_v743_unified_fair import compute_ndcg_at_k
from run_avgfp_v75_hier import fit_active_tobit_hier_cv
from run_avgfp_n5562_fair import fit_krr_hamming_5fold
from run_avgfp_blosum62_ref import load_avgfp_aa_indices, fit_blosum62_krr_5fold


def eval_overall_and_by_k(y_te, yp_raw, y_min, act_te, hd_te):
    yp_clp = np.maximum(yp_raw, y_min)
    y_te_clp = np.maximum(y_te, y_min)
    unc = y_te_clp > (y_min + 1e-6)
    overall = {
        "rmse_clp": float(np.sqrt(np.mean((yp_clp - y_te_clp) ** 2))),
        "rmse_unc": float(np.sqrt(np.mean((yp_clp[unc] - y_te_clp[unc]) ** 2))),
        "spearman": float(spearmanr(y_te_clp, yp_raw).statistic),
        "auroc": float(roc_auc_score(act_te, yp_raw)),
        "ndcg100": float(compute_ndcg_at_k(y_te_clp, yp_clp, k=100)),
    }
    by_k = {}
    for k_label, mask in [
        ("3", hd_te == 3),
        ("4", hd_te == 4),
        ("5", hd_te == 5),
        ("6", hd_te == 6),
        ("7", hd_te == 7),
        ("8+", hd_te >= 8),
    ]:
        spv = spearmanr(y_te_clp[mask], yp_raw[mask]).statistic
        by_k[k_label] = {
            "n": int(np.sum(mask)),
            "rmse_clp": float(np.sqrt(np.mean((yp_clp[mask] - y_te_clp[mask]) ** 2))),
            "signed_bias": float(np.mean(yp_clp[mask] - y_te_clp[mask])),
            "within_order_spearman": float(spv) if np.isfinite(spv) else 0.0,
            "ndcg100": float(compute_ndcg_at_k(y_te_clp[mask], yp_clp[mask], k=100)),
        }
    return overall, by_k


def load_cached_npz_preds(ds_name, model_name, seed):
    p = PREDS_DIR / f"{ds_name}_{model_name}_seed{seed}.npz"
    if p.exists() and p.stat().st_size > 10000:
        d = np.load(p)
        return d["y_pred_raw"].astype(np.float64)
    return None


def main():
    t0 = time.time()
    print("=== P1-2A: avGFP n x k Niche Boundary Sweep ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}")
    print(f"numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}", flush=True)

    X, hd, y, L = load_avgfp_full()
    X_aa, hd_aa, y_aa, L_aa = load_avgfp_aa_indices()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5

    wt = np.where(hd == 0)[0]
    mut12 = np.where((hd >= 1) & (hd <= 2))[0]
    te_idx = np.where(hd >= 3)[0]
    X_te, X_aa_te = X[te_idx], X_aa[te_idx]
    hd_te, y_te, act_te = hd[te_idx], y_clp[te_idx], act[te_idx]

    n_grid = [200, 500, 1000, 1500, 3000, 5562]
    seeds = [200, 201, 202]
    methods = ["HierEpi-Tobit (v7.5)", "Zero-Centered (old)", "Drop-Floor", "KRR-RBF-Hamming", "BLOSUM62-KRR"]

    per_seed_records = []

    for n_tr_target in n_grid:
        print(f"\n--- n_tr = {n_tr_target} ---", flush=True)
        for seed in seeds:
            # Use saved split for n=1500 and n=5562; deterministic sampling for other n
            if n_tr_target in (1500, 5562):
                with open(SPLITS_DIR / f"avGFP_n{n_tr_target}_seed{seed}.json") as f:
                    sp = json.load(f)
                tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
            else:
                rng = np.random.default_rng(seed)
                tr_idx = np.concatenate([wt, rng.choice(mut12, n_tr_target - len(wt), replace=False)])

            X_tr, X_aa_tr = X[tr_idx], X_aa[tr_idx]
            hd_tr, y_tr = hd[tr_idx], y_clp[tr_idx]
            cens_tr = y_tr <= (y_min + 1e-6)
            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = (y_min - ym) / ys
            folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)

            ds_cache = f"avGFP_n{n_tr_target}" if n_tr_target in (1500, 5562) else None
            X_tr_csr, X_te_csr, n1, _ = build_active_design(X_tr, X_te, order=2)

            # 1. HierEpi-Tobit (v7.5)
            yp = load_cached_npz_preds(ds_cache, "Active-GE-2nd-Hier-v75", seed) if ds_cache else None
            t1 = time.perf_counter()
            if yp is None:
                yp_n, _, _ = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0)
                yp = yp_n * ys + ym
            dt = time.perf_counter() - t1
            ov, bk = eval_overall_and_by_k(y_te, yp, y_min, act_te, hd_te)
            per_seed_records.append({"n_tr": n_tr_target, "method": "HierEpi-Tobit (v7.5)", "seed": seed, "fit_time_sec": dt, "overall": ov, "by_k": bk})

            # 2. Zero-Centered (old)
            yp = load_cached_npz_preds(ds_cache, "Active-GE-2nd-old", seed) if ds_cache else None
            t1 = time.perf_counter()
            if yp is None:
                yp_n, _ = fit_active_tobit_cv(X_tr_csr, X_te_csr, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5)
                yp = yp_n * ys + ym
            dt = time.perf_counter() - t1
            ov, bk = eval_overall_and_by_k(y_te, yp, y_min, act_te, hd_te)
            per_seed_records.append({"n_tr": n_tr_target, "method": "Zero-Centered (old)", "seed": seed, "fit_time_sec": dt, "overall": ov, "by_k": bk})

            # 3. Drop-Floor
            keep = ~cens_tr
            X_tr_k, y_tr_k, hd_tr_k = X_tr[keep], y_tr[keep], hd_tr[keep]
            ym_k, ys_k = float(np.mean(y_tr_k)), float(np.std(y_tr_k)) + 1e-8
            y_tr_kn = (y_tr_k - ym_k) / ys_k
            X_trk_csr, X_tek_csr, n1_k, _ = build_active_design(X_tr_k, X_te, order=2)
            t1 = time.perf_counter()
            yp_n, _, _ = fit_active_tobit_hier_cv(X_trk_csr, X_tek_csr, hd_tr_k, hd_te, y_tr_kn, np.zeros(int(np.sum(keep)), dtype=bool), -1e9, n1_k, seed, k_folds=5, mu2_ridge=0.0)
            yp = yp_n * ys_k + ym_k
            dt = time.perf_counter() - t1
            ov, bk = eval_overall_and_by_k(y_te, yp, y_min, act_te, hd_te)
            per_seed_records.append({"n_tr": n_tr_target, "method": "Drop-Floor", "seed": seed, "fit_time_sec": dt, "overall": ov, "by_k": bk})

            # 4. KRR-RBF-Hamming
            yp = load_cached_npz_preds(ds_cache, "KRR-RBF-Hamming-AutoTail", seed) if (ds_cache == "avGFP_n5562") else None
            t1 = time.perf_counter()
            if yp is None:
                _, krr_cal, _, _ = fit_krr_hamming_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed)
                yp = krr_cal * ys + ym
            dt = time.perf_counter() - t1
            ov, bk = eval_overall_and_by_k(y_te, yp, y_min, act_te, hd_te)
            per_seed_records.append({"n_tr": n_tr_target, "method": "KRR-RBF-Hamming", "seed": seed, "fit_time_sec": dt, "overall": ov, "by_k": bk})

            # 5. BLOSUM62-KRR
            yp = load_cached_npz_preds(ds_cache, "BLOSUM62-KRR-AutoTail", seed) if ds_cache else None
            t1 = time.perf_counter()
            if yp is None:
                _, b_cal, _, _ = fit_blosum62_krr_5fold(X_aa_tr, X_aa_te, y_tr_n, y_min_n, folds, seed)
                yp = b_cal * ys + ym
            dt = time.perf_counter() - t1
            ov, bk = eval_overall_and_by_k(y_te, yp, y_min, act_te, hd_te)
            per_seed_records.append({"n_tr": n_tr_target, "method": "BLOSUM62-KRR", "seed": seed, "fit_time_sec": dt, "overall": ov, "by_k": bk})

            sub_s = {r["method"]: r["overall"]["rmse_clp"] for r in per_seed_records[-5:]}
            print(
                f"  [n={n_tr_target:4d} seed={seed}] Hier={sub_s['HierEpi-Tobit (v7.5)']:.4f} | "
                f"Old={sub_s['Zero-Centered (old)']:.4f} | Drop={sub_s['Drop-Floor']:.4f} | "
                f"KRR={sub_s['KRR-RBF-Hamming']:.4f} | BLOSUM={sub_s['BLOSUM62-KRR']:.4f}",
                flush=True,
            )

    # Aggregate summary rows (overall + per-k)
    summary_rows = []
    print("\n=== P1-2A OVERALL SUMMARY (3-seed mean ± std) ===")
    print(f"{'n_tr':>5s} | {'Method':22s} | {'RMSE_clp':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s} | {'Bias(k=8+)':>13s}")
    print("-" * 105)
    for n_tr_target in n_grid:
        for mdl in methods:
            sub = [r for r in per_seed_records if r["n_tr"] == n_tr_target and r["method"] == mdl]
            row = {"n_tr": n_tr_target, "method": mdl, "k_group": "ALL"}
            for m in ("rmse_clp", "rmse_unc", "spearman", "auroc", "ndcg100"):
                vals = [r["overall"][m] for r in sub]
                row[f"{m}_mean"] = float(np.mean(vals))
                row[f"{m}_std"] = float(np.std(vals))
            row["signed_bias_mean"] = float(np.mean([r["by_k"]["8+"]["signed_bias"] for r in sub]))
            row["signed_bias_std"] = float(np.std([r["by_k"]["8+"]["signed_bias"] for r in sub]))
            summary_rows.append(row)
            print(
                f"{n_tr_target:5d} | {mdl:22s} | {row['rmse_clp_mean']:.4f}±{row['rmse_clp_std']:.4f} | "
                f"{row['spearman_mean']:.4f}±{row['spearman_std']:.4f} | {row['auroc_mean']:.4f}±{row['auroc_std']:.4f} | "
                f"{row['ndcg100_mean']:.4f}±{row['ndcg100_std']:.4f} | {row['signed_bias_mean']:+.4f}±{row['signed_bias_std']:.4f}"
            )
            # Also emit per-k rows for CSV
            for k_label in ("3", "4", "5", "6", "7", "8+"):
                krow = {"n_tr": n_tr_target, "method": mdl, "k_group": k_label}
                for m, dst in [("rmse_clp", "rmse_clp"), ("signed_bias", "signed_bias"), ("within_order_spearman", "spearman"), ("ndcg100", "ndcg100")]:
                    vals = [r["by_k"][k_label][m] for r in sub]
                    krow[f"{dst}_mean"] = float(np.mean(vals))
                    krow[f"{dst}_std"] = float(np.std(vals))
                krow["rmse_unc_mean"] = float("nan")
                krow["rmse_unc_std"] = float("nan")
                krow["auroc_mean"] = float("nan")
                krow["auroc_std"] = float("nan")
                summary_rows.append(krow)

    json_path = OUT_DIR / "p1_n_k_niche_slice.json"
    with open(json_path, "w") as f:
        json.dump({"summary": summary_rows, "per_seed": per_seed_records}, f, indent=2)

    csv_path = OUT_DIR / "p1_n_k_niche_slice.csv"
    fieldnames = [
        "n_tr", "method", "k_group",
        "rmse_clp_mean", "rmse_clp_std", "rmse_unc_mean", "rmse_unc_std",
        "spearman_mean", "spearman_std", "auroc_mean", "auroc_std",
        "ndcg100_mean", "ndcg100_std", "signed_bias_mean", "signed_bias_std",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nSaved {json_path} and {csv_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
