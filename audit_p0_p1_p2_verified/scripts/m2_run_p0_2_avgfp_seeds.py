"""P0-2 (resumable): Export avGFP seed 201 and 202 .npz predictions and generate p0_avgfp_3seed_by_order.csv."""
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
METRICS_DIR = Path(os.environ.get("EPISTASIS_METRICS_DIR", str(Path(__file__).resolve().parents[1] / "metrics")))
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
from run_avgfp_v75_hier import fit_active_tobit_hier_cv, _score_predictions
from run_avgfp_n5562_fair import fit_krr_hamming_5fold, fit_sparse_mlp_5fold
from run_avgfp_blosum62_ref import load_avgfp_aa_indices, fit_blosum62_krr_5fold


def score_npz(path):
    d = np.load(path)
    yt = d["y_true"].astype(np.float64)
    yp = d["y_pred"].astype(np.float64)
    ypr = d["y_pred_raw"].astype(np.float64)
    act = d["active_mask"].astype(bool)
    y_min = float(d["y_min"])
    unc = yt > y_min + 1e-6
    return {
        "rmse_clp": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "rmse_unc": float(np.sqrt(np.mean((yp[unc] - yt[unc]) ** 2))),
        "sp": float(spearmanr(yt, ypr).statistic),
        "auroc": float(roc_auc_score(act, ypr)),
        "ndcg": float(compute_ndcg_at_k(yt, yp, k=100)),
    }


def save_npz(path, y_te, yp_norm, ym, ys, y_min, act_te, hd_te):
    yp_raw = yp_norm * ys + ym
    yp_clp = np.maximum(yp_raw, y_min)
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        y_true=y_te.astype(np.float32),
        y_pred=yp_clp.astype(np.float32),
        y_pred_raw=yp_raw.astype(np.float32),
        active_mask=act_te.astype(bool),
        hd=hd_te.astype(np.int16),
        y_min=np.float32(y_min),
    )
    os.replace(tmp_path, path)
    return score_npz(path)


def is_valid_npz(path):
    if not path.exists() or path.stat().st_size < 10000:
        return False
    try:
        d = np.load(path)
        return "y_pred" in d and len(d["y_pred"]) == 37853
    except Exception:
        return False


def main():
    t0 = time.time()
    only_seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
    print(f"=== P0-2 (resumable, only_seed={only_seed}): Export avGFP seeds 201 & 202 ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}")
    print(f"numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}", flush=True)

    X, hd, y, L = load_avgfp_full()
    X_aa, hd_aa, y_aa, L_aa = load_avgfp_aa_indices()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5

    with open(METRICS_DIR / "avgfp_exported_preds_verified.json") as f:
        verified_rows = json.load(f)
    existing_keys = {(r["dataset"], r["model"], r["seed"]) for r in verified_rows}

    def add_verified(ds_name, model_name, seed, m):
        key = (ds_name, model_name, seed)
        row = {
            "dataset": ds_name,
            "model": model_name,
            "seed": seed,
            "rmse_clp": float(m["rmse_clp"]),
            "rmse_unc": float(m["rmse_unc"]),
            "sp": float(m["sp"]),
            "auroc": float(m["auroc"]),
            "ndcg": float(m["ndcg"]),
        }
        if key in existing_keys:
            for i, r in enumerate(verified_rows):
                if (r["dataset"], r["model"], r["seed"]) == key:
                    verified_rows[i] = row
        else:
            verified_rows.append(row)
            existing_keys.add(key)
        verified_rows.sort(key=lambda r: (r["dataset"], r["model"], r["seed"]))
        with open(METRICS_DIR / "avgfp_exported_preds_verified.json", "w") as f:
            json.dump(verified_rows, f, indent=2)

    seeds_to_run = (only_seed,) if only_seed is not None else (201, 202)

    # --- 1. avGFP_n1500 ---
    for seed in seeds_to_run:
        with open(SPLITS_DIR / f"avGFP_n1500_seed{seed}.json") as f:
            sp = json.load(f)
        tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
        te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
        X_tr, X_te = X[tr_idx], X[te_idx]
        X_aa_tr, X_aa_te = X_aa[tr_idx], X_aa[te_idx]
        hd_tr, hd_te = hd[tr_idx], hd[te_idx]
        y_tr, y_te = y_clp[tr_idx], y_clp[te_idx]
        act_te = act[te_idx]
        cens_tr = y_tr <= y_min + 1e-6
        ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
        y_tr_n = (y_tr - ym) / ys
        y_min_n = (y_min - ym) / ys
        folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)

        p1 = PREDS_DIR / f"avGFP_n1500_Active-GE-2nd-old_seed{seed}.npz"
        p2 = PREDS_DIR / f"avGFP_n1500_Active-GE-2nd-Hier-v75_seed{seed}.npz"
        p3 = PREDS_DIR / f"avGFP_n1500_BLOSUM62-KRR-AutoTail_seed{seed}.npz"

        if not (is_valid_npz(p1) and is_valid_npz(p2)):
            X_tr_csr, X_te_csr, n1, n2 = build_active_design(X_tr, X_te, order=2)
        print(f"\n[avGFP_n1500 seed={seed}]", flush=True)

        if is_valid_npz(p1):
            m = score_npz(p1)
            add_verified("avGFP_n1500", "Active-GE-2nd-old", seed, m)
            print(f"  Active-GE-2nd-old (cached): RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}", flush=True)
        else:
            t1 = time.time()
            yp_old, _ = fit_active_tobit_cv(X_tr_csr, X_te_csr, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5)
            m = save_npz(p1, y_te, yp_old, ym, ys, y_min, act_te, hd_te)
            add_verified("avGFP_n1500", "Active-GE-2nd-old", seed, m)
            print(f"  Active-GE-2nd-old:       RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f} ({time.time()-t1:.1f}s)", flush=True)

        if is_valid_npz(p2):
            m = score_npz(p2)
            add_verified("avGFP_n1500", "Active-GE-2nd-Hier-v75", seed, m)
            print(f"  Active-GE-2nd-Hier-v75 (cached): RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}", flush=True)
        else:
            t1 = time.time()
            yp_v75, tl75, mu75 = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0)
            m = save_npz(p2, y_te, yp_v75, ym, ys, y_min, act_te, hd_te)
            add_verified("avGFP_n1500", "Active-GE-2nd-Hier-v75", seed, m)
            print(f"  Active-GE-2nd-Hier-v75:  RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}, mu={mu75}, tl={tl75} ({time.time()-t1:.1f}s)", flush=True)

        if is_valid_npz(p3):
            m = score_npz(p3)
            add_verified("avGFP_n1500", "BLOSUM62-KRR-AutoTail", seed, m)
            print(f"  BLOSUM62-KRR-AutoTail (cached): RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}", flush=True)
        else:
            t1 = time.time()
            _, b_cal, b_ga, b_tl = fit_blosum62_krr_5fold(X_aa_tr, X_aa_te, y_tr_n, y_min_n, folds, seed)
            m = save_npz(p3, y_te, b_cal, ym, ys, y_min, act_te, hd_te)
            add_verified("avGFP_n1500", "BLOSUM62-KRR-AutoTail", seed, m)
            print(f"  BLOSUM62-KRR-AutoTail:   RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}, cfg={b_ga},{b_tl} ({time.time()-t1:.1f}s)", flush=True)

    # --- 2. avGFP_n5562 ---
    for seed in seeds_to_run:
        with open(SPLITS_DIR / f"avGFP_n5562_seed{seed}.json") as f:
            sp = json.load(f)
        tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
        te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
        X_tr, X_te = X[tr_idx], X[te_idx]
        X_aa_tr, X_aa_te = X_aa[tr_idx], X_aa[te_idx]
        hd_tr, hd_te = hd[tr_idx], hd[te_idx]
        y_tr, y_te = y_clp[tr_idx], y_clp[te_idx]
        act_te = act[te_idx]
        cens_tr = y_tr <= y_min + 1e-6
        ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
        y_tr_n = (y_tr - ym) / ys
        y_min_n = (y_min - ym) / ys
        folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)

        p1 = PREDS_DIR / f"avGFP_n5562_Active-GE-2nd-old_seed{seed}.npz"
        p2 = PREDS_DIR / f"avGFP_n5562_Active-GE-2nd-Hier-v75_seed{seed}.npz"
        p3 = PREDS_DIR / f"avGFP_n5562_KRR-RBF-Hamming-AutoTail_seed{seed}.npz"
        p4 = PREDS_DIR / f"avGFP_n5562_BLOSUM62-KRR-AutoTail_seed{seed}.npz"
        p5 = PREDS_DIR / f"avGFP_n5562_MLP-2Layer-Tobit-AutoTail_seed{seed}.npz"

        if not (is_valid_npz(p1) and is_valid_npz(p2) and is_valid_npz(p5)):
            X_tr_csr, X_te_csr, n1, n2 = build_active_design(X_tr, X_te, order=2)
            X1_tr, X1_te = X_tr_csr[:, :n1].tocsr(), X_te_csr[:, :n1].tocsr()
        print(f"\n[avGFP_n5562 seed={seed}]", flush=True)

        if is_valid_npz(p1):
            m = score_npz(p1)
            add_verified("avGFP_n5562", "Active-GE-2nd-old", seed, m)
            print(f"  Active-GE-2nd-old (cached): RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}", flush=True)
        else:
            t1 = time.time()
            yp_old, _ = fit_active_tobit_cv(X_tr_csr, X_te_csr, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5)
            m = save_npz(p1, y_te, yp_old, ym, ys, y_min, act_te, hd_te)
            add_verified("avGFP_n5562", "Active-GE-2nd-old", seed, m)
            print(f"  Active-GE-2nd-old:       RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f} ({time.time()-t1:.1f}s)", flush=True)

        if is_valid_npz(p2):
            m = score_npz(p2)
            add_verified("avGFP_n5562", "Active-GE-2nd-Hier-v75", seed, m)
            print(f"  Active-GE-2nd-Hier-v75 (cached): RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}", flush=True)
        else:
            t1 = time.time()
            yp_v75, tl75, mu75 = fit_active_tobit_hier_cv(X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0)
            m = save_npz(p2, y_te, yp_v75, ym, ys, y_min, act_te, hd_te)
            add_verified("avGFP_n5562", "Active-GE-2nd-Hier-v75", seed, m)
            print(f"  Active-GE-2nd-Hier-v75:  RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}, mu={mu75}, tl={tl75} ({time.time()-t1:.1f}s)", flush=True)

        if is_valid_npz(p3):
            m = score_npz(p3)
            add_verified("avGFP_n5562", "KRR-RBF-Hamming-AutoTail", seed, m)
            print(f"  KRR-RBF-Hamming-AutoTail (cached): RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}", flush=True)
        else:
            t1 = time.time()
            _, krr_cal, krr_ga, krr_tl = fit_krr_hamming_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed)
            m = save_npz(p3, y_te, krr_cal, ym, ys, y_min, act_te, hd_te)
            add_verified("avGFP_n5562", "KRR-RBF-Hamming-AutoTail", seed, m)
            print(f"  KRR-RBF-Hamming-AutoTail: RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}, cfg={krr_ga},{krr_tl} ({time.time()-t1:.1f}s)", flush=True)

        if is_valid_npz(p4):
            m = score_npz(p4)
            add_verified("avGFP_n5562", "BLOSUM62-KRR-AutoTail", seed, m)
            print(f"  BLOSUM62-KRR-AutoTail (cached): RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}", flush=True)
        else:
            t1 = time.time()
            _, b_cal, b_ga, b_tl = fit_blosum62_krr_5fold(X_aa_tr, X_aa_te, y_tr_n, y_min_n, folds, seed)
            m = save_npz(p4, y_te, b_cal, ym, ys, y_min, act_te, hd_te)
            add_verified("avGFP_n5562", "BLOSUM62-KRR-AutoTail", seed, m)
            print(f"  BLOSUM62-KRR-AutoTail:   RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}, cfg={b_ga},{b_tl} ({time.time()-t1:.1f}s)", flush=True)

        if is_valid_npz(p5):
            m = score_npz(p5)
            add_verified("avGFP_n5562", "MLP-2Layer-Tobit-AutoTail", seed, m)
            print(f"  MLP-2Layer-Tobit-AutoTail (cached): RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}", flush=True)
        else:
            t1 = time.time()
            _, mt_cal, mt_cfg, mt_tl = fit_sparse_mlp_5fold(X1_tr, X1_te, y_tr_n, cens_tr, y_min_n, folds, use_tobit=True, seed=seed)
            m = save_npz(p5, y_te, mt_cal, ym, ys, y_min, act_te, hd_te)
            add_verified("avGFP_n5562", "MLP-2Layer-Tobit-AutoTail", seed, m)
            print(f"  MLP-2Layer-Tobit-AutoTail: RMSE_clp={m['rmse_clp']:.4f}, Sp={m['sp']:.4f}, cfg={mt_cfg},{mt_tl} ({time.time()-t1:.1f}s)", flush=True)

    # --- 3. If all 3 seeds exist, compute 3-seed stratified metrics by order k in {3..10} ---
    regimes = [
        ("avGFP_n5562", ["Active-GE-2nd-Hier-v75", "Active-GE-2nd-old", "KRR-RBF-Hamming-AutoTail", "BLOSUM62-KRR-AutoTail", "MLP-2Layer-Tobit-AutoTail"]),
        ("avGFP_n1500", ["Active-GE-2nd-Hier-v75", "Active-GE-2nd-old", "BLOSUM62-KRR-AutoTail"]),
    ]
    all_present = all(
        is_valid_npz(PREDS_DIR / f"{ds}_{mdl}_seed{s}.npz")
        for ds, mdls in regimes for mdl in mdls for s in (200, 201, 202)
    )
    if all_present:
        rows_out = []
        for ds_name, models in regimes:
            for model in models:
                per_k = {k: {"bias": [], "rmse_clp": [], "sp": [], "n": 0} for k in range(3, 11)}
                for seed in (200, 201, 202):
                    d = np.load(PREDS_DIR / f"{ds_name}_{model}_seed{seed}.npz")
                    yt = d["y_true"].astype(np.float64)
                    yp = d["y_pred"].astype(np.float64)
                    ypr = d["y_pred_raw"].astype(np.float64)
                    hk = d["hd"]
                    for k in range(3, 11):
                        mask = (hk == k)
                        per_k[k]["n"] = int(np.sum(mask))
                        per_k[k]["bias"].append(float(np.mean(yp[mask] - yt[mask])))
                        per_k[k]["rmse_clp"].append(float(np.sqrt(np.mean((yp[mask] - yt[mask]) ** 2))))
                        per_k[k]["sp"].append(float(spearmanr(yt[mask], ypr[mask]).statistic))
                for k in range(3, 11):
                    b, r, s = per_k[k]["bias"], per_k[k]["rmse_clp"], per_k[k]["sp"]
                    rows_out.append({
                        "dataset": ds_name,
                        "model": model,
                        "k": k,
                        "n_variants": per_k[k]["n"],
                        "signed_bias_mean": float(np.mean(b)),
                        "signed_bias_std": float(np.std(b)),
                        "rmse_clp_mean": float(np.mean(r)),
                        "rmse_clp_std": float(np.std(r)),
                        "within_order_spearman_mean": float(np.mean(s)),
                        "within_order_spearman_std": float(np.std(s)),
                        "signed_bias_s200": b[0],
                        "signed_bias_s201": b[1],
                        "signed_bias_s202": b[2],
                        "spearman_s200": s[0],
                        "spearman_s201": s[1],
                        "spearman_s202": s[2],
                    })
        csv_path = OUT_DIR / "p0_avgfp_3seed_by_order.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"\nSaved 3-seed by-order summary to {csv_path} ({len(rows_out)} rows)")

    print(f"=== P0-2 RUN DONE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
