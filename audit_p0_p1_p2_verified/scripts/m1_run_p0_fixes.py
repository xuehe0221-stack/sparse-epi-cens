"""P0-1 & P0-2: Fix PhoQ-A MLP-2Layer-Tobit seed100 .npz + Export avGFP seeds 201 & 202 + 3-seed by-order stats."""
import csv
import hashlib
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

UPGRADE_DIR.mkdir(parents=True, exist_ok=True)
(UPGRADE_DIR / "p0_artifacts").mkdir(parents=True, exist_ok=True)
(UPGRADE_DIR / "logs").mkdir(parents=True, exist_ok=True)


def run_p0_1_fix_phoq_mlp():
    print("=" * 80, flush=True)
    print("[P0-1] Fixing PhoQ-A_MLP-2Layer-Tobit_seed100.npz (exact orig6 protocol, float64)", flush=True)
    t0 = time.time()
    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_ORIG6)
    import benchmark_v743_unified_fair as orig6
    orig6.DATA_DIR = DATA_ORIG6
    from v70_qary_solver import QarySparseEpiCensSolver

    X, hd, y, act, y_min = orig6.load_phoq_log1p()
    seed = 100
    rng = np.random.default_rng(seed)
    tr_mask = np.zeros(len(y), dtype=bool)
    tr_mask[rng.choice(len(y), 1400, replace=False)] = True
    te_mask = ~tr_mask

    # Verify split matches saved splits/PhoQ-A_seed100.json
    saved_sp = json.load(open(OUT_ROOT / "splits" / "PhoQ-A_seed100.json"))
    assert np.array_equal(np.where(tr_mask)[0], np.asarray(saved_sp["train_indices"], dtype=np.int64)), "Split mismatch!"

    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_te, y_te = X[te_mask], y[te_mask]
    act_te, hd_te = act[te_mask], hd[te_mask]

    X_all_oh = orig6.build_onehot_features(X, 4, 20, drop_wt=True)
    X_tr_oh, X_te_oh = X_all_oh[tr_mask], X_all_oh[te_mask]

    cens_tr = y_tr <= y_min + 1e-6
    has_cens = bool(np.any(cens_tr))
    wt_in_tr = np.where(hd[tr_mask] == 0)[0]
    y_wt = float(y_tr[wt_in_tr[0]]) if len(wt_in_tr) > 0 else float(np.mean(y_tr))
    t_scale = max(float(np.std(y_tr[~cens_tr])), 0.1)
    y_tr_n = (y_tr - y_wt) / t_scale
    y_min_n = (y_min - y_wt) / t_scale

    (p_mlpt, h_mlpt), oof_mlpt, gi_mlpt = orig6.fit_mlp_oof_cv(
        X_tr_oh, y_tr_n, cens_tr, y_min_n, seed + 750, use_tobit=True
    )
    raw_te_mlpt = orig6._mlp_predict(p_mlpt, X_te_oh, h_mlpt)
    yp_raw = orig6.calibrate_oof(oof_mlpt, raw_te_mlpt, y_tr_n, y_min_n, has_cens, seed, "linear") * t_scale + y_wt
    yp_c = np.maximum(yp_raw, y_min)

    # Save in float64 to preserve full precision
    for dst in (
        OUT_ROOT / "predictions" / "PhoQ-A_MLP-2Layer-Tobit_seed100.npz",
        UPGRADE_DIR / "p0_artifacts" / "PhoQ-A_MLP-2Layer-Tobit_seed100.npz",
    ):
        np.savez_compressed(
            dst,
            y_true=y_te.astype(np.float64),
            y_pred=yp_c.astype(np.float64),
            y_pred_raw=yp_raw.astype(np.float64),
            active_mask=act_te.astype(np.bool_),
            hd=hd_te.astype(np.int16),
            y_min=np.float64(y_min),
        )

    # Independent reload & verification from disk
    d = np.load(OUT_ROOT / "predictions" / "PhoQ-A_MLP-2Layer-Tobit_seed100.npz")
    yt_d, yp_d, ypr_d, act_d, ym_d = d["y_true"], d["y_pred"], d["y_pred_raw"], d["active_mask"], float(d["y_min"])
    std_yp = float(np.std(yp_d))
    std_ypr = float(np.std(ypr_d))
    assert std_yp > 1e-4 and std_ypr > 1e-4, f"Degenerate std: {std_yp}, {std_ypr}"

    unc = yt_d > ym_d + 1e-6
    metrics = {
        "dataset": "PhoQ-A",
        "model": "MLP-2Layer-Tobit",
        "seed": 100,
        "grid_idx": int(gi_mlpt),
        "std_y_pred": std_yp,
        "std_y_pred_raw": std_ypr,
        "rmse_clp": float(np.sqrt(np.mean((yp_d - yt_d) ** 2))),
        "rmse_unc": float(np.sqrt(np.mean((ypr_d[unc] - yt_d[unc]) ** 2))),
        "rmse_unc_clipped": float(np.sqrt(np.mean((yp_d[unc] - yt_d[unc]) ** 2))),
        "sp": float(spearmanr(yt_d, ypr_d).statistic),
        "auroc": float(roc_auc_score(act_d.astype(int), ypr_d)),
        "ndcg": float(orig6.compute_ndcg_at_k(yt_d, ypr_d, k=100)),
        "fit_time_sec": round(time.time() - t0, 2),
    }
    print(f"  [VERIFIED P0-1] grid_idx={gi_mlpt} std(y_pred)={std_yp:.6f} "
          f"RMSE_clp={metrics['rmse_clp']:.4f} RMSE_unc={metrics['rmse_unc']:.4f} "
          f"Sp={metrics['sp']:.4f} AUROC={metrics['auroc']:.4f} NDCG@100={metrics['ndcg']:.4f} "
          f"({metrics['fit_time_sec']}s)", flush=True)

    # Update comb_exported_preds_verified.json
    comb_json = OUT_ROOT / "metrics" / "comb_exported_preds_verified.json"
    if comb_json.exists():
        rows = json.load(open(comb_json))
        updated = False
        for r in rows:
            if r["dataset"] == "PhoQ-A" and r["model"] == "MLP-2Layer-Tobit" and r["seed"] == 100:
                r.update({k: metrics[k] for k in ("rmse_clp", "rmse_unc", "sp", "auroc", "ndcg")})
                r["std_y_pred"] = std_yp
                r["dtype"] = "float64"
                updated = True
        if updated:
            json.dump(rows, open(comb_json, "w"), indent=2)
            print("  Updated comb_exported_preds_verified.json", flush=True)
    return metrics


def run_p0_2_export_avgfp_seeds_201_202():
    print("=" * 80, flush=True)
    print("[P0-2] Exporting avGFP seeds 201 & 202 (.npz) + 3-seed by-order summary", flush=True)
    t0 = time.time()
    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
    from benchmark_v743_avgfp_active_set import load_avgfp_full, build_active_design, fit_active_tobit_cv
    from run_avgfp_v75_hier import fit_active_tobit_hier_cv, _score_predictions
    from run_avgfp_n5562_fair import fit_krr_hamming_5fold, fit_sparse_mlp_5fold
    from run_avgfp_blosum62_ref import load_avgfp_aa_indices, fit_blosum62_krr_5fold

    X, hd, y, L = load_avgfp_full()
    X_aa, hd_aa, y_aa, _ = load_avgfp_aa_indices()
    assert len(y) == len(y_aa)
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5

    verified_path = OUT_ROOT / "metrics" / "avgfp_exported_preds_verified.json"
    verified = json.load(open(verified_path)) if verified_path.exists() else []
    existing_keys = {(r["dataset"], r["model"], r["seed"]) for r in verified}

    def save_pred(ds, model, seed, yp_norm, y_te, ym, ys, act_te, hd_te):
        yp_raw = yp_norm * ys + ym
        yp_c = np.maximum(yp_raw, y_min)
        m = _score_predictions(yp_norm, ym, ys, y_te, y_min, act_te)
        fname = f"{ds}_{model}_seed{seed}.npz"
        for dst in (OUT_ROOT / "predictions" / fname, UPGRADE_DIR / "p0_artifacts" / fname):
            np.savez_compressed(
                dst,
                y_true=y_te.astype(np.float32),
                y_pred=yp_c.astype(np.float32),
                y_pred_raw=yp_raw.astype(np.float32),
                active_mask=act_te.astype(np.bool_),
                hd=hd_te.astype(np.int16),
                y_min=np.float32(y_min),
            )
        key = (ds, model, seed)
        rec = {"dataset": ds, "model": model, "seed": seed, **m}
        if key in existing_keys:
            verified[:] = [rec if (r["dataset"], r["model"], r["seed"]) == key else r for r in verified]
        else:
            verified.append(rec)
            existing_keys.add(key)
        print(f"  [SAVED] {fname} | RMSE_clp={m['rmse_clp']:.4f}, RMSE_unc={m['rmse_unc']:.4f}, "
              f"Sp={m['sp']:.4f}, AU={m['auroc']:.4f}, NDCG={m['ndcg']:.4f}", flush=True)

    for n_tr_target, run_all in [(1500, False), (5562, True)]:
        ds = f"avGFP_n{n_tr_target}"
        for seed in (201, 202):
            ts = time.time()
            sp_json = json.load(open(OUT_ROOT / "splits" / f"{ds}_seed{seed}.json"))
            tr_idx = np.asarray(sp_json["train_indices"], dtype=np.int64)
            te_idx = np.asarray(sp_json["test_indices"], dtype=np.int64)

            X_tr, X_te = X[tr_idx], X[te_idx]
            hd_tr, hd_te = hd[tr_idx], hd[te_idx]
            y_tr, y_te = y_clp[tr_idx], y_clp[te_idx]
            act_te = act[te_idx]
            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = (y_min - ym) / ys
            cens_tr = y_tr <= y_min + 1e-6
            folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)
            X_tr_csr, X_te_csr, n1, _ = build_active_design(X_tr, X_te, order=2)
            X1_tr, X1_te = X_tr_csr[:, :n1].tocsr(), X_te_csr[:, :n1].tocsr()

            yp_old, _ = fit_active_tobit_cv(X_tr_csr, X_te_csr, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5)
            save_pred(ds, "Active-GE-2nd-old", seed, yp_old, y_te, ym, ys, act_te, hd_te)

            yp_v75, _, _ = fit_active_tobit_hier_cv(
                X_tr_csr, X_te_csr, hd_tr, hd_te, y_tr_n, cens_tr, y_min_n, n1, seed, k_folds=5, mu2_ridge=0.0
            )
            save_pred(ds, "Active-GE-2nd-Hier-v75", seed, yp_v75, y_te, ym, ys, act_te, hd_te)

            _, yp_b62, _, _ = fit_blosum62_krr_5fold(X_aa[tr_idx], X_aa[te_idx], y_tr_n, y_min_n, folds, seed)
            save_pred(ds, "BLOSUM62-KRR-AutoTail", seed, yp_b62, y_te, ym, ys, act_te, hd_te)

            if run_all:
                _, yp_krr, _, _ = fit_krr_hamming_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed)
                save_pred(ds, "KRR-RBF-Hamming-AutoTail", seed, yp_krr, y_te, ym, ys, act_te, hd_te)

                _, yp_mlp_t, _, _ = fit_sparse_mlp_5fold(X1_tr, X1_te, y_tr_n, cens_tr, y_min_n, folds, True, seed)
                save_pred(ds, "MLP-2Layer-Tobit-AutoTail", seed, yp_mlp_t, y_te, ym, ys, act_te, hd_te)

            print(f"  -> {ds} seed={seed} done in {time.time()-ts:.1f}s", flush=True)

    json.dump(verified, open(verified_path, "w"), indent=2)

    # Compute 3-seed by-order summary table for Fig 1 & Fig 2
    by_order_rows = []
    configs = [
        ("avGFP_n5562", ["Active-GE-2nd-Hier-v75", "Active-GE-2nd-old", "KRR-RBF-Hamming-AutoTail",
                         "BLOSUM62-KRR-AutoTail", "MLP-2Layer-Tobit-AutoTail"]),
        ("avGFP_n1500", ["Active-GE-2nd-Hier-v75", "Active-GE-2nd-old", "BLOSUM62-KRR-AutoTail"]),
    ]
    for ds, models in configs:
        for mdl in models:
            per_k = {k: {"n": [], "rmse_clp": [], "bias": [], "sp": []} for k in range(3, 11)}
            for seed in (200, 201, 202):
                p = OUT_ROOT / "predictions" / f"{ds}_{mdl}_seed{seed}.npz"
                d = np.load(p)
                yt, yp, ypr, h = d["y_true"], d["y_pred"], d["y_pred_raw"], d["hd"]
                for k in range(3, 11):
                    mask = (h == k) if k < 10 else (h >= 10)
                    if np.sum(mask) < 5:
                        continue
                    per_k[k]["n"].append(int(np.sum(mask)))
                    per_k[k]["rmse_clp"].append(float(np.sqrt(np.mean((yp[mask] - yt[mask]) ** 2))))
                    per_k[k]["bias"].append(float(np.mean(yp[mask] - yt[mask])))
                    sp_val = float(spearmanr(ypr[mask], yt[mask]).statistic)
                    per_k[k]["sp"].append(sp_val if np.isfinite(sp_val) else float("nan"))
            for k in range(3, 11):
                if not per_k[k]["n"]:
                    continue
                by_order_rows.append({
                    "dataset": ds,
                    "model": mdl,
                    "k_label": str(k) if k < 10 else "10+",
                    "n_variants": per_k[k]["n"][0],
                    "rmse_clp_mean": round(float(np.mean(per_k[k]["rmse_clp"])), 6),
                    "rmse_clp_std": round(float(np.std(per_k[k]["rmse_clp"])), 6),
                    "signed_bias_mean": round(float(np.mean(per_k[k]["bias"])), 6),
                    "signed_bias_std": round(float(np.std(per_k[k]["bias"])), 6),
                    "within_order_spearman_mean": round(float(np.nanmean(per_k[k]["sp"])), 6),
                    "within_order_spearman_std": round(float(np.nanstd(per_k[k]["sp"])), 6),
                    "bias_seed200": round(per_k[k]["bias"][0], 6),
                    "bias_seed201": round(per_k[k]["bias"][1], 6),
                    "bias_seed202": round(per_k[k]["bias"][2], 6),
                    "sp_seed200": round(per_k[k]["sp"][0], 6),
                    "sp_seed201": round(per_k[k]["sp"][1], 6),
                    "sp_seed202": round(per_k[k]["sp"][2], 6),
                })

    csv_out = UPGRADE_DIR / "p0_avgfp_3seed_by_order.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(by_order_rows[0].keys()))
        w.writeheader()
        w.writerows(by_order_rows)
    print(f"  [SAVED] {csv_out} ({len(by_order_rows)} rows) in {time.time()-t0:.1f}s", flush=True)


def refresh_sha256():
    lines = []
    for p in sorted(OUT_ROOT.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS_ARTIFACTS.txt":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            rel = p.relative_to(OUT_ROOT).as_posix()
            lines.append(f"{h}  {rel}")
    sha_text = "\n".join(lines) + "\n"
    (OUT_ROOT / "SHA256SUMS_ARTIFACTS.txt").write_text(sha_text, encoding="utf-8")
    (UPGRADE_DIR / "SHA256SUMS_ARTIFACTS.txt").write_text(sha_text, encoding="utf-8")
    print(f"[SHA256] Refreshed SHA256SUMS_ARTIFACTS.txt ({len(lines)} files)", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    m1 = run_p0_1_fix_phoq_mlp()
    run_p0_2_export_avgfp_seeds_201_202()
    refresh_sha256()
    json.dump({"p0_1_phoq_mlp": m1}, open(UPGRADE_DIR / "p0_verification_summary.json", "w"), indent=2)
    print(f"=== ALL P0-1 & P0-2 DONE in {time.time()-t_all:.1f}s ===", flush=True)
