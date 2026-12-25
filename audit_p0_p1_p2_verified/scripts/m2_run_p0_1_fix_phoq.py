"""P0-1: Re-export and verify PhoQ-A_MLP-2Layer-Tobit_seed100.npz using exact saved split."""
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

from benchmark_v743_unified_fair import (
    load_phoq_log1p,
    fit_mlp_oof_cv,
    _mlp_predict,
    calibrate_oof,
    compute_ndcg_at_k,
    MLP_GRID,
)
from expanded_models import build_onehot_features

def main():
    print(f"=== P0-1: Re-export PhoQ-A_MLP-2Layer-Tobit_seed100.npz ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}")
    print(f"numpy={np.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")
    t_start = time.perf_counter()

    X, hd, y, func_mask, y_min = load_phoq_log1p()
    with open(SPLITS_DIR / "PhoQ-A_seed100.json") as f:
        sp_json = json.load(f)
    tr_idx = np.asarray(sp_json["train_indices"], dtype=np.int64)
    te_idx = np.asarray(sp_json["test_indices"], dtype=np.int64)
    seed = int(sp_json["seed"])
    print(f"Loaded PhoQ-A: N={len(y)}, n_tr={len(tr_idx)}, n_te={len(te_idx)}, seed={seed}, y_min={y_min}")

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]
    hd_te = hd[te_idx]
    act_te = func_mask[te_idx]

    # Exact normalization from benchmark_v743_unified_fair.py
    y_wt = float(np.median(y_tr[hd[tr_idx] == 0])) if np.any(hd[tr_idx] == 0) else float(np.mean(y_tr))
    t_scale = max(float(np.std(y_tr)), 1e-6)
    y_tr_n = (y_tr - y_wt) / t_scale
    y_min_n = (y_min - y_wt) / t_scale
    cens_tr = y_tr <= (y_min + 1e-9)
    has_cens = bool(np.any(cens_tr))
    print(f"Normalization: y_wt={y_wt:.6f}, t_scale={t_scale:.6f}, cens_tr={int(np.sum(cens_tr))}/{len(y_tr)} ({np.mean(cens_tr)*100:.2f}%)")

    X_oh = build_onehot_features(X, 4, 20, drop_wt=True)
    X_tr_oh, X_te_oh = X_oh[tr_idx], X_oh[te_idx]

    t0 = time.perf_counter()
    (p_mlpt, h_mlpt), oof_mlpt, gi_mlpt = fit_mlp_oof_cv(
        X_tr_oh, y_tr_n, cens_tr, y_min_n, seed + 750, use_tobit=True, k_folds=5
    )
    raw_te_mlpt = _mlp_predict(p_mlpt, X_te_oh, h_mlpt)
    yp_raw = calibrate_oof(oof_mlpt, raw_te_mlpt, y_tr_n, y_min_n, has_cens, seed, tail_mode="linear") * t_scale + y_wt
    yp_clp = np.maximum(yp_raw, y_min)
    dt = time.perf_counter() - t0

    print(f"Selected MLP_GRID[{gi_mlpt}] = {MLP_GRID[gi_mlpt]} | fit+pred time = {dt:.2f}s")
    print(f"yp_raw: min={np.min(yp_raw):.6f}, max={np.max(yp_raw):.6f}, std={np.std(yp_raw):.6f}")
    print(f"yp_clp: min={np.min(yp_clp):.6f}, max={np.max(yp_clp):.6f}, std={np.std(yp_clp):.6f}")
    assert np.std(yp_clp) > 0.05, "Degenerate prediction std!"

    # Verify metrics
    y_te_clp = np.maximum(y_te, y_min)
    unc_mask = y_te > (y_min + 1e-9)
    rmse_clp = float(np.sqrt(np.mean((yp_clp - y_te_clp) ** 2)))
    rmse_unc = float(np.sqrt(np.mean((yp_clp[unc_mask] - y_te_clp[unc_mask]) ** 2)))
    sp_corr = float(spearmanr(y_te, yp_raw).statistic)
    auroc = float(roc_auc_score(act_te, yp_raw))
    ndcg = float(compute_ndcg_at_k(y_te_clp, yp_clp, k=100))

    print(f"Metrics (seed={seed}):")
    print(f"  RMSE_clp = {rmse_clp:.6f}")
    print(f"  RMSE_unc = {rmse_unc:.6f}")
    print(f"  Spearman = {sp_corr:.6f}")
    print(f"  AUROC    = {auroc:.6f}")
    print(f"  NDCG@100 = {ndcg:.6f}")

    # Compare y_true/hd/active_mask against existing v75 npz to guarantee exact test index alignment
    ref = np.load(PREDS_DIR / "PhoQ-A_v75-Hier-Auto_seed100.npz")
    assert np.allclose(ref["y_true"], y_te_clp.astype(np.float32)), "y_true mismatch with reference npz!"
    assert np.array_equal(ref["hd"], hd_te.astype(np.int16)), "hd mismatch with reference npz!"
    assert np.array_equal(ref["active_mask"], act_te.astype(bool)), "active_mask mismatch!"
    print("Alignment check vs PhoQ-A_v75-Hier-Auto_seed100.npz: EXACT MATCH")

    out_path = PREDS_DIR / "PhoQ-A_MLP-2Layer-Tobit_seed100.npz"
    np.savez_compressed(
        out_path,
        y_true=y_te_clp.astype(np.float32),
        y_pred=yp_clp.astype(np.float32),
        y_pred_raw=yp_raw.astype(np.float32),
        active_mask=act_te.astype(bool),
        hd=hd_te.astype(np.int16),
        y_min=np.float32(y_min),
    )
    print(f"Saved fixed NPZ to {out_path} ({out_path.stat().st_size} bytes)")

    # Reload and independently verify
    chk = np.load(out_path)
    chk_rmse_clp = float(np.sqrt(np.mean((chk["y_pred"] - chk["y_true"]) ** 2)))
    chk_unc = chk["y_true"] > (float(chk["y_min"]) + 1e-9)
    chk_rmse_unc = float(np.sqrt(np.mean((chk["y_pred"][chk_unc] - chk["y_true"][chk_unc]) ** 2)))
    chk_sp = float(spearmanr(chk["y_true"], chk["y_pred_raw"]).statistic)
    chk_auroc = float(roc_auc_score(chk["active_mask"], chk["y_pred_raw"]))
    chk_ndcg = float(compute_ndcg_at_k(chk["y_true"], chk["y_pred"], k=100))
    print(f"Reload verification: std(y_pred)={np.std(chk['y_pred']):.6f}, RMSE_clp={chk_rmse_clp:.6f}, RMSE_unc={chk_rmse_unc:.6f}, Sp={chk_sp:.6f}, AUROC={chk_auroc:.6f}, NDCG@100={chk_ndcg:.6f}")

    # Update comb_exported_preds_verified.json
    comb_path = Path(os.environ.get("EPISTASIS_METRICS_DIR", str(Path(__file__).resolve().parents[1] / "metrics"))) / "comb_exported_preds_verified.json"
    with open(comb_path) as f:
        comb = json.load(f)
    for row in comb:
        if row["dataset"] == "PhoQ-A" and row["model"] == "MLP-2Layer-Tobit" and row["seed"] == 100:
            row["rmse_clp"] = chk_rmse_clp
            row["rmse_unc"] = chk_rmse_unc
            row["sp"] = chk_sp
            row["auroc"] = chk_auroc
            row["ndcg"] = chk_ndcg
            row["note"] = "Re-exported via P0-1 (fixed degenerate constant export)"
    with open(comb_path, "w") as f:
        json.dump(comb, f, indent=2)
    print(f"Updated {comb_path}")
    print(f"Total elapsed: {time.perf_counter() - t_start:.2f}s")

if __name__ == "__main__":
    main()
