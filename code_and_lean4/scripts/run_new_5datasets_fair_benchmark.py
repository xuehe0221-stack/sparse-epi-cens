"""
Epistasis Track 1 (v7.4.4) — Extended Fair Benchmark on 5 New Public Combinatorial Landscapes (7 Tasks).

Strict Fairness Protocol (Zero Handicapping of Baselines):
  1. All 9 models from the v7.4.4 unified fair benchmark are evaluated on EVERY task
     (including LightGBM-OH on every task, plus Tobit-Huber symmetry controls MAVE-NN-Tobit & MLP-2Layer-Tobit).
  2. Expanded hyperparameter grids with zero boundary-saturation tolerance:
       - v7.2 / v7.3 / v7.4.3 / MAVE-NN / MAVE-NN-Tobit: identical 7-point equivalent-span grid.
       - MLP-2Layer / MLP-2Layer-Tobit: true 2-hidden-layer GELU MLP, 10-point grid spanning h in {16,32,64}, l2 in [0.05, 64.0].
       - KRR-RBF: expanded 6x5 coarse grid (gamma in [0.03..3.0], alpha in [1e-3..10.0]) + local fine zoom.
       - LightGBM-OH: full 5-fold CV grid enabled on ALL tasks.
  3. Symmetric OOF Auto-Tail Calibration: EVERY baseline gets the exact same OOF CV auto-selection
     between linear-tail and softsat-tail SmoothMono calibration on y_tr_norm (zero test leakage).
  4. Full Grid-Saturation Audit + 3 seeds + all 5 metrics (RMSE_clp, RMSE_unc, Spearman, AUROC, NDCG@100).
"""
import os
import sys
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
PACK = ROOT / "pack_v744" / "epistasis_track1_v744_final_merged_pack"
for _p in [str(PACK / "solvers"), str(PACK / "scripts")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(Path(__file__).resolve().parent.parent.parent / "data")))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from v70_qary_solver import (
    QarySparseEpiCensSolver,
    fit_smooth_monotone_cv,
    predict_smooth_linear_tail_monotone,
)
from v72_solver import fit_v72_cv, predict_v72, CANONICAL_6PT_GRID
from v73_softsat_solver import fit_v73_cv, predict_v73, predict_softsat_monotone
from v74_auto_solver import fit_v74_auto_cv, predict_v74
from benchmark_v6_upgraded_vs_top_ge import compute_auroc
from expanded_models import (
    build_onehot_features,
    fit_predict_krr_hamming_cv,
    predict_krr_hamming,
    fit_lgbm_cv,
    predict_lgbm,
)
from benchmark_v743_unified_fair import (
    compute_ndcg_at_k,
    fit_mavenn_oof_cv,
    _mavenn_predict_latent_phi,
    _mlp_fit_single,
    _mlp_predict,
    print_grid_audit,
    verify_tobit_gradients,
)

# Expanded 10-point MLP grid (h up to 64, l2 in [0.05, 64.0]) — zero handicapping
MLP_GRID_FAIR = [
    (16, 0.05), (16, 0.5), (16, 4.0),
    (32, 0.1), (32, 0.5), (32, 2.0), (32, 8.0), (32, 32.0),
    (64, 1.0), (64, 16.0),
]


def fit_mlp_oof_cv_fair(X_oh, y_norm, cens_mask, y_min_norm, seed, use_tobit=False, k_folds=5):
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_norm)), k_folds)
    has_cens = bool(np.any(cens_mask))
    best_mse, best_idx, best_oof = np.inf, 0, None

    for gi, (h, l2) in enumerate(MLP_GRID_FAIR):
        oof = np.zeros(len(y_norm), dtype=np.float64)
        mse = 0.0
        for fi in range(k_folds):
            va = folds[fi]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
            p_f, _ = _mlp_fit_single(
                X_oh[tr], y_norm[tr], cens_mask[tr], y_min_norm,
                h=h, l2=l2 * (len(tr) / float(len(y_norm))),
                use_tobit=use_tobit, seed=seed + 31 * gi + fi, maxiter=140
            )
            pred = _mlp_predict(p_f, X_oh[va], h)
            oof[va] = pred
            p_ev = np.maximum(pred, y_min_norm) if has_cens else pred
            mse += float(np.sum((p_ev - y_norm[va]) ** 2))
        if mse < best_mse:
            best_mse, best_idx, best_oof = mse, gi, oof

    h, l2 = MLP_GRID_FAIR[best_idx]
    best_p, best_f = None, np.inf
    for r in range(2):
        p_c, f_c = _mlp_fit_single(
            X_oh, y_norm, cens_mask, y_min_norm, h=h, l2=l2,
            use_tobit=use_tobit, seed=seed + 800 + r, maxiter=180
        )
        if f_c < best_f:
            best_p, best_f = p_c, f_c
    return (best_p, h), best_oof, best_idx


def calibrate_oof_auto(oof_tr, raw_te, y_tr_n, y_min_n, has_cens, seed, tau_softsat=0.5):
    """Symmetric OOF auto-tail calibration (linear vs softsat selected by 5-fold OOF CV on y_tr_n)."""
    mu = float(np.mean(oof_tr))
    sd = max(float(np.std(oof_tr)), 1e-3)
    z_tr = (oof_tr - mu) / sd
    z_te = (raw_te - mu) / sd

    # 5-fold CV to choose linear vs softsat tail strictly on training data
    rng = np.random.default_rng(seed + 999)
    folds = np.array_split(rng.permutation(len(y_tr_n)), 5)
    mse_lin, mse_sat = 0.0, 0.0
    for fi in range(5):
        va = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        g_f, _ = fit_smooth_monotone_cv(
            z_tr[tr], y_tr_n[tr], seed=seed + 777 + fi,
            y_min=(y_min_n if has_cens else None), k_folds=3
        )
        p_lin = predict_smooth_linear_tail_monotone(g_f, z_tr[va])
        p_sat = predict_softsat_monotone(g_f, z_tr[va], tau_L=tau_softsat, tau_R=tau_softsat)
        if has_cens:
            p_lin = np.maximum(p_lin, y_min_n)
            p_sat = np.maximum(p_sat, y_min_n)
        mse_lin += float(np.sum((p_lin - y_tr_n[va]) ** 2))
        mse_sat += float(np.sum((p_sat - y_tr_n[va]) ** 2))

    g_full, _ = fit_smooth_monotone_cv(
        z_tr, y_tr_n, seed=seed + 777,
        y_min=(y_min_n if has_cens else None), k_folds=5
    )
    if mse_sat < mse_lin:
        return predict_softsat_monotone(g_full, z_te, tau_L=tau_softsat, tau_R=tau_softsat), "softsat"
    return predict_smooth_linear_tail_monotone(g_full, z_te), "linear"


def run_fair_task(task_id, name, solver, X_int, hd, y, func_mask, y_min, split_fn, grid,
                  seeds=(100, 101, 102)):
    X_all_csr = solver._build_obs_csr(X_int)
    X_all_oh = build_onehot_features(X_int, solver.L, solver.q, drop_wt=True)
    d1 = solver.L * (solver.q - 1)

    methods = [
        "v7.2+AutoCal", "v7.3-SoftSat", "v7.4.3-Auto",
        "MAVE-NN+AutoCal", "MAVE-NN-Tobit+AutoCal",
        "MLP-2Layer+AutoCal", "MLP-2Layer-Tobit+AutoCal",
        "KRR-RBF+AutoCal", "LightGBM-OH+AutoCal",
    ]
    res = {m: {"dt": [], "rmse_unc": [], "rmse_clp": [], "sp": [], "auroc": [], "ndcg": []} for m in methods}
    audits = {k: [] for k in ["v7.2", "v7.3", "v7.4.3", "MAVE-NN", "MAVE-NN-Tobit", "MLP", "MLP-Tobit"]}
    picked_v74 = []
    krr_cfgs = []
    split_stats = []

    for seed in seeds:
        tr_mask, te_mask = split_fn(seed, hd, y)
        X_tr, y_tr = X_int[tr_mask], y[tr_mask]
        X_te, y_te = X_int[te_mask], y[te_mask]
        X_tr_csr, X_te_csr = X_all_csr[tr_mask], X_all_csr[te_mask]
        X_tr_oh, X_te_oh = X_all_oh[tr_mask], X_all_oh[te_mask]

        cens_tr = y_tr <= y_min + 1e-6
        has_cens = bool(np.any(cens_tr))
        unc_te = y_te > y_min + 1e-6
        f_te = func_mask[te_mask]
        split_stats.append((int(tr_mask.sum()), int(te_mask.sum()), float(cens_tr.mean()), float((~unc_te).mean()), float(f_te.mean())))

        wt_in_tr = np.where(hd[tr_mask] == 0)[0]
        y_wt = float(y_tr[wt_in_tr[0]]) if len(wt_in_tr) > 0 else float(np.mean(y_tr))
        t_scale = max(float(np.std(y_tr[~cens_tr])) if np.sum(~cens_tr) > 5 else float(np.std(y_tr)), 0.1)
        y_tr_n = (y_tr - y_wt) / t_scale
        y_min_n = (y_min - y_wt) / t_scale

        def rec(m, dt, yp):
            res[m]["dt"].append(dt)
            res[m]["rmse_unc"].append(float(np.sqrt(np.mean((yp[unc_te] - y_te[unc_te]) ** 2))) if np.any(unc_te) else float("nan"))
            res[m]["rmse_clp"].append(float(np.sqrt(np.mean((np.maximum(yp, y_min) - y_te) ** 2))))
            sp = spearmanr(y_te, yp).statistic
            res[m]["sp"].append(float(sp) if np.isfinite(sp) else 0.0)
            res[m]["auroc"].append(compute_auroc(f_te, yp))
            res[m]["ndcg"].append(compute_ndcg_at_k(y_te, yp, k=100))

        # 1. v7.2
        t0 = time.perf_counter()
        m72 = fit_v72_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid)
        audits["v7.2"].append(grid.index(m72["cfg"]))
        yp72 = predict_v72(m72, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.2+AutoCal", (time.perf_counter() - t0) * 1000.0, yp72)

        # 2. v7.3-SoftSat
        t0 = time.perf_counter()
        m73 = fit_v73_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_L=0.5, tau_R=0.5)
        audits["v7.3"].append(grid.index(m73["cfg"]))
        yp73 = predict_v73(m73, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.3-SoftSat", (time.perf_counter() - t0) * 1000.0, yp73)

        # 3. v7.4.3-Auto
        t0 = time.perf_counter()
        m74 = fit_v74_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        audits["v7.4.3"].append(grid.index(m74["cfg"]))
        picked_v74.append(m74["tail_mode"])
        yp74 = predict_v74(m74, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.4.3-Auto", (time.perf_counter() - t0) * 1000.0, yp74)

        # 4. MAVE-NN & MAVE-NN-Tobit
        t0 = time.perf_counter()
        pm, oof_phi_m, gi_m = fit_mavenn_oof_cv(X_tr_csr, y_tr_n, cens_tr, y_min_n, d1, grid, seed + 700, use_tobit=False)
        audits["MAVE-NN"].append(gi_m)
        phi_te_m = _mavenn_predict_latent_phi(pm, X_te_csr)
        yp_m_n, _ = calibrate_oof_auto(oof_phi_m, phi_te_m, y_tr_n, y_min_n, has_cens, seed)
        rec("MAVE-NN+AutoCal", (time.perf_counter() - t0) * 1000.0, yp_m_n * t_scale + y_wt)

        t0 = time.perf_counter()
        pmt, oof_phi_mt, gi_mt = fit_mavenn_oof_cv(X_tr_csr, y_tr_n, cens_tr, y_min_n, d1, grid, seed + 700, use_tobit=True)
        audits["MAVE-NN-Tobit"].append(gi_mt)
        phi_te_mt = _mavenn_predict_latent_phi(pmt, X_te_csr)
        yp_mt_n, _ = calibrate_oof_auto(oof_phi_mt, phi_te_mt, y_tr_n, y_min_n, has_cens, seed)
        rec("MAVE-NN-Tobit+AutoCal", (time.perf_counter() - t0) * 1000.0, yp_mt_n * t_scale + y_wt)

        # 5. MLP-2Layer & MLP-2Layer-Tobit (expanded 10-pt grid)
        t0 = time.perf_counter()
        (p_mlp, h_mlp), oof_mlp, gi_mlp = fit_mlp_oof_cv_fair(X_tr_oh, y_tr_n, cens_tr, y_min_n, seed + 750, use_tobit=False)
        audits["MLP"].append(gi_mlp)
        raw_te_mlp = _mlp_predict(p_mlp, X_te_oh, h_mlp)
        yp_mlp_n, _ = calibrate_oof_auto(oof_mlp, raw_te_mlp, y_tr_n, y_min_n, has_cens, seed)
        rec("MLP-2Layer+AutoCal", (time.perf_counter() - t0) * 1000.0, yp_mlp_n * t_scale + y_wt)

        t0 = time.perf_counter()
        (p_mlpt, h_mlpt), oof_mlpt, gi_mlpt = fit_mlp_oof_cv_fair(X_tr_oh, y_tr_n, cens_tr, y_min_n, seed + 750, use_tobit=True)
        audits["MLP-Tobit"].append(gi_mlpt)
        raw_te_mlpt = _mlp_predict(p_mlpt, X_te_oh, h_mlpt)
        yp_mlpt_n, _ = calibrate_oof_auto(oof_mlpt, raw_te_mlpt, y_tr_n, y_min_n, has_cens, seed)
        rec("MLP-2Layer-Tobit+AutoCal", (time.perf_counter() - t0) * 1000.0, yp_mlpt_n * t_scale + y_wt)

        # 6. KRR-RBF (expanded coarse + fine grid)
        t0 = time.perf_counter()
        krr_mdl = fit_predict_krr_hamming_cv(
            X_tr, y_tr_n, y_min_n if has_cens else -1e9, seed + 800, k_folds=5,
            gammas=[0.03, 0.08, 0.25, 0.6, 1.4, 3.0],
            alphas=[1e-3, 1e-2, 1e-1, 1.0, 10.0],
        )
        krr_cfgs.append((round(krr_mdl["gamma"], 4), round(krr_mdl["alpha"], 5)))
        raw_te_krr = predict_krr_hamming(krr_mdl, X_te)
        yp_krr_n, _ = calibrate_oof_auto(krr_mdl["oof_tr"], raw_te_krr, y_tr_n, y_min_n, has_cens, seed)
        rec("KRR-RBF+AutoCal", (time.perf_counter() - t0) * 1000.0, yp_krr_n * t_scale + y_wt)

        # 7. LightGBM-OH (full 5-fold CV)
        t0 = time.perf_counter()
        lgb_mdl = fit_lgbm_cv(X_tr_oh, y_tr_n, y_min_n if has_cens else -1e9, seed + 850, k_folds=5)
        raw_te_lgb = predict_lgbm(lgb_mdl, X_te_oh)
        yp_lgb_n, _ = calibrate_oof_auto(lgb_mdl["oof_tr"], raw_te_lgb, y_tr_n, y_min_n, has_cens, seed)
        rec("LightGBM-OH+AutoCal", (time.perf_counter() - t0) * 1000.0, yp_lgb_n * t_scale + y_wt)

    s0 = split_stats[0]
    print(f"\n=== {name} | seeds={list(seeds)} | n_tr={s0[0]} (cens={s0[2]*100:.1f}%) -> n_te={s0[1]} (cens={s0[3]*100:.1f}%, active={s0[4]*100:.1f}%) | v7.4.3 picked={picked_v74} ===", flush=True)
    print_grid_audit("v7.2", audits["v7.2"], len(grid))
    print_grid_audit("v7.3", audits["v7.3"], len(grid))
    print_grid_audit("v7.4.3", audits["v7.4.3"], len(grid))
    print_grid_audit("MAVE-NN", audits["MAVE-NN"], len(grid))
    print_grid_audit("MAVE-NN-Tobit", audits["MAVE-NN-Tobit"], len(grid))
    print_grid_audit("MLP-2Layer", audits["MLP"], len(MLP_GRID_FAIR))
    print_grid_audit("MLP-2Layer-Tobit", audits["MLP-Tobit"], len(MLP_GRID_FAIR))
    print(f"  Grid-audit {'KRR-RBF (g,a)':22s}: {krr_cfgs}", flush=True)

    print(f"{'Method':26s} | {'sec':>6s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
    print("-" * 111, flush=True)
    summary = {"task_id": task_id, "name": name, "split": {"n_tr": s0[0], "n_te": s0[1], "cens_tr": s0[2], "cens_te": s0[3], "active_te": s0[4]}, "picked_v74": picked_v74, "audits": audits, "krr_cfgs": krr_cfgs, "methods": {}}
    for m in methods:
        s = res[m]
        print(f"{m:26s} | {np.mean(s['dt'])/1000.0:6.2f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['sp']):.4f}±{np.std(s['sp']):.4f} | "
              f"{np.mean(s['auroc']):.4f}±{np.std(s['auroc']):.4f} | "
              f"{np.mean(s['ndcg']):.4f}±{np.std(s['ndcg']):.4f}", flush=True)
        summary["methods"][m] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "vals": [float(x) for x in v]} for k, v in s.items()}
    for base in methods:
        if base == "v7.4.3-Auto":
            continue
        diffs = np.asarray(res["v7.4.3-Auto"]["rmse_clp"]) - np.asarray(res[base]["rmse_clp"])
        wins = int(np.sum(diffs < 0))
        d_str = ",".join(f"{x:+.4f}" for x in diffs)
        print(f"  Diff (v7.4.3 - {base:24s}): mean={np.mean(diffs):+.4f} ({wins}/{len(diffs)} wins, [{d_str}])", flush=True)

    out_json = ROOT / f"result_task_{task_id}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)


# =====================================================================
# Loaders for the 5 New Public Combinatorial Landscapes
# =====================================================================
def load_cr9114_h3():
    df = pd.read_csv(DATA_DIR / "cr9114.csv", dtype={"genotype": str}).dropna(subset=["h3_mean"]).reset_index(drop=True)
    # Reference = somatic 1111111111111111 (allele 0 = somatic '1', allele 1 = germline reversion '0')
    seqs = df["genotype"].tolist()
    X = np.array([[0 if c == "1" else 1 for c in s] for s in seqs], dtype=np.int32)
    hd = np.sum(X != 0, axis=1)
    y = df["h3_mean"].to_numpy(dtype=np.float64)
    return X, hd, y, y > 6.5, 6.0


def load_cr6261_h9():
    df = pd.read_csv(DATA_DIR / "cr6261.csv", dtype={"genotype": str}).dropna(subset=["h9_mean"]).reset_index(drop=True)
    seqs = df["genotype"].tolist()
    X = np.array([[0 if c == "1" else 1 for c in s] for s in seqs], dtype=np.int32)
    hd = np.sum(X != 0, axis=1)
    y = df["h9_mean"].to_numpy(dtype=np.float64)
    return X, hd, y, y > 7.5, 7.0


def load_ancsr1_11p(target="ERE"):
    df = pd.read_csv(DATA_DIR / "ancsr1_11p_raw.csv")
    if target == "ERE":
        m_l6 = [np.log(65.0), 0.5 * (np.log(129.5) + np.log(614.5)), 0.5 * (np.log(614.5) + np.log(1284.5)), np.log(4000.0)]
        m_l13 = [np.log(68.0), 0.5 * ((np.log(137.5) - 0.01014) / 1.00035 + (np.log(329.5) - 0.01014) / 1.00035),
                 0.5 * ((np.log(329.5) - 0.01014) / 1.00035 + (np.log(938.5) - 0.01014) / 1.00035), np.log(4000.0)]
        specs = [("l6", m_l6), ("l13", m_l13)]
        wt = "EGKA"
    else:
        m_l8 = [np.log(70.0), 0.5 * (np.log(140.5) + np.log(472.5)), 0.5 * (np.log(472.5) + np.log(1875.5)), np.log(5000.0)]
        m_l5 = [np.log(80.0), 0.5 * ((np.log(178.5) - 0.46994) / 0.95213 + (np.log(496.5) - 0.46994) / 0.95213),
                0.5 * ((np.log(496.5) - 0.46994) / 0.95213 + (np.log(2183.5) - 0.46994) / 0.95213), np.log(5000.0)]
        specs = [("l8", m_l8), ("l5", m_l5)]
        wt = "GSKV"

    num = np.zeros(len(df), dtype=np.float64)
    den = np.zeros(len(df), dtype=np.float64)
    for pref, mids in specs:
        for b in range(1, 5):
            cols = [c for c in df.columns if c.startswith(f"{pref}_b{b}_")]
            if cols:
                cnt = df[cols].sum(axis=1).to_numpy(dtype=np.float64)
                num += cnt * mids[b - 1]
                den += cnt
    mean_f = np.where(den > 0, num / np.maximum(den, 1.0), np.nan)
    is_stop = df["AAseq"].str.contains(r"\*", na=False).to_numpy()
    stop_vals = mean_f[is_stop & (den >= 15) & np.isfinite(mean_f)]
    y_min = float(np.median(stop_vals))
    act_thr = float(np.quantile(stop_vals, 0.95))

    keep = (~is_stop) & (den >= 15) & np.isfinite(mean_f)
    seqs = df.loc[keep, "AAseq"].astype(str).tolist()
    y_raw = mean_f[keep]
    y = np.maximum(y_raw, y_min)

    aa = "ACDEFGHIKLMNPQRSTVWY"
    X = np.zeros((len(seqs), 4), dtype=np.int32)
    for pos in range(4):
        mp = {wt[pos]: 0}; idx = 1
        for ch in aa:
            if ch != wt[pos]:
                mp[ch] = idx; idx += 1
        X[:, pos] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    return X, hd, y, y_raw > act_thr, y_min


def load_pard3_pare2():
    df = pd.read_csv(DATA_DIR / "pard3_fitness.csv.gz")
    seqs = df["Variant"].astype(str).tolist()
    wt = "ILK"
    aa = "ACDEFGHIKLMNPQRSTVWY"
    X = np.zeros((len(seqs), 3), dtype=np.int32)
    for pos in range(3):
        mp = {wt[pos]: 0}; idx = 1
        for ch in aa:
            if ch != wt[pos]:
                mp[ch] = idx; idx += 1
        X[:, pos] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    y_raw = df["W_ParE2"].to_numpy(dtype=np.float64)
    y = np.maximum(y_raw, 0.0)
    return X, hd, y, y_raw > 0.5, 0.0


def load_eqfp611_red():
    df = pd.read_excel(DATA_DIR / "eqfp611.xlsx", sheet_name="genodata", skiprows=2, header=None)
    df.columns = ["genotype", "aa_seq", "cnt_in", "cnt_red", "cnt_blue", "_e1", "b_red", "b_blue", "_e2", "b_comb"]
    seqs = df["genotype"].astype(str).str.strip("'").tolist()
    # Reference = mKate2 red fluorescent '1111111111111'
    X = np.array([[0 if c == "1" else 1 for c in s] for s in seqs], dtype=np.int32)
    hd = np.sum(X != 0, axis=1)
    b_red = df["b_red"].astype(float).to_numpy()
    y_min = 0.15  # dark-population floor (paper bright cutoff is 0.45; cnt_red==0 median is 0.081)
    y = np.maximum(b_red, y_min)
    return X, hd, y, b_red > 0.45, y_min


def load_dhfr_folA_9nt():
    df = pd.read_csv(DATA_DIR / "dhfr_folA_9nt.csv")
    seqs = df["SV"].astype(str).tolist()
    wt = "GCCGATCTC"
    bases = "ACGT"
    X = np.zeros((len(seqs), 9), dtype=np.int32)
    for pos in range(9):
        mp = {wt[pos]: 0}; idx = 1
        for ch in bases:
            if ch != wt[pos]:
                mp[ch] = idx; idx += 1
        X[:, pos] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    m_raw = df["m"].to_numpy(dtype=np.float64)
    y_min = -0.507774  # Paper's exact 0.999 non-functional quantile threshold
    y = np.maximum(m_raw, y_min)
    return X, hd, y, m_raw >= y_min, y_min


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="1,2,3,4,5,6,7", help="Comma-separated task IDs (1..7)")
    args = ap.parse_args()
    sel = set(int(x.strip()) for x in args.tasks.split(",") if x.strip())

    if 1 in sel:
        verify_tobit_gradients()

    BIN_GRID = [
        (0.05, 0.25, 0.05, 0.0, 0.05), (0.15, 0.75, 0.15, 0.0, 0.10),
        (0.5, 2.5, 0.5, 0.0, 0.10), (1.5, 7.5, 1.5, 0.5, 0.20), (4.0, 20.0, 3.0, 1.5, 0.20),
        (10.0, 50.0, 6.0, 3.0, 0.30), (25.0, 125.0, 12.0, 6.0, 0.50), (60.0, 300.0, 25.0, 12.0, 0.50),
    ]
    QARY_GRID = [(0.15, 0.75, 0.15, 0.0, 0.10), (0.4, 2.0, 0.4, 0.0, 0.10)] + list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]

    if 1 in sel:
        X, hd, y, act, ymin = load_cr9114_h3()
        def sp_cr9114(seed, hd, y):
            rng = np.random.default_rng(seed)
            wt_idx = np.where(hd == 0)[0]
            pool = np.where((hd >= 1) & (hd <= 4))[0]
            tr_idx = np.concatenate([wt_idx, rng.choice(pool, size=799, replace=False)])
            tr = np.zeros(len(y), dtype=bool); tr[tr_idx] = True
            te = hd >= 5
            return tr, te
        run_fair_task(1, "NEW-1: CR9114-H3 (L=16,q=2, 89.1% floor=6.0, k<=4->k>=5)",
                      QarySparseEpiCensSolver(16, 2), X, hd, y, act, ymin, sp_cr9114, BIN_GRID, seeds=(100, 101, 102))

    if 2 in sel:
        X, hd, y, act, ymin = load_cr6261_h9()
        def sp_cr6261(seed, hd, y):
            rng = np.random.default_rng(seed)
            wt_idx = np.where(hd == 0)[0]
            pool = np.where((hd >= 1) & (hd <= 4))[0]
            tr_idx = np.concatenate([wt_idx, rng.choice(pool, size=min(399, len(pool)), replace=False)])
            tr = np.zeros(len(y), dtype=bool); tr[tr_idx] = True
            te = hd >= 5
            return tr, te
        run_fair_task(2, "NEW-2: CR6261-H9 (L=11,q=2, 20.2% floor=7.0, k<=4->k>=5)",
                      QarySparseEpiCensSolver(11, 2), X, hd, y, act, ymin, sp_cr6261, BIN_GRID, seeds=(100, 101, 102))

    if 3 in sel:
        X, hd, y, act, ymin = load_ancsr1_11p("ERE")
        def sp_anc(seed, hd, y):
            rng = np.random.default_rng(seed)
            tr = (hd == 0) | (hd == 1) | ((hd == 2) & (rng.random(len(y)) < 0.28))
            te_pool = np.where(hd >= 3)[0]
            # Evaluate on deterministic 30,000 high-order variants (keeps KRR/MLP predict fast & exact)
            te_idx = rng.choice(te_pool, size=min(30000, len(te_pool)), replace=False)
            te = np.zeros(len(y), dtype=bool); te[te_idx] = True
            return tr, te
        run_fair_task(3, "NEW-3: AncSR1-ERE (L=4,q=20, ~60% stop-floor, k<=2->3,4)",
                      QarySparseEpiCensSolver(4, 20), X, hd, y, act, ymin, sp_anc, QARY_GRID, seeds=(200, 201, 202))

    if 4 in sel:
        X, hd, y, act, ymin = load_ancsr1_11p("SRE")
        def sp_anc_sre(seed, hd, y):
            rng = np.random.default_rng(seed)
            tr = (hd == 0) | (hd == 1) | ((hd == 2) & (rng.random(len(y)) < 0.28))
            te_pool = np.where(hd >= 3)[0]
            te_idx = rng.choice(te_pool, size=min(30000, len(te_pool)), replace=False)
            te = np.zeros(len(y), dtype=bool); te[te_idx] = True
            return tr, te
        run_fair_task(4, "NEW-4: AncSR1-SRE (L=4,q=20, ~57% stop-floor, k<=2->3,4)",
                      QarySparseEpiCensSolver(4, 20), X, hd, y, act, ymin, sp_anc_sre, QARY_GRID, seeds=(200, 201, 202))

    if 5 in sel:
        X, hd, y, act, ymin = load_pard3_pare2()
        def sp_pard3(seed, hd, y):
            rng = np.random.default_rng(seed)
            tr = (hd == 0) | (hd == 1) | ((hd == 2) & (rng.random(len(y)) < 0.35))
            te = hd == 3
            return tr, te
        run_fair_task(5, "NEW-5: ParD3-ParE2 (L=3,q=20, stop-floor=0.0, k<=2->k=3)",
                      QarySparseEpiCensSolver(3, 20), X, hd, y, act, ymin, sp_pard3, QARY_GRID, seeds=(200, 201, 202))

    if 6 in sel:
        X, hd, y, act, ymin = load_eqfp611_red()
        def sp_eqfp(seed, hd, y):
            rng = np.random.default_rng(seed)
            wt_idx = np.where(hd == 0)[0]
            pool = np.where((hd >= 1) & (hd <= 4))[0]
            tr_idx = np.concatenate([wt_idx, rng.choice(pool, size=599, replace=False)])
            tr = np.zeros(len(y), dtype=bool); tr[tr_idx] = True
            te = hd >= 5
            return tr, te
        run_fair_task(6, "NEW-6: eqFP611-Red (L=13,q=2, dark-floor=0.15, k<=4->k>=5)",
                      QarySparseEpiCensSolver(13, 2), X, hd, y, act, ymin, sp_eqfp, BIN_GRID, seeds=(200, 201, 202))

    if 7 in sel:
        X, hd, y, act, ymin = load_dhfr_folA_9nt()
        def sp_dhfr(seed, hd, y):
            rng = np.random.default_rng(seed)
            low = np.where(hd <= 2)[0]
            k3 = np.where(hd == 3)[0]
            tr_idx = np.concatenate([low, rng.choice(k3, size=800, replace=False)])
            tr = np.zeros(len(y), dtype=bool); tr[tr_idx] = True
            te_pool = np.where(hd >= 4)[0]
            te_idx = rng.choice(te_pool, size=25000, replace=False)
            te = np.zeros(len(y), dtype=bool); te[te_idx] = True
            return tr, te
        run_fair_task(7, "NEW-7: DHFR-folA-9nt (L=9,q=4, 93.1% non-func floor, k<=3->k>=4)",
                      QarySparseEpiCensSolver(9, 4), X, hd, y, act, ymin, sp_dhfr, QARY_GRID, seeds=(200, 201, 202))
