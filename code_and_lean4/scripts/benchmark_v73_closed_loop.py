"""
Closed-Loop Fair Audit Benchmark for Epistasis Track 1 (v7.3-HCS-SoftSat):
Addresses EVERY P0/P1/P2 finding from epistasis_track1_v73_fair_audit_feedback.md:
  1. [P0] Same split, same grid, equal-capacity + SoftSatMono ablation across ALL 5 extrap tasks:
          v7.0+SM, v7.0+SoftSat, v7.2+SM, v7.2+SoftSat, v7.3-HCS-SoftSat,
          GE-ENet+SoftSat, MAVE-NN-Fixed+SoftSat (5 seeds 200..204).
  2. [P0] Unified y_tr_norm target scale for SmoothMono / SoftSatMono across EVERY model
          (eliminates t_scale^2 smoothing asymmetry flagged in prior audit).
  3. [P1] PhoQ-B grid lower bound extended leftward (fixes v7.0 idx0=5/5 saturation).
  4. [P1] Regression check on all 5 random interpolation (-A) tasks (5 seeds 100..104)
          including NDCG@100 to verify SoftSatMono does not suppress high-fitness spikes.
  5. [P1 Bonus] Frozen closed-book check on unseen MPSA 5'ss RNA (L=8, q=4, 3 seeds 100..102).
  6. Note: v7.3 g-block is a surrogate monotone update (L2 linear-tail QP) guarded by
           exact Huber+SoftSat unified objective acceptance check J_H.
"""
import os as _os, sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
for _p in [str(_ROOT / "solvers"), str(_ROOT / "scripts")]:
    if _p not in _sys.path: _sys.path.insert(0, _p)
DATA_DIR = _Path(_os.environ.get("EPISTASIS_DATA_DIR", str(_ROOT / "data")))

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel

warnings.filterwarnings("ignore")

from v70_qary_solver import (
    QarySparseEpiCensSolver,
    fit_smooth_monotone_cv,
    predict_smooth_linear_tail_monotone,
)
from v72_solver import (
    fit_v72_cv,
    fit_v70_same_grid_cv,
    predict_v72,
    CANONICAL_6PT_GRID,
)
from v73_softsat_solver import (
    fit_v73_cv,
    predict_v73,
    predict_softsat_monotone,
)
from benchmark_v70_real_gb1_and_qary import (
    load_real_gb1,
    fit_qary_fair_ge_cv,
    predict_qary_ge_softplus,
)
from benchmark_v72_full_fair import (
    fit_qary_mavenn_fixed_cv,
    predict_qary_mavenn_fixed,
)
from benchmark_v6_upgraded_vs_top_ge import compute_auroc


def compute_ndcg_at_k(y_true, y_pred, k=100):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    k = min(k, len(y_true))
    if k <= 0:
        return 0.0
    # Shift gains to non-negative for standard NDCG
    shift = float(np.min(y_true))
    gains = y_true - shift
    order_p = np.argsort(-y_pred)[:k]
    order_t = np.argsort(-y_true)[:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains[order_p] * discounts))
    idcg = float(np.sum(gains[order_t] * discounts))
    return dcg / idcg if idcg > 1e-12 else 0.0


def predict_v72_softsat(mdl, solver, X_new, X_csr_new=None, tau_L=0.5, tau_R=0.5):
    X_csr = X_csr_new if X_csr_new is not None else solver._build_obs_csr(X_new)
    th0, th1, th2 = mdl["theta"]
    phi = th0 + X_csr @ np.concatenate([th1.ravel(), th2.ravel()])
    z = (phi - mdl["x_mu"]) / mdl["x_sd"]
    return predict_softsat_monotone(mdl["g"], z, tau_L=tau_L, tau_R=tau_R)


def eval_grid_audit(label, idxs, n_pts):
    c0 = sum(1 for i in idxs if i == 0)
    c1 = sum(1 for i in idxs if i == n_pts - 1)
    sat = " *** SATURATED ***" if (c0 >= 4 or c1 >= 4) else ""
    print(f"  Grid-audit {label:18s}: {idxs} (idx0={c0}/{len(idxs)}, idx{n_pts-1}={c1}/{len(idxs)}){sat}", flush=True)


def run_extrap_p0(name, solver, X_int, hd, y, func_mask, y_min, split_fn, grid, seeds=range(200, 205), tau=0.5, run_external=True):
    X_all_csr = solver._build_obs_csr(X_int)
    d1 = solver.L * (solver.q - 1)
    methods = [
        "v7.0+SM",
        "v7.0+SoftSat",
        "v7.2+SM",
        "v7.2+SoftSat",
        "v7.3-HCS-SoftSat",
    ]
    if run_external:
        methods += ["GE-ENet+SoftSat", "MAVE-NN+SoftSat"]

    res = {m: {"dt": [], "rmse_unc": [], "rmse_clp": [], "sp": [], "auroc": [], "ndcg": []} for m in methods}
    gidx_70, gidx_72, gidx_73 = [], [], []

    for seed in seeds:
        tr_mask = split_fn(seed, hd, y)
        te_mask = ~tr_mask
        X_tr, y_tr = X_int[tr_mask], y[tr_mask]
        X_te, y_te = X_int[te_mask], y[te_mask]
        X_tr_csr = X_all_csr[tr_mask]
        X_te_csr = X_all_csr[te_mask]

        cens_tr = y_tr <= y_min + 1e-6
        has_cens = bool(np.any(cens_tr))
        wt_in_tr = np.where(hd[tr_mask] == 0)[0]
        y_wt = float(y_tr[wt_in_tr[0]]) if len(wt_in_tr) > 0 else 0.0
        t_scale = max(float(np.std(y_tr[~cens_tr])), 0.1)
        y_tr_n = (y_tr - y_wt) / t_scale
        y_min_n = (y_min - y_wt) / t_scale

        unc_te = y_te > y_min + 1e-6
        f_te = func_mask[te_mask]

        def rec(m, dt, yp):
            res[m]["dt"].append(dt)
            res[m]["rmse_unc"].append(float(np.sqrt(np.mean((yp[unc_te] - y_te[unc_te]) ** 2))))
            res[m]["rmse_clp"].append(float(np.sqrt(np.mean((np.maximum(yp, y_min) - y_te) ** 2))))
            res[m]["sp"].append(float(spearmanr(y_te, yp).statistic))
            res[m]["auroc"].append(compute_auroc(f_te, yp))
            res[m]["ndcg"].append(compute_ndcg_at_k(y_te, yp, k=100))

        # v7.0
        t0 = time.perf_counter()
        m70 = fit_v70_same_grid_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, grid=grid)
        dt70 = (time.perf_counter() - t0) * 1000.0
        gidx_70.append(grid.index(m70["cfg"]) if m70.get("cfg") in grid else -1)
        yp70_sm = predict_v72(m70, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        yp70_ss = predict_v72_softsat(m70, solver, X_te, X_csr_new=X_te_csr, tau_L=tau, tau_R=tau) * t_scale + y_wt
        rec("v7.0+SM", dt70, yp70_sm)
        rec("v7.0+SoftSat", dt70, yp70_ss)

        # v7.2
        t0 = time.perf_counter()
        m72 = fit_v72_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid)
        dt72 = (time.perf_counter() - t0) * 1000.0
        gidx_72.append(grid.index(m72["cfg"]) if m72.get("cfg") in grid else -1)
        yp72_sm = predict_v72(m72, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        yp72_ss = predict_v72_softsat(m72, solver, X_te, X_csr_new=X_te_csr, tau_L=tau, tau_R=tau) * t_scale + y_wt
        rec("v7.2+SM", dt72, yp72_sm)
        rec("v7.2+SoftSat", dt72, yp72_ss)

        # v7.3-HCS-SoftSat
        t0 = time.perf_counter()
        m73 = fit_v73_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_L=tau, tau_R=tau)
        dt73 = (time.perf_counter() - t0) * 1000.0
        gidx_73.append(grid.index(m73["cfg"]) if m73.get("cfg") in grid else -1)
        yp73 = predict_v73(m73, solver, X_te, X_csr_new=X_te_csr) * t_scale + y_wt
        rec("v7.3-HCS-SoftSat", dt73, yp73)

        if run_external:
            # GE-ENet + SoftSatMono (fit strictly on y_tr_n!)
            t0 = time.perf_counter()
            ge_mdl, _ = fit_qary_fair_ge_cv(X_tr_csr, y_tr_n, d1, "softplus_enet", y_min_n, seed + 2500)
            yp_ge_tr = predict_qary_ge_softplus(ge_mdl, X_tr_csr, y_min_n)
            yp_ge_te = predict_qary_ge_softplus(ge_mdl, X_te_csr, y_min_n)
            mu_e, sd_e = float(np.mean(yp_ge_tr)), max(float(np.std(yp_ge_tr)), 1e-3)
            g_en, _ = fit_smooth_monotone_cv((yp_ge_tr - mu_e) / sd_e, y_tr_n, seed=seed + 777, y_min=(y_min_n if has_cens else None), k_folds=5)
            yp_en_ss = predict_softsat_monotone(g_en, (yp_ge_te - mu_e) / sd_e, tau_L=tau, tau_R=tau) * t_scale + y_wt
            rec("GE-ENet+SoftSat", (time.perf_counter() - t0) * 1000.0, yp_en_ss)

            # MAVE-NN-Fixed + SoftSatMono (fit strictly on y_tr_n!)
            t0 = time.perf_counter()
            nn_mdl, _ = fit_qary_mavenn_fixed_cv(X_tr_csr, y_tr_n, d1, (y_min_n if has_cens else -1e9), seed + 3000)
            yp_nn_tr = predict_qary_mavenn_fixed(nn_mdl, X_tr_csr)
            yp_nn_te = predict_qary_mavenn_fixed(nn_mdl, X_te_csr)
            mu_n, sd_n = float(np.mean(yp_nn_tr)), max(float(np.std(yp_nn_tr)), 1e-3)
            g_nn, _ = fit_smooth_monotone_cv((yp_nn_tr - mu_n) / sd_n, y_tr_n, seed=seed + 777, y_min=(y_min_n if has_cens else None), k_folds=5)
            yp_nn_ss = predict_softsat_monotone(g_nn, (yp_nn_te - mu_n) / sd_n, tau_L=tau, tau_R=tau) * t_scale + y_wt
            rec("MAVE-NN+SoftSat", (time.perf_counter() - t0) * 1000.0, yp_nn_ss)

    print(f"\n=== {name} (seeds {list(seeds)[0]}..{list(seeds)[-1]}, n={len(seeds)}) ===", flush=True)
    eval_grid_audit("v7.0", gidx_70, len(grid))
    eval_grid_audit("v7.2", gidx_72, len(grid))
    eval_grid_audit("v7.3", gidx_73, len(grid))
    print(f"{'Method':18s} | {'ms':>7s} | {'RMSE_unc':>13s} | {'RMSE_clp':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
    print("-" * 105, flush=True)
    for m in methods:
        s = res[m]
        print(f"{m:18s} | {np.mean(s['dt']):7.1f} | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['rmse_clp']):.4f}±{np.std(s['rmse_clp']):.4f} | "
              f"{np.mean(s['sp']):.4f}±{np.std(s['sp']):.4f} | "
              f"{np.mean(s['auroc']):.4f}±{np.std(s['auroc']):.4f} | "
              f"{np.mean(s['ndcg']):.4f}±{np.std(s['ndcg']):.4f}", flush=True)
    for base in methods:
        if base == "v7.3-HCS-SoftSat":
            continue
        d_arr = np.asarray(res["v7.3-HCS-SoftSat"]["rmse_clp"]) - np.asarray(res[base]["rmse_clp"])
        if len(d_arr) >= 2 and np.std(d_arr) > 0:
            pc = float(ttest_rel(res["v7.3-HCS-SoftSat"]["rmse_clp"], res[base]["rmse_clp"]).pvalue)
        else:
            pc = float("nan")
        dn = float(np.mean(res["v7.3-HCS-SoftSat"]["ndcg"]) - np.mean(res[base]["ndcg"]))
        d_str = ",".join(f"{x:+.4f}" for x in d_arr)
        print(f"  Paired (v7.3 - {base:16s}): RMSE_clp {np.mean(d_arr):+.4f} (p={pc:.3g}, [{d_str}]) | NDCG@100 {dn:+.4f}", flush=True)


def load_trpb():
    df = pd.read_csv(str(DATA_DIR / "trpb_4site.csv"))
    df = df[~df["imputed"]].reset_index(drop=True)
    wt = "VFVS"; aa = "ACDEFGHIKLMNPQRSTVWY"
    X = np.zeros((len(df), 4), dtype=np.int32)
    seqs = df["sequence"].astype(str).tolist()
    for pos in range(4):
        mp = {wt[pos]: 0}; idx = 1
        for ch in aa:
            if ch != wt[pos]: mp[ch] = idx; idx += 1
        X[:, pos] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    y = np.log10(np.maximum(df["fitness"].to_numpy(dtype=np.float64), 1e-3))
    act = df["active"].to_numpy(dtype=bool)
    return X, hd, y, act, -3.0


def load_phoq():
    df = pd.read_excel(str(DATA_DIR / "PhoQ.xlsx"))
    aa_col = [c for c in df.columns if "AA" in str(c) or "seq" in str(c).lower() or "Var" in str(c)][0]
    y_col = [c for c in df.columns if "fit" in str(c).lower()][0]
    seqs = df[aa_col].astype(str).tolist()
    y_raw = df[y_col].to_numpy(dtype=np.float64)
    wt = "AVST"; aa = "ACDEFGHIKLMNPQRSTVWY"
    X = np.zeros((len(seqs), 4), dtype=np.int32)
    for pos in range(4):
        mp = {wt[pos]: 0}; idx = 1
        for ch in aa:
            if ch != wt[pos]: mp[ch] = idx; idx += 1
        X[:, pos] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    y = np.log10(np.maximum(y_raw, 1e-3))
    act = y_raw > 0.01
    return X, hd, y, act, -3.0


def load_dhfr():
    df = pd.read_csv(str(DATA_DIR / "dhfr.csv"))
    wt = "GCCGATCTC"; seqs = df["sequence"].astype(str).tolist()
    y = df["fitness"].to_numpy(dtype=np.float64)
    X = np.zeros((len(seqs), 9), dtype=np.int32)
    for pos in range(9):
        mp = {wt[pos]: 0}; idx = 1
        for ch in "ACGT":
            if ch != wt[pos]: mp[ch] = idx; idx += 1
        X[:, pos] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    wt_idx = int(np.where(hd == 0)[0][0])
    return X, hd, y, y > 0.0, -1.2, wt_idx


def load_ribo():
    df = pd.read_csv(str(DATA_DIR / "ribozyme.csv"))
    seqs = df["sequence"].astype(str).tolist()
    hdv = df["hdv_fitness"].to_numpy(dtype=np.float64)
    ref_idx = int(np.argmax(hdv)); ref = seqs[ref_idx]
    X = np.zeros((len(seqs), 14), dtype=np.int32)
    for pos in range(14):
        X[:, pos] = [0 if s[pos] == ref[pos] else 1 for s in seqs]
    hd = np.sum(X != 0, axis=1)
    y = np.log10(np.maximum(hdv, 1e-4))
    return X, hd, y, hdv > 0.01, -4.0, ref_idx


def load_mpsa(path):
    df = pd.read_csv(path)
    seqs = df["x"].astype(str).tolist()
    y = df["y"].to_numpy(dtype=np.float64)
    # Remove invariant position 3 (G) -> 8 variable RNA sites
    var_pos = [p for p in range(len(seqs[0])) if len({s[p] for s in seqs}) > 1]
    ref = seqs[0]
    X = np.zeros((len(seqs), len(var_pos)), dtype=np.int32)
    for i, pos in enumerate(var_pos):
        mp = {ref[pos]: 0}; idx = 1
        for ch in sorted({s[pos] for s in seqs}):
            if ch != ref[pos]: mp[ch] = idx; idx += 1
        X[:, i] = [mp[s[pos]] for s in seqs]
    hd = np.sum(X != 0, axis=1)
    act = y > float(np.median(y))
    return X, hd, y, act, -9.0, len(var_pos)


if __name__ == "__main__":
    print("=========================================================================", flush=True)
    print("PART 1 (P0): UNIFIED SAME-SPLIT + SOFTSATMONO ABLATION (5 EXTRAP TASKS)", flush=True)
    print("=========================================================================", flush=True)

    RIBO_GRID = [
        (0.5, 2.5, 0.5, 0.0, 0.10), (1.5, 7.5, 1.5, 0.5, 0.20), (4.0, 20.0, 3.0, 1.5, 0.20),
        (10.0, 50.0, 6.0, 3.0, 0.30), (25.0, 125.0, 12.0, 6.0, 0.50), (60.0, 300.0, 25.0, 12.0, 0.50),
    ]
    # Extended leftward PhoQ-B grid so v7.0 is NOT saturated at idx0=5/5
    PHOQ_EXT_GRID = [
        (0.15, 0.75, 0.15, 0.0, 0.05),
        (0.40, 2.00, 0.40, 0.0, 0.10),
    ] + list(CANONICAL_6PT_GRID)

    def split_4site_b(seed, hd, y):
        rng = np.random.default_rng(seed)
        return (hd == 0) | (hd == 1) | ((hd == 2) & (rng.random(len(y)) < 0.28))

    X_r, hd_r, y_r, act_r, ymin_r, ref_r = load_ribo()
    def split_ribo_b(seed, hd, y):
        rng = np.random.default_rng(seed)
        pool = np.where(hd <= 4)[0]; rest = pool[pool != ref_r]
        idx = np.concatenate([[ref_r], rng.choice(rest, size=799, replace=False)])
        m = np.zeros(len(y), dtype=bool); m[idx] = True; return m
    run_extrap_p0("P0-1: Ribozyme-HDV-B (k<=4 -> k>=5)", QarySparseEpiCensSolver(14, 2), X_r, hd_r, y_r, act_r, ymin_r, split_ribo_b, RIBO_GRID, run_external=True)

    X_d, hd_d, y_d, act_d, ymin_d, wt_d = load_dhfr()
    def split_dhfr_b(seed, hd, y):
        rng = np.random.default_rng(seed)
        pool = np.where(hd <= 3)[0]; rest = pool[pool != wt_d]
        idx = np.concatenate([[wt_d], rng.choice(rest, size=999, replace=False)])
        m = np.zeros(len(y), dtype=bool); m[idx] = True; return m
    run_extrap_p0("P0-2: DHFR-B (k<=3 -> k>=4, Canonical)", QarySparseEpiCensSolver(9, 4), X_d, hd_d, y_d, act_d, ymin_d, split_dhfr_b, CANONICAL_6PT_GRID, run_external=True)

    X_g, hd_g, y_g, fit_g, _ = load_real_gb1()
    run_extrap_p0("P0-3: GB1-B (k<=2 -> k=3,4, rate=0.28)", QarySparseEpiCensSolver(4, 20), X_g, hd_g, y_g, fit_g > 0.01, -3.0, split_4site_b, CANONICAL_6PT_GRID, run_external=True)

    X_t, hd_t, y_t, act_t, ymin_t = load_trpb()
    run_extrap_p0("P0-4: TrpB-B (k<=2 -> k=3,4, rate=0.28)", QarySparseEpiCensSolver(4, 20), X_t, hd_t, y_t, act_t, ymin_t, split_4site_b, CANONICAL_6PT_GRID, run_external=True)

    X_p, hd_p, y_p, act_p, ymin_p = load_phoq()
    run_extrap_p0("P0-5: PhoQ-B (k<=2 -> k=3,4, Extended Grid)", QarySparseEpiCensSolver(4, 20), X_p, hd_p, y_p, act_p, ymin_p, split_4site_b, PHOQ_EXT_GRID, run_external=True)

    print("\n=========================================================================", flush=True)
    print("PART 2 (P1): RANDOM INTERPOLATION (-A) REGRESSION CHECK (5 TASKS)", flush=True)
    print("=========================================================================", flush=True)

    def make_rand_split(n_tr):
        def _sp(seed, hd, y):
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(y), size=n_tr, replace=False)
            m = np.zeros(len(y), dtype=bool); m[idx] = True; return m
        return _sp

    run_extrap_p0("P1-1: GB1-A (~1% random)", QarySparseEpiCensSolver(4, 20), X_g, hd_g, y_g, fit_g > 0.01, -3.0, make_rand_split(1500), CANONICAL_6PT_GRID, seeds=range(100, 105), run_external=False)
    TRPB_A_GRID = list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]
    run_extrap_p0("P1-2: TrpB-A (~1% random)", QarySparseEpiCensSolver(4, 20), X_t, hd_t, y_t, act_t, ymin_t, make_rand_split(1500), TRPB_A_GRID, seeds=range(100, 105), run_external=False)
    run_extrap_p0("P1-3: PhoQ-A (~1% random)", QarySparseEpiCensSolver(4, 20), X_p, hd_p, y_p, act_p, ymin_p, make_rand_split(1400), CANONICAL_6PT_GRID, seeds=range(100, 105), run_external=False)
    run_extrap_p0("P1-4: DHFR-A (n=1500 random)", QarySparseEpiCensSolver(9, 4), X_d, hd_d, y_d, act_d, ymin_d, make_rand_split(1500), CANONICAL_6PT_GRID, seeds=range(100, 105), run_external=False)
    run_extrap_p0("P1-5: Ribozyme-HDV-A (5% random)", QarySparseEpiCensSolver(14, 2), X_r, hd_r, y_r, act_r, ymin_r, make_rand_split(820), RIBO_GRID, seeds=range(100, 105), run_external=False)

    mpsa_path = str(DATA_DIR / "mpsa_data.csv.gz")
    if os.path.exists(mpsa_path):
        print("\n=========================================================================", flush=True)
        print("PART 3 (CLOSED-BOOK UNSEEN HOLDOUT): MPSA 5'ss RNA (L=8, q=4, 3 seeds)", flush=True)
        print("=========================================================================", flush=True)
        X_m, hd_m, y_m, act_m, ymin_m, Lm = load_mpsa(mpsa_path)
        run_extrap_p0("HOLDOUT: MPSA 5'ss RNA (n=1500)", QarySparseEpiCensSolver(Lm, 4), X_m, hd_m, y_m, act_m, ymin_m, make_rand_split(1500), CANONICAL_6PT_GRID, seeds=range(100, 103), run_external=False)

    print("\nDONE CLOSED-LOOP BENCHMARK.", flush=True)
