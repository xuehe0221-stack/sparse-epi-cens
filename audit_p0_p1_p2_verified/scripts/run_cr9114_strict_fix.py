"""
Strict-protocol verification for CR9114-H3 P1-1 (Drop-Floor vs Naive-Uncensored vs HierEpi-Tobit)
and P2-2 (Epistasis Parameter Shift with dual variance-share & strict sign-flip decomposition).
Matches run_new_5datasets_fair_benchmark.py lines 173-177 & 424-442 verbatim.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BUNDLE_ROOT = Path(__file__).resolve().parents[2]
PACK_ROOT = BUNDLE_ROOT / "code_and_lean4"
BASE = BUNDLE_ROOT / "audit_p0_p1_p2_verified"
for p in (str(PACK_ROOT / "scripts"), str(PACK_ROOT / "solvers")):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_new_5datasets_fair_benchmark as new5
new5.DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(BUNDLE_ROOT / "data")))

from v70_qary_solver import QarySparseEpiCensSolver
from v75_hier_solver import fit_v75_hier_auto_cv, predict_v75
from benchmark_v6_upgraded_vs_top_ge import compute_auroc
from benchmark_v743_unified_fair import compute_ndcg_at_k

BIN_GRID = [
    (0.05, 0.25, 0.05, 0.0, 0.05),
    (0.15, 0.75, 0.15, 0.0, 0.10),
    (0.5, 2.5, 0.5, 0.0, 0.10),
    (1.5, 7.5, 1.5, 0.5, 0.20),
    (4.0, 20.0, 3.0, 1.5, 0.20),
    (10.0, 50.0, 6.0, 3.0, 0.30),
    (25.0, 125.0, 12.0, 6.0, 0.50),
    (60.0, 300.0, 25.0, 12.0, 0.50),
]


def sp_cr9114(seed, hd, y):
    rng = np.random.default_rng(seed)
    wt_idx = np.where(hd == 0)[0]
    pool = np.where((hd >= 1) & (hd <= 4))[0]
    tr_idx = np.concatenate([wt_idx, rng.choice(pool, size=799, replace=False)])
    tr = np.zeros(len(y), dtype=bool)
    tr[tr_idx] = True
    te = hd >= 5
    return tr, te


def extract_w1_w2_shares(model, solver, X_tr, X_tr_csr):
    _, th1, th2 = model["theta"]
    w1 = np.asarray(th1, dtype=np.float64).ravel()
    w2 = np.asarray(th2, dtype=np.float64).ravel()
    d1 = solver.L * (solver.q - 1)
    mu1, mu2 = float(model["hier_mu"][0]), float(model["hier_mu"][1])
    X1 = X_tr_csr[:, :d1]
    X2 = X_tr_csr[:, d1:]
    # Deviation contributions (Model 1 definition)
    f1_dev = np.asarray(X1.dot(w1)).ravel()
    f2_dev = np.asarray(X2.dot(w2)).ravel()
    v1_dev = float(np.var(f1_dev))
    v2_dev = float(np.var(f2_dev))
    dev_share = v2_dev / max(v1_dev + v2_dev, 1e-12)
    # Total contributions including global hierarchical priors mu1*k1, mu2*k2 (Model 2 definition)
    k1 = np.sum(X_tr != 0, axis=1).astype(np.float64)
    k2 = 0.5 * k1 * (k1 - 1.0)
    f1_tot = f1_dev + mu1 * k1
    f2_tot = f2_dev + mu2 * k2
    v1_tot = float(np.var(f1_tot))
    v2_tot = float(np.var(f2_tot))
    tot_share = v2_tot / max(v1_tot + v2_tot, 1e-12)
    return {
        "w2": w2,
        "epi_var_share": round(dev_share, 4),
        "epi_var_share_total": round(tot_share, 4),
        "w2_l2_norm": round(float(np.linalg.norm(w2)), 4),
        "mu1": round(mu1, 4),
        "mu2": round(mu2, 4),
    }


def compare_w2(w_ref, w_alt):
    sp = float(spearmanr(w_ref, w_alt).statistic)
    if not np.isfinite(sp):
        sp = 0.0
    l2_ratio = float(np.linalg.norm(w_alt) / max(np.linalg.norm(w_ref), 1e-12))
    out = {
        "spearman_w2": round(sp, 4),
        "l2_ratio_alt_over_ref": round(l2_ratio, 4),
    }
    for K in (20, 50):
        idx_ref = set(np.argsort(-np.abs(w_ref))[:K].tolist())
        idx_alt = set(np.argsort(-np.abs(w_alt))[:K].tolist())
        inter = len(idx_ref & idx_alt)
        union = len(idx_ref | idx_alt)
        jacc = inter / max(union, 1)
        top_ref = np.argsort(-np.abs(w_ref))[:K]
        zeroed = 0
        flips = 0
        nz_both = 0
        for idx in top_ref:
            r, a = float(w_ref[idx]), float(w_alt[idx])
            if abs(a) <= 1e-8:
                zeroed += 1
            elif abs(r) > 1e-8:
                nz_both += 1
                if r * a < 0:
                    flips += 1
        out[f"top{K}_jaccard"] = round(jacc, 4)
        out[f"top{K}_overlap_count"] = inter
        out[f"top{K}_sign_flip_rate"] = round(flips / max(nz_both, 1), 4)
        out[f"top{K}_zeroed_frac"] = round(zeroed / K, 4)
    return out


def main():
    X, hd, y, act, ymin = new5.load_cr9114_h3()
    solver = QarySparseEpiCensSolver(16, 2)
    X_all_csr = solver._build_obs_csr(X)
    seeds = (100, 101, 102)

    p1_records = {m: [] for m in ("Floor-Only (Trivial)", "Drop-Floor", "Naive-Uncensored", "HierEpi-Tobit (v7.5)")}
    p2_per_seed = []

    for seed in seeds:
        tr, te = sp_cr9114(seed, hd, y)
        X_tr, y_tr = X[tr], y[tr]
        X_te, y_te = X[te], y[te]
        X_tr_csr = X_all_csr[tr]
        act_te = act[te]
        cens_tr = y_tr <= ymin + 1e-6
        unc_te = y_te > ymin + 1e-6

        wt_in_tr = np.where(hd[tr] == 0)[0]
        y_wt = float(y_tr[wt_in_tr[0]]) if len(wt_in_tr) > 0 else float(np.mean(y_tr))
        t_scale = max(float(np.std(y_tr[~cens_tr])) if np.sum(~cens_tr) > 5 else float(np.std(y_tr)), 0.1)
        y_tr_n = (y_tr - y_wt) / t_scale
        y_min_n = (ymin - y_wt) / t_scale

        def eval_pred(name, yp, dt, n_kept):
            yp_clp = np.maximum(yp, ymin)
            p1_records[name].append({
                "seed": seed,
                "n_train_kept": int(n_kept),
                "fit_time_sec": float(dt),
                "rmse_clp": float(np.sqrt(np.mean((yp_clp - y_te) ** 2))),
                "rmse_unc": float(np.sqrt(np.mean((yp[unc_te] - y_te[unc_te]) ** 2))),
                "spearman": float(spearmanr(y_te, yp).statistic) if np.std(yp) > 1e-12 else 0.0,
                "auroc": float(compute_auroc(act_te, yp)),
                "ndcg100": float(compute_ndcg_at_k(y_te, yp, k=100)),
            })

        # 1. Floor-Only
        eval_pred("Floor-Only (Trivial)", np.full(len(y_te), ymin), 0.0, len(y_tr))

        # 2. HierEpi-Tobit (exact original protocol)
        t0 = time.perf_counter()
        m_tobit = fit_v75_hier_auto_cv(
            solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600,
            k_folds=5, n_outer=2, grid=BIN_GRID, tau_softsat=0.5
        )
        dt_tobit = time.perf_counter() - t0
        yp_tobit = predict_v75(m_tobit, solver, X_te) * t_scale + y_wt
        eval_pred("HierEpi-Tobit (v7.5)", yp_tobit, dt_tobit, len(y_tr))

        # 3. Naive-Uncensored (real y_min_n, cens_tr = all False)
        t0 = time.perf_counter()
        m_naive = fit_v75_hier_auto_cv(
            solver, X_tr, y_tr_n, np.zeros_like(cens_tr, dtype=bool), y_min_n, seed + 600,
            k_folds=5, n_outer=2, grid=BIN_GRID, tau_softsat=0.5
        )
        dt_naive = time.perf_counter() - t0
        yp_naive = predict_v75(m_naive, solver, X_te) * t_scale + y_wt
        eval_pred("Naive-Uncensored", yp_naive, dt_naive, len(y_tr))

        # 4. Drop-Floor (same y_wt, t_scale, real y_min_n, only uncensored rows)
        keep = ~cens_tr
        t0 = time.perf_counter()
        m_drop = fit_v75_hier_auto_cv(
            solver, X_tr[keep], y_tr_n[keep], np.zeros(int(keep.sum()), dtype=bool), y_min_n, seed + 600,
            k_folds=5, n_outer=2, grid=BIN_GRID, tau_softsat=0.5
        )
        dt_drop = time.perf_counter() - t0
        yp_drop = predict_v75(m_drop, solver, X_te) * t_scale + y_wt
        eval_pred("Drop-Floor", yp_drop, dt_drop, int(keep.sum()))

        # P2-2 Extraction
        d_tobit = extract_w1_w2_shares(m_tobit, solver, X_tr, X_tr_csr)
        d_drop = extract_w1_w2_shares(m_drop, solver, X_tr, X_tr_csr)
        d_naive = extract_w1_w2_shares(m_naive, solver, X_tr, X_tr_csr)

        sh_drop = compare_w2(d_tobit["w2"], d_drop["w2"])
        sh_naive = compare_w2(d_tobit["w2"], d_naive["w2"])

        p2_per_seed.append({
            "dataset": "CR9114-H3",
            "seed": seed,
            "n_pairwise_params": len(d_tobit["w2"]),
            "train_floor_frac": round(float(cens_tr.mean()), 4),
            "hier_tobit": {k: v for k, v in d_tobit.items() if k != "w2"},
            "drop_floor": {k: v for k, v in d_drop.items() if k != "w2"},
            "naive_uncensored": {k: v for k, v in d_naive.items() if k != "w2"},
            "shift_drop_floor_vs_tobit": sh_drop,
            "shift_naive_unc_vs_tobit": sh_naive,
        })
        print(f"Seed {seed}: Tobit={p1_records['HierEpi-Tobit (v7.5)'][-1]['rmse_clp']:.4f} "
              f"Naive={p1_records['Naive-Uncensored'][-1]['rmse_clp']:.4f} "
              f"Drop={p1_records['Drop-Floor'][-1]['rmse_clp']:.4f} "
              f"| P2-2 drop_sp={sh_drop['spearman_w2']} naive_sp={sh_naive['spearman_w2']} "
              f"naive_j20={sh_naive['top20_jaccard']}")

    # Aggregate P1-1
    p1_summary = []
    for m, rows in p1_records.items():
        p1_summary.append({
            "dataset": "CR9114-H3",
            "method": m,
            "n_seeds": len(rows),
            "n_train_kept_mean": float(np.mean([r["n_train_kept"] for r in rows])),
            "fit_time_sec_mean": round(float(np.mean([r["fit_time_sec"] for r in rows])), 3),
            "rmse_clp_mean": round(float(np.mean([r["rmse_clp"] for r in rows])), 6),
            "rmse_clp_std": round(float(np.std([r["rmse_clp"] for r in rows], ddof=0)), 6),
            "rmse_unc_mean": round(float(np.mean([r["rmse_unc"] for r in rows])), 6),
            "rmse_unc_std": round(float(np.std([r["rmse_unc"] for r in rows], ddof=0)), 6),
            "spearman_mean": round(float(np.mean([r["spearman"] for r in rows])), 6),
            "spearman_std": round(float(np.std([r["spearman"] for r in rows], ddof=0)), 6),
            "auroc_mean": round(float(np.mean([r["auroc"] for r in rows])), 6),
            "auroc_std": round(float(np.std([r["auroc"] for r in rows], ddof=0)), 6),
            "ndcg100_mean": round(float(np.mean([r["ndcg100"] for r in rows])), 6),
            "ndcg100_std": round(float(np.std([r["ndcg100"] for r in rows], ddof=0)), 6),
        })

    # Aggregate P2-2
    p2_summary = {
        "dataset": "CR9114-H3",
        "n_seeds": len(p2_per_seed),
        "train_floor_frac": round(float(np.mean([r["train_floor_frac"] for r in p2_per_seed])), 4),
        "epi_var_share_tobit": round(float(np.mean([r["hier_tobit"]["epi_var_share"] for r in p2_per_seed])), 4),
        "epi_var_share_drop_floor": round(float(np.mean([r["drop_floor"]["epi_var_share"] for r in p2_per_seed])), 4),
        "epi_var_share_naive_unc": round(float(np.mean([r["naive_uncensored"]["epi_var_share"] for r in p2_per_seed])), 4),
        "epi_var_share_total_tobit": round(float(np.mean([r["hier_tobit"]["epi_var_share_total"] for r in p2_per_seed])), 4),
        "epi_var_share_total_drop_floor": round(float(np.mean([r["drop_floor"]["epi_var_share_total"] for r in p2_per_seed])), 4),
        "epi_var_share_total_naive_unc": round(float(np.mean([r["naive_uncensored"]["epi_var_share_total"] for r in p2_per_seed])), 4),
        "drop_floor_vs_tobit_spearman_w2": round(float(np.mean([r["shift_drop_floor_vs_tobit"]["spearman_w2"] for r in p2_per_seed])), 4),
        "drop_floor_vs_tobit_top20_jaccard": round(float(np.mean([r["shift_drop_floor_vs_tobit"]["top20_jaccard"] for r in p2_per_seed])), 4),
        "drop_floor_vs_tobit_top50_jaccard": round(float(np.mean([r["shift_drop_floor_vs_tobit"]["top50_jaccard"] for r in p2_per_seed])), 4),
        "drop_floor_vs_tobit_top20_sign_flip": round(float(np.mean([r["shift_drop_floor_vs_tobit"]["top20_sign_flip_rate"] for r in p2_per_seed])), 4),
        "drop_floor_vs_tobit_top20_zeroed_frac": round(float(np.mean([r["shift_drop_floor_vs_tobit"]["top20_zeroed_frac"] for r in p2_per_seed])), 4),
        "naive_unc_vs_tobit_spearman_w2": round(float(np.mean([r["shift_naive_unc_vs_tobit"]["spearman_w2"] for r in p2_per_seed])), 4),
        "naive_unc_vs_tobit_top20_jaccard": round(float(np.mean([r["shift_naive_unc_vs_tobit"]["top20_jaccard"] for r in p2_per_seed])), 4),
        "naive_unc_vs_tobit_top50_jaccard": round(float(np.mean([r["shift_naive_unc_vs_tobit"]["top50_jaccard"] for r in p2_per_seed])), 4),
        "naive_unc_vs_tobit_top20_sign_flip": round(float(np.mean([r["shift_naive_unc_vs_tobit"]["top20_sign_flip_rate"] for r in p2_per_seed])), 4),
        "naive_unc_vs_tobit_top20_zeroed_frac": round(float(np.mean([r["shift_naive_unc_vs_tobit"]["top20_zeroed_frac"] for r in p2_per_seed])), 4),
    }

    out = {"p1_summary": p1_summary, "p1_per_seed": p1_records, "p2_summary": p2_summary, "p2_per_seed": p2_per_seed}
    with open(BASE / "cr9114_strict_verified.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== P1-1 SUMMARY ===")
    for row in p1_summary:
        print(f"{row['method']:22s}: RMSE_clp={row['rmse_clp_mean']:.4f}+/-{row['rmse_clp_std']:.4f} "
              f"RMSE_unc={row['rmse_unc_mean']:.4f} Sp={row['spearman_mean']:.4f} "
              f"AUROC={row['auroc_mean']:.4f} NDCG@100={row['ndcg100_mean']:.4f}")
    print("\n=== P2-2 SUMMARY ===")
    print(json.dumps(p2_summary, indent=2))


if __name__ == "__main__":
    main()
