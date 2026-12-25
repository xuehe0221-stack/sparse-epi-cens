"""P2-2: Quantitative Epistasis Conclusion Shift Reanalysis (Drop-Floor vs Naive-Uncensored vs HierEpi-Tobit)."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

PACK_ROOT = Path(os.environ.get("EPISTASIS_PACK_ROOT", str(Path(__file__).resolve().parents[2] / "code_and_lean4")))
OUT_ROOT = Path(os.environ.get("EPISTASIS_SPLITS_PREDS_DIR", str(Path(__file__).resolve().parents[2] / "splits_and_predictions")))
UPGRADE_DIR = Path(os.environ.get("EPISTASIS_AUDIT_OUT_DIR", str(Path(__file__).resolve().parents[1])))
DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
DATA_ORIG6 = Path(os.environ.get("EPISTASIS_DATA_ORIG6_DIR", str(DATA_DIR)))

for sub in ("scripts", "solvers"):
    sys.path.insert(0, str(PACK_ROOT / sub))

from v70_qary_solver import QarySparseEpiCensSolver
from v72_solver import CANONICAL_6PT_GRID
from v75_hier_solver import fit_v75_hier_auto_cv
import benchmark_v743_unified_fair as orig6
orig6.DATA_DIR = DATA_ORIG6
import run_new_5datasets_fair_benchmark as new7
new7.DATA_DIR = DATA_DIR


def extract_w1_w2(model_dict, solver):
    _, th1, th2 = model_dict["theta"]
    return np.asarray(th1, dtype=float).ravel(), np.asarray(th2, dtype=float).ravel()


def compare_epistasis(w_ref, w_alt, k_list=(20, 50)):
    abs_ref = np.abs(w_ref)
    abs_alt = np.abs(w_alt)
    sp = float(spearmanr(w_ref, w_alt).statistic) if (np.std(w_ref) > 1e-12 and np.std(w_alt) > 1e-12) else 0.0
    res = {"spearman_w2": round(sp, 4), "l2_ratio_alt_over_ref": round(float(np.linalg.norm(w_alt) / max(np.linalg.norm(w_ref), 1e-12)), 4)}
    for k in k_list:
        kk = min(k, len(w_ref))
        top_ref = set(np.argsort(-abs_ref)[:kk].tolist())
        top_alt = set(np.argsort(-abs_alt)[:kk].tolist())
        inter = top_ref & top_alt
        jacc = len(inter) / max(len(top_ref | top_alt), 1)
        # Sign flip rate on top-k reference interactions (where alt has non-negligible weight)
        idx_ref = np.argsort(-abs_ref)[:kk]
        nz = (np.abs(w_ref[idx_ref]) > 1e-8) & (np.abs(w_alt[idx_ref]) > 1e-8)
        sign_flip = float(np.mean(np.sign(w_ref[idx_ref][nz]) != np.sign(w_alt[idx_ref][nz]))) if np.any(nz) else float("nan")
        zeroed_out = float(np.mean(np.abs(w_alt[idx_ref]) <= 1e-8))
        res[f"top{k}_jaccard"] = round(jacc, 4)
        res[f"top{k}_overlap_count"] = int(len(inter))
        res[f"top{k}_sign_flip_rate"] = round(sign_flip, 4) if np.isfinite(sign_flip) else None
        res[f"top{k}_zeroed_frac"] = round(zeroed_out, 4)
    return res


def analyze_dataset(ds_name, split_prefix, seeds, solver, X, hd, y, y_min, grid):
    X_all_csr = solver._build_obs_csr(X)
    d1 = solver.L * (solver.q - 1)
    per_seed = []

    for seed in seeds:
        sp = json.load(open(OUT_ROOT / "splits" / f"{split_prefix}_seed{seed}.json"))
        tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
        X_tr, y_tr_raw = X[tr_idx], y[tr_idx]
        cens_tr = y_tr_raw <= y_min + 1e-6

        y_wt = float(np.mean(y_tr_raw))
        t_scale = float(np.std(y_tr_raw)) + 1e-8
        y_tr_n = (np.maximum(y_tr_raw, y_min) - y_wt) / t_scale
        y_min_n = (y_min - y_wt) / t_scale

        # Fit HierEpi-Tobit (reference)
        m_ht = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        w1_ht, w2_ht = extract_w1_w2(m_ht, solver)

        # Fit Drop-Floor
        keep = ~cens_tr
        ym_k, ys_k = float(np.mean(y_tr_raw[keep])), max(float(np.std(y_tr_raw[keep])), 1e-6)
        m_df = fit_v75_hier_auto_cv(solver, X_tr[keep], (y_tr_raw[keep] - ym_k) / ys_k,
                                    np.zeros(int(np.sum(keep)), dtype=bool), -1e9,
                                    seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        w1_df, w2_df = extract_w1_w2(m_df, solver)

        # Fit Naive-Uncensored
        m_nu = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, np.zeros(len(y_tr_n), dtype=bool), -1e9,
                                    seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
        w1_nu, w2_nu = extract_w1_w2(m_nu, solver)

        # Pairwise variance share on training support
        X_tr_csr = X_all_csr[tr_idx]
        def epi_share(w1, w2):
            v1 = float(np.var(X_tr_csr[:, :d1].dot(w1)))
            v2 = float(np.var(X_tr_csr[:, d1:].dot(w2)))
            return round(v2 / max(v1 + v2, 1e-12), 4), round(float(np.linalg.norm(w2)), 4)

        sh_ht, n2_ht = epi_share(w1_ht, w2_ht)
        sh_df, n2_df = epi_share(w1_df, w2_df)
        sh_nu, n2_nu = epi_share(w1_nu, w2_nu)

        rec = {
            "dataset": ds_name,
            "seed": seed,
            "n_pairwise_params": int(len(w2_ht)),
            "train_floor_frac": round(float(np.mean(cens_tr)), 4),
            "hier_tobit": {"epi_var_share": sh_ht, "w2_l2_norm": n2_ht, "mu1": round(float(m_ht["hier_mu"][0]), 4), "mu2": round(float(m_ht["hier_mu"][1]), 4)},
            "drop_floor": {"epi_var_share": sh_df, "w2_l2_norm": n2_df, "mu1": round(float(m_df["hier_mu"][0]), 4), "mu2": round(float(m_df["hier_mu"][1]), 4)},
            "naive_uncensored": {"epi_var_share": sh_nu, "w2_l2_norm": n2_nu, "mu1": round(float(m_nu["hier_mu"][0]), 4), "mu2": round(float(m_nu["hier_mu"][1]), 4)},
            "shift_drop_floor_vs_tobit": compare_epistasis(w2_ht, w2_df),
            "shift_naive_unc_vs_tobit": compare_epistasis(w2_ht, w2_nu),
        }
        per_seed.append(rec)
        print(f"  [{ds_name} seed={seed}] DropFloor vs Tobit: Sp={rec['shift_drop_floor_vs_tobit']['spearman_w2']:.3f}, "
              f"Top20-Jacc={rec['shift_drop_floor_vs_tobit']['top20_jaccard']:.3f}, "
              f"SignFlip20={rec['shift_drop_floor_vs_tobit']['top20_sign_flip_rate']}, "
              f"EpiVarShare: Tobit={sh_ht:.3f} vs DropFloor={sh_df:.3f} vs NaiveUnc={sh_nu:.3f}", flush=True)

    # Aggregate 3-seed means
    def mean_key(path):
        vals = []
        for r in per_seed:
            cur = r
            for k in path:
                cur = cur[k]
            if cur is not None:
                vals.append(float(cur))
        return round(float(np.mean(vals)), 4) if vals else None

    agg = {
        "dataset": ds_name,
        "n_seeds": len(seeds),
        "train_floor_frac": mean_key(["train_floor_frac"]),
        "epi_var_share_tobit": mean_key(["hier_tobit", "epi_var_share"]),
        "epi_var_share_drop_floor": mean_key(["drop_floor", "epi_var_share"]),
        "epi_var_share_naive_unc": mean_key(["naive_uncensored", "epi_var_share"]),
        "drop_floor_vs_tobit_spearman_w2": mean_key(["shift_drop_floor_vs_tobit", "spearman_w2"]),
        "drop_floor_vs_tobit_top20_jaccard": mean_key(["shift_drop_floor_vs_tobit", "top20_jaccard"]),
        "drop_floor_vs_tobit_top50_jaccard": mean_key(["shift_drop_floor_vs_tobit", "top50_jaccard"]),
        "drop_floor_vs_tobit_top20_sign_flip": mean_key(["shift_drop_floor_vs_tobit", "top20_sign_flip_rate"]),
        "naive_unc_vs_tobit_spearman_w2": mean_key(["shift_naive_unc_vs_tobit", "spearman_w2"]),
        "naive_unc_vs_tobit_top20_jaccard": mean_key(["shift_naive_unc_vs_tobit", "top20_jaccard"]),
        "naive_unc_vs_tobit_top50_jaccard": mean_key(["shift_naive_unc_vs_tobit", "top50_jaccard"]),
        "naive_unc_vs_tobit_top20_sign_flip": mean_key(["shift_naive_unc_vs_tobit", "top20_sign_flip_rate"]),
    }
    return agg, per_seed


if __name__ == "__main__":
    t0 = time.time()
    print("=== P2-2: Epistasis Conclusion Shift Reanalysis ===", flush=True)
    BIN_GRID = [
        (0.05, 0.25, 0.05, 0.0, 0.05), (0.15, 0.75, 0.15, 0.0, 0.10),
        (0.5, 2.5, 0.5, 0.0, 0.10), (1.5, 7.5, 1.5, 0.5, 0.20), (4.0, 20.0, 3.0, 1.5, 0.20),
        (10.0, 50.0, 6.0, 3.0, 0.30), (25.0, 125.0, 12.0, 6.0, 0.50), (60.0, 300.0, 25.0, 12.0, 0.50),
    ]
    QARY_GRID = [(0.15, 0.75, 0.15, 0.0, 0.10), (0.4, 2.0, 0.4, 0.0, 0.10)] + list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]
    PHOQ_A_GRID = list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]

    summaries, all_seeds = [], []

    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_ORIG6)
    X, hd, y, _, ym = orig6.load_phoq_log1p()
    agg, ps = analyze_dataset("PhoQ-A", "PhoQ-A", (100, 101, 102), QarySparseEpiCensSolver(4, 20), X, hd, y, ym, PHOQ_A_GRID)
    summaries.append(agg); all_seeds += ps

    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
    X, hd, y, _, ym = new7.load_cr9114_h3()
    agg, ps = analyze_dataset("CR9114-H3", "CR9114-H3", (100, 101, 102), QarySparseEpiCensSolver(16, 2), X, hd, y, ym, BIN_GRID)
    summaries.append(agg); all_seeds += ps

    X, hd, y, _, ym = new7.load_dhfr_folA_9nt()
    agg, ps = analyze_dataset("DHFR-folA-9nt", "DHFR-folA-9nt", (200, 201, 202), QarySparseEpiCensSolver(9, 4), X, hd, y, ym, QARY_GRID)
    summaries.append(agg); all_seeds += ps

    out = UPGRADE_DIR / "p2_reanalysis_epistasis_shift.json"
    json.dump({"summary": summaries, "per_seed": all_seeds}, open(out, "w"), indent=2)
    print(f"=== P2-2 DONE in {time.time()-t0:.1f}s -> {out.name} ===", flush=True)
    print(json.dumps(summaries, indent=2), flush=True)
