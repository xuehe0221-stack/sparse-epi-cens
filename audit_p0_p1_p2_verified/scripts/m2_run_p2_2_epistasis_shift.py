"""P2-2: Quantitative reanalysis of how Drop-Floor and Naive-Uncensored distort inferred pairwise epistasis
relative to HierEpi-Tobit (v7.5) on heavily censored landscapes (CR9114-H3, DHFR-folA-9nt, PhoQ-A).
Outputs: p2_reanalysis_epistasis_shift.json
"""
import json
import os
import sys
import time
import platform
from pathlib import Path

PACK_ROOT = Path(os.environ.get("EPISTASIS_PACK_ROOT", str(Path(__file__).resolve().parents[2] / "code_and_lean4")))
DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
SPLITS_DIR = Path(os.environ.get("EPISTASIS_SPLITS_DIR", str(Path(__file__).resolve().parents[2] / "splits_and_predictions" / "splits")))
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
from scipy.stats import spearmanr

from v70_qary_solver import QarySparseEpiCensSolver
from v72_solver import CANONICAL_6PT_GRID
from v75_hier_solver import fit_v75_hier_auto_cv, _hier_basis
from benchmark_v743_unified_fair import load_phoq_log1p
from run_new_5datasets_fair_benchmark import load_cr9114_h3, load_dhfr_folA_9nt

QARY_GRID = [(0.15, 0.75, 0.15, 0.0, 0.10), (0.4, 2.0, 0.4, 0.0, 0.10)] + list(CANONICAL_6PT_GRID) + [(120.0, 600.0, 50.0, 25.0, 0.50)]


def extract_epistasis_profile(mdl, solver, X_eval, X_eval_csr):
    """Extract standardized effective site/pair parameters and variance decomposition."""
    th0, th1, th2 = mdl["theta"]
    mu1, mu2 = float(mdl["hier_mu"][0]), float(mdl["hier_mu"][1])
    x_sd = max(float(mdl["x_sd"]), 1e-8)

    w1_dev = th1.ravel() / x_sd
    w2_dev = th2.ravel() / x_sd
    w1_eff = (mu1 + th1.ravel()) / x_sd
    w2_eff = (mu2 + th2.ravel()) / x_sd

    # Site-pair Frobenius norms (shape: (n_pairs,))
    n_pairs = solver.L * (solver.L - 1) // 2
    m = solver.m
    w2_dev_grp = w2_dev.reshape(n_pairs, m * m)
    w2_eff_grp = w2_eff.reshape(n_pairs, m * m)
    pair_frob_dev = np.linalg.norm(w2_dev_grp, axis=1)
    pair_frob_eff = np.linalg.norm(w2_eff_grp, axis=1)

    # Variance decomposition on X_eval
    d1 = solver.L * m
    k1, k2 = _hier_basis(X_eval)
    phi_add = (mu1 * k1 + X_eval_csr[:, :d1] @ th1.ravel()) / x_sd
    phi_pair = (mu2 * k2 + X_eval_csr[:, d1:] @ th2.ravel()) / x_sd
    phi_pair_dev = (X_eval_csr[:, d1:] @ th2.ravel()) / x_sd
    var_add = float(np.var(phi_add))
    var_pair = float(np.var(phi_pair))
    var_pair_dev = float(np.var(phi_pair_dev))
    var_tot = float(np.var(phi_add + phi_pair)) + 1e-12

    return {
        "mu1_std": mu1 / x_sd,
        "mu2_std": mu2 / x_sd,
        "w1_eff": w1_eff,
        "w2_eff": w2_eff,
        "w2_dev": w2_dev,
        "pair_frob_dev": pair_frob_dev,
        "pair_frob_eff": pair_frob_eff,
        "pair_var_share_total": var_pair / (var_add + var_pair + 1e-12),
        "pair_dev_var_share": var_pair_dev / (var_add + var_pair_dev + 1e-12),
        "l2_ratio_eff": float(np.linalg.norm(w2_eff) / (np.linalg.norm(w1_eff) + 1e-12)),
        "l2_ratio_dev": float(np.linalg.norm(w2_dev) / (np.linalg.norm(w1_dev) + 1e-12)),
        "nnz_w2_dev": int(np.sum(np.abs(w2_dev) > 1e-4)),
    }


def compare_profiles(ref, alt, top_ks=(10, 20)):
    """Compare alt method's inferred pairwise epistasis against ref (HierEpi-Tobit)."""
    out = {}
    for label, v_ref, v_alt in [
        ("eff_w2", ref["w2_eff"], alt["w2_eff"]),
        ("dev_w2", ref["w2_dev"], alt["w2_dev"]),
    ]:
        sp_signed = float(spearmanr(v_ref, v_alt).statistic) if (np.std(v_ref) > 1e-12 and np.std(v_alt) > 1e-12) else 0.0
        sp_abs = float(spearmanr(np.abs(v_ref), np.abs(v_alt)).statistic) if (np.std(np.abs(v_ref)) > 1e-12 and np.std(np.abs(v_alt)) > 1e-12) else 0.0

        # Sign flip rate on active terms (|ref| > 1e-3 and |alt| > 1e-3)
        act_both = (np.abs(v_ref) > 1e-3) & (np.abs(v_alt) > 1e-3)
        sign_flip_active = float(np.mean(np.sign(v_ref[act_both]) != np.sign(v_alt[act_both]))) if np.any(act_both) else float("nan")

        # Top-K overlap & sign flip among reference's Top-K
        top_stats = {}
        for K in top_ks:
            K_eff = min(K, len(v_ref))
            idx_ref = set(np.argsort(-np.abs(v_ref))[:K_eff].tolist())
            idx_alt = set(np.argsort(-np.abs(v_alt))[:K_eff].tolist())
            jacc = len(idx_ref & idx_alt) / float(len(idx_ref | idx_alt))
            idx_ref_arr = np.array(sorted(idx_ref))
            # Sign disagreement on reference's top-K (including zeroing out)
            sf_topk = float(np.mean(np.sign(v_ref[idx_ref_arr]) != np.sign(v_alt[idx_ref_arr])))
            top_stats[f"top{K}_jaccard"] = jacc
            top_stats[f"top{K}_sign_flip_rate"] = sf_topk

        # Spurious epistasis L2 inflation ratio: ||alt - ref||_2 / ||ref||_2
        rel_l2_shift = float(np.linalg.norm(v_alt - v_ref) / (np.linalg.norm(v_ref) + 1e-12))

        out[label] = {
            "spearman_signed": sp_signed,
            "spearman_magnitude": sp_abs,
            "sign_flip_rate_active": sign_flip_active,
            "relative_l2_shift": rel_l2_shift,
            **top_stats,
        }

    # Site-pair level Jaccard (for L>=4)
    n_pairs = len(ref["pair_frob_dev"])
    for K in (5, 10, 20):
        if K < n_pairs:
            pr = set(np.argsort(-ref["pair_frob_dev"])[:K].tolist())
            pa = set(np.argsort(-alt["pair_frob_dev"])[:K].tolist())
            out[f"site_pair_top{K}_jaccard"] = len(pr & pa) / float(len(pr | pa))

    out["delta_pair_var_share_total"] = alt["pair_var_share_total"] - ref["pair_var_share_total"]
    out["delta_pair_dev_var_share"] = alt["pair_dev_var_share"] - ref["pair_dev_var_share"]
    out["alt_pair_var_share_total"] = alt["pair_var_share_total"]
    out["ref_pair_var_share_total"] = ref["pair_var_share_total"]
    out["alt_l2_ratio_dev"] = alt["l2_ratio_dev"]
    out["ref_l2_ratio_dev"] = ref["l2_ratio_dev"]
    return out


def main():
    t0 = time.time()
    print("=== P2-2: Epistasis Shift Reanalysis (Drop-Floor & Naive-Uncensored vs HierEpi-Tobit) ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}", flush=True)

    tasks = [
        ("CR9114-H3", QarySparseEpiCensSolver(16, 2), load_cr9114_h3, (100, 101, 102), QARY_GRID, "Phillips et al. (2021), eLife"),
        ("DHFR-folA-9nt", QarySparseEpiCensSolver(9, 4), load_dhfr_folA_9nt, (200, 201, 202), QARY_GRID, "Papkou et al. (2023), Science"),
        ("PhoQ-A", QarySparseEpiCensSolver(4, 20), load_phoq_log1p, (100, 101, 102), CANONICAL_6PT_GRID, "Podgornaia & Laub (2015), Science"),
    ]

    results = {}
    for ds_name, solver, loader, seeds, grid, citation in tasks:
        X, hd, y, act, y_min = loader()[:5]
        # Subsample 10,000 variants deterministically for fast variance decomposition
        rng_ev = np.random.default_rng(42)
        ev_idx = rng_ev.choice(len(y), min(10000, len(y)), replace=False)
        X_ev = X[ev_idx]
        X_ev_csr = solver._build_obs_csr(X_ev)

        print(f"\n--- {ds_name} ({citation}) | L={solver.L}, q={solver.q}, n_pairs={solver.L*(solver.L-1)//2} ---", flush=True)
        seed_runs = []
        for seed in seeds:
            with open(SPLITS_DIR / f"{ds_name}_seed{seed}.json") as f:
                sp = json.load(f)
            tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
            X_tr, hd_tr, y_tr = X[tr_idx], hd[tr_idx], y[tr_idx]
            cens_tr = y_tr <= (y_min + 1e-6)

            y_wt = float(np.median(y_tr[hd_tr == 0])) if np.any(hd_tr == 0) else float(np.mean(y_tr))
            t_scale = max(float(np.std(y_tr)), 1e-6)
            y_tr_n = (y_tr - y_wt) / t_scale
            y_min_n = (y_min - y_wt) / t_scale

            # 1. HierEpi-Tobit (v7.5)
            m_v75 = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, cens_tr, y_min_n, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
            p_v75 = extract_epistasis_profile(m_v75, solver, X_ev, X_ev_csr)

            # 2. Naive-Uncensored
            m_nv = fit_v75_hier_auto_cv(solver, X_tr, y_tr_n, np.zeros(len(tr_idx), dtype=bool), -1e9, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
            p_nv = extract_epistasis_profile(m_nv, solver, X_ev, X_ev_csr)

            # 3. Drop-Floor
            keep = ~cens_tr
            X_tr_k, hd_tr_k, y_tr_k = X_tr[keep], hd_tr[keep], y_tr[keep]
            y_wt_k = float(np.median(y_tr_k[hd_tr_k == 0])) if np.any(hd_tr_k == 0) else float(np.mean(y_tr_k))
            t_scale_k = max(float(np.std(y_tr_k)), 1e-6)
            y_tr_kn = (y_tr_k - y_wt_k) / t_scale_k
            m_df = fit_v75_hier_auto_cv(solver, X_tr_k, y_tr_kn, np.zeros(int(np.sum(keep)), dtype=bool), -1e9, seed + 600, k_folds=5, n_outer=2, grid=grid, tau_softsat=0.5)
            p_df = extract_epistasis_profile(m_df, solver, X_ev, X_ev_csr)

            cmp_df = compare_profiles(p_v75, p_df)
            cmp_nv = compare_profiles(p_v75, p_nv)

            seed_runs.append({
                "seed": seed,
                "n_train": len(tr_idx),
                "n_kept_drop_floor": int(np.sum(keep)),
                "hier_tobit_summary": {
                    "mu1_std": p_v75["mu1_std"],
                    "mu2_std": p_v75["mu2_std"],
                    "pair_var_share_total": p_v75["pair_var_share_total"],
                    "pair_dev_var_share": p_v75["pair_dev_var_share"],
                    "l2_ratio_dev": p_v75["l2_ratio_dev"],
                    "nnz_w2_dev": p_v75["nnz_w2_dev"],
                },
                "drop_floor_vs_hier_tobit": cmp_df,
                "naive_uncensored_vs_hier_tobit": cmp_nv,
            })

            print(
                f"  [seed={seed}] Drop-Floor vs HierEpi-Tobit: "
                f"dev_w2 Top20-Jaccard={cmp_df['dev_w2']['top20_jaccard']:.3f}, "
                f"Sp_signed={cmp_df['dev_w2']['spearman_signed']:.3f}, "
                f"Top20-SignFlip={cmp_df['dev_w2']['top20_sign_flip_rate']*100:.1f}%, "
                f"RelL2Shift={cmp_df['dev_w2']['relative_l2_shift']:.2f}x | "
                f"Naive vs HierEpi: Top20-Jaccard={cmp_nv['dev_w2']['top20_jaccard']:.3f}, "
                f"Sp_signed={cmp_nv['dev_w2']['spearman_signed']:.3f}, "
                f"Top20-SignFlip={cmp_nv['dev_w2']['top20_sign_flip_rate']*100:.1f}%",
                flush=True,
            )

        # Aggregate 3-seed means
        def agg(key_cmp):
            return {
                "dev_w2_top10_jaccard_mean": float(np.mean([r[key_cmp]["dev_w2"]["top10_jaccard"] for r in seed_runs])),
                "dev_w2_top20_jaccard_mean": float(np.mean([r[key_cmp]["dev_w2"]["top20_jaccard"] for r in seed_runs])),
                "dev_w2_spearman_signed_mean": float(np.mean([r[key_cmp]["dev_w2"]["spearman_signed"] for r in seed_runs])),
                "dev_w2_spearman_mag_mean": float(np.mean([r[key_cmp]["dev_w2"]["spearman_magnitude"] for r in seed_runs])),
                "dev_w2_top20_sign_flip_mean": float(np.mean([r[key_cmp]["dev_w2"]["top20_sign_flip_rate"] for r in seed_runs])),
                "dev_w2_rel_l2_shift_mean": float(np.mean([r[key_cmp]["dev_w2"]["relative_l2_shift"] for r in seed_runs])),
                "eff_w2_top20_jaccard_mean": float(np.mean([r[key_cmp]["eff_w2"]["top20_jaccard"] for r in seed_runs])),
                "eff_w2_spearman_signed_mean": float(np.mean([r[key_cmp]["eff_w2"]["spearman_signed"] for r in seed_runs])),
                "eff_w2_top20_sign_flip_mean": float(np.mean([r[key_cmp]["eff_w2"]["top20_sign_flip_rate"] for r in seed_runs])),
                "alt_pair_var_share_total_mean": float(np.mean([r[key_cmp]["alt_pair_var_share_total"] for r in seed_runs])),
                "ref_pair_var_share_total_mean": float(np.mean([r[key_cmp]["ref_pair_var_share_total"] for r in seed_runs])),
            }

        results[ds_name] = {
            "citation": citation,
            "L": solver.L,
            "q": solver.q,
            "y_min": y_min,
            "summary_drop_floor_vs_hier_tobit": agg("drop_floor_vs_hier_tobit"),
            "summary_naive_uncensored_vs_hier_tobit": agg("naive_uncensored_vs_hier_tobit"),
            "per_seed": seed_runs,
        }

    out_path = OUT_DIR / "p2_reanalysis_epistasis_shift.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
