"""
Gate 2 (v6.2) Structural Contact Enrichment Audit:
Directly compares V5 (Epi-Cens Sym-H) vs v6.2 (Sparse Epi-Cens, exact sparse w2)
on CR9114-H3 (PDB 4FQY.pdb, 5 seeds 100..104) across BOTH:
  - All 120 residue pairs (@Top-15)
  - 78 non-required residue pairs (@Top-10 and @Top-15, excluding required_idx=[3,8,9])
Eliminates the V5 vs v6.1 / 120-pair vs 78-pair documentation mismatch flagged in blind audit.
"""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, fisher_exact

from run_all_real_benchmarks import build_layer_arrays, flip_geno
from gate2_bio_structure_and_cliffs import parse_pdb_distances
from v62_solver import SparseEpiCensSolverV62, fit_sparse_epicens_cv_v62

CR9114_KABAT = ['29', '30', '31', '52', '56', '57', '58', '70', '73', '74', '75', '76', '82A', '83', '91', '100B']
REQUIRED_IDX = [3, 8, 9]


def eval_enrichment(abs_th2, dists, mask_sub, top_k):
    d_sub = dists[mask_sub]
    s_sub = abs_th2[mask_sub]
    rho, p_rho = spearmanr(s_sub, d_sub)
    order = np.argsort(-s_sub)
    top_mask = np.zeros(len(s_sub), dtype=bool)
    top_mask[order[:top_k]] = True
    contact = d_sub < 6.0
    a = int(np.sum(top_mask & contact))
    b = int(np.sum(top_mask & (~contact)))
    c = int(np.sum((~top_mask) & contact))
    d = int(np.sum((~top_mask) & (~contact)))
    or_val, p_fish = fisher_exact([[a, b], [c, d]], alternative="greater")
    return rho, p_rho, or_val, p_fish, (a, b, c, d)


if __name__ == "__main__":
    df1 = pd.read_csv("data/cr9114.csv", dtype={"genotype": str})
    cr9114_h3 = {flip_geno(k): v for k, v in zip(df1["genotype"], df1["h3_mean"]) if not np.isnan(v)}
    L = 16; layers = (0, 1, 2, 3, 4); y_min_raw = 6.0; floor_tol = 1e-6
    obs_rates = {0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}

    solver = SparseEpiCensSolverV62(L, 2, layers)
    y_full_raw, valid_mask, _ = build_layer_arrays(L, layers, cr9114_h3)

    d_heavy, _ = parse_pdb_distances("data/pdb/4FQY.pdb", "H", CR9114_KABAT)
    pairs = list(itertools.combinations(range(L), 2))
    dists = np.array([d_heavy[i, j] for i, j in pairs], dtype=np.float64)

    req_set = set(REQUIRED_IDX)
    nonreq_mask = np.array([(i not in req_set) and (j not in req_set) for i, j in pairs], dtype=bool)
    all_mask = np.ones(len(pairs), dtype=bool)
    print(f"CR9114-H3 required loci (0-indexed): {REQUIRED_IDX} -> non-required pairs={int(nonreq_mask.sum())}/120")

    th2_v5_list, th2_v62_list = [], []
    for seed in range(100, 105):
        rng = np.random.default_rng(seed)
        mask_obs, cens_mask, train_unc_vals = {}, {}, []
        for k in layers:
            mk = valid_mask[k] & (rng.random(len(y_full_raw[k])) < obs_rates[k])
            ck = mk & (y_full_raw[k] <= y_min_raw + floor_tol)
            mask_obs[k], cens_mask[k] = mk, ck
            if (mk & ~ck).any():
                train_unc_vals.append(y_full_raw[k][mk & ~ck])
        y_wt = float(y_full_raw[0][0])
        sc = max(float(np.std(np.concatenate(train_unc_vals))), 0.1)
        y_obs_norm = {k: np.where(valid_mask[k], (y_full_raw[k] - y_wt) / sc, 0.0) for k in layers}
        y_min_norm = (y_min_raw - y_wt) / sc

        th_v5, _, _ = solver.fit_admm_sparse(
            y_obs_norm, mask_obs, cens_mask, y_min=y_min_norm,
            beta_h=3.0, lam1_l2=0.02, lam2_l2=0.15, lam2_l1=0.0, rho=2.0, alpha_relax=1.0, max_iter=1500
        )
        th_v62, _ = fit_sparse_epicens_cv_v62(solver, y_obs_norm, mask_obs, cens_mask, y_min_norm, seed + 500)
        th2_v5_list.append(np.abs(th_v5[2]) * sc)
        th2_v62_list.append(np.abs(th_v62[2]) * sc)

    mean_v5 = np.mean(th2_v5_list, axis=0)
    mean_v62 = np.mean(th2_v62_list, axis=0)

    print("\n=== Gate 2 (v6.2) 3D Structural Contact Enrichment on CR9114-H3 (PDB 4FQY.pdb, 5 seeds 100..104) ===")
    print(f"{'Model':24s} | {'Subset & Top-K':18s} | {'Spearman rho':>12s} | {'p(rho)':>10s} | {'OR(<6A)':>8s} | {'p(Fisher)':>10s} | {'Table a/b/c/d'}")
    print("-" * 105)
    for label, arr in [("V5 (Epi-Cens Sym-H)", mean_v5), ("v6.2 (Sparse Epi-Cens)", mean_v62)]:
        for sub_name, msk, top_k in [
            ("All 120 pairs @15", all_mask, 15),
            ("78 non-req @15", nonreq_mask, 15),
            ("78 non-req @10", nonreq_mask, 10),
        ]:
            rho, pr, orv, pf, tab = eval_enrichment(arr, dists, msk, top_k)
            print(f"{label:24s} | {sub_name:18s} | {rho:12.4f} | {pr:10.2e} | {orv:8.2f} | {pf:10.2e} | {tab[0]}/{tab[1]}/{tab[2]}/{tab[3]}")
