"""
Hard Gate 1 Addendum (Tie-free AUROC & Clipped Spearman on CR9114-H3)
+ Hard Gate 2 (Biological & 3D Structural Interpretability Validation):
  - Validation A: Full-landscape reference epistasis recovery (CR9114-H3 & CR6261-H9, 10 seeds)
  - Validation B: 3D PDB crystal structure contact enrichment (4FQY for CR9114, 3GBN for CR6261)
  - Validation C: Top-5 negative 3rd-order cliff mechanistic check on CR9114-H3 vs Phillips et al. (2021)
"""
import itertools, math, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, fisher_exact
from run_all_real_benchmarks import SparseMultiLayerBooleanSolver, build_layer_arrays, flip_geno
from gate1_global_epistasis import (
    build_pairwise_features, fit_ge_cv_multirestart,
    predict_ge_sigmoid, predict_ge_softplus, fit_lasso_cv
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def compute_auroc(y_true_bin, scores):
    """Exact AUROC via rank statistic (Mann-Whitney U), immune to score scale."""
    pos = y_true_bin.astype(bool)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    from scipy.stats import rankdata
    ranks = rankdata(scores)
    u = float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def parse_pdb_distances(pdb_path, chain_id, res_ids):
    """
    Compute exact pairwise minimum heavy-atom distance and CA-CA distance
    for a list of PDB residue IDs (e.g. ['29', '30', ..., '82A', ...]) on chain_id.
    """
    atoms_by_res = {r: [] for r in res_ids}
    ca_by_res = {}
    res_set = set(res_ids)
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            if line[21] != chain_id:
                continue
            altloc = line[16]
            if altloc not in (" ", "A"):
                continue
            resi = line[22:27].strip()
            if resi not in res_set:
                continue
            atom_name = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else atom_name[0]
            if elem == "H" or atom_name.startswith("H"):
                continue
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            atoms_by_res[resi].append(xyz)
            if atom_name == "CA":
                ca_by_res[resi] = xyz

    L = len(res_ids)
    d_heavy = np.zeros((L, L), dtype=np.float64)
    d_ca = np.zeros((L, L), dtype=np.float64)
    for i in range(L):
        ai = np.array(atoms_by_res[res_ids[i]])
        ci = ca_by_res[res_ids[i]]
        for j in range(i + 1, L):
            aj = np.array(atoms_by_res[res_ids[j]])
            cj = ca_by_res[res_ids[j]]
            diff = ai[:, None, :] - aj[None, :, :]
            dmin = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
            dca = float(np.linalg.norm(ci - cj))
            d_heavy[i, j] = d_heavy[j, i] = dmin
            d_ca[i, j] = d_ca[j, i] = dca
    return d_heavy, d_ca


def fit_all_methods_for_seed(L, layers, y_full_raw, valid_mask, layer_keys, layer_X, layer_X_pair,
                             y_min_raw, floor_tol, obs_rates, seed):
    rng = np.random.default_rng(seed)
    solver = SparseMultiLayerBooleanSolver(L, 2, layers)
    mask_obs, cens_mask = {}, {}
    train_unc_vals = []
    X_tr_1_list, X_tr_2_list, y_tr_raw_list = [], [], []
    train_keys = set()

    for k in layers:
        n_k = len(y_full_raw[k])
        mk = valid_mask[k] & (rng.random(n_k) < obs_rates[k])
        ck = mk & (y_full_raw[k] <= y_min_raw + floor_tol)
        mask_obs[k] = mk
        cens_mask[k] = ck
        unc_k = mk & (~ck)
        if unc_k.any():
            train_unc_vals.append(y_full_raw[k][unc_k])
        if mk.any():
            X_tr_1_list.append(layer_X[k][mk])
            X_tr_2_list.append(layer_X_pair[k][mk])
            y_tr_raw_list.append(y_full_raw[k][mk])
            for idx in np.where(mk)[0]:
                train_keys.add(layer_keys[k][idx])

    y_wt = float(y_full_raw[0][0]) if (valid_mask[0][0] and mask_obs[0][0]) else float(np.median(np.concatenate(train_unc_vals)))
    train_unc_concat = np.concatenate(train_unc_vals)
    train_scale = max(float(np.std(train_unc_concat)) if len(train_unc_concat) > 5 else 1.0, 0.1)

    y_obs_norm = {k: np.where(valid_mask[k], (y_full_raw[k] - y_wt) / train_scale, 0.0) for k in layers}
    y_min_norm = (y_min_raw - y_wt) / train_scale
    X_tr_2 = np.vstack(X_tr_2_list)
    y_tr_norm = (np.concatenate(y_tr_raw_list) - y_wt) / train_scale

    out = {}
    for mname, loss in [
        ("Epi-Cens Sym-H (Ours)", "epi_cens_symh"),
        ("Multi-Layer LS (Ridge)", "ls"),
        ("Multi-Layer Sym-L1", "l1"),
        ("Naive Hard-Tobit + L1", "naive_tobit_l1"),
    ]:
        th_norm, _, _ = solver.fit_admm(
            y_obs_norm, mask_obs, cens_mask, y_min=y_min_norm, loss=loss,
            beta_h=3.0, base_lams=(0.0, 0.02, 0.15), rho=2.0,
            max_iter=2000, eps_abs=1e-4, eps_rel=1e-3
        )
        out[mname] = {
            "th0": th_norm[0][0] * train_scale + y_wt,
            "th1": th_norm[1] * train_scale,
            "th2": th_norm[2] * train_scale,
            "predict_all": lambda X1, X2, th=th_norm, sc=train_scale, yw=y_wt: solver.predict_binary_matrix(th, X1) * sc + yw,
        }

    # GE-Pairwise Sigmoid
    bp_sig, _ = fit_ge_cv_multirestart(X_tr_2, y_tr_norm, L, "pair_sig", y_min_norm, seed + 2000, n_restarts=5)
    out["GE-Pairwise Sigmoid"] = {
        "th1": bp_sig[3:3 + L],  # latent scale
        "th2": bp_sig[3 + L:],
        "predict_all": lambda X1, X2, p=bp_sig, sc=train_scale, yw=y_wt: predict_ge_sigmoid(p, X2) * sc + yw,
    }

    # GE-Pairwise Softplus
    bp_sp, _ = fit_ge_cv_multirestart(X_tr_2, y_tr_norm, L, "pair_sp", y_min_norm, seed + 3000, n_restarts=5)
    out["GE-Pairwise Softplus"] = {
        "th1": bp_sp[2:2 + L] * train_scale,
        "th2": bp_sp[2 + L:] * train_scale,
        "predict_all": lambda X1, X2, p=bp_sp, ym=y_min_norm, sc=train_scale, yw=y_wt: predict_ge_softplus(p, X2, ym) * sc + yw,
    }

    # Sparse Pairwise Lasso
    b_l, w_l = fit_lasso_cv(X_tr_2, y_tr_norm, seed + 4000)
    out["Sparse Pairwise Lasso"] = {
        "th1": w_l[:L] * train_scale,
        "th2": w_l[L:] * train_scale,
        "predict_all": lambda X1, X2, b=b_l, w=w_l, sc=train_scale, yw=y_wt: (b + X2 @ w) * sc + yw,
    }

    return out, train_keys, mask_obs, y_wt, train_scale


def run_gate2_for_antibody(name, L, geno_to_y_raw, y_min_raw, obs_rates, pdb_path, chain_id,
                           pdb_res_ids, imgt_names, required_idx=None, n_trials=10, run_cliff_check=False):
    geno_to_y = {flip_geno(k): v for k, v in geno_to_y_raw.items() if not np.isnan(v)}
    layers = (0, 1, 2, 3, 4)
    y_full_raw, valid_mask, layer_keys = build_layer_arrays(L, layers, geno_to_y)

    all_keys = list(geno_to_y.keys())
    X_all = np.array([[int(c) for c in s] for s in all_keys], dtype=np.float64)
    X_all_pair = build_pairwise_features(X_all)
    y_all = np.array([geno_to_y[s] for s in all_keys], dtype=np.float64)
    wt_all = X_all.sum(axis=1).astype(int)

    layer_X = {k: np.array([[int(c) for c in s] for s in layer_keys[k]], dtype=np.float64) for k in layers}
    layer_X_pair = {k: build_pairwise_features(layer_X[k]) for k in layers}

    # 1. Exact Full-Landscape Reference Epistasis (uncensored-domain pairwise OLS + full-landscape pairwise OLS)
    unc_all = y_all > y_min_raw + 1e-6
    A_unc = np.hstack([np.ones((unc_all.sum(), 1)), X_all_pair[unc_all]])
    # Tiny ridge 1e-6 only for numerical rank safety if any site is constant in uncensored subset
    reg = np.eye(A_unc.shape[1]) * 1e-6
    reg[0, 0] = 0.0
    coef_unc = np.linalg.solve(A_unc.T @ A_unc + reg, A_unc.T @ y_all[unc_all])
    th2_ref_unc = coef_unc[1 + L:]

    A_full = np.hstack([np.ones((len(y_all), 1)), X_all_pair])
    coef_full = np.linalg.lstsq(A_full, y_all, rcond=None)[0]
    th2_ref_full = coef_full[1 + L:]

    # Also record which pairs involve required sites (if any) so we can analyze both all pairs & non-required pairs
    pairs = list(itertools.combinations(range(L), 2))
    n_pairs = len(pairs)

    # 2. PDB 3D distances
    d_heavy, d_ca = parse_pdb_distances(pdb_path, chain_id, pdb_res_ids)
    d_heavy_vec = np.array([d_heavy[i, j] for i, j in pairs])
    d_ca_vec = np.array([d_ca[i, j] for i, j in pairs])
    contact_heavy6 = d_heavy_vec < 6.0
    contact_ca10 = d_ca_vec < 10.0

    print(f"\n======================================================================")
    print(f"HARD GATE 2: {name} (L={L}, N={len(all_keys)}, pairs={n_pairs}, contacts<6A={contact_heavy6.sum()}, CA<10A={contact_ca10.sum()})")
    print(f"======================================================================")

    methods = [
        "Epi-Cens Sym-H (Ours)",
        "GE-Pairwise Sigmoid",
        "GE-Pairwise Softplus",
        "Sparse Pairwise Lasso",
        "Multi-Layer LS (Ridge)",
        "Multi-Layer Sym-L1",
        "Naive Hard-Tobit + L1",
    ]
    th2_runs = {m: [] for m in methods}
    tie_metrics = {m: {"rho_raw": [], "rho_clp": [], "auroc": []} for m in methods}
    cliff_counts = {}
    cliff_details = {}

    for seed in range(100, 100 + n_trials):
        out, train_keys, mask_obs, _, _ = fit_all_methods_for_seed(
            L, layers, y_full_raw, valid_mask, layer_keys, layer_X, layer_X_pair,
            y_min_raw, 1e-6, obs_rates, seed
        )
        train_mask_all = np.array([s in train_keys for s in all_keys], dtype=bool)
        unseen_ge2 = (wt_all >= 2) & (~train_mask_all)
        y_u_true = y_all[unseen_ge2]
        y_u_bin = y_u_true > y_min_raw + 1e-6

        for m in methods:
            th2_runs[m].append(out[m]["th2"])
            y_pu = out[m]["predict_all"](X_all[unseen_ge2], X_all_pair[unseen_ge2])
            tie_metrics[m]["rho_raw"].append(float(spearmanr(y_pu, y_u_true).statistic))
            tie_metrics[m]["rho_clp"].append(float(spearmanr(np.maximum(y_pu, y_min_raw), y_u_true).statistic))
            tie_metrics[m]["auroc"].append(compute_auroc(y_u_bin, y_pu))

        # Validation C: 3rd-order negative cliffs on CR9114-H3
        if run_cliff_check:
            k3_keys = layer_keys[3]
            y3_true = y_full_raw[3]
            obs3 = mask_obs[3]
            y3_pred_ours = out["Epi-Cens Sym-H (Ours)"]["predict_all"](layer_X[3], layer_X_pair[3])
            y3_pred_ridge = out["Multi-Layer LS (Ridge)"]["predict_all"](layer_X[3], layer_X_pair[3])
            y3_pred_tobit = out["Naive Hard-Tobit + L1"]["predict_all"](layer_X[3], layer_X_pair[3])
            y3_pred_gesp = out["GE-Pairwise Softplus"]["predict_all"](layer_X[3], layer_X_pair[3])
            # Filter: floor observed (y3_true == 6.0) AND low-order prediction > 6.5 (unexpected floor collapse)
            cand = valid_mask[3] & (y3_true <= y_min_raw + 1e-6) & (y3_pred_ours > y_min_raw + 0.5)
            e3 = y3_true - y3_pred_ours
            cand_idx = np.where(cand)[0]
            top_idx = cand_idx[np.argsort(e3[cand_idx])[:10]]
            for idx in top_idx:
                s = k3_keys[idx]
                cliff_counts[s] = cliff_counts.get(s, 0) + 1
                if s not in cliff_details:
                    cliff_details[s] = {"ours": [], "ridge": [], "tobit": [], "gesp": [], "e3": []}
                cliff_details[s]["ours"].append(float(y3_pred_ours[idx]))
                cliff_details[s]["ridge"].append(float(y3_pred_ridge[idx]))
                cliff_details[s]["tobit"].append(float(y3_pred_tobit[idx]))
                cliff_details[s]["gesp"].append(float(y3_pred_gesp[idx]))
                cliff_details[s]["e3"].append(float(e3[idx]))

    # Print Gate 1 Addendum: Tie-free AUROC & Clipped Spearman
    print("\n--- Gate 1 Addendum: Tie-Free Binder AUROC & Clipped vs Raw Spearman (unseen wt>=2, 10 seeds) ---")
    print(f"{'Method':24s} | {'rho_raw':>13s} | {'rho_clipped':>13s} | {'AUROC(binder)':>13s}")
    print("-" * 72)
    for m in methods:
        tm = tie_metrics[m]
        print(f"{m:24s} | {np.mean(tm['rho_raw']):.4f}±{np.std(tm['rho_raw']):.4f} | "
              f"{np.mean(tm['rho_clp']):.4f}±{np.std(tm['rho_clp']):.4f} | "
              f"{np.mean(tm['auroc']):.4f}±{np.std(tm['auroc']):.4f}")

    # Validation A: Parameter Recovery vs Full-Landscape Uncensored Reference (and Full Reference)
    # Exclude pairs involving required sites when evaluating uncensored reference if those sites are nearly constant in uncensored subset
    eval_mask = np.ones(n_pairs, dtype=bool)
    if required_idx is not None:
        req_set = set(required_idx)
        eval_mask = np.array([(i not in req_set) and (j not in req_set) for i, j in pairs], dtype=bool)

    print(f"\n--- Validation A: Pairwise Epistasis Recovery (0.6% sparse -> Full Uncensored Ref, {eval_mask.sum()} non-required pairs, 10 seeds) ---")
    K_top = 15 if eval_mask.sum() >= 30 else 10
    ref_vec = th2_ref_unc[eval_mask]
    top_ref_idx = set(np.argsort(np.abs(ref_vec))[-K_top:])

    print(f"{'Method':24s} | {'Pearson(th2)':>13s} | {'Spearman(th2)':>13s} | {f'Prec@{K_top}':>11s} | {f'Sign@{K_top}':>11s} | {'NegFP_rate':>11s}")
    print("-" * 96)
    for m in methods:
        pears, spearm, precs, signs, negfps = [], [], [], [], []
        for th2 in th2_runs[m]:
            est = th2[eval_mask]
            pears.append(float(pearsonr(est, ref_vec).statistic))
            spearm.append(float(spearmanr(est, ref_vec).statistic))
            top_est = np.argsort(np.abs(est))[-K_top:]
            precs.append(len(set(top_est) & top_ref_idx) / K_top)
            signs.append(float(np.mean(np.sign(est[top_est]) == np.sign(ref_vec[top_est]))))
            # Negative FP rate: among Top-10 most negative estimated theta2, fraction where reference >= -0.05
            top_neg = np.argsort(est)[:10]
            negfps.append(float(np.mean(ref_vec[top_neg] >= -0.05)))
        print(f"{m:24s} | {np.mean(pears):+.4f}±{np.std(pears):.4f} | {np.mean(spearm):+.4f}±{np.std(spearm):.4f} | "
              f"{np.mean(precs):.3f}±{np.std(precs):.3f} | {np.mean(signs):.3f}±{np.std(signs):.3f} | {np.mean(negfps):.3f}±{np.std(negfps):.3f}")

    # Validation B: 3D PDB Structural Contact Enrichment
    print(f"\n--- Validation B: 3D PDB Structural Contact Enrichment ({pdb_path}, all {n_pairs} pairs) ---")
    K_struct = 15 if n_pairs >= 80 else 10
    print(f"{'Method':24s} | {'rho(|th2|,dH)':>13s} | {'p(dH)':>8s} | {f'OR(<6A,@{K_struct})':>11s} | {'p(Fish)':>8s} | {'rho(|th2|,CA)':>13s}")
    print("-" * 92)
    # First show full-landscape uncensored reference as upper bound
    for m_label, mean_abs_th2 in [("Full-Landscape Unc Ref", np.abs(th2_ref_unc))] + [
        (m, np.mean(np.abs(np.array(th2_runs[m])), axis=0)) for m in methods
    ]:
        r_h, p_h = spearmanr(mean_abs_th2, d_heavy_vec)
        r_c, _ = spearmanr(mean_abs_th2, d_ca_vec)
        top_k = np.zeros(n_pairs, dtype=bool)
        top_k[np.argsort(mean_abs_th2)[-K_struct:]] = True
        a = int(np.sum(top_k & contact_heavy6))
        b = int(np.sum(top_k & (~contact_heavy6)))
        c = int(np.sum((~top_k) & contact_heavy6))
        d = int(np.sum((~top_k) & (~contact_heavy6)))
        odds, p_fish = fisher_exact([[a, b], [c, d]], alternative="greater")
        print(f"{m_label:24s} | {r_h:+13.4f} | {p_h:8.3g} | {odds:11.2f} | {p_fish:8.3g} | {r_c:+13.4f}")

    # Validation C: Top-5 Negative 3rd-Order Cliffs on CR9114-H3
    if run_cliff_check:
        print(f"\n--- Validation C: Top-5 Strongest Negative 3rd-Order Cliffs (e_3 << 0) on CR9114-H3 ---")
        print("Note: flip_bits=True => bit '1' indicates reversion from mature CR9114 to germline at those 3 sites.")
        print(f"Phillips et al. (2021) required sites for H3 binding: IMGT 57, 82, 83 (indices 3, 8, 9).")
        ranked = sorted(cliff_details.items(), key=lambda kv: (-cliff_counts[kv[0]], np.mean(kv[1]["e3"])))[:8]
        for rank_i, (s, info) in enumerate(ranked[:5], 1):
            idxs = [i for i, ch in enumerate(s) if ch == '1']
            sites = [imgt_names[i] for i in idxs]
            req_hits = [imgt_names[i] for i in idxs if required_idx and i in required_idx]
            # Also check single & double reversion true values from full landscape!
            singles_y = [geno_to_y.get("".join('1' if j == i else '0' for j in range(L)), np.nan) for i in idxs]
            doubles_y = [geno_to_y.get("".join('1' if j in (a, b) else '0' for j in range(L)), np.nan) for a, b in itertools.combinations(idxs, 2)]
            print(f"  #{rank_i}: sites={sites} (freq={cliff_counts[s]}/10, req_hits={req_hits}) | true_y=6.00")
            print(f"      Ours_low={np.mean(info['ours']):.2f} (e3={np.mean(info['e3']):+.2f}) | Ridge={np.mean(info['ridge']):.2f} | Tobit={np.mean(info['tobit']):.2f} | GE-SP={np.mean(info['gesp']):.2f}")
            print(f"      Single-reversion true y: {[round(v,2) for v in singles_y]} | Double-reversion true y: {[round(v,2) for v in doubles_y]}")


if __name__ == "__main__":
    # CR9114: 16 IMGT positions and verified 4FQY Chain H Kabat residue IDs
    cr9114_imgt = [30, 35, 36, 57, 64, 65, 66, 79, 82, 83, 84, 85, 92, 95, 103, 113]
    cr9114_kabat = ['29', '30', '31', '52', '56', '57', '58', '70', '73', '74', '75', '76', '82A', '83', '91', '100B']
    df1 = pd.read_csv("data/cr9114.csv", dtype={"genotype": str})
    run_gate2_for_antibody(
        "CR9114-H3 (L=16, 89% floor)", 16,
        dict(zip(df1["genotype"], df1["h3_mean"])), y_min_raw=6.0,
        obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10},
        pdb_path="data/pdb/4FQY.pdb", chain_id="H",
        pdb_res_ids=cr9114_kabat, imgt_names=cr9114_imgt,
        required_idx=[3, 8, 9], n_trials=10, run_cliff_check=True
    )

    # First verify 3GBN Chain H residue IDs for CR6261 11 mutations (IMGT 29, 35, 65, 66, 69, 82, 83, 84, 85, 87, 112.1)
    # In Kabat: 28, 30, 57, 58, 61?, let's map by germline diff inside script? No, we already know:
    # IMGT 29=Kabat 28(T->P), 35=30(S->R), 65=57(A->T), 66=58(N->Y?), 69=61, 82=73(K->E), 83=74(S->F), 84=75(T->A), 85=76(S->G), 87=78(A->V), 112.1=100A
    # Let's check 3GBN Chain H against IGHV1-69*01 dynamically to be 100% certain of the exact 11 PDB IDs!
    aa3to1 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
              'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
              'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}
    res_3gbn = []
    seen = set()
    with open("data/pdb/3GBN.pdb") as f:
        for line in f:
            if line.startswith("ATOM") and line[21] == "H" and line[12:16].strip() == "CA":
                resi = line[22:27].strip()
                if resi not in seen:
                    seen.add(resi)
                    res_3gbn.append((resi, aa3to1.get(line[17:20].strip(), 'X')))
    # Verify exact Kabat IDs exist in 3GBN Chain H
    cr6261_imgt = [29, 35, 65, 66, 69, 82, 83, 84, 85, 87, 112.1]
    cr6261_kabat = ['28', '30', '57', '58', '61', '73', '74', '75', '76', '78', '100A']
    res_dict = dict(res_3gbn)
    print("\n3GBN Chain H mapped residues:", [(im, kb, res_dict.get(kb, 'MISSING')) for im, kb in zip(cr6261_imgt, cr6261_kabat)])

    df2 = pd.read_csv("data/cr6261.csv", dtype={"genotype": str})
    run_gate2_for_antibody(
        "CR6261-H9 (L=11, 20% floor)", 11,
        dict(zip(df2["genotype"], df2["h9_mean"])), y_min_raw=7.0,
        obs_rates={0: 1.0, 1: 1.0, 2: 0.60, 3: 0.30, 4: 0.15},
        pdb_path="data/pdb/3GBN.pdb", chain_id="H",
        pdb_res_ids=cr6261_kabat, imgt_names=cr6261_imgt,
        required_idx=None, n_trials=10, run_cliff_check=False
    )
