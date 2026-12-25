"""
External Evolutionary-Matrix Reference Baseline: BLOSUM62-RBF-KRR (Simplified LOCK-GP)
Evaluated on Full-Length avGFP (L=233, q=20, 51,715 variants; Sarkisyan et al. 2016)
under identical splits, seeds (200..202), shared 5-fold CV, and 5-fold OOF AutoTail
at both n_tr = 1,500 and n_tr = 5,562 (k <= 2 -> all 37,853 k >= 3 variants).
"""
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
PACK_ROOT = Path(os.environ.get("EPISTASIS_PACK_ROOT", _HERE.parent))
for _sub in ("scripts", "solvers"):
    _p = PACK_ROOT / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from benchmark_v743_avgfp_active_set import load_avgfp_full
from run_avgfp_v75_hier import _score_predictions
from v70_qary_solver import fit_smooth_monotone_cv, predict_smooth_linear_tail_monotone
from v73_softsat_solver import predict_softsat_monotone

# Exact NCBI BLOSUM62 matrix in alphabetical AA order: A C D E F G H I K L M N P Q R S T V W Y
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
BLOSUM62 = np.array([
    [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],  # A
    [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],  # C
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],  # D
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],  # E
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],  # F
    [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],  # G
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],  # H
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],  # I
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],  # K
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],  # L
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],  # M
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],  # N
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],  # P
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],  # Q
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],  # R
    [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],  # S
    [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],  # T
    [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],  # V
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],  # W
    [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],  # Y
], dtype=np.float64)


def load_avgfp_aa_indices():
    """Load avGFP with true amino-acid indices (0..19 in AA_ORDER) alongside load_avgfp_full()."""
    import re
    import pandas as pd

    tsv_path = None
    for d in [Path(os.environ.get("EPISTASIS_DATA_DIR", "data")), Path("data"), Path("data_extra")]:
        if (d / "amino_acid_genotypes_to_brightness.tsv").exists():
            tsv_path = d / "amino_acid_genotypes_to_brightness.tsv"
            break
    if tsv_path is None:
        raise FileNotFoundError("amino_acid_genotypes_to_brightness.tsv not found")

    df = pd.read_csv(tsv_path, sep="\t")
    aa_to_idx = {c: i for i, c in enumerate(AA_ORDER)}
    wt_by_pos = {}
    parsed = []
    ys = []
    pat = re.compile(r"^S([A-Z])(\d+)([A-Z\*])$")
    for muts, bright in zip(df["aaMutations"].fillna("").astype(str), df["medianBrightness"].to_numpy(dtype=np.float64)):
        if "*" in muts:
            continue
        if muts == "":
            parsed.append([])
            ys.append(bright)
            continue
        mlist = []
        ok = True
        for tok in muts.split(":"):
            m = pat.match(tok.strip())
            if not m or m.group(3) not in aa_to_idx:
                ok = False
                break
            w, p, mut_aa = m.group(1), int(m.group(2)), m.group(3)
            wt_by_pos.setdefault(p, w)
            mlist.append((p, mut_aa))
        if ok:
            parsed.append(mlist)
            ys.append(bright)

    sorted_pos = sorted(wt_by_pos.keys())
    pos_to_col = {p: i for i, p in enumerate(sorted_pos)}
    L = len(sorted_pos)
    wt_vec = np.array([aa_to_idx[wt_by_pos[p]] for p in sorted_pos], dtype=np.int16)
    X_aa = np.tile(wt_vec, (len(parsed), 1))
    hd = np.zeros(len(parsed), dtype=np.int32)
    for r, mlist in enumerate(parsed):
        for p, mut_aa in mlist:
            X_aa[r, pos_to_col[p]] = aa_to_idx[mut_aa]
        hd[r] = len(mlist)
    return X_aa, hd, np.asarray(ys, dtype=np.float64), L


def blosum62_distance_matrix(X_a, X_b):
    """Exact squared Euclidean distance in unit-normalized BLOSUM62 row-embedding space.
    Each amino acid a is mapped to b_a = BLOSUM62[a] / ||BLOSUM62[a]||_2 in R^20,
    so ||b_a - b_b||_2^2 = 2 - 2<b_a, b_b> in [0, 4] (0 iff a==b) and K = exp(-gamma*D) is strictly PD.
    """
    Phi = BLOSUM62 / np.linalg.norm(BLOSUM62, axis=1, keepdims=True)  # (20, 20), unit rows
    n_a, L = X_a.shape
    n_b = X_b.shape[0]
    sim = np.zeros((n_a, n_b), dtype=np.float32)
    step = 32
    Phi32 = Phi.astype(np.float32)
    for s in range(0, L, step):
        e = min(s + step, L)
        Fa = Phi32[X_a[:, s:e]].reshape(n_a, -1)
        Fb = Phi32[X_b[:, s:e]].reshape(n_b, -1)
        sim += Fa @ Fb.T
    return np.maximum(2.0 * L - 2.0 * sim.astype(np.float64), 0.0)


def apply_autotail_oof(oof, raw_te, y_tr_n, y_min_n, folds, seed):
    se_raw = float(np.sum((np.maximum(oof, y_min_n) - y_tr_n) ** 2))
    se_l, se_s = 0.0, 0.0
    k_folds = len(folds)
    for fi in range(k_folds):
        va = folds[fi]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
        mu_f, sd_f = float(np.mean(oof[tr])), max(float(np.std(oof[tr])), 1e-3)
        gm, _ = fit_smooth_monotone_cv((oof[tr] - mu_f) / sd_f, y_tr_n[tr], seed=seed + 20 + fi, y_min=y_min_n, k_folds=3)
        pl = np.maximum(predict_smooth_linear_tail_monotone(gm, (oof[va] - mu_f) / sd_f), y_min_n)
        ps = np.maximum(predict_softsat_monotone(gm, (oof[va] - mu_f) / sd_f, 0.5, 0.5), y_min_n)
        se_l += float(np.sum((pl - y_tr_n[va]) ** 2))
        se_s += float(np.sum((ps - y_tr_n[va]) ** 2))
    if se_raw <= min(se_l, se_s):
        return raw_te, "raw"
    mu, sd = float(np.mean(oof)), max(float(np.std(oof)), 1e-3)
    gm, _ = fit_smooth_monotone_cv((oof - mu) / sd, y_tr_n, seed=seed + 777, y_min=y_min_n, k_folds=5)
    z_te = (raw_te - mu) / sd
    if se_s < se_l:
        return predict_softsat_monotone(gm, z_te, 0.5, 0.5), "softsat"
    return predict_smooth_linear_tail_monotone(gm, z_te), "linear"


def fit_blosum62_krr_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed):
    n_tr = X_tr.shape[0]
    D_tr = blosum62_distance_matrix(X_tr, X_tr)

    gammas = [0.01, 0.03, 0.1, 0.3]
    alphas = [1e-3, 1e-2, 1e-1, 1.0]
    best_mse, best_ga, best_oof, best_coef = np.inf, (0.015, 0.01), None, None

    perm = np.concatenate(folds)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n_tr)
    fold_slices = []
    pos = 0
    for f in folds:
        fold_slices.append((pos, pos + len(f)))
        pos += len(f)

    D_p = D_tr[np.ix_(perm, perm)]
    y_p = y_tr_n[perm]
    eye_n = np.eye(n_tr, dtype=np.float64)

    for g in gammas:
        K_p = np.exp(-g * D_p)
        for a in alphas:
            A = K_p.copy()
            A[np.diag_indices_from(A)] += a
            L_mat, lower = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
            coef_p = cho_solve((L_mat, lower), y_p, check_finite=False)
            oof_p = np.empty(n_tr, dtype=np.float64)
            for s, e in fold_slices:
                U = solve_triangular(L_mat, eye_n[:, s:e], lower=True, check_finite=False)
                M_vv = U.T @ U
                oof_p[s:e] = y_p[s:e] - np.linalg.solve(M_vv, coef_p[s:e])
            oof = oof_p[inv_perm]
            mse = float(np.sum((np.maximum(oof, y_min_n) - y_tr_n) ** 2))
            if mse < best_mse:
                best_mse, best_ga, best_oof = mse, (g, a), oof
                best_coef = coef_p[inv_perm]

    g, _ = best_ga
    n_te = X_te.shape[0]
    raw_te = np.empty(n_te, dtype=np.float64)
    bs = 4096
    for s in range(0, n_te, bs):
        e = min(s + bs, n_te)
        D_te = blosum62_distance_matrix(X_te[s:e], X_tr)
        raw_te[s:e] = np.exp(-g * D_te) @ best_coef

    yp_cal, tl = apply_autotail_oof(best_oof, raw_te, y_tr_n, y_min_n, folds, seed)
    return raw_te, yp_cal, best_ga, tl


def main():
    X_aa, hd, y, L = load_avgfp_aa_indices()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5

    for n_tr_target in (1500, 5562):
        t0 = time.time()
        res = {m: {k: [] for k in ("rmse_clp", "rmse_unc", "sp", "auroc", "ndcg")}
               for m in ("BLOSUM62-KRR (raw)", "BLOSUM62-KRR+AutoTail")}
        for seed in (200, 201, 202):
            rng = np.random.default_rng(seed)
            wt = np.where(hd == 0)[0]
            mut12 = np.where((hd >= 1) & (hd <= 2))[0]
            tr_idx = np.concatenate([wt, rng.choice(mut12, n_tr_target - 1, replace=False)])
            te_idx = np.where(hd >= 3)[0]
            X_tr, X_te = X_aa[tr_idx], X_aa[te_idx]
            y_tr, y_te = y_clp[tr_idx], y_clp[te_idx]
            ym, ys = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-8
            y_tr_n = (y_tr - ym) / ys
            y_min_n = (y_min - ym) / ys
            folds = np.array_split(np.random.default_rng(seed).permutation(len(y_tr_n)), 5)

            t1 = time.time()
            raw_te, cal_te, ga, tl = fit_blosum62_krr_5fold(X_tr, X_te, y_tr_n, y_min_n, folds, seed)
            m_raw = _score_predictions(raw_te, ym, ys, y_te, y_min, act[te_idx])
            m_cal = _score_predictions(cal_te, ym, ys, y_te, y_min, act[te_idx])
            print(f"[n_tr={n_tr_target}, seed={seed}] BLOSUM62-KRR ({ga},{tl}): raw={m_raw['rmse_clp']:.4f}, cal={m_cal['rmse_clp']:.4f}, Sp={m_cal['sp']:.4f}, AU={m_cal['auroc']:.4f} ({time.time()-t1:.1f}s)", flush=True)
            for name, md in [("BLOSUM62-KRR (raw)", m_raw), ("BLOSUM62-KRR+AutoTail", m_cal)]:
                for k in ("rmse_clp", "rmse_unc", "sp", "auroc", "ndcg"):
                    res[name][k].append(md[k])

        print(f"\n=== avGFP BLOSUM62-KRR Reference (L=233, q=20, n_tr={n_tr_target}, k<=2 -> 37,853 k>=3) | {time.time()-t0:.1f}s ===", flush=True)
        print(f"{'Method':24s} | {'RMSE_clp':>13s} | {'RMSE_unc':>13s} | {'Spearman':>13s} | {'AUROC':>13s} | {'NDCG@100':>13s}", flush=True)
        print("-" * 101, flush=True)
        for name, d in res.items():
            print(
                f"{name:24s} | {np.mean(d['rmse_clp']):.4f}±{np.std(d['rmse_clp']):.4f} | "
                f"{np.mean(d['rmse_unc']):.4f}±{np.std(d['rmse_unc']):.4f} | "
                f"{np.mean(d['sp']):.4f}±{np.std(d['sp']):.4f} | "
                f"{np.mean(d['auroc']):.4f}±{np.std(d['auroc']):.4f} | "
                f"{np.mean(d['ndcg']):.4f}±{np.std(d['ndcg']):.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
