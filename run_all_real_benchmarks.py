"""
v3 Leak-free, Boyd-converged, 10-seed real-world biological epistasis benchmark suite.
Polishes all 4 v2 audit items:
  1. Boyd et al. (2011) dimension-scaled ADMM stopping (eps_abs=1e-4, eps_rel=1e-3, max_iter=2000) + conv% reporting.
  2. 10 independent random seeds per dataset (mean +/- std).
  3. Explicit paired per-seed difference analysis (mean(Delta) +/- std(Delta) and two-sided paired t-test p-value)
     comparing Epi-Cens Sym-H against Multi-Layer LS (Ridge), Multi-Layer Sym-L1, and Naive Hard-Tobit + L1.
  4. Strict leak-free centering/scaling and strictly held-out full-landscape rho_unseen.
"""
import itertools, math, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr, ttest_rel

def build_W_sparse(L, r, k):
    R_list = list(itertools.combinations(range(L), r))
    K_list = list(itertools.combinations(range(L), k))
    R_idx = {R: i for i, R in enumerate(R_list)}
    n_k, n_r = len(K_list), len(R_list)
    nnz_per_row = math.comb(k, r)
    rows = np.repeat(np.arange(n_k, dtype=np.int32), nnz_per_row)
    cols = np.empty(n_k * nnz_per_row, dtype=np.int32)
    pos = 0
    for K in K_list:
        for R in itertools.combinations(K, r):
            cols[pos] = R_idx[R]
            pos += 1
    data = np.ones(len(rows), dtype=np.float64)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_k, n_r))

class SparseMultiLayerBooleanSolver:
    def __init__(self, L, R, layers):
        if R > L // 2:
            raise ValueError(f"Theorem A requires R <= floor(L/2); got R={R}, L={L}.")
        self.L = L
        self.R = R
        self.layers = tuple(layers)
        self.W = {}
        self.WT = {}
        for a in range(R + 1):
            for b in range(a, max(max(layers), R) + 1):
                Wab = build_W_sparse(L, a, b)
                self.W[(a, b)] = Wab
                self.WT[(a, b)] = Wab.T.tocsr()
        self.dims = [math.comb(L, r) for r in range(R + 1)]
        self.n_split = sum(math.comb(L, k) for k in self.layers)

    def _build_B_inv(self, rhos, lams):
        L, R = self.L, self.R
        B_inv = {}
        for i in range(R + 1):
            sz = R + 1 - i
            B_i = np.zeros((sz, sz))
            for a, r in enumerate(range(i, R + 1)):
                B_i[a, a] += lams[r]
                for b, rp in enumerate(range(i, R + 1)):
                    val = 0.0
                    for k, rho_k in zip(self.layers, rhos):
                        if k >= max(r, rp):
                            val += (rho_k * math.comb(k - i, r - i) * math.comb(k - i, rp - i)
                                    * math.comb(L - 2 * i, k - i)
                                    / math.sqrt(math.comb(L - 2 * i, r - i) * math.comb(L - 2 * i, rp - i)))
                    B_i[a, b] += val
            if float(np.linalg.eigvalsh(B_i).min()) <= 1e-12:
                raise np.linalg.LinAlgError(f"Block B_{i} is not positive definite.")
            B_inv[i] = np.linalg.inv(B_i)
        return B_inv

    def apply_G_inv(self, rhs_parts, B_inv):
        L, R = self.L, self.R
        u = {}
        for r in range(R + 1):
            rem = rhs_parts[r].copy()
            for i in range(r + 1):
                v_i = self.WT[(i, r)] @ rem
                u_ri = v_i / math.comb(L - 2 * i, r - i)
                u[(r, i)] = u_ri
                rem = rem - self.W[(i, r)] @ u_ri
        x_u = {}
        for i in range(R + 1):
            alpha = np.vstack([math.sqrt(math.comb(L - 2 * i, r - i)) * u[(r, i)] for r in range(i, R + 1)])
            beta = B_inv[i] @ alpha
            for a, r in enumerate(range(i, R + 1)):
                x_u[(r, i)] = beta[a] / math.sqrt(math.comb(L - 2 * i, r - i))
        x_parts = []
        for r in range(R + 1):
            xr = np.zeros(self.dims[r])
            for i in range(r + 1):
                xr += self.W[(i, r)] @ x_u[(r, i)]
            x_parts.append(xr)
        return x_parts

    def forward(self, theta_parts):
        preds = {}
        for k in self.layers:
            yk = np.zeros(math.comb(self.L, k))
            for r in range(min(self.R, k) + 1):
                yk += self.W[(r, k)] @ theta_parts[r]
            preds[k] = yk
        return preds

    def predict_binary_matrix(self, theta_parts, X_bin):
        N, L = X_bin.shape
        y = np.full(N, theta_parts[0][0], dtype=np.float64)
        if self.R >= 1:
            y += X_bin @ theta_parts[1]
        if self.R >= 2:
            T2 = np.zeros((L, L), dtype=np.float64)
            idx = 0
            for i in range(L):
                for j in range(i + 1, L):
                    T2[i, j] = theta_parts[2][idx]
                    idx += 1
            y += np.sum((X_bin @ T2) * X_bin, axis=1)
        return y

    @staticmethod
    def prox_onesided_l1(v, y_min, rho):
        step = 1.0 / rho
        return np.where(v <= y_min, v, np.where(v <= y_min + step, y_min, v - step))

    @staticmethod
    def prox_tobit_quad(v, y_min, rho, beta):
        return np.where(v <= y_min, v, (beta * y_min + rho * v) / (beta + rho))

    @staticmethod
    def prox_sym_huber(v, y, rho, beta):
        s_v = v - y
        thr = 1.0 / beta + 1.0 / rho
        s_new = np.where(
            np.abs(s_v) <= thr,
            (rho / (rho + beta)) * s_v,
            s_v - np.sign(s_v) / rho,
        )
        return y + s_new

    def fit_admm(self, y_obs, mask_obs, censored_mask=None, y_min=-3.0,
                 loss="epi_cens_symh", beta_h=3.0, base_lams=(0.0, 0.02, 0.15),
                 rho=2.0, max_iter=2000, eps_abs=1e-4, eps_rel=1e-3):
        if loss in ("l1", "naive_tobit_l1", "epi_cens_l1"):
            lams = [c for c in base_lams]
        else:
            lams = [c * beta_h for c in base_lams]
        rhos = [rho] * len(self.layers)
        B_inv = self._build_B_inv(rhos, lams)

        theta = [np.zeros(d) for d in self.dims]
        z = {k: np.zeros(math.comb(self.L, k)) for k in self.layers}
        u = {k: np.zeros(math.comb(self.L, k)) for k in self.layers}
        thr = 1.0 / beta_h + 1.0 / rho
        sqrt_n = math.sqrt(self.n_split)
        iters_used = max_iter
        converged = False

        for it in range(1, max_iter + 1):
            rhs = [np.zeros(d) for d in self.dims]
            for k in self.layers:
                target = z[k] - u[k]
                for r in range(min(self.R, k) + 1):
                    rhs[r] += rho * (self.WT[(r, k)] @ target)
            theta = self.apply_G_inv(rhs, B_inv)

            preds = self.forward(theta)
            check = (it % 25 == 0)
            r_sq = s_sq = p_sq = z_sq = ru_sq = 0.0

            for k in self.layers:
                v = preds[k] + u[k]
                zk = v.copy()
                obs = mask_obs[k]
                cens = censored_mask[k] if censored_mask is not None else np.zeros_like(obs, dtype=bool)
                unc = obs & (~cens)

                if loss == "ls":
                    zk[obs] = (beta_h * y_obs[k][obs] + rho * v[obs]) / (beta_h + rho)
                elif loss == "l1":
                    diff = v[obs] - y_obs[k][obs]
                    zk[obs] = y_obs[k][obs] + np.sign(diff) * np.maximum(np.abs(diff) - 1.0 / rho, 0.0)
                elif loss == "naive_tobit_l1":
                    diff = v[unc] - y_obs[k][unc]
                    zk[unc] = y_obs[k][unc] + np.sign(diff) * np.maximum(np.abs(diff) - 1.0 / rho, 0.0)
                    zk[cens] = np.minimum(v[cens], y_min)
                elif loss == "epi_cens_l1":
                    diff = v[unc] - y_obs[k][unc]
                    zk[unc] = y_obs[k][unc] + np.sign(diff) * np.maximum(np.abs(diff) - 1.0 / rho, 0.0)
                    if k <= self.R:
                        zk[cens] = self.prox_tobit_quad(v[cens], y_min, rho, beta_h)
                    else:
                        zk[cens] = self.prox_onesided_l1(v[cens], y_min, rho)
                elif loss == "epi_cens_symh":
                    if k <= self.R:
                        zk[unc] = (beta_h * y_obs[k][unc] + rho * v[unc]) / (beta_h + rho)
                        zk[cens] = self.prox_tobit_quad(v[cens], y_min, rho, beta_h)
                    else:
                        zk[unc] = self.prox_sym_huber(v[unc], y_obs[k][unc], rho, beta_h)
                        sc_v = v[cens] - y_min
                        sc_new = np.where(
                            sc_v <= 0.0, sc_v,
                            np.where(sc_v < thr, (rho / (rho + beta_h)) * sc_v, sc_v - 1.0 / rho)
                        )
                        zk[cens] = y_min + sc_new
                elif loss == "epi_cens_asym":
                    if k <= self.R:
                        zk[unc] = (beta_h * y_obs[k][unc] + rho * v[unc]) / (beta_h + rho)
                        zk[cens] = self.prox_tobit_quad(v[cens], y_min, rho, beta_h)
                    else:
                        s_v = v[unc] - y_obs[k][unc]
                        s_new = np.where(s_v < thr, (rho / (rho + beta_h)) * s_v, s_v - 1.0 / rho)
                        zk[unc] = y_obs[k][unc] + s_new
                        sc_v = v[cens] - y_min
                        sc_new = np.where(
                            sc_v <= 0.0, sc_v,
                            np.where(sc_v < thr, (rho / (rho + beta_h)) * sc_v, sc_v - 1.0 / rho)
                        )
                        zk[cens] = y_min + sc_new

                u_new = u[k] + preds[k] - zk
                if check:
                    r_sq += float(np.sum((preds[k] - zk) ** 2))
                    s_sq += float(np.sum((rho * (zk - z[k])) ** 2))
                    p_sq += float(np.sum(preds[k] ** 2))
                    z_sq += float(np.sum(zk ** 2))
                    ru_sq += float(np.sum((rho * u_new) ** 2))
                z[k] = zk
                u[k] = u_new

            if check:
                eps_pri = sqrt_n * eps_abs + eps_rel * max(math.sqrt(p_sq), math.sqrt(z_sq))
                eps_dual = sqrt_n * eps_abs + eps_rel * math.sqrt(ru_sq)
                if math.sqrt(r_sq) <= eps_pri and math.sqrt(s_sq) <= eps_dual:
                    iters_used = it
                    converged = True
                    break
        return theta, iters_used, converged

def flip_geno(s):
    return "".join('1' if c == '0' else '0' for c in s)

def build_layer_arrays(L, layers, geno_to_y):
    y_full, valid_mask, layer_keys = {}, {}, {}
    for k in layers:
        K_list = list(itertools.combinations(range(L), k))
        yk = np.full(len(K_list), np.nan, dtype=np.float64)
        keys_k = []
        for idx, K in enumerate(K_list):
            bits = ['0'] * L
            for pos in K:
                bits[pos] = '1'
            s = "".join(bits)
            keys_k.append(s)
            if s in geno_to_y and not np.isnan(geno_to_y[s]):
                yk[idx] = geno_to_y[s]
        y_full[k] = yk
        valid_mask[k] = ~np.isnan(yk)
        layer_keys[k] = keys_k
    return y_full, valid_mask, layer_keys

def eval_landscape(name, L, geno_to_y_raw, y_min_raw, floor_tol=1e-6, flip_bits=False,
                   layers=(0, 1, 2, 3, 4), obs_rates=None, n_trials=10):
    if obs_rates is None:
        obs_rates = {0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}
    if flip_bits:
        geno_to_y_raw = {flip_geno(k): v for k, v in geno_to_y_raw.items()}
    geno_to_y_clean = {k: v for k, v in geno_to_y_raw.items() if not np.isnan(v)}

    solver = SparseMultiLayerBooleanSolver(L, 2, layers)
    y_full_raw, valid_mask, layer_keys = build_layer_arrays(L, layers, geno_to_y_clean)

    all_keys = list(geno_to_y_clean.keys())
    X_all = np.array([[int(c) for c in s] for s in all_keys], dtype=np.float64)
    y_all_raw = np.array([geno_to_y_clean[s] for s in all_keys], dtype=np.float64)
    wt_all = X_all.sum(axis=1).astype(int)
    key_to_allidx = {s: i for i, s in enumerate(all_keys)}

    methods = [
        ("Multi-Layer LS (Ridge)", "ls"),
        ("Multi-Layer Sym-L1", "l1"),
        ("Naive Hard-Tobit + L1", "naive_tobit_l1"),
        ("Epi-Censored L1 (Ours)", "epi_cens_l1"),
        ("Epi-Cens Sym-H (Ours)", "epi_cens_symh"),
        ("Epi-Cens Asym-H (Ours)", "epi_cens_asym"),
    ]
    res = {m[0]: {"dt": [], "it": [], "conv": [], "rmse_unc": [], "rmse_clip": [], "rho_held": [], "rho_all_unseen": []} for m in methods}
    obs_cnts, cens_cnts = [], []

    for seed in range(100, 100 + n_trials):
        rng = np.random.default_rng(seed)
        mask_obs, cens_mask = {}, {}
        train_all_mask = np.zeros(len(all_keys), dtype=bool)
        train_unc_vals = []
        n_obs, n_cens = 0, 0

        for k in layers:
            n_k = len(y_full_raw[k])
            mk = valid_mask[k] & (rng.random(n_k) < obs_rates[k])
            ck = mk & (y_full_raw[k] <= y_min_raw + floor_tol)
            mask_obs[k] = mk
            cens_mask[k] = ck
            n_obs += int(mk.sum())
            n_cens += int(ck.sum())
            unc_k = mk & (~ck)
            if unc_k.any():
                train_unc_vals.append(y_full_raw[k][unc_k])
            for idx in np.where(mk)[0]:
                s = layer_keys[k][idx]
                if s in key_to_allidx:
                    train_all_mask[key_to_allidx[s]] = True

        obs_cnts.append(n_obs)
        cens_cnts.append(n_cens)

        if valid_mask[0][0] and mask_obs[0][0]:
            y_wt = float(y_full_raw[0][0])
        else:
            y_wt = float(np.median(np.concatenate(train_unc_vals)))
        train_unc_concat = np.concatenate(train_unc_vals)
        train_scale = max(float(np.std(train_unc_concat)) if len(train_unc_concat) > 5 else 1.0, 0.1)

        y_obs_norm = {k: np.where(valid_mask[k], (y_full_raw[k] - y_wt) / train_scale, 0.0) for k in layers}
        y_min_norm = (y_min_raw - y_wt) / train_scale
        unseen_ge2 = (wt_all >= 2) & (~train_all_mask)

        for mname, loss in methods:
            t0 = time.perf_counter()
            th_norm, iters_used, conv = solver.fit_admm(
                y_obs_norm, mask_obs, cens_mask, y_min=y_min_norm, loss=loss,
                beta_h=3.0, base_lams=(0.0, 0.02, 0.15), rho=2.0,
                max_iter=2000, eps_abs=1e-4, eps_rel=1e-3
            )
            dt = (time.perf_counter() - t0) * 1000.0

            preds_norm = solver.forward(th_norm)
            y_true_h, y_pred_h = [], []
            for k in (2, 3, 4):
                if k in layers:
                    held = valid_mask[k] & (~mask_obs[k])
                    y_true_h.append(y_full_raw[k][held])
                    y_pred_h.append(preds_norm[k][held] * train_scale + y_wt)
            y_true_h = np.concatenate(y_true_h)
            y_pred_h = np.concatenate(y_pred_h)

            unc_h = y_true_h > y_min_raw + floor_tol
            rmse_unc = np.sqrt(np.mean((y_pred_h[unc_h] - y_true_h[unc_h]) ** 2)) if unc_h.sum() > 2 else np.nan
            rmse_clip = np.sqrt(np.mean((np.maximum(y_pred_h, y_min_raw) - y_true_h) ** 2))
            rho_held = spearmanr(y_pred_h, y_true_h).statistic

            y_pred_unseen = solver.predict_binary_matrix(th_norm, X_all[unseen_ge2]) * train_scale + y_wt
            rho_all_unseen = spearmanr(y_pred_unseen, y_all_raw[unseen_ge2]).statistic

            res[mname]["dt"].append(dt)
            res[mname]["it"].append(iters_used)
            res[mname]["conv"].append(int(conv))
            res[mname]["rmse_unc"].append(rmse_unc)
            res[mname]["rmse_clip"].append(rmse_clip)
            res[mname]["rho_held"].append(rho_held)
            res[mname]["rho_all_unseen"].append(rho_all_unseen)

    tot_floor = np.mean(y_all_raw <= y_min_raw + floor_tol) * 100
    print(f"\n=== {name} (L={L}, N={len(all_keys)}, floor={tot_floor:.1f}%, avg_obs={np.mean(obs_cnts):.0f} [{100*np.mean(obs_cnts)/len(all_keys):.1f}%], obs_cens={100*np.mean(cens_cnts)/max(np.mean(obs_cnts),1):.1f}%, {n_trials} seeds) ===")
    print(f"{'Method':24s} | {'ms':>5s} | {'it':>4s} | {'conv':>4s} | {'RMSE_unc':>13s} | {'RMSE_clp':>13s} | {'rho_234':>13s} | {'rho_unseen':>13s}")
    print("-" * 111)
    for mname, _ in methods:
        s = res[mname]
        print(f"{mname:24s} | {np.mean(s['dt']):5.1f} | {np.mean(s['it']):4.0f} | {100*np.mean(s['conv']):3.0f}% | "
              f"{np.mean(s['rmse_unc']):.4f}±{np.std(s['rmse_unc']):.4f} | "
              f"{np.mean(s['rmse_clip']):.4f}±{np.std(s['rmse_clip']):.4f} | "
              f"{np.mean(s['rho_held']):.4f}±{np.std(s['rho_held']):.4f} | "
              f"{np.mean(s['rho_all_unseen']):.4f}±{np.std(s['rho_all_unseen']):.4f}")

    # Paired per-seed difference analysis: Epi-Cens Sym-H minus each baseline
    ours = res["Epi-Cens Sym-H (Ours)"]
    print("  Paired Delta (Epi-Cens Sym-H minus Baseline; negative RMSE & positive rho = Ours better):")
    for base_name in ["Multi-Layer LS (Ridge)", "Multi-Layer Sym-L1", "Naive Hard-Tobit + L1"]:
        b = res[base_name]
        parts = []
        for key, lbl in [("rmse_unc", "dRMSE_unc"), ("rmse_clip", "dRMSE_clp"), ("rho_all_unseen", "drho_unseen")]:
            diff = np.array(ours[key]) - np.array(b[key])
            p_val = float(ttest_rel(ours[key], b[key]).pvalue)
            parts.append(f"{lbl}={np.mean(diff):+.4f}±{np.std(diff):.4f} (p={p_val:.3g})")
        print(f"    vs {base_name:22s}: " + " | ".join(parts))

if __name__ == "__main__":
    df1 = pd.read_csv("data/cr9114.csv", dtype={"genotype": str})
    eval_landscape("1a. CR9114-H1 (mature-anchored, L=16)", 16, dict(zip(df1["genotype"], df1["h1_mean"])), y_min_raw=7.0,
                   flip_bits=True, obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, n_trials=10)
    eval_landscape("1b. CR9114-H3 (mature-anchored, L=16, 89% floor)", 16, dict(zip(df1["genotype"], df1["h3_mean"])), y_min_raw=6.0,
                   flip_bits=True, obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, n_trials=10)

    df2 = pd.read_csv("data/cr6261.csv", dtype={"genotype": str})
    eval_landscape("2a. CR6261-H1 (mature-anchored, L=11)", 11, dict(zip(df2["genotype"], df2["h1_mean"])), y_min_raw=7.0,
                   flip_bits=True, obs_rates={0: 1.0, 1: 1.0, 2: 0.60, 3: 0.30, 4: 0.15}, n_trials=10)
    eval_landscape("2b. CR6261-H9 (mature-anchored, L=11, 20% floor)", 11, dict(zip(df2["genotype"], df2["h9_mean"])), y_min_raw=7.0,
                   flip_bits=True, obs_rates={0: 1.0, 1: 1.0, 2: 0.60, 3: 0.30, 4: 0.15}, n_trials=10)

    df3 = pd.read_csv("data/omicron_ace2.tsv", sep="\t", dtype={"geno": str})
    df3["geno_pad"] = df3["geno"].str.zfill(15)
    eval_landscape("3. Omicron BA.1 ACE2 (WT-anchored, L=15, 0% floor)", 15, dict(zip(df3["geno_pad"], df3["log10Kd"])), y_min_raw=6.87,
                   flip_bits=False, obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.25, 4: 0.10}, n_trials=10)

    df4 = pd.read_excel("data/poelwijk_gfp.xlsx", sheet_name="genodata").iloc[1:].copy()
    g4 = df4.iloc[:, 0].astype(str).str.replace("'", "", regex=False).str.strip()
    y4 = pd.to_numeric(df4.iloc[:, 2], errors="coerce")
    eval_landscape("4. Poelwijk mTagBFP2-GFP (WT-anchored, L=13, 54% dark)", 13, dict(zip(g4, y4)), y_min_raw=0.32,
                   floor_tol=0.0, flip_bits=False, obs_rates={0: 1.0, 1: 1.0, 2: 0.50, 3: 0.30, 4: 0.15}, n_trials=10)
