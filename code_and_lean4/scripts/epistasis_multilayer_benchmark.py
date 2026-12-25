"""
10-trial synthetic benchmark (L=13, 26.3% left-censored, 15% 3-way & 10% 4-way cliffs)
with Boyd et al. (2011) dimension-scaled ADMM stopping (eps_abs=1e-4, eps_rel=1e-3, max_iter=2000),
convergence rate tracking, and mean +/- std reporting across all 6 methods.
"""
import itertools, math, time
import numpy as np

def build_W(L, r, k):
    R_list = list(itertools.combinations(range(L), r))
    K_list = list(itertools.combinations(range(L), k))
    R_idx = {R: i for i, R in enumerate(R_list)}
    W = np.zeros((len(K_list), len(R_list)), dtype=float)
    for ki, K in enumerate(K_list):
        for R in itertools.combinations(K, r):
            W[ki, R_idx[R]] = 1.0
    return W

class MultiLayerBooleanSolver:
    def __init__(self, L, R, layers):
        if R > L // 2:
            raise ValueError(f"Theorem A requires R <= floor(L/2); got R={R}, L={L}.")
        self.L = L
        self.R = R
        self.layers = tuple(layers)
        self.W = {(a, b): build_W(L, a, b) for a in range(R + 1) for b in range(a, max(max(layers), R) + 1)}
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
                v_i = self.W[(i, r)].T @ rem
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

    @staticmethod
    def prox_onesided_l1(v, y_min, rho, weight=1.0):
        step = weight / rho
        return np.where(v <= y_min, v, np.where(v <= y_min + step, y_min, v - step))

    @staticmethod
    def prox_tobit_quad(v, y_min, rho, beta):
        return np.where(v <= y_min, v, (beta * y_min + rho * v) / (beta + rho))

    def fit_admm(self, y_obs, mask_obs, censored_mask=None, y_min=-3.0,
                 loss="epi_cens_asym", beta_asym=12.0, lams=None, rho=2.0,
                 max_iter=2000, eps_abs=1e-4, eps_rel=1e-3):
        if lams is None:
            lams = [0.0] + [1e-4] * self.R
        rhos = [rho] * len(self.layers)
        B_inv = self._build_B_inv(rhos, lams)

        theta = [np.zeros(d) for d in self.dims]
        z = {k: np.zeros(math.comb(self.L, k)) for k in self.layers}
        u = {k: np.zeros(math.comb(self.L, k)) for k in self.layers}
        thr = 1.0 / beta_asym + 1.0 / rho
        sqrt_n = math.sqrt(self.n_split)
        iters_used = max_iter
        converged = False

        for it in range(1, max_iter + 1):
            rhs = [np.zeros(d) for d in self.dims]
            for k in self.layers:
                target = z[k] - u[k]
                for r in range(min(self.R, k) + 1):
                    rhs[r] += rho * (self.W[(r, k)].T @ target)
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
                    zk[obs] = (y_obs[k][obs] + rho * v[obs]) / (1.0 + rho)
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
                        zk[cens] = self.prox_tobit_quad(v[cens], y_min, rho, beta_asym)
                    else:
                        zk[cens] = self.prox_onesided_l1(v[cens], y_min, rho, weight=1.0)
                elif loss == "epi_cens_asym":
                    if k <= self.R:
                        zk[unc] = (beta_asym * y_obs[k][unc] + rho * v[unc]) / (beta_asym + rho)
                        zk[cens] = self.prox_tobit_quad(v[cens], y_min, rho, beta_asym)
                    else:
                        s_v = v[unc] - y_obs[k][unc]
                        s_new = np.where(s_v < thr, (rho / (rho + beta_asym)) * s_v, s_v - 1.0 / rho)
                        zk[unc] = y_obs[k][unc] + s_new
                        sc_v = v[cens] - y_min
                        sc_new = np.where(
                            sc_v <= 0.0, sc_v,
                            np.where(sc_v < thr, (rho / (rho + beta_asym)) * sc_v, sc_v - 1.0 / rho)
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

def run_benchmark(n_trials=10):
    L, R = 13, 2
    layers = (0, 1, 2, 3, 4)
    solver = MultiLayerBooleanSolver(L, R, layers)
    W34 = build_W(L, 3, 4)

    methods = [
        ("Multi-Layer LS (Ridge)", "ls", 4.0),
        ("Multi-Layer Sym-L1", "l1", 4.0),
        ("Naive Hard-Tobit + L1", "naive_tobit_l1", 4.0),
        ("Epi-Censored L1 (Ours)", "epi_cens_l1", 4.0),
        ("Epi-Cens Asym-H (b=4)", "epi_cens_asym", 4.0),
        ("Epi-Cens Asym-H (b=12)", "epi_cens_asym", 12.0),
    ]
    stats = {m[0]: {"dt": [], "it": [], "conv": [], "rmse1": [], "rmse2": [], "r2": [], "r_e3": []} for m in methods}
    obs_counts, cens_counts = [], []

    for seed in range(2026, 2026 + n_trials):
        rng = np.random.default_rng(seed)
        theta_true = [
            np.array([0.0]),
            rng.normal(-0.4, 0.6, math.comb(L, 1)),
            rng.normal(0.0, 0.35, math.comb(L, 2)),
        ]
        theta_true[2] *= (rng.random(math.comb(L, 2)) < 0.4)
        e3_true = np.zeros(math.comb(L, 3))
        idx3 = rng.choice(math.comb(L, 3), size=int(0.15 * math.comb(L, 3)), replace=False)
        e3_true[idx3] = -rng.uniform(1.5, 4.0, size=len(idx3))
        e4_true = np.zeros(math.comb(L, 4))
        idx4 = rng.choice(math.comb(L, 4), size=int(0.10 * math.comb(L, 4)), replace=False)
        e4_true[idx4] = -rng.uniform(1.5, 4.0, size=len(idx4))

        preds_clean = solver.forward(theta_true)
        y_true_full = {
            0: preds_clean[0], 1: preds_clean[1], 2: preds_clean[2],
            3: preds_clean[3] + e3_true,
            4: preds_clean[4] + W34 @ e3_true + e4_true,
        }
        y_min, sigma = -3.0, 0.08
        obs_rates = {0: 1.0, 1: 1.0, 2: 0.60, 3: 0.35, 4: 0.15}
        y_obs, mask_obs, cens_mask = {}, {}, {}
        total_obs, total_cens = 0, 0
        for k in layers:
            n_k = math.comb(L, k)
            yk = y_true_full[k] + rng.normal(0.0, sigma, n_k)
            mk = rng.random(n_k) < obs_rates[k]
            ck = mk & (yk <= y_min)
            y_obs[k] = np.maximum(yk, y_min)
            mask_obs[k] = mk
            cens_mask[k] = ck
            total_obs += int(mk.sum())
            total_cens += int(ck.sum())
        obs_counts.append(total_obs)
        cens_counts.append(total_cens)

        for name, loss, beta in methods:
            t0 = time.perf_counter()
            th, it, conv = solver.fit_admm(y_obs, mask_obs, cens_mask, y_min=y_min, loss=loss,
                                           beta_asym=beta, rho=2.0, max_iter=2000, eps_abs=1e-4, eps_rel=1e-3)
            dt = (time.perf_counter() - t0) * 1000
            stats[name]["dt"].append(dt)
            stats[name]["it"].append(it)
            stats[name]["conv"].append(int(conv))
            stats[name]["rmse1"].append(np.sqrt(np.mean((th[1] - theta_true[1]) ** 2)))
            stats[name]["rmse2"].append(np.sqrt(np.mean((th[2] - theta_true[2]) ** 2)))
            stats[name]["r2"].append(np.corrcoef(th[2], theta_true[2])[0, 1])
            pred3 = solver.forward(th)[3]
            unc3 = mask_obs[3] & (~cens_mask[3])
            stats[name]["r_e3"].append(np.corrcoef(y_obs[3][unc3] - pred3[unc3], e3_true[unc3])[0, 1])

    print(f"Synthetic Benchmark ({n_trials} trials, Boyd ADMM eps_abs=1e-4, eps_rel=1e-3): L={L}, avg_obs={np.mean(obs_counts):.1f}, avg_cens={np.mean(cens_counts):.1f} ({100*np.mean(cens_counts)/np.mean(obs_counts):.1f}%)")
    print(f"{'Method':24s} | {'ms':>5s} | {'it':>4s} | {'conv':>4s} | {'RMSE(th1)':>13s} | {'RMSE(th2)':>13s} | {'r(th2)':>13s} | {'r(e3_res)':>13s}")
    print("-" * 112)
    for name, _, _ in methods:
        s = stats[name]
        print(f"{name:24s} | {np.mean(s['dt']):5.1f} | {np.mean(s['it']):4.0f} | {100*np.mean(s['conv']):3.0f}% | "
              f"{np.mean(s['rmse1']):.4f}±{np.std(s['rmse1']):.4f} | "
              f"{np.mean(s['rmse2']):.4f}±{np.std(s['rmse2']):.4f} | "
              f"{np.mean(s['r2']):.4f}±{np.std(s['r2']):.4f} | "
              f"{np.mean(s['r_e3']):.4f}±{np.std(s['r_e3']):.4f}")

if __name__ == "__main__":
    run_benchmark(n_trials=10)
