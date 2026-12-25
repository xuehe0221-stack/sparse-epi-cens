"""
Generalized Theorem A (v7.0):
Exact Factorization-Free Block-Diagonal Inverse of the q-ary (S_m wr S_L) Multi-Layer
Boolean/Hamming-Lattice Gram Operator for arbitrary alphabet size q = m + 1 (e.g., q=2, 4, 20).

Decomposes the parameter space (theta_0, theta_1 in R^{L x m}, theta_2 in R^{C(L,2) x m x m})
into 3 orthogonal S_m-color sectors, each simultaneously diagonalized by S_L / S_{L-1}:
  1. Color-Mean Sector (V_0):       1 + L + C(L,2) dims -> 3x3 + 2x2 + 1x1 scalar inverses.
  2. Single-Contrast Sector (V_10): L*(m-1) + 2*C(L,2)*(m-1) dims -> 2x2 + 1x1 scalar inverses.
  3. Double-Contrast Sector (V_11): C(L,2)*(m-1)^2 dims -> SINGLE 1x1 SCALAR INVERSE!

Total cost: O(P) time and O(P) memory, ZERO dense matrices, machine-precision exact.
"""
import itertools, math, time
import numpy as np


def _comb(n, k):
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


class QaryTheoremAOperator:
    def __init__(self, L, q, layers):
        assert L >= 2 and q >= 2
        self.L = L
        self.q = q
        self.m = q - 1  # number of non-WT mutant alleles per site
        self.layers = tuple(layers)
        self.pairs = list(itertools.combinations(range(L), 2))
        self.n_pairs = len(self.pairs)
        self.pair_to_idx = {p: idx for idx, p in enumerate(self.pairs)}

    def _layer_moments(self, rhos):
        """
        Compute exact S_m wr S_L overlap scalars c_j = sum_k rho_k * C(L-j, k-j) * m^{k-j}
        for j = 0, 1, 2, 3, 4.
        """
        m = self.m
        L = self.L
        c = [0.0] * 5
        for k, rho_k in zip(self.layers, rhos):
            for j in range(5):
                if k >= j and L >= j:
                    c[j] += rho_k * _comb(L - j, k - j) * (m ** (k - j))
        return c

    def build_blocks(self, rhos, lams):
        """
        Precompute exact small-matrix inverses (one 3x3, two 2x2, three 1x1 scalars)
        for G = sum_k rho_k W_k^T W_k + diag(lam0, lam1, lam2).
        """
        L, m = self.L, self.m
        lam0, lam1, lam2 = lams
        c0, c1, c2, c3, c4 = self._layer_moments(rhos)

        # ------------------------------------------------------------------
        # 1. Color-Mean Sector V_00:
        #    Represented in normalized color-mean coordinates:
        #      u0 = theta_0
        #      u1[i] = (1/sqrt(m)) * sum_a theta_1[i, a]
        #      u2[i,j] = (1/m) * sum_{a,b} theta_2[i,j,a,b]
        #    In these orthonormal coordinates, the Gram matrix on (u0, u1, u2) is:
        #      (0,0): c0 + lam0
        #      (0,1): sqrt(m)*c1
        #      (0,2): m*c2
        #      (1,1): diag = c1 + lam1, off-diag (i!=i') = m*c2
        #      (1,2): i in {p,q} => sqrt(m)*c2; i not in {p,q} => m*sqrt(m)*c3
        #      (2,2): |cap|=2 => c2 + lam2; |cap|=1 => m*c3; |cap|=0 => m^2*c4
        #    Now project onto the 3 S_L irreps (V_0^(L), V_1^(L), V_2^(L)) using exact
        #    normalized Johnson scheme basis:
        #      - V_0^(L) (dim 1 per order: e0 = 1, e1 = 1_L/sqrt(L), e2 = 1_{C(L,2)}/sqrt(C(L,2)))
        #      - V_1^(L) (dim L-1: v1 with sum v1=0; v2[i,j] = (v1[i]+v1[j])/sqrt(L-2))
        #      - V_2^(L) (dim C(L,2)-L: v2 with sum_{j!=i} v2[i,j] = 0 for all i)
        # ------------------------------------------------------------------
        n2 = self.n_pairs
        sqL = math.sqrt(L)
        sqN2 = math.sqrt(n2)

        # V_0^(L) 3x3 matrix:
        a00 = c0 + lam0
        a01 = math.sqrt(m) * c1 * sqL
        a02 = m * c2 * sqN2
        a11 = (c1 + lam1) + (L - 1) * m * c2
        # Sum over pairs of (1,2) entry for fixed i: (L-1) incident pairs + C(L-1,2) disjoint pairs
        row_12_sum = (L - 1) * math.sqrt(m) * c2 + _comb(L - 1, 2) * (m * math.sqrt(m) * c3)
        a12 = row_12_sum * sqL / sqN2
        a22 = (c2 + lam2) + 2 * (L - 2) * m * c3 + _comb(L - 2, 2) * (m * m * c4)
        M_00_0 = np.array([
            [a00, a01, a02],
            [a01, a11, a12],
            [a02, a12, a22],
        ], dtype=np.float64)
        inv_00_0 = np.linalg.inv(M_00_0)

        # V_1^(L) 2x2 matrix (exists for L >= 2; pair component exists for L >= 3):
        b11 = (c1 + lam1) - m * c2
        if L >= 3:
            # For v1 with sum v1 = 0, define normalized u2[i,j] = (v1[i]+v1[j])/sqrt(L-2).
            # (G12 u2)[i] = sum_{j!=i} sqrt(m)*c2*(v1[i]+v1[j])/sqrt(L-2)
            #             + sum_{p<q, i not in {p,q}} m*sqrt(m)*c3*(v1[p]+v1[q])/sqrt(L-2)
            # Note sum_{j!=i}(v1[i]+v1[j]) = (L-2)*v1[i];
            # and sum_{p<q, i not in {p,q}}(v1[p]+v1[q]) = (L-2)*sum_{p!=i} v1[p] = -(L-2)*v1[i]!
            b12 = math.sqrt(L - 2) * (math.sqrt(m) * c2 - m * math.sqrt(m) * c3)
            # (G22 u2)[i,j]:
            #   self: (c2 + lam2) * (v1[i]+v1[j])
            #   |cap|=1 (k != i,j): sum_{k!=i,j} [(v1[i]+v1[k]) + (v1[j]+v1[k])]
            #       = (L-2)*(v1[i]+v1[j]) + 2*(-v1[i]-v1[j]) = (L-4)*(v1[i]+v1[j])
            #   |cap|=0: sum_{p<q disjoint from i,j} (v1[p]+v1[q]) = (L-3)*(-v1[i]-v1[j]) = -(L-3)*(v1[i]+v1[j])
            b22 = (c2 + lam2) + (L - 4) * m * c3 - (L - 3) * (m * m * c4)
            M_00_1 = np.array([[b11, b12], [b12, b22]], dtype=np.float64)
            inv_00_1 = np.linalg.inv(M_00_1)
        else:
            inv_00_1 = np.array([[1.0 / b11]], dtype=np.float64)

        # V_2^(L) 1x1 scalar (exists for L >= 4):
        # For u2 with row sums 0: sum_{k!=i,j}(u2[i,k]+u2[j,k]) = -2*u2[i,j];
        # sum_{disjoint} u2[p,q] = -sum_{not disjoint} u2 = -(u2[i,j] - 2*u2[i,j]) = +u2[i,j]!
        s_00_2 = (c2 + lam2) - 2.0 * m * c3 + (m * m * c4)
        inv_00_2 = 1.0 / s_00_2 if L >= 4 else 0.0

        # ------------------------------------------------------------------
        # 2. Single-Contrast Sector V_10 (exists for m >= 2):
        #    For each fixed site i and color-contrast direction w in V_perp:
        #      x1 = theta_1^perp[i, w]
        #      x2[j] = (1/sqrt(m)) * sum_b theta_2^perp_i_mean_j[{i,j}, w, b]  for j != i
        #    In these orthonormal coordinates:
        #      G(x1, x1) = c1 + lam1
        #      G(x1, x2[j]) = sqrt(m) * c2  (for every j != i)
        #      G(x2[j], x2[j]) = c2 + lam2
        #      G(x2[j], x2[j']) = m * c3    (for j != j', both != i; shared site i has same color!)
        #    Note: NO coupling across different contrast sites i != i' (because P_perp 1_m = 0)!
        #    Decomposing x2 in R^{L-1} into (L-1)-mean vs (L-1)-contrast:
        #      - (L-1)-mean (2x2 with x1):
        #          [[c1 + lam1,                 sqrt(L-1)*sqrt(m)*c2],
        #           [sqrt(L-1)*sqrt(m)*c2,      c2 + lam2 + (L-2)*m*c3]]
        #      - (L-1)-contrast (1x1 scalar):
        #          c2 + lam2 - m*c3
        # ------------------------------------------------------------------
        if m >= 2:
            M_10_0 = np.array([
                [c1 + lam1, math.sqrt((L - 1) * m) * c2],
                [math.sqrt((L - 1) * m) * c2, (c2 + lam2) + (L - 2) * m * c3],
            ], dtype=np.float64)
            inv_10_0 = np.linalg.inv(M_10_0)
            inv_10_1 = 1.0 / ((c2 + lam2) - m * c3) if L >= 3 else 0.0
            inv_11 = 1.0 / (c2 + lam2)
        else:
            inv_10_0 = None
            inv_10_1 = 0.0
            inv_11 = 0.0

        return {
            "inv_00_0": inv_00_0,
            "inv_00_1": inv_00_1,
            "inv_00_2": inv_00_2,
            "inv_10_0": inv_10_0,
            "inv_10_1": inv_10_1,
            "inv_11": inv_11,
        }

    def apply_G_inv(self, rhs0, rhs1, rhs2, blocks):
        """
        Apply G^{-1} to (rhs0: float, rhs1: (L, m), rhs2: (n_pairs, m, m)) in exact O(P) time.
        Convention for rhs2[p_idx, a, b]: pair (i, j) with i < j, allele a at site i, allele b at site j.
        """
        L, m = self.L, self.m
        n2 = self.n_pairs
        sqM = math.sqrt(m)

        # ---- Step 1: Decompose rhs1 (L, m) into color-mean & color-contrast ----
        # Normalized color-mean: u1[i] = sum_a rhs1[i, a] / sqrt(m)
        u1 = np.sum(rhs1, axis=1) / sqM                       # (L,)
        r1_perp = rhs1 - (u1[:, None] / sqM)                  # (L, m), zero row-sum

        # ---- Step 2: Decompose rhs2 (n_pairs, m, m) into 4 orthogonal color parts ----
        #   - u2_00[p] = sum_{a,b} rhs2[p, a, b] / m                        (V_0 x V_0)
        #   - r2_i_perp[p, a] = sum_b rhs2[p, a, b] / sqrt(m) - u2_00[p]/sqrt(m)  (V_perp on site i, V_0 on site j)
        #   - r2_j_perp[p, b] = sum_a rhs2[p, a, b] / sqrt(m) - u2_00[p]/sqrt(m)  (V_0 on site i, V_perp on site j)
        #   - r2_11[p, a, b] = remainder                                    (V_perp x V_perp)
        sum_b = np.sum(rhs2, axis=2) / sqM                    # (n_pairs, m)
        sum_a = np.sum(rhs2, axis=1) / sqM                    # (n_pairs, m)
        u2_00 = np.sum(sum_b, axis=1) / sqM                   # (n_pairs,)
        r2_i_perp = sum_b - u2_00[:, None] / sqM              # (n_pairs, m)
        r2_j_perp = sum_a - u2_00[:, None] / sqM              # (n_pairs, m)
        r2_11 = (
            rhs2
            - (u2_00[:, None, None] / m)
            - (r2_i_perp[:, :, None] / sqM)
            - (r2_j_perp[:, None, :] / sqM)
        )

        # ---- Step 3: Solve Sector V_00 via S_L Johnson decomposition ----
        sqL = math.sqrt(L)
        sqN2 = math.sqrt(n2)

        # V_0^(L) projection
        c0_0 = float(rhs0)
        c1_0 = float(np.sum(u1)) / sqL
        c2_0 = float(np.sum(u2_00)) / sqN2
        sol_0 = blocks["inv_00_0"] @ np.array([c0_0, c1_0, c2_0])
        out0 = float(sol_0[0])

        # Residuals orthogonal to V_0^(L)
        u1_rem = u1 - c1_0 / sqL                              # (L,), sum=0
        u2_rem = u2_00 - c2_0 / sqN2                          # (n_pairs,), sum=0

        # V_1^(L) projection
        if L >= 3:
            # Compute row sums of symmetric matrix U2_rem
            row_sum_u2 = np.zeros(L, dtype=np.float64)
            for p_idx, (i, j) in enumerate(self.pairs):
                val = u2_rem[p_idx]
                row_sum_u2[i] += val
                row_sum_u2[j] += val
            # Normalized projection onto V_1^(L): v2_1[i] = row_sum_u2[i] / sqrt(L-2)
            v2_1 = row_sum_u2 / math.sqrt(L - 2)
            inv1 = blocks["inv_00_1"]
            sol_1_u1 = inv1[0, 0] * u1_rem + inv1[0, 1] * v2_1
            sol_1_v2 = inv1[1, 0] * u1_rem + inv1[1, 1] * v2_1

            # Project u2_rem onto V_1^(L) to extract V_2^(L) remainder
            u2_v1_proj = np.empty(n2, dtype=np.float64)
            u2_v1_sol = np.empty(n2, dtype=np.float64)
            inv_sqLm2 = 1.0 / math.sqrt(L - 2)
            for p_idx, (i, j) in enumerate(self.pairs):
                u2_v1_proj[p_idx] = (v2_1[i] + v2_1[j]) * inv_sqLm2
                u2_v1_sol[p_idx] = (sol_1_v2[i] + sol_1_v2[j]) * inv_sqLm2
            u2_v2_rem = u2_rem - u2_v1_proj
            u2_v2_sol = blocks["inv_00_2"] * u2_v2_rem

            out_u1 = (sol_0[1] / sqL) + sol_1_u1
            out_u2_00 = (sol_0[2] / sqN2) + u2_v1_sol + u2_v2_sol
        else:
            # L == 2: n2 == 1, no V_1^(L) pair component, no V_2^(L)
            out_u1 = (sol_0[1] / sqL) + blocks["inv_00_1"][0, 0] * u1_rem
            out_u2_00 = np.array([sol_0[2] / sqN2], dtype=np.float64)

        # ---- Step 4: Solve Sector V_10 (single-contrast per site i) ----
        # Assemble for each site i, the sum of incident contrast vectors across j != i:
        #   sum_inc[i, :] = sum_{j > i} r2_i_perp[(i,j), :] + sum_{j < i} r2_j_perp[(j,i), :]
        if m >= 2:
            sum_inc = np.zeros((L, m), dtype=np.float64)
            for p_idx, (i, j) in enumerate(self.pairs):
                sum_inc[i] += r2_i_perp[p_idx]
                sum_inc[j] += r2_j_perp[p_idx]

            sqLm1 = math.sqrt(L - 1)
            mean_inc = sum_inc / sqLm1                        # (L, m) normalized (L-1)-mean
            inv10 = blocks["inv_10_0"]
            out_r1_perp = inv10[0, 0] * r1_perp + inv10[0, 1] * mean_inc
            sol_inc_mean = inv10[1, 0] * r1_perp + inv10[1, 1] * mean_inc  # (L, m)

            s10_1 = blocks["inv_10_1"]
            out_r2_i_perp = np.empty_like(r2_i_perp)
            out_r2_j_perp = np.empty_like(r2_j_perp)
            for p_idx, (i, j) in enumerate(self.pairs):
                rem_i = r2_i_perp[p_idx] - mean_inc[i] / sqLm1
                rem_j = r2_j_perp[p_idx] - mean_inc[j] / sqLm1
                out_r2_i_perp[p_idx] = sol_inc_mean[i] / sqLm1 + s10_1 * rem_i
                out_r2_j_perp[p_idx] = sol_inc_mean[j] / sqLm1 + s10_1 * rem_j

            # ---- Step 5: Solve Sector V_11 (double-contrast, 1x1 scalar!) ----
            out_r2_11 = blocks["inv_11"] * r2_11
        else:
            out_r1_perp = np.zeros_like(r1_perp)
            out_r2_i_perp = np.zeros_like(r2_i_perp)
            out_r2_j_perp = np.zeros_like(r2_j_perp)
            out_r2_11 = np.zeros_like(r2_11)

        # ---- Step 6: Recombine orthogonal color components ----
        out1 = (out_u1[:, None] / sqM) + out_r1_perp
        out2 = (
            (out_u2_00[:, None, None] / m)
            + (out_r2_i_perp[:, :, None] / sqM)
            + (out_r2_j_perp[:, None, :] / sqM)
            + out_r2_11
        )
        return out0, out1, out2


def build_exact_dense_gram(L, q, layers, rhos, lams):
    """Brute-force exact dense Gram matrix G = sum_k rho_k W_k^T W_k + diag(lams) for verification."""
    m = q - 1
    pairs = list(itertools.combinations(range(L), 2))
    n2 = len(pairs)
    P = 1 + L * m + n2 * m * m
    G = np.zeros((P, P), dtype=np.float64)
    G[0, 0] = lams[0]
    for idx in range(1, 1 + L * m):
        G[idx, idx] = lams[1]
    for idx in range(1 + L * m, P):
        G[idx, idx] = lams[2]

    # Exact closed-form block entries directly from counting (verified against explicit W_k for small cases)
    c = [0.0] * 5
    for k, rho_k in zip(layers, rhos):
        for j in range(5):
            if k >= j and L >= j:
                c[j] += rho_k * _comb(L - j, k - j) * (m ** (k - j))

    # (0,0)
    G[0, 0] += c[0]
    # (0,1)
    G[0, 1:1 + L * m] += c[1]
    G[1:1 + L * m, 0] += c[1]
    # (0,2)
    G[0, 1 + L * m:] += c[2]
    G[1 + L * m:, 0] += c[2]

    # (1,1)
    for i in range(L):
        for a in range(m):
            r1 = 1 + i * m + a
            for j in range(L):
                for b in range(m):
                    r2 = 1 + j * m + b
                    if i == j:
                        if a == b:
                            G[r1, r2] += c[1]
                    else:
                        G[r1, r2] += c[2]

    # (1,2)
    off2 = 1 + L * m
    for i in range(L):
        for a in range(m):
            r1 = 1 + i * m + a
            for p_idx, (p, qq) in enumerate(pairs):
                for b in range(m):
                    for d in range(m):
                        r2 = off2 + p_idx * m * m + b * m + d
                        if i == p:
                            val = c[2] if a == b else 0.0
                        elif i == qq:
                            val = c[2] if a == d else 0.0
                        else:
                            val = c[3]
                        G[r1, r2] += val
                        G[r2, r1] += val

    # (2,2)
    for p1, (i, j) in enumerate(pairs):
        for a in range(m):
            for b in range(m):
                r1 = off2 + p1 * m * m + a * m + b
                for p2, (p, qq) in enumerate(pairs):
                    for c_al in range(m):
                        for d_al in range(m):
                            r2 = off2 + p2 * m * m + c_al * m + d_al
                            if (i, j) == (p, qq):
                                val = c[2] if (a == c_al and b == d_al) else 0.0
                            elif i == p:
                                val = c[3] if a == c_al else 0.0
                            elif i == qq:
                                val = c[3] if a == d_al else 0.0
                            elif j == p:
                                val = c[3] if b == c_al else 0.0
                            elif j == qq:
                                val = c[3] if b == d_al else 0.0
                            else:
                                val = c[4]
                            G[r1, r2] += val
    return G


def verify_explicit_W_matches_dense_gram(L=4, q=3, layers=(0, 1, 2, 3, 4)):
    """Independently enumerate ALL q^L states to verify build_exact_dense_gram against explicit W^T W."""
    m = q - 1
    pairs = list(itertools.combinations(range(L), 2))
    n2 = len(pairs)
    P = 1 + L * m + n2 * m * m
    rhos = [0.7 + 0.3 * idx for idx in range(len(layers))]
    lams = (0.05, 0.13, 0.27)

    G_explicit = np.diag([lams[0]] + [lams[1]] * (L * m) + [lams[2]] * (n2 * m * m))
    for k, rho_k in zip(layers, rhos):
        rows = []
        for sites in itertools.combinations(range(L), k):
            for alleles in itertools.product(range(m), repeat=k):
                row = np.zeros(P, dtype=np.float64)
                row[0] = 1.0
                s_map = dict(zip(sites, alleles))
                for i, a in s_map.items():
                    row[1 + i * m + a] = 1.0
                for p_idx, (i, j) in enumerate(pairs):
                    if i in s_map and j in s_map:
                        row[1 + L * m + p_idx * m * m + s_map[i] * m + s_map[j]] = 1.0
                rows.append(row)
        W_k = np.vstack(rows)
        G_explicit += rho_k * (W_k.T @ W_k)

    G_formula = build_exact_dense_gram(L, q, layers, rhos, lams)
    err = np.linalg.norm(G_explicit - G_formula) / np.linalg.norm(G_explicit)
    print(f"[Sanity] Explicit enumerated W^T W vs counting Gram (L={L}, q={q}): rel_err = {err:.3e}")
    assert err < 1e-14


if __name__ == "__main__":
    verify_explicit_W_matches_dense_gram(L=4, q=3, layers=(0, 1, 2, 3, 4))
    verify_explicit_W_matches_dense_gram(L=4, q=4, layers=(0, 1, 2, 4))  # missing layer k=3!

    rng = np.random.default_rng(42)
    test_cases = [
        ("Binary (L=6, q=2, full)", 6, 2, (0, 1, 2, 3, 4), [1.0, 0.8, 1.2, 0.5, 0.3], (0.0, 0.1, 0.2)),
        ("RNA (L=5, q=4, missing k=3)", 5, 4, (0, 1, 2, 4), [1.0, 0.5, 0.7, 0.4], (0.01, 0.15, 0.35)),
        ("Protein 20-AA GB1-scale (L=4, q=20, full)", 4, 20, (0, 1, 2, 3, 4), [1.0, 0.9, 0.8, 0.6, 0.4], (0.0, 0.2, 0.5)),
        ("Protein 20-AA L=2 edge (L=2, q=20)", 2, 20, (0, 1, 2), [1.0, 0.5, 0.3], (0.0, 0.1, 0.2)),
        ("Protein 20-AA L=3 edge (L=3, q=20)", 3, 20, (0, 1, 2, 3), [1.0, 0.5, 0.3, 0.2], (0.0, 0.1, 0.2)),
    ]

    print("\n=== Generalized Theorem A (q-ary S_m wr S_L) vs Dense np.linalg.solve ===")
    for label, L, q, layers, rhos, lams in test_cases:
        m = q - 1
        n2 = math.comb(L, 2)
        P = 1 + L * m + n2 * m * m
        op = QaryTheoremAOperator(L, q, layers)
        blocks = op.build_blocks(rhos, lams)

        rhs0 = float(rng.normal())
        rhs1 = rng.normal(size=(L, m))
        rhs2 = rng.normal(size=(n2, m, m))
        rhs_vec = np.concatenate([[rhs0], rhs1.ravel(), rhs2.ravel()])

        t0 = time.perf_counter()
        o0, o1, o2 = op.apply_G_inv(rhs0, rhs1, rhs2, blocks)
        t_fast = (time.perf_counter() - t0) * 1000.0
        sol_fast = np.concatenate([[o0], o1.ravel(), o2.ravel()])

        t1 = time.perf_counter()
        G_dense = build_exact_dense_gram(L, q, layers, rhos, lams)
        sol_dense = np.linalg.solve(G_dense, rhs_vec)
        t_dense = (time.perf_counter() - t1) * 1000.0

        rel_err = np.linalg.norm(sol_fast - sol_dense) / np.linalg.norm(sol_dense)
        print(f"  {label:44s} | P={P:4d} | rel_err={rel_err:.3e} | fast={t_fast:6.3f}ms vs dense={t_dense:8.2f}ms")
        assert rel_err < 1e-12, f"FAILED on {label}: {rel_err}"

    # Speed benchmark on L=16, q=20 (P = 43,625 parameters -> dense solve would need 15 GB RAM & minutes!)
    L_big, q_big = 16, 20
    m_big = q_big - 1
    n2_big = math.comb(L_big, 2)
    P_big = 1 + L_big * m_big + n2_big * m_big * m_big
    op_big = QaryTheoremAOperator(L_big, q_big, (0, 1, 2, 3, 4))
    blocks_big = op_big.build_blocks([0.5] * 5, (0.0, 0.1, 0.3))
    r0 = float(rng.normal())
    r1 = rng.normal(size=(L_big, m_big))
    r2 = rng.normal(size=(n2_big, m_big, m_big))
    t0 = time.perf_counter()
    for _ in range(10):
        op_big.apply_G_inv(r0, r1, r2, blocks_big)
    t_avg = (time.perf_counter() - t0) * 100.0
    print(f"\n[Scale Test] L=16, q=20 (P={P_big:,} params; dense G would be 15.2 GB!): exact G^-1 takes {t_avg:.2f} ms/call!")
