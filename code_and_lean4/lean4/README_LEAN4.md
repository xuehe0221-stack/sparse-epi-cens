# Lean 4 Formal Verification — Epistasis Track 1 (`HierEpi-Tobit` / `v7.5-Hier-Auto`)

## Verification Status

`EpistasisTrack1Verified.lean` is **mechanically verified end-to-end** with the standalone Lean 4 compiler (`Lean 4.14.0`, `lean-toolchain: leanprover/lean4:v4.14.0`) with:
- **Zero Mathlib dependencies** (compiles in ~1 second with standalone `lean`; unused `require mathlib` removed from `lakefile.lean`)
- **Zero `sorry` / `sorryAx`**
- **Zero custom global `axiom` declarations** (ordered real field + `exp`/`sqrt`/`abs` properties are packaged explicitly into a transparent typeclass/structure `RealSpec`, so every theorem is parameterized over any model of `RealSpec`)
- **29 public theorems across 6 groups** (`3 + 9 + 5 + 3 + 3 + 6`) audited via `#print axioms` — all depend solely on standard Lean core foundations (`{}`, `[propext]`, or `[propext, Classical.choice, Quot.sound]`).

### Quick Local Reproduction
```bash
lean lean4/EpistasisTrack1Verified.lean
```
Expected output: empty stdout/stderr, exit code `0`.

## Summary of Mechanically Verified Theorems (29 Public Theorems)

1. **Active-Set Exact Zero-Column Reduction (3 theorems)**
   - `active_set_predictor_invariant`: Zero columns contribute identically `0` to the linear predictor $\phi(x)$.
   - `active_set_sgl_le`: Setting any zero-column weight $w = 0$ is weakly optimal under the full Sparse Group Lasso penalty $\frac{1}{2}\lambda_2 w^2 + \lambda_1 |w| + \lambda_{\text{grp}}\sqrt{\text{restSq} + w^2}$.
   - `active_set_sgl_strict`: Strict optimality ($w = 0$ strictly lowers the objective) whenever $w \neq 0$ and at least one of $\lambda_2, \lambda_1, \lambda_{\text{grp}}$ is strictly positive.

2. **Global Piecewise `SoftSatMono` Construction (9 theorems)**
   - `softSatLeft_at_knot`, `softSatRight_at_knot`: Exact $C^0$ knot continuity at $k_0$ and $k_M$.
   - `softSatLeft_strictMono`, `softSatRight_strictMono`: Strict monotonicity on both exponential tails.
   - `softSatLeft_lower_bound`, `softSatRight_upper_bound`: Asymptotic tail bounds $c_0 - \tau_L s_0$ and $g_{\text{hi}} + \tau_R s_M$.
   - `softSatGlobal_strictMono`: Global strict monotonicity across all 9 regime-pair cases.
   - `softSatGlobal_bounded`: Global uniform two-sided boundedness for all $z \in \mathbb{R}$.
   - `strictMono_rank_invariance`: Exact pairwise rank preservation (Spearman / AUROC invariance).

3. **Huber & Left-Censored Tobit-Huber Loss & Gradient Theory (5 theorems)**
   - `huberLoss_nonneg`, `huberLoss_symm`: Nonnegativity and symmetry of $\ell_\delta(r)$.
   - `huberGrad_abs_le`: Uniform Lipschitz gradient bound $|\nabla \ell_\delta(r)| \le \delta$.
   - `tobitHuberGrad_bounds`: Left-censored Tobit-Huber gradient bounds $0 \le \nabla \ell_{\text{Tobit},\delta}(r) \le \delta$.
   - `huber_quad_subgradient`: Exact quadratic-regime convexity / supporting hyperplane inequality.

4. **$\varepsilon$-Safeguarded Unified Objective Descent & Finite Termination (3 theorems)**
   - `epsSafeguardTrace_step_le`, `epsSafeguardTrace_antitone`: Exact monotone non-increasing sequence $J_H^{(t)}$ under acceptance safeguard.
   - `eps_descent_step_budget`: Finite-step budget bound $\text{lb} + k \cdot \varepsilon \le J_H^{(0)}$.

5. **Generalized $q$-ary Zero-Sum Gauge & Orthogonal Projection (3 theorems)**
   - `qary_zero_sum_gauge`: Exact zero-sum identity $\sum_{a=0}^{q-1} (v_a - \bar{v}) = 0$ for arbitrary finite alphabet size $q \ge 1$.
   - `qary_zero_sum_idempotent`: Projection idempotence $P(P(v)) = P(v)$.
   - `qary_zero_sum_orthogonal_const`: Orthogonality to the constant subspace $\langle P(v), c\cdot\mathbf{1}\rangle = 0$.

6. **Hierarchical Mean-Centered Prior & Nonpositive Half-Space Projection $\Pi_{\le 0}$ (6 theorems)**
   - `projNonpos_le_zero`: $\Pi_{\le 0}(x) \le 0$ for all $x$.
   - `projNonpos_idempotent`: $\Pi_{\le 0}(\Pi_{\le 0}(x)) = \Pi_{\le 0}(x)$.
   - `projNonpos_nonexpansive`: $|\Pi_{\le 0}(a) - \Pi_{\le 0}(b)| \le |a - b|$ (1-Lipschitz non-expansiveness).
   - `hier_quadratic_term_nonpos`: $\mu_2 \binom{k}{2} \le 0$ whenever $\mu_2 \le 0$.
   - `hier_baseline_le_linear`: $\theta_0 + \mu_1 k + \mu_2 \binom{k}{2} \le \theta_0 + \mu_1 k$ whenever $\mu_2 \le 0$ (eliminating positive $O(k^2)$ extrapolation blow-up).
   - `nonpos_halfspace_convex`: Convexity of the nonpositive half-space $\{x : x \le 0\}$.

## Honest Scope Boundary
- **Specification-level verification only**: This Lean 4 file verifies the algebraic and order-theoretic mathematical specification over an abstract `RealSpec` interface. It does **not** depend on Mathlib's Dedekind/Cauchy `ℝ`, and it does **not** constitute a floating-point or Python code-level refinement proof of `solvers/v75_hier_solver.py`.
- Full wreath-product $S_m \wr S_L$ representation theory for $q$-ary combinatorial Fourier analysis (Theorem A) is verified numerically via `scripts/verify_qary_theorem_a.py` up to $L=4, q=5$, not formalized in Lean 4.
- Real-analytic $C^1$ derivative limits over `Mathlib.Analysis.Calculus` are not formalized here.

*(The original uncompiled draft `EpistasisTrack1Theorems.lean` is preserved alongside `EpistasisTrack1Verified.lean` for audit provenance.)*
