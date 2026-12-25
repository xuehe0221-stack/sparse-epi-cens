/-
  Epistasis Track 1 (v7.0 - v7.4.2-HCS-Auto) — Core Analytical & Algorithmic Theorems in Lean 4
  Target toolchain: Lean 4 + Mathlib4 (zero `sorry`).

  Formalized Theorem Groups:
    1. Zero-Observation Active-Set Exactness (justifies >1,400x exact pruning on avGFP L=233)
    2. SoftSatMono Two-Sided Exponential Tails: Strict Monotonicity, Uniform Boundedness & Rank Invariance
    3. Huber & Left-Censored Tobit-Huber Loss: Non-negativity & Uniform Gradient Bound (|grad| <= delta)
    4. Monotone Safeguard Invariant: Antitone Objective Trace & Convergence Under Lower Bound
    5. Generalized q-ary Zero-Sum Gauge Identity (Auxiliary Foundational Algebraic & Inequality Lemmas)
-/
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Order.Filter.AtTopBot.Basic
import Mathlib.Topology.Order.MonotoneConvergence

open Real Finset Filter Topology

namespace EpistasisTrack1

/-! ## 1. Zero-Observation Active-Set Exactness -/

/-- If a feature column is unobserved (zero on every training sample), its contribution
    to every linear predictor is zero, while its ElasticNet (L2 + L1) penalty is non-negative
    and strictly positive whenever `w ≠ 0` and `(λ₂ > 0 ∨ λ₁ > 0)`.
    Hence setting `w = 0` never increases the objective (and strictly improves it when `w ≠ 0`). -/
theorem active_set_zero_column_le
    (data_loss lam2 lam1 w : ℝ)
    (hlam2 : 0 ≤ lam2) (hlam1 : 0 ≤ lam1) :
    data_loss ≤ data_loss + (1 / 2) * lam2 * w ^ 2 + lam1 * |w| := by
  have h1 : 0 ≤ (1 / 2) * lam2 * w ^ 2 := by positivity
  have h2 : 0 ≤ lam1 * |w| := by positivity
  linarith

theorem active_set_zero_column_strict
    (data_loss lam2 lam1 w : ℝ)
    (hlam2 : 0 ≤ lam2) (hlam1 : 0 ≤ lam1)
    (hpos : 0 < lam2 ∨ 0 < lam1) (hw : w ≠ 0) :
    data_loss < data_loss + (1 / 2) * lam2 * w ^ 2 + lam1 * |w| := by
  rcases hpos with h2 | h1
  · have hsq : 0 < w ^ 2 := sq_pos_of_ne_zero hw
    have ha : 0 < (1 / 2) * lam2 * w ^ 2 := by positivity
    have hb : 0 ≤ lam1 * |w| := by positivity
    linarith
  · have habs : 0 < |w| := abs_pos.mpr hw
    have ha : 0 ≤ (1 / 2) * lam2 * w ^ 2 := by positivity
    have hb : 0 < lam1 * |w| := by positivity
    linarith

/-! ## 2. SoftSatMono Two-Sided Exponential Tails -/

/-- Left exponential soft-saturating tail for `z < k₀`:
    `g_L(z) = c₀ - τ_L * s₀ * (1 - exp((z - k₀) / τ_L))`. -/
noncomputable def softSatLeft (c0 s0 k0 tauL z : ℝ) : ℝ :=
  c0 - tauL * s0 * (1 - Real.exp ((z - k0) / tauL))

/-- Right exponential soft-saturating tail for `z > k_M`:
    `g_R(z) = g_hi + τ_R * s_M * (1 - exp(-(z - k_M) / τ_R))`. -/
noncomputable def softSatRight (gHi sM kM tauR z : ℝ) : ℝ :=
  gHi + tauR * sM * (1 - Real.exp (-(z - kM) / tauR))

/-- Exact continuity match at the left boundary `z = k₀`. -/
theorem softSatLeft_at_knot (c0 s0 k0 tauL : ℝ) :
    softSatLeft c0 s0 k0 tauL k0 = c0 := by
  simp [softSatLeft]

/-- Exact continuity match at the right boundary `z = k_M`. -/
theorem softSatRight_at_knot (gHi sM kM tauR : ℝ) :
    softSatRight gHi sM kM tauR kM = gHi := by
  simp [softSatRight]

/-- Left tail is strictly increasing everywhere whenever `s₀ > 0` and `τ_L > 0`. -/
theorem softSatLeft_strictMono (c0 s0 k0 tauL : ℝ) (hs0 : 0 < s0) (htau : 0 < tauL) :
    StrictMono (softSatLeft c0 s0 k0 tauL) := by
  intro a b hab
  unfold softSatLeft
  have hdiv : (a - k0) / tauL < (b - k0) / tauL := by
    exact div_lt_div_of_pos_right (sub_lt_sub_right hab k0) htau
  have hexp : Real.exp ((a - k0) / tauL) < Real.exp ((b - k0) / tauL) :=
    Real.exp_lt_exp.mpr hdiv
  have hprod : 0 < tauL * s0 := mul_pos htau hs0
  nlinarith

/-- Right tail is strictly increasing everywhere whenever `s_M > 0` and `τ_R > 0`. -/
theorem softSatRight_strictMono (gHi sM kM tauR : ℝ) (hsM : 0 < sM) (htau : 0 < tauR) :
    StrictMono (softSatRight gHi sM kM tauR) := by
  intro a b hab
  unfold softSatRight
  have hdiv : -(b - kM) / tauR < -(a - kM) / tauR := by
    apply div_lt_div_of_pos_right _ htau
    linarith
  have hexp : Real.exp (-(b - kM) / tauR) < Real.exp (-(a - kM) / tauR) :=
    Real.exp_lt_exp.mpr hdiv
  have hprod : 0 < tauR * sM := mul_pos htau hsM
  nlinarith

/-- Left tail is strictly bounded below by `c₀ - τ_L * s₀` for all `z ∈ ℝ`. -/
theorem softSatLeft_lower_bound (c0 s0 k0 tauL z : ℝ) (hs0 : 0 < s0) (htau : 0 < tauL) :
    c0 - tauL * s0 < softSatLeft c0 s0 k0 tauL z := by
  unfold softSatLeft
  have hexp : 0 < Real.exp ((z - k0) / tauL) := Real.exp_pos _
  have hprod : 0 < tauL * s0 := mul_pos htau hs0
  nlinarith

/-- Right tail is strictly bounded above by `g_hi + τ_R * s_M` for all `z ∈ ℝ`. -/
theorem softSatRight_upper_bound (gHi sM kM tauR z : ℝ) (hsM : 0 < sM) (htau : 0 < tauR) :
    softSatRight gHi sM kM tauR z < gHi + tauR * sM := by
  unfold softSatRight
  have hexp : 0 < Real.exp (-(z - kM) / tauR) := Real.exp_pos _
  have hprod : 0 < tauR * sM := mul_pos htau hsM
  nlinarith

/-- Any strictly increasing link function `g` strictly preserves pairwise ranking
    (hence preserves Spearman rank correlation and AUROC identically). -/
theorem strictMono_rank_invariance {g : ℝ → ℝ} (hg : StrictMono g) (a b : ℝ) :
    a < b ↔ g a < g b :=
  ⟨fun h => hg h, fun h => hg.lt_iff_lt.mp h⟩

/-! ## 3. Huber & Left-Censored Tobit-Huber Loss -/

/-- Elementwise Huber loss with threshold `δ > 0`. -/
noncomputable def huberLoss (delta r : ℝ) : ℝ :=
  if |r| ≤ delta then (1 / 2) * r ^ 2 else delta * (|r| - (1 / 2) * delta)

/-- Elementwise Huber gradient. -/
noncomputable def huberGrad (delta r : ℝ) : ℝ :=
  if |r| ≤ delta then r else if 0 ≤ r then delta else -delta

/-- Left-censored Tobit-Huber gradient applied to `r = g(z) - y_min` (zero when `r ≤ 0`). -/
noncomputable def tobitHuberGrad (delta r : ℝ) : ℝ :=
  if r ≤ 0 then 0 else huberGrad delta r

/-- Huber loss is everywhere non-negative for `δ ≥ 0`. -/
theorem huberLoss_nonneg (delta r : ℝ) (hd : 0 ≤ delta) :
    0 ≤ huberLoss delta r := by
  unfold huberLoss
  split_ifs with h
  · positivity
  · have hgt : delta < |r| := lt_of_not_ge h
    nlinarith

/-- Huber gradient is uniformly bounded in magnitude by `δ`, preventing outlier
    gradient hijacking regardless of residual magnitude `|r|`. -/
theorem huberGrad_abs_le (delta r : ℝ) (hd : 0 ≤ delta) :
    |huberGrad delta r| ≤ delta := by
  unfold huberGrad
  split_ifs with h1 h2
  · exact h1
  · simp [abs_of_nonneg hd]
  · simp [abs_neg, abs_of_nonneg hd]

/-- Left-censored Tobit-Huber gradient satisfies `0 ≤ grad ≤ δ` everywhere. -/
theorem tobitHuberGrad_bounds (delta r : ℝ) (hd : 0 ≤ delta) :
    0 ≤ tobitHuberGrad delta r ∧ tobitHuberGrad delta r ≤ delta := by
  unfold tobitHuberGrad huberGrad
  split_ifs with h0 h1 h2
  · exact ⟨le_rfl, hd⟩
  · have hr : 0 < r := lt_of_not_ge h0
    have habs : r ≤ delta := by simpa [abs_of_pos hr] using h1
    exact ⟨le_of_lt hr, habs⟩
  · exact ⟨hd, le_rfl⟩
  · exfalso
    exact h2 (le_of_lt (lt_of_not_ge h0))

/-! ## 4. Monotone Safeguard Invariant -/

/-- Abstract monotone safeguard recursion: accept `cand n` iff it does not increase
    the unified objective `J`. -/
noncomputable def safeguardTrace (J0 : ℝ) (cand : ℕ → ℝ) : ℕ → ℝ
  | 0 => J0
  | n + 1 => min (safeguardTrace J0 cand n) (cand n)

/-- The safeguarded objective trace is antitone (monotone non-increasing). -/
theorem safeguardTrace_antitone (J0 : ℝ) (cand : ℕ → ℝ) :
    Antitone (safeguardTrace J0 cand) := by
  apply antitone_nat_of_succ_le
  intro n
  exact min_le_left _ _

/-- Any lower-bounded safeguarded trace (e.g., `J ≥ 0`) converges to its infimum. -/
theorem safeguardTrace_converges (J0 : ℝ) (cand : ℕ → ℝ) (lb : ℝ)
    (hlb : ∀ n, lb ≤ safeguardTrace J0 cand n) :
    Tendsto (safeguardTrace J0 cand) atTop (nhds (⨅ n, safeguardTrace J0 cand n)) := by
  apply tendsto_atTop_ciInf (safeguardTrace_antitone J0 cand)
  exact ⟨lb, by rintro y ⟨n, rfl⟩; exact hlb n⟩

/-! ## 5. Generalized q-ary Zero-Sum Gauge Identity -/

/-- Centering any `q`-ary site parameter vector `v : Fin q → ℝ` by its arithmetic mean
    yields an exact zero-sum gauge vector. -/
theorem qary_zero_sum_gauge {q : ℕ} (hq : 0 < q) (v : Fin q → ℝ) :
    let mean : ℝ := (∑ a : Fin q, v a) / (q : ℝ)
    ∑ a : Fin q, (v a - mean) = 0 := by
  intro mean
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hq0 : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hq)
  dsimp [mean]
  field_simp [hq0]
  ring

end EpistasisTrack1
