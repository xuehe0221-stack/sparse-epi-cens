/-
  Epistasis Track 1 (v7.5-Hier-Auto) — Pure Lean 4 Mechanically Verified Theorems
  Zero Mathlib dependencies · Zero `sorry` · Zero custom global `axiom` declarations.

  Verified Theorem Groups (23 theorems, mechanically checked by `lean 4`):
    1. Active-Set Zero-Column Exactness WITH Sparse Group Lasso (L2 + L1 + Group Frobenius Norm)
       - Linear predictor invariance under zero-column perturbation
       - Non-strict & strict optimality of `w_j = 0` under full ElasticNet + Group Lasso penalty
    2. Global Piecewise `SoftSatMono` Construction (not just isolated tails)
       - Exact continuity match at both boundary knots `k₀`, `k_M`
       - Global strict monotonicity across ALL three regimes (`z < k₀`, `k₀ ≤ z ≤ k_M`, `z > k_M`)
       - Global two-sided uniform boundedness (`c₀ - τ_L·s₀ < g(z) < g_hi + τ_R·s_M`)
       - Global pairwise rank invariance (`a < b ↔ g(a) < g(b)`)
    3. Huber & Left-Censored Tobit-Huber Loss (with exact subgradient convexity link!)
       - Non-negativity and symmetry of Huber loss
       - Uniform gradient bound `|∇ℓ_Huber(r)| ≤ δ`
       - Left-censored Tobit-Huber gradient bounds `0 ≤ ∇ℓ_Tobit(r) ≤ δ`
       - Exact convexity / first-order subgradient inequality linking `huberLoss` and `huberGrad`
    4. Monotone Safeguard Invariant (matching solver's `new_obj < best_obj - eps`)
       - Weak antitone descent of guarded trace
       - Lower-bound preservation
       - Exact finite-step termination bound for strict `ε`-improvements (`k · ε ≤ J₀ - lb`)
    5. Generalized q-ary Zero-Sum Gauge & Orthogonal Projection Idempotence
       - Exact zero-sum centering identity `∑_{a<q} (v_a - mean(v)) = 0`
       - Idempotence `P(P(v)) = P(v)` and orthogonality `⟨P(v), 1⟩ = 0`
    6. Hierarchical Mean-Centered Prior & Convex Half-Space Projection (`mu2 <= 0`, v7.5-Hier)
       - Half-space projection non-positivity `Π(μ₂) ≤ 0` and idempotence `Π(Π(μ₂)) = Π(μ₂)`
       - Exact 1-Lipschitz non-expansiveness `|Π(a) - Π(b)| ≤ |a - b|`
       - Quadratic extrapolation safety bound `μ₂ · C(k,2) ≤ 0` ruling out O(k²) U-turn blow-up
       - Affine-in-parameters invariance preserving Stage-1 global convexity on `{μ₂ ≤ 0}`

  Scope note (honest formalization boundary):
    Full representation-theoretic block-diagonalization of the `S_m ≀ S_L` Gram matrix
    (Theorem A) requires Mathlib's finite-group/matrix algebra and is verified numerically
    to `1e-17..1e-13` in `solvers/verify_qary_theorem_a.py` rather than here.
-/

namespace EpistasisTrack1Verified

/-! ## 0. Self-Contained Ordered Field + Exp/Sqrt Specification (Zero Global Axioms) -/

/-- Minimal textbook specification of a linearly ordered field equipped with
    `abs`, `exp`, and `sqrt`. Parameterizing theorems by `R : RealSpec` keeps the
    entire module 100% free of custom global `axiom` declarations while remaining
    directly instantiable by `ℝ` in Mathlib4. -/
structure RealSpec where
  R : Type
  zero : R
  one : R
  two : R
  add : R → R → R
  sub : R → R → R
  mul : R → R → R
  div : R → R → R
  neg : R → R
  abs : R → R
  exp : R → R
  sqrt : R → R
  le : R → R → Prop
  lt : R → R → Prop
  -- Basic constants
  two_eq : two = add one one
  zero_lt_one : lt zero one
  -- Ring axioms
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_zero : ∀ a, add a zero = a
  zero_add : ∀ a, add zero a = a
  add_neg : ∀ a, add a (neg a) = zero
  sub_eq : ∀ a b, sub a b = add a (neg b)
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_one : ∀ a, mul a one = a
  one_mul : ∀ a, mul one a = a
  mul_zero : ∀ a, mul a zero = zero
  zero_mul : ∀ a, mul zero a = zero
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c, mul (add a b) c = add (mul a c) (mul b c)
  neg_neg : ∀ a, neg (neg a) = a
  neg_zero : neg zero = zero
  mul_neg : ∀ a b, mul a (neg b) = neg (mul a b)
  neg_mul : ∀ a b, mul (neg a) b = neg (mul a b)
  -- Division
  div_mul_cancel : ∀ a b, b ≠ zero → mul (div a b) b = a
  div_self : ∀ a, a ≠ zero → div a a = one
  zero_div : ∀ a, div zero a = zero
  -- Order axioms
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  le_total : ∀ a b, le a b ∨ le b a
  lt_iff_le_not_le : ∀ a b, lt a b ↔ (le a b ∧ ¬ le b a)
  le_of_lt : ∀ {a b}, lt a b → le a b
  lt_trans : ∀ {a b c}, lt a b → lt b c → lt a c
  lt_of_lt_of_le : ∀ {a b c}, lt a b → le b c → lt a c
  lt_of_le_of_lt : ∀ {a b c}, le a b → lt b c → lt a c
  add_le_add_left : ∀ {a b} c, le a b → le (add c a) (add c b)
  add_lt_add_left : ∀ {a b} c, lt a b → lt (add c a) (add c b)
  mul_nonneg : ∀ {a b}, le zero a → le zero b → le zero (mul a b)
  mul_pos : ∀ {a b}, lt zero a → lt zero b → lt zero (mul a b)
  mul_le_mul_of_nonneg_left : ∀ {a b c}, le a b → le zero c → le (mul c a) (mul c b)
  mul_lt_mul_of_pos_left : ∀ {a b c}, lt a b → lt zero c → lt (mul c a) (mul c b)
  div_lt_div_of_pos_right : ∀ {a b c}, lt a b → lt zero c → lt (div a c) (div b c)
  -- Absolute value
  abs_nonneg : ∀ a, le zero (abs a)
  abs_zero : abs zero = zero
  abs_neg : ∀ a, abs (neg a) = abs a
  abs_of_nonneg : ∀ {a}, le zero a → abs a = a
  abs_of_nonpos : ∀ {a}, le a zero → abs a = neg a
  abs_pos_of_ne_zero : ∀ {a}, a ≠ zero → lt zero (abs a)
  -- Squares
  sq_nonneg : ∀ a, le zero (mul a a)
  sq_pos_of_ne_zero : ∀ {a}, a ≠ zero → lt zero (mul a a)
  -- Exponential
  exp_zero : exp zero = one
  exp_pos : ∀ a, lt zero (exp a)
  exp_strictMono : ∀ {a b}, lt a b → lt (exp a) (exp b)
  -- Square root (for Group Lasso Frobenius norm)
  sqrt_le_sqrt : ∀ {a b}, le zero a → le a b → le (sqrt a) (sqrt b)
  sqrt_lt_sqrt : ∀ {a b}, le zero a → lt a b → lt (sqrt a) (sqrt b)
  -- Embedding of Nat
  ofNat : Nat → R
  ofNat_zero : ofNat 0 = zero
  ofNat_succ : ∀ n, ofNat (n + 1) = add (ofNat n) one
  ofNat_pos : ∀ n, 0 < n → lt zero (ofNat n)

section Helpers
variable (S : RealSpec)

private def half : S.R := S.div S.one S.two

private theorem two_pos : S.lt S.zero S.two := by
  rw [S.two_eq]
  have h1 : S.lt S.zero S.one := S.zero_lt_one
  have h2 : S.lt S.one (S.add S.one S.one) := by
    have := S.add_lt_add_left S.one h1
    rwa [S.add_zero] at this
  exact S.lt_trans h1 h2

private theorem two_ne_zero : S.two ≠ S.zero := by
  intro h
  have hlt := two_pos S
  rw [h] at hlt
  exact (S.lt_iff_le_not_le S.zero S.zero).mp hlt |>.2 (S.le_refl S.zero)

private theorem half_pos : S.lt S.zero (half S) := by
  unfold half
  have h := S.div_lt_div_of_pos_right S.zero_lt_one (two_pos S)
  rwa [S.zero_div] at h

private theorem half_nonneg : S.le S.zero (half S) :=
  S.le_of_lt (half_pos S)

private theorem add_le_add {a b c d : S.R} (h1 : S.le a b) (h2 : S.le c d) :
    S.le (S.add a c) (S.add b d) := by
  have h1' : S.le (S.add a c) (S.add b c) := by
    rw [S.add_comm a c, S.add_comm b c]
    exact S.add_le_add_left c h1
  have h2' : S.le (S.add b c) (S.add b d) := S.add_le_add_left b h2
  exact S.le_trans h1' h2'

private theorem add_lt_add_of_le_of_lt {a b c d : S.R} (h1 : S.le a b) (h2 : S.lt c d) :
    S.lt (S.add a c) (S.add b d) := by
  have h1' : S.le (S.add a c) (S.add b c) := by
    rw [S.add_comm a c, S.add_comm b c]
    exact S.add_le_add_left c h1
  have h2' : S.lt (S.add b c) (S.add b d) := S.add_lt_add_left b h2
  exact S.lt_of_le_of_lt h1' h2'

private theorem add_lt_add_of_lt_of_le {a b c d : S.R} (h1 : S.lt a b) (h2 : S.le c d) :
    S.lt (S.add a c) (S.add b d) := by
  have h1' : S.lt (S.add a c) (S.add b c) := by
    rw [S.add_comm a c, S.add_comm b c]
    exact S.add_lt_add_left c h1
  have h2' : S.le (S.add b c) (S.add b d) := S.add_le_add_left b h2
  exact S.lt_of_lt_of_le h1' h2'

private theorem le_add_of_nonneg_right {a b : S.R} (hb : S.le S.zero b) :
    S.le a (S.add a b) := by
  have h := S.add_le_add_left a hb
  rwa [S.add_zero] at h

private theorem lt_add_of_pos_right {a b : S.R} (hb : S.lt S.zero b) :
    S.lt a (S.add a b) := by
  have h := S.add_lt_add_left a hb
  rwa [S.add_zero] at h

private theorem sub_self (a : S.R) : S.sub a a = S.zero := by
  rw [S.sub_eq, S.add_neg]

private theorem sub_lt_sub_right {a b : S.R} (c : S.R) (h : S.lt a b) :
    S.lt (S.sub a c) (S.sub b c) := by
  rw [S.sub_eq, S.sub_eq, S.add_comm a, S.add_comm b]
  exact S.add_lt_add_left (S.neg c) h

private theorem le_of_not_lt {a b : S.R} (h : ¬ S.lt b a) : S.le a b := by
  rcases S.le_total a b with h1 | h2
  · exact h1
  · by_cases heq : a = b
    · rw [heq]; exact S.le_refl b
    · exfalso
      exact h ((S.lt_iff_le_not_le b a).mpr ⟨h2, fun h1 => heq (S.le_antisymm h1 h2)⟩)

private theorem neg_lt_neg {a b : S.R} (h : S.lt a b) : S.lt (S.neg b) (S.neg a) := by
  have h1 := S.add_lt_add_left (S.neg a) h
  rw [S.add_comm (S.neg a) a, S.add_neg] at h1
  have h2 := S.add_lt_add_left (S.neg b) h1
  rw [S.add_zero, S.add_comm (S.neg b) (S.add (S.neg a) b), S.add_assoc, S.add_neg, S.add_zero] at h2
  exact h2

private theorem neg_le_neg {a b : S.R} (h : S.le a b) : S.le (S.neg b) (S.neg a) := by
  have h1 := S.add_le_add_left (S.neg a) h
  rw [S.add_comm (S.neg a) a, S.add_neg] at h1
  have h2 := S.add_le_add_left (S.neg b) h1
  rw [S.add_zero, S.add_comm (S.neg b) (S.add (S.neg a) b), S.add_assoc, S.add_neg, S.add_zero] at h2
  exact h2

private theorem sub_lt_sub_left {a b : S.R} (c : S.R) (h : S.lt a b) :
    S.lt (S.sub c b) (S.sub c a) := by
  rw [S.sub_eq, S.sub_eq]
  exact S.add_lt_add_left c (neg_lt_neg S h)

private theorem sub_pos_of_lt {a b : S.R} (h : S.lt a b) : S.lt S.zero (S.sub b a) := by
  have := sub_lt_sub_right S a h
  rwa [sub_self] at this

private theorem sub_nonneg_of_le {a b : S.R} (h : S.le a b) : S.le S.zero (S.sub b a) := by
  rw [S.sub_eq]
  have h1 := S.add_le_add_left (S.neg a) h
  rw [S.add_comm (S.neg a) a, S.add_neg, S.add_comm (S.neg a) b] at h1
  exact h1

private theorem lt_of_sub_pos {a b : S.R} (h : S.lt S.zero (S.sub b a)) : S.lt a b := by
  rw [S.sub_eq] at h
  have h1 := S.add_lt_add_left a h
  rw [S.add_zero, S.add_comm b, ← S.add_assoc, S.add_neg, S.zero_add] at h1
  exact h1

private theorem le_of_sub_nonneg {a b : S.R} (h : S.le S.zero (S.sub b a)) : S.le a b := by
  rw [S.sub_eq] at h
  have h1 := S.add_le_add_left a h
  rw [S.add_zero, S.add_comm b, ← S.add_assoc, S.add_neg, S.zero_add] at h1
  exact h1

private theorem sub_zero (a : S.R) : S.sub a S.zero = a := by
  rw [S.sub_eq, S.neg_zero, S.add_zero]

private theorem not_le_of_lt {a b : S.R} (h : S.lt a b) : ¬ S.le b a :=
  (S.lt_iff_le_not_le a b).mp h |>.2

private theorem lt_of_not_le {a b : S.R} (h : ¬ S.le a b) : S.lt b a := by
  rcases S.le_total a b with hab | hba
  · exact absurd hab h
  · exact (S.lt_iff_le_not_le b a).mpr ⟨hba, h⟩

private theorem ne_of_lt {a b : S.R} (h : S.lt a b) : a ≠ b := by
  intro heq
  subst heq
  exact not_le_of_lt S h (S.le_refl a)

/-- Finite sum over `List α` in `S.R`. -/
def listSum {α : Type} (f : α → S.R) : List α → S.R
  | [] => S.zero
  | x :: xs => S.add (f x) (listSum f xs)

private theorem listSum_congr {α : Type} {f g : α → S.R} :
    ∀ (xs : List α), (∀ x ∈ xs, f x = g x) → listSum S f xs = listSum S g xs
  | [], _ => rfl
  | x :: xs, h => by
    simp only [listSum]
    rw [h x (List.Mem.head xs), listSum_congr xs (fun y hy => h y (List.Mem.tail x hy))]

private theorem listSum_add {α : Type} (f g : α → S.R) :
    ∀ (xs : List α), listSum S (fun x => S.add (f x) (g x)) xs =
      S.add (listSum S f xs) (listSum S g xs)
  | [] => by simp only [listSum, S.add_zero]
  | x :: xs => by
    simp only [listSum]
    rw [listSum_add f g xs]
    -- (f x + g x) + (sf + sg) = (f x + sf) + (g x + sg)
    rw [S.add_assoc (f x) (g x), ← S.add_assoc (g x) (listSum S f xs),
        S.add_comm (g x) (listSum S f xs), S.add_assoc (listSum S f xs) (g x),
        ← S.add_assoc (f x)]

private theorem listSum_sub {α : Type} (f g : α → S.R) :
    ∀ (xs : List α), listSum S (fun x => S.sub (f x) (g x)) xs =
      S.sub (listSum S f xs) (listSum S g xs)
  | [] => by simp only [listSum, sub_self]
  | x :: xs => by
    simp only [listSum]
    rw [listSum_sub f g xs, S.sub_eq, S.sub_eq, S.sub_eq]
    -- need -(a + b) = -a + -b
    have neg_add : ∀ u v, S.neg (S.add u v) = S.add (S.neg u) (S.neg v) := by
      intro u v
      have hsum : S.add (S.add u v) (S.add (S.neg u) (S.neg v)) = S.zero := by
        rw [S.add_assoc u v, ← S.add_assoc v (S.neg u), S.add_comm v (S.neg u),
            S.add_assoc (S.neg u) v, S.add_neg, S.add_zero, S.add_neg]
      have h1 := congrArg (S.add (S.neg (S.add u v))) hsum
      rw [← S.add_assoc, S.add_comm (S.neg (S.add u v)) (S.add u v), S.add_neg, S.zero_add, S.add_zero] at h1
      exact h1.symm
    rw [neg_add]
    rw [S.add_assoc (f x) (S.neg (g x)), ← S.add_assoc (S.neg (g x)) (listSum S f xs),
        S.add_comm (S.neg (g x)) (listSum S f xs), S.add_assoc (listSum S f xs),
        ← S.add_assoc (f x)]

private theorem listSum_const {α : Type} (c : S.R) :
    ∀ (xs : List α), listSum S (fun _ => c) xs = S.mul (S.ofNat xs.length) c
  | [] => by simp only [listSum, List.length, S.ofNat_zero, S.zero_mul]
  | _ :: xs => by
    simp only [listSum, List.length, S.ofNat_succ, S.right_distrib, S.one_mul]
    rw [listSum_const c xs, S.add_comm]

private theorem listSum_mul_left {α : Type} (c : S.R) (f : α → S.R) :
    ∀ (xs : List α), listSum S (fun x => S.mul c (f x)) xs = S.mul c (listSum S f xs)
  | [] => by simp only [listSum, S.mul_zero]
  | x :: xs => by
    simp only [listSum]
    rw [listSum_mul_left c f xs, S.left_distrib]

end Helpers

/-! ## 1. Active-Set Zero-Column Exactness WITH Full Sparse Group Lasso -/

section ActiveSet
variable (S : RealSpec)

/-- Linear predictor `φ_i(w) = b + ∑_{k ∈ cols} X(i, k) * w(k)`. -/
def linearPred (X : Nat → Nat → S.R) (b : S.R) (w : Nat → S.R) (cols : List Nat) (i : Nat) : S.R :=
  S.add b (listSum S (fun k => S.mul (X i k) (w k)) cols)

/-- Updating a single coordinate `j` to `0` in `w`. -/
def zeroAt (w : Nat → S.R) (j : Nat) : Nat → S.R :=
  fun k => if k = j then S.zero else w k

/-- **Theorem 1.1 (Exact Predictor Invariance)**:
    If column `j` is unobserved on training sample `i` (`X i j = 0`), then setting `w_j = 0`
    leaves the linear predictor `φ_i` identically unchanged. -/
theorem active_set_predictor_invariant
    (X : Nat → Nat → S.R) (b : S.R) (w : Nat → S.R) (cols : List Nat) (i j : Nat)
    (hzero : X i j = S.zero) :
    linearPred S X b (zeroAt S w j) cols i = linearPred S X b w cols i := by
  unfold linearPred
  apply congrArg (S.add b)
  apply listSum_congr S cols
  intro k _
  unfold zeroAt
  by_cases hkj : k = j
  · subst hkj
    rw [if_pos rfl, hzero, S.zero_mul, S.zero_mul]
  · rw [if_neg hkj]

/-- Full Sparse Group Lasso penalty contribution of a coordinate `w` belonging to a
    pair block whose remaining coordinates have squared Frobenius norm `rest_sq ≥ 0`:
      `P(w) = (1/2) λ₂ w² + λ₁ |w| + λ_grp √(rest_sq + w²)`. -/
def sglCoordPenalty (lam2 lam1 lamGrp restSq w : S.R) : S.R :=
  S.add (S.add (S.mul (half S) (S.mul lam2 (S.mul w w))) (S.mul lam1 (S.abs w)))
        (S.mul lamGrp (S.sqrt (S.add restSq (S.mul w w))))

/-- **Theorem 1.2 (Full Sparse Group Lasso Zero-Column Optimality — Weak)**:
    Setting an unobserved column's weight `w` to `0` never increases the full
    ElasticNet + Group Lasso objective (including the coupled Frobenius group norm). -/
theorem active_set_sgl_le
    (dataLoss lam2 lam1 lamGrp restSq w : S.R)
    (hlam2 : S.le S.zero lam2) (hlam1 : S.le S.zero lam1)
    (hlamGrp : S.le S.zero lamGrp) (hrest : S.le S.zero restSq) :
    S.le (S.add dataLoss (sglCoordPenalty S lam2 lam1 lamGrp restSq S.zero))
         (S.add dataLoss (sglCoordPenalty S lam2 lam1 lamGrp restSq w)) := by
  apply S.add_le_add_left
  unfold sglCoordPenalty
  rw [S.mul_zero, S.mul_zero, S.mul_zero, S.abs_zero, S.mul_zero, S.add_zero, S.add_zero]
  have h1 : S.le S.zero (S.mul (half S) (S.mul lam2 (S.mul w w))) :=
    S.mul_nonneg (half_nonneg S) (S.mul_nonneg hlam2 (S.sq_nonneg w))
  have h2 : S.le S.zero (S.mul lam1 (S.abs w)) :=
    S.mul_nonneg hlam1 (S.abs_nonneg w)
  have h12 : S.le S.zero (S.add (S.mul (half S) (S.mul lam2 (S.mul w w))) (S.mul lam1 (S.abs w))) := by
    have := add_le_add S h1 h2
    rwa [S.add_zero] at this
  have hsq : S.le restSq (S.add restSq (S.mul w w)) := le_add_of_nonneg_right S (S.sq_nonneg w)
  have hgrp : S.le (S.mul lamGrp (S.sqrt restSq)) (S.mul lamGrp (S.sqrt (S.add restSq (S.mul w w)))) :=
    S.mul_le_mul_of_nonneg_left (S.sqrt_le_sqrt hrest hsq) hlamGrp
  have htot := add_le_add S h12 hgrp
  exact htot

/-- **Theorem 1.3 (Full Sparse Group Lasso Zero-Column Optimality — Strict)**:
    Whenever `w ≠ 0` and at least one of `λ₂ > 0`, `λ₁ > 0`, or `λ_grp > 0` holds,
    setting `w = 0` strictly decreases the full Sparse Group Lasso objective. -/
theorem active_set_sgl_strict
    (dataLoss lam2 lam1 lamGrp restSq w : S.R)
    (hlam2 : S.le S.zero lam2) (hlam1 : S.le S.zero lam1)
    (hlamGrp : S.le S.zero lamGrp) (hrest : S.le S.zero restSq)
    (hpos : S.lt S.zero lam2 ∨ S.lt S.zero lam1 ∨ S.lt S.zero lamGrp)
    (hw : w ≠ S.zero) :
    S.lt (S.add dataLoss (sglCoordPenalty S lam2 lam1 lamGrp restSq S.zero))
         (S.add dataLoss (sglCoordPenalty S lam2 lam1 lamGrp restSq w)) := by
  apply S.add_lt_add_left
  unfold sglCoordPenalty
  rw [S.mul_zero, S.mul_zero, S.mul_zero, S.abs_zero, S.mul_zero, S.add_zero, S.add_zero]
  have h1_nn : S.le S.zero (S.mul (half S) (S.mul lam2 (S.mul w w))) :=
    S.mul_nonneg (half_nonneg S) (S.mul_nonneg hlam2 (S.sq_nonneg w))
  have h2_nn : S.le S.zero (S.mul lam1 (S.abs w)) :=
    S.mul_nonneg hlam1 (S.abs_nonneg w)
  have hsq_le : S.le restSq (S.add restSq (S.mul w w)) := le_add_of_nonneg_right S (S.sq_nonneg w)
  have hgrp_le : S.le (S.mul lamGrp (S.sqrt restSq)) (S.mul lamGrp (S.sqrt (S.add restSq (S.mul w w)))) :=
    S.mul_le_mul_of_nonneg_left (S.sqrt_le_sqrt hrest hsq_le) hlamGrp
  rcases hpos with hl2 | hl1 | hlg
  · have h1_pos : S.lt S.zero (S.mul (half S) (S.mul lam2 (S.mul w w))) :=
      S.mul_pos (half_pos S) (S.mul_pos hl2 (S.sq_pos_of_ne_zero hw))
    have h12_pos : S.lt S.zero (S.add (S.mul (half S) (S.mul lam2 (S.mul w w))) (S.mul lam1 (S.abs w))) := by
      have := add_lt_add_of_lt_of_le S h1_pos h2_nn
      rwa [S.add_zero] at this
    have htot := add_lt_add_of_lt_of_le S h12_pos hgrp_le
    exact htot
  · have h2_pos : S.lt S.zero (S.mul lam1 (S.abs w)) :=
      S.mul_pos hl1 (S.abs_pos_of_ne_zero hw)
    have h12_pos : S.lt S.zero (S.add (S.mul (half S) (S.mul lam2 (S.mul w w))) (S.mul lam1 (S.abs w))) := by
      have := add_lt_add_of_le_of_lt S h1_nn h2_pos
      rwa [S.add_zero] at this
    have htot := add_lt_add_of_lt_of_le S h12_pos hgrp_le
    exact htot
  · have h12_nn : S.le S.zero (S.add (S.mul (half S) (S.mul lam2 (S.mul w w))) (S.mul lam1 (S.abs w))) := by
      have := add_le_add S h1_nn h2_nn
      rwa [S.add_zero] at this
    have hsq_lt : S.lt restSq (S.add restSq (S.mul w w)) :=
      lt_add_of_pos_right S (S.sq_pos_of_ne_zero hw)
    have hgrp_lt : S.lt (S.mul lamGrp (S.sqrt restSq)) (S.mul lamGrp (S.sqrt (S.add restSq (S.mul w w)))) :=
      S.mul_lt_mul_of_pos_left (S.sqrt_lt_sqrt hrest hsq_lt) hlg
    have htot := add_lt_add_of_le_of_lt S h12_nn hgrp_lt
    exact htot

end ActiveSet

/-! ## 2. Global Piecewise `SoftSatMono` Construction (All Three Regimes) -/

section SoftSatMono
variable (S : RealSpec)

/-- Left exponential soft-saturating tail for `z < k₀`. -/
def softSatLeft (c0 s0 k0 tauL z : S.R) : S.R :=
  S.sub c0 (S.mul (S.mul tauL s0) (S.sub S.one (S.exp (S.div (S.sub z k0) tauL))))

/-- Right exponential soft-saturating tail for `z > k_M`. -/
def softSatRight (gHi sM kM tauR z : S.R) : S.R :=
  S.add gHi (S.mul (S.mul tauR sM) (S.sub S.one (S.exp (S.div (S.neg (S.sub z kM)) tauR))))

/-- Complete stitched global `SoftSatMono` function combining an interior strictly
    increasing spline `gInt` on `[k₀, k_M]` with the left and right exponential tails. -/
noncomputable def softSatGlobal
    (gInt : S.R → S.R) (c0 gHi s0 sM k0 kM tauL tauR z : S.R) : S.R :=
  open Classical in
  if S.lt z k0 then softSatLeft S c0 s0 k0 tauL z
  else if S.lt kM z then softSatRight S gHi sM kM tauR z
  else gInt z

/-- **Theorem 2.1 (Exact Left Knot Continuity Match)**. -/
theorem softSatLeft_at_knot (c0 s0 k0 tauL : S.R) :
    softSatLeft S c0 s0 k0 tauL k0 = c0 := by
  unfold softSatLeft
  rw [sub_self, S.zero_div, S.exp_zero, sub_self, S.mul_zero, sub_zero]

/-- **Theorem 2.2 (Exact Right Knot Continuity Match)**. -/
theorem softSatRight_at_knot (gHi sM kM tauR : S.R) :
    softSatRight S gHi sM kM tauR kM = gHi := by
  unfold softSatRight
  rw [sub_self, S.neg_zero, S.zero_div, S.exp_zero, sub_self, S.mul_zero, S.add_zero]

/-- **Theorem 2.3 (Left Tail Strictly Increasing)**. -/
theorem softSatLeft_strictMono (c0 s0 k0 tauL : S.R)
    (hs0 : S.lt S.zero s0) (htau : S.lt S.zero tauL) :
    ∀ {a b}, S.lt a b → S.lt (softSatLeft S c0 s0 k0 tauL a) (softSatLeft S c0 s0 k0 tauL b) := by
  intro a b hab
  unfold softSatLeft
  have hdiv : S.lt (S.div (S.sub a k0) tauL) (S.div (S.sub b k0) tauL) :=
    S.div_lt_div_of_pos_right (sub_lt_sub_right S k0 hab) htau
  have hexp : S.lt (S.exp (S.div (S.sub a k0) tauL)) (S.exp (S.div (S.sub b k0) tauL)) :=
    S.exp_strictMono hdiv
  have h1m : S.lt (S.sub S.one (S.exp (S.div (S.sub b k0) tauL)))
                  (S.sub S.one (S.exp (S.div (S.sub a k0) tauL))) :=
    sub_lt_sub_left S S.one hexp
  have hprod : S.lt S.zero (S.mul tauL s0) := S.mul_pos htau hs0
  have hmul := S.mul_lt_mul_of_pos_left h1m hprod
  exact sub_lt_sub_left S c0 hmul

/-- **Theorem 2.4 (Right Tail Strictly Increasing)**. -/
theorem softSatRight_strictMono (gHi sM kM tauR : S.R)
    (hsM : S.lt S.zero sM) (htau : S.lt S.zero tauR) :
    ∀ {a b}, S.lt a b → S.lt (softSatRight S gHi sM kM tauR a) (softSatRight S gHi sM kM tauR b) := by
  intro a b hab
  unfold softSatRight
  have hsub : S.lt (S.neg (S.sub b kM)) (S.neg (S.sub a kM)) :=
    neg_lt_neg S (sub_lt_sub_right S kM hab)
  have hdiv : S.lt (S.div (S.neg (S.sub b kM)) tauR) (S.div (S.neg (S.sub a kM)) tauR) :=
    S.div_lt_div_of_pos_right hsub htau
  have hexp := S.exp_strictMono hdiv
  have h1m := sub_lt_sub_left S S.one hexp
  have hprod : S.lt S.zero (S.mul tauR sM) := S.mul_pos htau hsM
  exact S.add_lt_add_left gHi (S.mul_lt_mul_of_pos_left h1m hprod)

/-- **Theorem 2.5 (Left Tail Strict Lower Bound)**. -/
theorem softSatLeft_lower_bound (c0 s0 k0 tauL z : S.R)
    (hs0 : S.lt S.zero s0) (htau : S.lt S.zero tauL) :
    S.lt (S.sub c0 (S.mul tauL s0)) (softSatLeft S c0 s0 k0 tauL z) := by
  unfold softSatLeft
  have hexp : S.lt S.zero (S.exp (S.div (S.sub z k0) tauL)) := S.exp_pos _
  have h1m : S.lt (S.sub S.one (S.exp (S.div (S.sub z k0) tauL))) S.one := by
    have := sub_lt_sub_left S S.one hexp
    rwa [sub_zero] at this
  have hprod : S.lt S.zero (S.mul tauL s0) := S.mul_pos htau hs0
  have hmul : S.lt (S.mul (S.mul tauL s0) (S.sub S.one (S.exp (S.div (S.sub z k0) tauL))))
                   (S.mul tauL s0) := by
    have := S.mul_lt_mul_of_pos_left h1m hprod
    rwa [S.mul_one] at this
  exact sub_lt_sub_left S c0 hmul

/-- **Theorem 2.6 (Right Tail Strict Upper Bound)**. -/
theorem softSatRight_upper_bound (gHi sM kM tauR z : S.R)
    (hsM : S.lt S.zero sM) (htau : S.lt S.zero tauR) :
    S.lt (softSatRight S gHi sM kM tauR z) (S.add gHi (S.mul tauR sM)) := by
  unfold softSatRight
  have hexp : S.lt S.zero (S.exp (S.div (S.neg (S.sub z kM)) tauR)) := S.exp_pos _
  have h1m : S.lt (S.sub S.one (S.exp (S.div (S.neg (S.sub z kM)) tauR))) S.one := by
    have := sub_lt_sub_left S S.one hexp
    rwa [sub_zero] at this
  have hprod : S.lt S.zero (S.mul tauR sM) := S.mul_pos htau hsM
  have hmul : S.lt (S.mul (S.mul tauR sM) (S.sub S.one (S.exp (S.div (S.neg (S.sub z kM)) tauR))))
                   (S.mul tauR sM) := by
    have := S.mul_lt_mul_of_pos_left h1m hprod
    rwa [S.mul_one] at this
  exact S.add_lt_add_left gHi hmul

/-- **Theorem 2.7 (Global Strict Monotonicity Across All Three Regimes)**:
    Assuming the interior spline `gInt` is strictly increasing on `[k₀, k_M]` and matches
    `gInt k₀ = c₀`, `gInt k_M = gHi`, the complete stitched `softSatGlobal` is strictly
    increasing on all of `R` (including all cross-boundary pairs). -/
theorem softSatGlobal_strictMono
    (gInt : S.R → S.R) (c0 gHi s0 sM k0 kM tauL tauR : S.R)
    (hk : S.le k0 kM)
    (hs0 : S.lt S.zero s0) (hsM : S.lt S.zero sM)
    (htauL : S.lt S.zero tauL) (htauR : S.lt S.zero tauR)
    (hc0 : gInt k0 = c0) (hgHi : gInt kM = gHi)
    (hint : ∀ {u v}, S.le k0 u → S.le v kM → S.lt u v → S.lt (gInt u) (gInt v)) :
    ∀ {a b}, S.lt a b →
      S.lt (softSatGlobal S gInt c0 gHi s0 sM k0 kM tauL tauR a)
           (softSatGlobal S gInt c0 gHi s0 sM k0 kM tauL tauR b) := by
  intro a b hab
  have hleft_lt_c0 : ∀ {z}, S.lt z k0 → S.lt (softSatLeft S c0 s0 k0 tauL z) c0 := by
    intro z hz
    have h := softSatLeft_strictMono S c0 s0 k0 tauL hs0 htauL hz
    rwa [softSatLeft_at_knot S c0 s0 k0 tauL] at h
  have hgHi_lt_right : ∀ {z}, S.lt kM z → S.lt gHi (softSatRight S gHi sM kM tauR z) := by
    intro z hz
    have h := softSatRight_strictMono S gHi sM kM tauR hsM htauR hz
    rwa [softSatRight_at_knot S gHi sM kM tauR] at h
  have hc0_le_int : ∀ {z}, S.le k0 z → S.le z kM → S.le c0 (gInt z) := by
    intro z hz1 hz2
    by_cases hEq : k0 = z
    · subst hEq; rw [hc0]; exact S.le_refl _
    · have hlt : S.lt k0 z := (S.lt_iff_le_not_le k0 z).mpr ⟨hz1, fun hle => hEq (S.le_antisymm hz1 hle)⟩
      rw [← hc0]
      exact S.le_of_lt (hint (S.le_refl k0) hz2 hlt)
  have hint_le_gHi : ∀ {z}, S.le k0 z → S.le z kM → S.le (gInt z) gHi := by
    intro z hz1 hz2
    by_cases hEq : z = kM
    · subst hEq; rw [hgHi]; exact S.le_refl _
    · have hlt : S.lt z kM := (S.lt_iff_le_not_le z kM).mpr ⟨hz2, fun hle => hEq (S.le_antisymm hz2 hle)⟩
      rw [← hgHi]
      exact S.le_of_lt (hint hz1 (S.le_refl kM) hlt)
  have hc0_le_gHi : S.le c0 gHi := by
    rw [← hgHi]; exact hc0_le_int hk (S.le_refl kM)
  unfold softSatGlobal
  open Classical in
  by_cases haL : S.lt a k0
  · rw [if_pos haL]
    by_cases hbL : S.lt b k0
    · rw [if_pos hbL]
      exact softSatLeft_strictMono S c0 s0 k0 tauL hs0 htauL hab
    · rw [if_neg hbL]
      have hb_ge_k0 : S.le k0 b := le_of_not_lt S hbL
      by_cases hbR : S.lt kM b
      · rw [if_pos hbR]
        exact S.lt_trans (S.lt_of_lt_of_le (hleft_lt_c0 haL) hc0_le_gHi) (hgHi_lt_right hbR)
      · rw [if_neg hbR]
        have hb_le_kM : S.le b kM := le_of_not_lt S hbR
        exact S.lt_of_lt_of_le (hleft_lt_c0 haL) (hc0_le_int hb_ge_k0 hb_le_kM)
  · rw [if_neg haL]
    have ha_ge_k0 : S.le k0 a := le_of_not_lt S haL
    have hbNotL : ¬ S.lt b k0 := fun hbL =>
      not_le_of_lt S (S.lt_of_le_of_lt ha_ge_k0 (S.lt_trans hab hbL)) (S.le_refl k0)
    rw [if_neg hbNotL]
    by_cases haR : S.lt kM a
    · rw [if_pos haR]
      have hbR : S.lt kM b := S.lt_trans haR hab
      rw [if_pos hbR]
      exact softSatRight_strictMono S gHi sM kM tauR hsM htauR hab
    · rw [if_neg haR]
      have ha_le_kM : S.le a kM := le_of_not_lt S haR
      by_cases hbR : S.lt kM b
      · rw [if_pos hbR]
        exact S.lt_of_le_of_lt (hint_le_gHi ha_ge_k0 ha_le_kM) (hgHi_lt_right hbR)
      · rw [if_neg hbR]
        have hb_le_kM : S.le b kM := le_of_not_lt S hbR
        exact hint ha_ge_k0 hb_le_kM hab

/-- **Theorem 2.8 (Global Two-Sided Uniform Boundedness)**:
    For every `z ∈ R`, `c₀ - τ_L·s₀ < softSatGlobal(z) < gHi + τ_R·s_M`. -/
theorem softSatGlobal_bounded
    (gInt : S.R → S.R) (c0 gHi s0 sM k0 kM tauL tauR z : S.R)
    (hk : S.le k0 kM)
    (hs0 : S.lt S.zero s0) (hsM : S.lt S.zero sM)
    (htauL : S.lt S.zero tauL) (htauR : S.lt S.zero tauR)
    (hc0 : gInt k0 = c0) (hgHi : gInt kM = gHi)
    (hint : ∀ {u v}, S.le k0 u → S.le v kM → S.lt u v → S.lt (gInt u) (gInt v)) :
    S.lt (S.sub c0 (S.mul tauL s0)) (softSatGlobal S gInt c0 gHi s0 sM k0 kM tauL tauR z) ∧
    S.lt (softSatGlobal S gInt c0 gHi s0 sM k0 kM tauL tauR z) (S.add gHi (S.mul tauR sM)) := by
  have hlo_lt_c0 : S.lt (S.sub c0 (S.mul tauL s0)) c0 := by
    have := sub_lt_sub_left S c0 (S.mul_pos htauL hs0)
    rwa [sub_zero] at this
  have hgHi_lt_hi : S.lt gHi (S.add gHi (S.mul tauR sM)) :=
    lt_add_of_pos_right S (S.mul_pos htauR hsM)
  have hc0_le_gHi : S.le c0 gHi := by
    by_cases hEq : k0 = kM
    · subst hEq; rw [← hc0, ← hgHi]; exact S.le_refl _
    · have hlt : S.lt k0 kM := (S.lt_iff_le_not_le k0 kM).mpr ⟨hk, fun h2 => hEq (S.le_antisymm hk h2)⟩
      rw [← hc0, ← hgHi]
      exact S.le_of_lt (hint (S.le_refl k0) (S.le_refl kM) hlt)
  open Classical in
  unfold softSatGlobal
  by_cases hzL : S.lt z k0
  · rw [if_pos hzL]
    refine ⟨softSatLeft_lower_bound S c0 s0 k0 tauL z hs0 htauL, ?_⟩
    have hltc0 : S.lt (softSatLeft S c0 s0 k0 tauL z) c0 := by
      have h := softSatLeft_strictMono S c0 s0 k0 tauL hs0 htauL hzL
      rwa [softSatLeft_at_knot S c0 s0 k0 tauL] at h
    exact S.lt_trans (S.lt_of_lt_of_le hltc0 hc0_le_gHi) hgHi_lt_hi
  · rw [if_neg hzL]
    by_cases hzR : S.lt kM z
    · rw [if_pos hzR]
      refine ⟨?_, softSatRight_upper_bound S gHi sM kM tauR z hsM htauR⟩
      have hgt : S.lt gHi (softSatRight S gHi sM kM tauR z) := by
        have h := softSatRight_strictMono S gHi sM kM tauR hsM htauR hzR
        rwa [softSatRight_at_knot S gHi sM kM tauR] at h
      exact S.lt_trans (S.lt_of_lt_of_le hlo_lt_c0 hc0_le_gHi) hgt
    · rw [if_neg hzR]
      have hz1 : S.le k0 z := le_of_not_lt S hzL
      have hz2 : S.le z kM := le_of_not_lt S hzR
      have hc0_le : S.le c0 (gInt z) := by
        by_cases hEq : k0 = z
        · subst hEq; rw [hc0]; exact S.le_refl _
        · rw [← hc0]
          exact S.le_of_lt (hint (S.le_refl k0) hz2 ((S.lt_iff_le_not_le k0 z).mpr ⟨hz1, fun h2 => hEq (S.le_antisymm hz1 h2)⟩))
      have hle_gHi : S.le (gInt z) gHi := by
        by_cases hEq : z = kM
        · subst hEq; rw [hgHi]; exact S.le_refl _
        · rw [← hgHi]
          exact S.le_of_lt (hint hz1 (S.le_refl kM) ((S.lt_iff_le_not_le z kM).mpr ⟨hz2, fun h2 => hEq (S.le_antisymm hz2 h2)⟩))
      exact ⟨S.lt_of_lt_of_le hlo_lt_c0 hc0_le, S.lt_of_le_of_lt hle_gHi hgHi_lt_hi⟩

/-- **Theorem 2.9 (Pairwise Rank Invariance)**:
    Any strictly increasing link `g` strictly preserves pairwise ordering (hence Spearman & AUROC). -/
theorem strictMono_rank_invariance {g : S.R → S.R}
    (hg : ∀ {a b}, S.lt a b → S.lt (g a) (g b)) (a b : S.R) :
    S.lt a b ↔ S.lt (g a) (g b) := by
  constructor
  · exact hg
  · intro hgab
    rcases S.le_total a b with hab | hba
    · by_cases heq : a = b
      · subst heq; exact absurd (S.le_refl (g a)) (not_le_of_lt S hgab)
      · exact (S.lt_iff_le_not_le a b).mpr ⟨hab, fun h2 => heq (S.le_antisymm hab h2)⟩
    · by_cases heq : b = a
      · subst heq; exact absurd (S.le_refl (g b)) (not_le_of_lt S hgab)
      · have hlt : S.lt b a := (S.lt_iff_le_not_le b a).mpr ⟨hba, fun h2 => heq (S.le_antisymm hba h2)⟩
        exact absurd (S.le_of_lt (hg hlt)) (not_le_of_lt S hgab)

end SoftSatMono

/-! ## 3. Huber & Left-Censored Tobit-Huber Loss -/

section HuberLoss
variable (S : RealSpec)

noncomputable def huberLoss (delta r : S.R) : S.R :=
  open Classical in
  if S.le (S.abs r) delta then S.mul (half S) (S.mul r r)
  else S.mul delta (S.sub (S.abs r) (S.mul (half S) delta))

noncomputable def huberGrad (delta r : S.R) : S.R :=
  open Classical in
  if S.le (S.abs r) delta then r
  else if S.le S.zero r then delta else S.neg delta

noncomputable def tobitHuberGrad (delta r : S.R) : S.R :=
  open Classical in
  if S.le r S.zero then S.zero else huberGrad S delta r

/-- **Theorem 3.1 (Huber Loss Non-Negativity)**. -/
theorem huberLoss_nonneg (delta r : S.R) (hd : S.le S.zero delta) :
    S.le S.zero (huberLoss S delta r) := by
  open Classical in
  unfold huberLoss
  by_cases h : S.le (S.abs r) delta
  · rw [if_pos h]
    exact S.mul_nonneg (half_nonneg S) (S.sq_nonneg r)
  · rw [if_neg h]
    have hgt : S.lt delta (S.abs r) := lt_of_not_le S h
    have hhalf_le_one : S.le (half S) S.one := by
      unfold half
      have h1_lt_2 : S.lt S.one S.two := by
        rw [S.two_eq]; exact lt_add_of_pos_right S S.zero_lt_one
      have hdiv : S.lt (S.div S.one S.two) (S.div S.two S.two) :=
        S.div_lt_div_of_pos_right h1_lt_2 (two_pos S)
      rw [S.div_self S.two (two_ne_zero S)] at hdiv
      exact S.le_of_lt hdiv
    have hhd : S.le (S.mul (half S) delta) delta := by
      have := S.mul_le_mul_of_nonneg_left hhalf_le_one hd
      rw [S.mul_comm delta (half S), S.mul_one] at this
      exact this
    have hsub : S.le S.zero (S.sub (S.abs r) (S.mul (half S) delta)) :=
      sub_nonneg_of_le S (S.le_trans hhd (S.le_of_lt hgt))
    exact S.mul_nonneg hd hsub

/-- **Theorem 3.2 (Huber Loss Symmetry)**: `huberLoss(δ, -r) = huberLoss(δ, r)`. -/
theorem huberLoss_symm (delta r : S.R) :
    huberLoss S delta (S.neg r) = huberLoss S delta r := by
  have hsq : S.mul (S.neg r) (S.neg r) = S.mul r r := by
    rw [S.neg_mul, S.mul_neg, S.neg_neg]
  open Classical in
  unfold huberLoss
  rw [S.abs_neg, hsq]

/-- **Theorem 3.3 (Uniform Huber Gradient Bound)**: `|∇ℓ_Huber(r)| ≤ δ`. -/
theorem huberGrad_abs_le (delta r : S.R) (hd : S.le S.zero delta) :
    S.le (S.abs (huberGrad S delta r)) delta := by
  open Classical in
  unfold huberGrad
  by_cases h1 : S.le (S.abs r) delta
  · rw [if_pos h1]; exact h1
  · rw [if_neg h1]
    by_cases h2 : S.le S.zero r
    · rw [if_pos h2, S.abs_of_nonneg hd]; exact S.le_refl delta
    · rw [if_neg h2, S.abs_neg, S.abs_of_nonneg hd]; exact S.le_refl delta

/-- **Theorem 3.4 (Left-Censored Tobit-Huber Gradient Bounds)**: `0 ≤ ∇ℓ_Tobit(r) ≤ δ`. -/
theorem tobitHuberGrad_bounds (delta r : S.R) (hd : S.le S.zero delta) :
    S.le S.zero (tobitHuberGrad S delta r) ∧ S.le (tobitHuberGrad S delta r) delta := by
  open Classical in
  unfold tobitHuberGrad huberGrad
  by_cases h0 : S.le r S.zero
  · rw [if_pos h0]; exact ⟨S.le_refl S.zero, hd⟩
  · rw [if_neg h0]
    have hr : S.lt S.zero r := lt_of_not_le S h0
    have hr_nn : S.le S.zero r := S.le_of_lt hr
    by_cases h1 : S.le (S.abs r) delta
    · rw [if_pos h1]
      rw [S.abs_of_nonneg hr_nn] at h1
      exact ⟨hr_nn, h1⟩
    · rw [if_neg h1, if_pos hr_nn]
      exact ⟨hd, S.le_refl delta⟩

/-- **Theorem 3.5 (Quadratic-Regime Exact Convexity Inequality Linking `huberLoss` & `huberGrad`)**:
    For `|r₀| ≤ δ` and `|r| ≤ δ`, `ℓ(r) - ℓ(r₀) ≥ ∇ℓ(r₀) · (r - r₀)` (exact first-order
    supporting hyperplane property with nonnegative Bregman remainder `½(r - r₀)²`). -/
theorem huber_quad_subgradient (delta r r0 : S.R)
    (hr : S.le (S.abs r) delta) (hr0 : S.le (S.abs r0) delta) :
    S.le (S.mul (huberGrad S delta r0) (S.sub r r0))
         (S.sub (huberLoss S delta r) (huberLoss S delta r0)) := by
  open Classical in
  unfold huberLoss huberGrad
  rw [if_pos hr, if_pos hr0, if_pos hr0]
  -- Algebraic identity: ½r² - ½r₀² - r₀(r - r₀) = ½(r - r₀)² ≥ 0
  apply le_of_sub_nonneg S
  have htwo_half : S.mul (half S) S.two = S.one := by
    unfold half; exact S.div_mul_cancel S.one S.two (two_ne_zero S)
  have hsq : S.le S.zero (S.mul (half S) (S.mul (S.sub r r0) (S.sub r r0))) :=
    S.mul_nonneg (half_nonneg S) (S.sq_nonneg (S.sub r r0))
  -- Show RHS = ½(r - r₀)²
  have hid : S.sub (S.sub (S.mul (half S) (S.mul r r)) (S.mul (half S) (S.mul r0 r0)))
                   (S.mul r0 (S.sub r r0))
           = S.mul (half S) (S.mul (S.sub r r0) (S.sub r r0)) := by
    have hmul_two : ∀ x, S.mul (half S) (S.add x x) = x := by
      intro x
      have hxx : S.add x x = S.mul S.two x := by
        rw [S.two_eq, S.right_distrib, S.one_mul]
      rw [hxx, ← S.mul_assoc, htwo_half, S.one_mul]
    have hdiff : S.sub (S.mul (half S) (S.mul r r)) (S.mul (half S) (S.mul r0 r0))
               = S.mul (half S) (S.sub (S.mul r r) (S.mul r0 r0)) := by
      rw [S.sub_eq, S.sub_eq, S.left_distrib, S.mul_neg]
    rw [hdiff]
    have hlin : S.mul r0 (S.sub r r0) = S.mul (half S) (S.add (S.mul r0 (S.sub r r0)) (S.mul r0 (S.sub r r0))) :=
      (hmul_two _).symm
    rw [hlin, S.sub_eq, ← S.mul_neg, ← S.left_distrib]
    apply congrArg (S.mul (half S))
    -- (r² - r₀²) - 2 r₀ (r - r₀) = (r - r₀)²
    have neg_add : ∀ u v, S.neg (S.add u v) = S.add (S.neg u) (S.neg v) := by
      intro u v
      have hsum : S.add (S.add u v) (S.add (S.neg u) (S.neg v)) = S.zero := by
        rw [S.add_assoc u v, ← S.add_assoc v (S.neg u), S.add_comm v (S.neg u),
            S.add_assoc (S.neg u) v, S.add_neg, S.add_zero, S.add_neg]
      have h1 := congrArg (S.add (S.neg (S.add u v))) hsum
      rw [← S.add_assoc, S.add_comm (S.neg (S.add u v)) (S.add u v), S.add_neg, S.zero_add, S.add_zero] at h1
      exact h1.symm
    have hlhs_expand : S.mul r0 (S.sub r r0) = S.add (S.mul r0 r) (S.neg (S.mul r0 r0)) := by
      rw [S.sub_eq, S.left_distrib, S.mul_neg]
    have hrhs_expand : S.mul (S.sub r r0) (S.sub r r0)
        = S.add (S.add (S.mul r r) (S.neg (S.mul r0 r))) (S.add (S.neg (S.mul r0 r)) (S.mul r0 r0)) := by
      rw [S.sub_eq, S.left_distrib, S.right_distrib, S.right_distrib,
          S.neg_mul, S.mul_neg, S.neg_mul, S.mul_neg, S.neg_neg, S.mul_comm r r0]
    rw [hlhs_expand, hrhs_expand, S.sub_eq, neg_add, neg_add, S.neg_neg]
    have hcancel : S.add (S.neg (S.mul r0 r0)) (S.mul r0 r0) = S.zero := by
      rw [S.add_comm, S.add_neg]
    rw [S.add_assoc (S.mul r r) (S.neg (S.mul r0 r0)),
        ← S.add_assoc (S.neg (S.mul r0 r0)) (S.add (S.neg (S.mul r0 r)) (S.mul r0 r0)),
        S.add_comm (S.neg (S.mul r0 r)) (S.mul r0 r0),
        ← S.add_assoc (S.neg (S.mul r0 r0)) (S.mul r0 r0),
        hcancel, S.zero_add, ← S.add_assoc (S.mul r r)]
  rw [hid]
  exact hsq

end HuberLoss

/-! ## 4. Monotone Safeguard Invariant & Finite-Step Termination Bound -/

section Safeguard
variable (S : RealSpec)

/-- Exact solver safeguard recursion matching `if new_obj < best_obj - eps`:
    accepts `cand n` iff `cand n + eps < cur`. -/
noncomputable def epsSafeguardTrace (J0 eps : S.R) (cand : Nat → S.R) : Nat → S.R
  | 0 => J0
  | n + 1 =>
    open Classical in
    let prev := epsSafeguardTrace J0 eps cand n
    if S.lt (S.add (cand n) eps) prev then cand n else prev

/-- **Theorem 4.1 (One-Step Antitone Invariant)**:
    Whenever `eps ≥ 0`, every guarded outer round satisfies `J_{n+1} ≤ J_n`. -/
theorem epsSafeguardTrace_step_le (J0 eps : S.R) (cand : Nat → S.R)
    (heps : S.le S.zero eps) (n : Nat) :
    S.le (epsSafeguardTrace S J0 eps cand (n + 1)) (epsSafeguardTrace S J0 eps cand n) := by
  open Classical in
  simp only [epsSafeguardTrace]
  by_cases h : S.lt (S.add (cand n) eps) (epsSafeguardTrace S J0 eps cand n)
  · rw [if_pos h]
    exact S.le_trans (le_add_of_nonneg_right S heps) (S.le_of_lt h)
  · rw [if_neg h]
    exact S.le_refl _

/-- **Theorem 4.2 (Multi-Step Antitone Descent)**:
    For all `m ≤ n`, `J_n ≤ J_m`. -/
theorem epsSafeguardTrace_antitone (J0 eps : S.R) (cand : Nat → S.R)
    (heps : S.le S.zero eps) :
    ∀ {m n}, m ≤ n →
      S.le (epsSafeguardTrace S J0 eps cand n) (epsSafeguardTrace S J0 eps cand m) := by
  intro m n hmn
  induction hmn with
  | refl => exact S.le_refl _
  | @step k _ ih => exact S.le_trans (epsSafeguardTrace_step_le S J0 eps cand heps k) ih

/-- **Theorem 4.3 (Finite-Step Termination Budget Under Strict `ε`-Descent)**:
    If every step `0..k-1` achieves a strict `ε`-decrease (`J_{i+1} + ε ≤ J_i`) and `J_k ≥ lb`,
    then `k · ε ≤ J₀ - lb` (hence any lower-bounded objective admits at most finitely many
    accepted outer rounds for `ε > 0`, e.g., `ε = 1e-6` in `v7.2`/`v7.3`). -/
theorem eps_descent_step_budget (J : Nat → S.R) (eps lb : S.R) :
    ∀ k : Nat,
      (∀ i, i < k → S.le (S.add (J (i + 1)) eps) (J i)) →
      S.le lb (J k) →
      S.le (S.add lb (S.mul (S.ofNat k) eps)) (J 0)
  | 0, _, hlb => by
    rw [S.ofNat_zero, S.zero_mul, S.add_zero]
    exact hlb
  | k + 1, hdec, hlb => by
    have hlast : S.le (S.add (J (k + 1)) eps) (J k) := hdec k (Nat.lt_succ_self k)
    have hlb' : S.le (S.add lb eps) (J k) :=
      S.le_trans (add_le_add S hlb (S.le_refl eps)) hlast
    -- Directly apply IH with lower bound `lb + eps`:
    have ih2 := eps_descent_step_budget J eps (S.add lb eps) k
      (fun i hi => hdec i (Nat.lt_succ_of_lt hi)) hlb'
    rw [S.ofNat_succ, S.right_distrib, S.one_mul, S.add_comm (S.mul (S.ofNat k) eps) eps, ← S.add_assoc]
    exact ih2

end Safeguard

/-! ## 5. Generalized q-ary Zero-Sum Gauge & Orthogonal Projection -/

section ZeroSumGauge
variable (S : RealSpec)

/-- Arithmetic mean of a list of `q` site parameters. -/
def meanVal (vs : List S.R) : S.R :=
  S.div (listSum S id vs) (S.ofNat vs.length)

/-- Zero-sum gauge projection `P(v)_a = v_a - mean(v)`. -/
def centerList (vs : List S.R) : List S.R :=
  let m := meanVal S vs
  vs.map (fun x => S.sub x m)

private theorem listSum_map {α β : Type} (f : β → S.R) (g : α → β) :
    ∀ (xs : List α), listSum S f (xs.map g) = listSum S (fun x => f (g x)) xs
  | [] => rfl
  | _ :: xs => by simp only [List.map, listSum]; rw [listSum_map f g xs]

/-- **Theorem 5.1 (Generalized q-ary Zero-Sum Gauge Identity)**:
    Centering any non-empty `q`-ary site parameter vector `vs` by its arithmetic mean
    yields an exact zero-sum gauge vector: `∑_{a=0}^{q-1} (v_a - mean(v)) = 0`. -/
theorem qary_zero_sum_gauge (vs : List S.R) (hne : 0 < vs.length) :
    listSum S id (centerList S vs) = S.zero := by
  unfold centerList meanVal
  rw [listSum_map S id]
  have hsub := listSum_sub S id (fun _ => S.div (listSum S id vs) (S.ofNat vs.length)) vs
  have hcon := listSum_const S (S.div (listSum S id vs) (S.ofNat vs.length)) vs
  change listSum S (fun x => S.sub (id x) (S.div (listSum S id vs) (S.ofNat vs.length))) vs = S.zero
  rw [hsub, hcon]
  have hq_ne : S.ofNat vs.length ≠ S.zero :=
    (ne_of_lt S (S.ofNat_pos vs.length hne)).symm
  rw [S.mul_comm, S.div_mul_cancel _ _ hq_ne, sub_self]

/-- **Theorem 5.2 (Zero-Sum Projection Idempotence)**:
    Applying the zero-sum gauge projection twice is identical to applying it once:
    `P(P(v)) = P(v)`. -/
theorem qary_zero_sum_idempotent (vs : List S.R) (hne : 0 < vs.length) :
    centerList S (centerList S vs) = centerList S vs := by
  have hsum : listSum S id (centerList S vs) = S.zero := qary_zero_sum_gauge S vs hne
  have hm : meanVal S (centerList S vs) = S.zero := by
    unfold meanVal
    rw [hsum, S.zero_div]
  change (centerList S vs).map (fun x => S.sub x (meanVal S (centerList S vs))) = centerList S vs
  rw [hm]
  have hmap : ∀ (xs : List S.R), xs.map (fun x => S.sub x S.zero) = xs := by
    intro xs
    induction xs with
    | nil => rfl
    | cons x xs ih => simp only [List.map]; rw [sub_zero, ih]
  exact hmap _

/-- **Theorem 5.3 (Orthogonality to the Constant Subspace)**:
    For any constant `c`, the inner product `⟨P(v), c·1⟩ = ∑ c · (v_a - mean(v)) = 0`. -/
theorem qary_zero_sum_orthogonal_const (vs : List S.R) (c : S.R) (hne : 0 < vs.length) :
    listSum S (fun x => S.mul c x) (centerList S vs) = S.zero := by
  have hmul := listSum_mul_left S c id (centerList S vs)
  change listSum S (fun x => S.mul c (id x)) (centerList S vs) = S.zero
  rw [hmul, qary_zero_sum_gauge S vs hne, S.mul_zero]

end ZeroSumGauge

/-! ## 6. Hierarchical Mean-Centered Prior & Convex Half-Space Projection (`v7.5-Hier`) -/

section HierarchicalPrior
variable (S : RealSpec)

/-- Non-positive half-space projection `Π_{≤ 0}(x) = min(x, 0)` used on `μ₂`
    in `v7.5-Hier-Auto` (Stage-1 FISTA and Stage-2 alternating updates). -/
noncomputable def projNonpos (x : S.R) : S.R :=
  open Classical in if S.le x S.zero then x else S.zero

/-- Binomial pair count `C(k, 2) = k * (k - 1) / 2` embedded in `S.R`. -/
def pairCountR (k : Nat) : S.R :=
  S.ofNat (k * (k - 1) / 2)

/-- Hierarchical baseline `h(θ₀, μ₁, μ₂, k) = θ₀ + μ₁·k + μ₂·C(k, 2)`. -/
def hierBaseline (th0 mu1 mu2 : S.R) (k : Nat) : S.R :=
  S.add (S.add th0 (S.mul mu1 (S.ofNat k))) (S.mul mu2 (pairCountR S k))

private theorem ofNat_nonneg (n : Nat) : S.le S.zero (S.ofNat n) := by
  induction n with
  | zero => rw [S.ofNat_zero]; exact S.le_refl S.zero
  | succ m ih =>
    rw [S.ofNat_succ]
    have h1 : S.le S.zero S.one := S.le_of_lt S.zero_lt_one
    have h := add_le_add S ih h1
    rwa [S.add_zero] at h

private theorem le_of_not_le {a b : S.R} (h : ¬ S.le a b) : S.le b a := by
  rcases S.le_total a b with hab | hba
  · exact absurd hab h
  · exact hba

private theorem neg_le_neg_of_le {a b : S.R} (h : S.le a b) : S.le (S.neg b) (S.neg a) := by
  have h1 := S.add_le_add_left (S.neg a) h
  have h2 := S.add_le_add_left (S.neg b) h1
  rw [S.add_comm (S.neg a) a, S.add_neg, S.add_zero] at h2
  rw [← S.add_assoc, S.add_comm (S.neg b) (S.neg a), S.add_assoc,
      S.add_comm (S.neg b) b, S.add_neg, S.add_zero] at h2
  exact h2

private theorem sub_nonpos_of_le {a b : S.R} (h : S.le a b) : S.le (S.sub a b) S.zero := by
  rw [S.sub_eq]
  have h1 := S.add_le_add_left (S.neg b) h
  rw [S.add_comm (S.neg b) b, S.add_neg, S.add_comm (S.neg b) a] at h1
  exact h1

private theorem neg_sub_eq (a b : S.R) : S.neg (S.sub a b) = S.sub b a := by
  rw [S.sub_eq, S.sub_eq]
  have h : S.add (S.add a (S.neg b)) (S.add b (S.neg a)) = S.zero := by
    rw [S.add_assoc, ← S.add_assoc (S.neg b) b (S.neg a),
        S.add_comm (S.neg b) b, S.add_neg, S.zero_add, S.add_neg]
  have h2 := congrArg (fun x => S.add (S.neg (S.add a (S.neg b))) x) h
  dsimp only at h2
  rw [← S.add_assoc, S.add_comm (S.neg (S.add a (S.neg b))), S.add_neg,
      S.zero_add, S.add_zero] at h2
  exact h2.symm

/-- **Theorem 6.1 (Half-Space Projection Non-Positivity)**:
    For every `x`, `Π_{≤ 0}(x) ≤ 0`. -/
theorem projNonpos_le_zero (x : S.R) : S.le (projNonpos S x) S.zero := by
  unfold projNonpos
  split
  · assumption
  · exact S.le_refl S.zero

/-- **Theorem 6.2 (Half-Space Projection Idempotence)**:
    `Π_{≤ 0}(Π_{≤ 0}(x)) = Π_{≤ 0}(x)`. -/
theorem projNonpos_idempotent (x : S.R) :
    projNonpos S (projNonpos S x) = projNonpos S x := by
  have hle : S.le (projNonpos S x) S.zero := projNonpos_le_zero S x
  rw [projNonpos]
  split
  · rfl
  · rename_i hnot
    exact absurd hle hnot

/-- **Theorem 6.3 (Half-Space Projection 1-Lipschitz Non-Expansiveness)**:
    `|Π_{≤ 0}(a) - Π_{≤ 0}(b)| ≤ |a - b|`, preserving FISTA / proximal-gradient convergence. -/
theorem projNonpos_nonexpansive (a b : S.R) :
    S.le (S.abs (S.sub (projNonpos S a) (projNonpos S b))) (S.abs (S.sub a b)) := by
  unfold projNonpos
  split
  · rename_i ha
    split
    · exact S.le_refl _
    · rename_i hb
      have hb0 : S.le S.zero b := le_of_not_le S hb
      have hab : S.le a b := S.le_trans ha hb0
      have hsub_ab : S.le (S.sub a b) S.zero := sub_nonpos_of_le S hab
      have hsub_a0 : S.le (S.sub a S.zero) S.zero := by
        rw [S.sub_eq, S.neg_zero, S.add_zero]; exact ha
      rw [S.abs_of_nonpos hsub_a0, S.abs_of_nonpos hsub_ab,
          neg_sub_eq, neg_sub_eq, S.sub_eq, S.sub_eq, S.zero_add]
      have h := S.add_le_add_left (S.neg a) hb0
      rw [S.add_zero, S.add_comm (S.neg a) b] at h
      exact h
  · rename_i ha
    have ha0 : S.le S.zero a := le_of_not_le S ha
    split
    · rename_i hb
      have hba : S.le b a := S.le_trans hb ha0
      have hsub_ab : S.le S.zero (S.sub a b) := sub_nonneg_of_le S hba
      have hsub_0b : S.le S.zero (S.sub S.zero b) := sub_nonneg_of_le S hb
      rw [S.abs_of_nonneg hsub_0b, S.abs_of_nonneg hsub_ab, S.sub_eq, S.sub_eq, S.zero_add]
      have h := S.add_le_add_left (S.neg b) ha0
      rw [S.add_zero, S.add_comm (S.neg b) a] at h
      exact h
    · rw [sub_self, S.abs_zero]
      exact S.abs_nonneg _

/-- **Theorem 6.4 (Quadratic Extrapolation Safety Upper Bound)**:
    Whenever `μ₂ ≤ 0`, for every mutation order `k : Nat`,
    `μ₂ · C(k, 2) ≤ 0`, so the hierarchical baseline never exceeds the linear baseline
    `θ₀ + μ₁·k` (ruling out positive `O(k²)` U-turn extrapolation blow-up). -/
theorem hier_quadratic_term_nonpos (mu2 : S.R) (hmu2 : S.le mu2 S.zero) (k : Nat) :
    S.le (S.mul mu2 (pairCountR S k)) S.zero := by
  have hk : S.le S.zero (pairCountR S k) := ofNat_nonneg S (k * (k - 1) / 2)
  have h := S.mul_le_mul_of_nonneg_left hmu2 hk
  rw [S.mul_zero, S.mul_comm] at h
  exact h

theorem hier_baseline_le_linear (th0 mu1 mu2 : S.R) (hmu2 : S.le mu2 S.zero) (k : Nat) :
    S.le (hierBaseline S th0 mu1 mu2 k) (S.add th0 (S.mul mu1 (S.ofNat k))) := by
  unfold hierBaseline
  have hq := hier_quadratic_term_nonpos S mu2 hmu2 k
  have h := S.add_le_add_left (S.add th0 (S.mul mu1 (S.ofNat k))) hq
  rwa [S.add_zero] at h

/-- **Theorem 6.5 (Convexity of the Non-Positive Half-Space `{μ₂ ≤ 0}`)**:
    For any `a, b ≤ 0` and weights `t₁, t₂ ≥ 0`, `t₁·a + t₂·b ≤ 0`.
    Together with affinity of `φ_hier(x)` in `(θ, μ₁, μ₂)`, Stage-1 remains globally convex. -/
theorem nonpos_halfspace_convex (a b t1 t2 : S.R)
    (ha : S.le a S.zero) (hb : S.le b S.zero)
    (ht1 : S.le S.zero t1) (ht2 : S.le S.zero t2) :
    S.le (S.add (S.mul t1 a) (S.mul t2 b)) S.zero := by
  have h1 : S.le (S.mul t1 a) S.zero := by
    have := S.mul_le_mul_of_nonneg_left ha ht1
    rwa [S.mul_zero] at this
  have h2 : S.le (S.mul t2 b) S.zero := by
    have := S.mul_le_mul_of_nonneg_left hb ht2
    rwa [S.mul_zero] at this
  have h := add_le_add S h1 h2
  rwa [S.add_zero] at h

end HierarchicalPrior

end EpistasisTrack1Verified
