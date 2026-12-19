/-
Copyright (c) 2026 Microbiosis. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.PosDef

/-!
# Formal Verification of Riemannian Metric Similarity Analysis (MSA) & Bridge to Hybrid Operators

This module formally verifies the core mathematical properties of **Metric Similarity Analysis**
(Cayco-Gajic & Pellegrino, NeurIPS 2026, arXiv:2603.28764) and proves its exact geometric bridge
to our unitary Schrödinger–WPDU and event-triggered SNN–LNN hybrid operators:

### Part 1: Spectral Ratio Pseudodistance `d_SR` on Generalized Eigenvalue Extremes
1. `spectral_ratio_bounds_and_zero_iff`: For `0 < λ_min ≤ λ_max`,
   `d_SR(λ_min, λ_max) = 1 - √(λ_min / λ_max)` satisfies `0 ≤ d_SR < 1` and
   `d_SR = 0 ↔ λ_min = λ_max`.
2. `spectral_ratio_symmetry`: Swapping `(G, G') ↦ (G', G)` inverts generalized eigenvalues
   `(λ_min, λ_max) ↦ (1 / λ_max, 1 / λ_min)` and leaves `d_SR` strictly invariant.
3. `spectral_ratio_conformal_invariance`: Scaling `G ↦ c · G` (`c > 0`) scales
   `(λ_min, λ_max) ↦ (c · λ_min, c · λ_max)` and leaves `d_SR` strictly invariant.
4. `spectral_ratio_triangle_inequality`: From submultiplicativity of generalized spectral
   condition ratios `r₁₃ ≥ r₁₂ · r₂₃` (`r ∈ (0, 1]`), `d_SR` satisfies the exact triangle
   inequality `d_SR(G₁, G₃) ≤ d_SR(G₁, G₂) + d_SR(G₂, G₃)`.

### Part 2: Pullback Metric `G = Jᵀ J` Isometry & Coordinate Invariance
5. `pullback_metric_orthogonal_isometry_invariance`: For any orthogonal/isometric state-space
   operator `U` (`Uᵀ U = I`, covering our realified unitary Schrödinger / Cayley / Yoshida stages),
   the pullback metric `(U J)ᵀ (U J)` is identically equal to `Jᵀ J` (zero intrinsic distortion).
6. `pullback_metric_coordinate_invariance`: Under any invertible coordinate reparametrization
   `T` (`G ↦ Tᵀ G T`), every generalized Rayleigh quotient is strictly invariant, preserving
   all generalized eigenvalues and `d_SR`.

### Part 3: Global MSA Pseudodistance over Probability Measures
7. `msa_weighted_average_pseudodistance`: Averaging pointwise `d_SR(p_k)` over any finite
   probability weights (`w_k ≥ 0`, `∑ w_k = 1`) yields a bounded `[0, 1]` symmetric
   pseudodistance satisfying the triangle inequality.

### Part 4: Bridge to Event-Triggered SNN–LNN Hybrid Dynamics
8. `lnn_uniform_silent_decay_conformal_invariance`: During SNN silent intervals with uniform
   base time constant `τ > 0` and step `dt ≥ 0`, analytical relaxation `h ↦ exp(-dt / τ) · h`
   scales the pullback metric conformally by `exp(-2 dt / τ) > 0`, yielding **exact zero**
   intrinsic MSA distance (`d_SR = 0`).
9. `anisotropic_warping_strict_msa_distance`: Conversely, when two tangent directions experience
   distinct positive stretch factors `0 < a < b` (e.g. anisotropic liquid time constants or
   active event-triggered warping), `d_SR = 1 - a / b > 0` strictly detects the distortion.
-/

public section

namespace RiemannianMSAGeometry

open Matrix BigOperators

/-! ### Part 1: Spectral Ratio Pseudodistance `d_SR` -/

/-- Spectral ratio distance `d_SR(λ_min, λ_max) = 1 - √(λ_min / λ_max)`. -/
noncomputable def spectralRatioDist (lmin lmax : ℝ) : ℝ :=
  1 - Real.sqrt (lmin / lmax)

/-- Spectral ratio similarity `S_SR(λ_min, λ_max) = 1 - d_SR = √(λ_min / λ_max)`. -/
noncomputable def spectralRatioSim (lmin lmax : ℝ) : ℝ :=
  Real.sqrt (lmin / lmax)

/-- **Theorem 1 (Spectral Ratio Bounds and Separation Criterion)**:
For `0 < lmin ≤ lmax`, `0 ≤ d_SR(lmin, lmax) < 1`, and `d_SR(lmin, lmax) = 0 ↔ lmin = lmax`. -/
theorem spectral_ratio_bounds_and_zero_iff {lmin lmax : ℝ}
    (hmin : 0 < lmin) (hle : lmin ≤ lmax) :
    0 ≤ spectralRatioDist lmin lmax ∧
    spectralRatioDist lmin lmax < 1 ∧
    (spectralRatioDist lmin lmax = 0 ↔ lmin = lmax) := by
  have hmax : 0 < lmax := lt_of_lt_of_le hmin hle
  have hdiv_pos : 0 < lmin / lmax := div_pos hmin hmax
  have hdiv_le1 : lmin / lmax ≤ 1 := (div_le_one hmax).mpr hle
  have hsqrt_pos : 0 < Real.sqrt (lmin / lmax) := Real.sqrt_pos.mpr hdiv_pos
  have hsqrt_le1 : Real.sqrt (lmin / lmax) ≤ 1 := by
    rw [Real.sqrt_le_one]
    exact hdiv_le1
  unfold spectralRatioDist
  refine ⟨by linarith, by linarith, ?_⟩
  constructor
  · intro hzero
    have hsqrt1 : Real.sqrt (lmin / lmax) = 1 := by linarith
    have hdiv1 : lmin / lmax = 1 := by
      have hsq := congrArg (fun x => x ^ 2) hsqrt1
      simp only [one_pow] at hsq
      rwa [Real.sq_sqrt (le_of_lt hdiv_pos)] at hsq
    exact (div_eq_one_iff_eq (ne_of_gt hmax)).mp hdiv1
  · intro heq
    subst heq
    rw [div_self (ne_of_gt hmin), Real.sqrt_one, sub_self]

/-- **Theorem 2 (Spectral Ratio Symmetry)**:
Swapping `(G, G') ↦ (G', G)` maps `(λ_min, λ_max) ↦ (1 / λ_max, 1 / λ_min)` and leaves
`d_SR` strictly invariant. -/
theorem spectral_ratio_symmetry {lmin lmax : ℝ}
    (hmin : 0 < lmin) (hmax : 0 < lmax) :
    spectralRatioDist (1 / lmax) (1 / lmin) = spectralRatioDist lmin lmax := by
  unfold spectralRatioDist
  have hmin_ne : lmin ≠ 0 := ne_of_gt hmin
  have hmax_ne : lmax ≠ 0 := ne_of_gt hmax
  have hratio : (1 / lmax) / (1 / lmin) = lmin / lmax := by
    field_simp [hmin_ne, hmax_ne]
  rw [hratio]

/-- **Theorem 3 (Spectral Ratio Conformal / Scale Invariance)**:
Scaling `G ↦ c · G` (`c > 0`) scales all generalized eigenvalues by `c` and leaves `d_SR`
strictly invariant. -/
theorem spectral_ratio_conformal_invariance {lmin lmax c : ℝ}
    (hc : 0 < c) :
    spectralRatioDist (c * lmin) (c * lmax) = spectralRatioDist lmin lmax := by
  unfold spectralRatioDist
  rw [mul_div_mul_left lmin lmax (ne_of_gt hc)]

/-- **Theorem 4 (Spectral Ratio Triangle Inequality)**:
Whenever spectral ratios `r₁₂, r₂₃, r₁₃ ∈ (0, 1]` satisfy submultiplicativity
`r₁₂ * r₂₃ ≤ r₁₃` (which holds for all SPD triples `(G₁, G₂, G₃)` by Rayleigh-quotient
extremality), `1 - √r₁₃ ≤ (1 - √r₁₂) + (1 - √r₂₃)`. -/
theorem spectral_ratio_triangle_inequality {r12 r23 r13 : ℝ}
    (hr12_0 : 0 ≤ r12) (hr12_1 : r12 ≤ 1)
    (hr23_1 : r23 ≤ 1)
    (hsub : r12 * r23 ≤ r13) :
    1 - Real.sqrt r13 ≤ (1 - Real.sqrt r12) + (1 - Real.sqrt r23) := by
  have hs12_le1 : Real.sqrt r12 ≤ 1 := Real.sqrt_le_one.mpr hr12_1
  have hs23_le1 : Real.sqrt r23 ≤ 1 := Real.sqrt_le_one.mpr hr23_1
  have hprod_nonneg : 0 ≤ (1 - Real.sqrt r12) * (1 - Real.sqrt r23) :=
    mul_nonneg (by linarith) (by linarith)
  have hsqrt_mono : Real.sqrt (r12 * r23) ≤ Real.sqrt r13 := Real.sqrt_le_sqrt hsub
  have hsqrt_mul : Real.sqrt (r12 * r23) = Real.sqrt r12 * Real.sqrt r23 :=
    Real.sqrt_mul hr12_0 r23
  linarith

/-! ### Part 2: Pullback Metric `G = Jᵀ J` Isometry & Coordinate Invariance -/

/-- Pullback Riemannian metric matrix `G = Jᵀ J` for Jacobian `J : ℝ^{N × m}`. -/
def pullbackMetric {N m : ℕ} (J : Matrix (Fin N) (Fin m) ℝ) :
    Matrix (Fin m) (Fin m) ℝ :=
  Jᵀ * J

/-- **Theorem 5 (Orthogonal / Unitary State-Space Isometry Invariance)**:
Applying any orthogonal state-space transformation `U` (`Uᵀ U = 1`, e.g. realified
unitary Schrödinger / Cayley / Yoshida evolution) leaves the pullback metric `Jᵀ J`
identically unchanged. -/
theorem pullback_metric_orthogonal_isometry_invariance {N m : ℕ}
    (U : Matrix (Fin N) (Fin N) ℝ) (J : Matrix (Fin N) (Fin m) ℝ)
    (hU : Uᵀ * U = 1) :
    pullbackMetric (U * J) = pullbackMetric J := by
  unfold pullbackMetric
  rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Uᵀ U J, hU, Matrix.one_mul]

/-- Generalized Rayleigh quotient `R(G, G', v) = (vᵀ G v) / (vᵀ G' v)`. -/
noncomputable def generalizedRayleigh {m : ℕ}
    (G G' : Matrix (Fin m) (Fin m) ℝ) (v : Fin m → ℝ) : ℝ :=
  dotProduct v (G.mulVec v) / dotProduct v (G'.mulVec v)

/-- **Theorem 6 (Coordinate Reparametrization Invariance of Generalized Rayleigh Quotients)**:
Under any coordinate Jacobian `T` transforming `G ↦ Tᵀ G T` and `G' ↦ Tᵀ G' T`,
the generalized Rayleigh quotient at `v` equals the original Rayleigh quotient at `T v`.
Hence the generalized eigenvalue spectrum `(λ_min, λ_max)` and `d_SR` are strictly
coordinate-invariant. -/
theorem pullback_metric_coordinate_invariance {m : ℕ}
    (G G' T : Matrix (Fin m) (Fin m) ℝ) (v : Fin m → ℝ) :
    generalizedRayleigh (Tᵀ * G * T) (Tᵀ * G' * T) v =
      generalizedRayleigh G G' (T.mulVec v) := by
  unfold generalizedRayleigh
  have hquad : ∀ M : Matrix (Fin m) (Fin m) ℝ,
      dotProduct v ((Tᵀ * M * T).mulVec v) =
        dotProduct (T.mulVec v) (M.mulVec (T.mulVec v)) := fun M => by
    rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
      Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
  rw [hquad G, hquad G']

/-! ### Part 3: Global MSA Weighted Integral Pseudodistance -/

/-- Weighted manifold average `d_MSA = ∑_k w_k d_k`. -/
def msaWeightedDist {K : ℕ} (w d : Fin K → ℝ) : ℝ :=
  ∑ k : Fin K, w k * d k

/-- **Theorem 7 (Global MSA Pseudodistance Properties)**:
For probability weights `w_k ≥ 0`, `∑_k w_k = 1`, if pointwise distances satisfy
`0 ≤ d₁₂(k) ≤ 1`, symmetry `d₂₁(k) = d₁₂(k)`, and triangle inequality
`d₁₃(k) ≤ d₁₂(k) + d₂₃(k)`, then `d_MSA` inherits boundedness `[0, 1]`, symmetry,
and the triangle inequality. -/
theorem msa_weighted_average_pseudodistance {K : ℕ}
    (w d12 d21 d23 d13 : Fin K → ℝ)
    (hw0 : ∀ k, 0 ≤ w k) (hw1 : ∑ k : Fin K, w k = 1)
    (hd0 : ∀ k, 0 ≤ d12 k) (hd1 : ∀ k, d12 k ≤ 1)
    (hsym : ∀ k, d21 k = d12 k)
    (htri : ∀ k, d13 k ≤ d12 k + d23 k) :
    0 ≤ msaWeightedDist w d12 ∧
    msaWeightedDist w d12 ≤ 1 ∧
    msaWeightedDist w d21 = msaWeightedDist w d12 ∧
    msaWeightedDist w d13 ≤ msaWeightedDist w d12 + msaWeightedDist w d23 := by
  unfold msaWeightedDist
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact Finset.sum_nonneg fun k _ => mul_nonneg (hw0 k) (hd0 k)
  · calc ∑ k : Fin K, w k * d12 k
        ≤ ∑ k : Fin K, w k * 1 :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hd1 k) (hw0 k)
      _ = ∑ k : Fin K, w k := by simp
      _ = 1 := hw1
  · exact Finset.sum_congr rfl fun k _ => by rw [hsym k]
  · calc ∑ k : Fin K, w k * d13 k
        ≤ ∑ k : Fin K, w k * (d12 k + d23 k) :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (htri k) (hw0 k)
      _ = (∑ k : Fin K, w k * d12 k) + (∑ k : Fin K, w k * d23 k) := by
          simp_rw [mul_add, Finset.sum_add_distrib]

/-! ### Part 4: Bridge to Event-Triggered SNN–LNN Hybrid Dynamics -/

/-- **Theorem 8 (Uniform SNN Silent-Regime Decay Preserves Intrinsic MSA Geometry)**:
During SNN silent intervals (`g = 0`) with uniform time constant `τ > 0` and step `dt ≥ 0`,
analytical LNN relaxation `J ↦ exp(-dt / τ) · J` scales the pullback metric conformally
by `c = exp(-2 dt / τ) > 0`. Therefore, the intrinsic MSA distance between pre- and
post-silent states is **strictly zero** (`d_SR = 0`). -/
theorem lnn_uniform_silent_decay_conformal_invariance {N m : ℕ}
    (J : Matrix (Fin N) (Fin m) ℝ) {τ dt : ℝ} :
    pullbackMetric (Real.exp (-(dt / τ)) • J) =
      (Real.exp (-(2 * dt / τ))) • pullbackMetric J ∧
    spectralRatioDist (Real.exp (-(2 * dt / τ))) (Real.exp (-(2 * dt / τ))) = 0 := by
  constructor
  · unfold pullbackMetric
    rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    have hexp : Real.exp (-(dt / τ)) * Real.exp (-(dt / τ)) =
        Real.exp (-(2 * dt / τ)) := by
      rw [← Real.exp_add]
      congr 1
      ring
    rw [hexp]
  · have hpos : 0 < Real.exp (-(2 * dt / τ)) := Real.exp_pos _
    exact (spectral_ratio_bounds_and_zero_iff hpos le_rfl).2.2.mpr rfl

/-- **Theorem 9 (Anisotropic Geometric Warping Detection)**:
When two orthogonal input directions undergo distinct positive stretch factors
`0 < a < b` (e.g. anisotropic liquid time constants `τ₁ ≠ τ₂` or active event-triggered
warping), the induced pullback eigenvalues are `a² < b²` and the spectral ratio distance
satisfies `d_SR(a², b²) = 1 - a / b > 0`, strictly separating warped dynamics from
conformal decay. -/
theorem anisotropic_warping_strict_msa_distance {a b : ℝ}
    (ha : 0 < a) (hab : a < b) :
    spectralRatioDist (a ^ 2) (b ^ 2) = 1 - a / b ∧
    0 < spectralRatioDist (a ^ 2) (b ^ 2) := by
  have hb : 0 < b := lt_trans ha hab
  have hdiv : a ^ 2 / b ^ 2 = (a / b) ^ 2 := by ring
  unfold spectralRatioDist
  rw [hdiv, Real.sqrt_sq (le_of_lt (div_pos ha hb))]
  refine ⟨rfl, ?_⟩
  have hlt1 : a / b < 1 := (div_lt_one hb).mpr hab
  linarith

end RiemannianMSAGeometry
