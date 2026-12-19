module

public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Analysis.SpecialFunctions.Complex.Circle
public import Mathlib.Data.Matrix.Mul
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.ToLinearEquiv

/-!
# Formal Verification of `SchrodingerWPDUBlock` over `ℝ` and `ℂ`

This module provides zero-`sorry`, kernel-checked Lean 4 + Mathlib proofs of the
core mathematical invariants of the Schrödinger Wave-Particle Duality Unified
(`SchrodingerWPDUBlock`) neural operator.

## Main results

* `SchrodingerWPDUMathlib.strang_exp_phase_preserves_l2`: Exact `ℓ²` norm
  preservation under arbitrary `N`-dimensional real-phase complex exponential
  rotations `ψ k ↦ exp (-i * θ k) * ψ k`.
* `SchrodingerWPDUMathlib.cayley_one_add_isUnit` and
  `SchrodingerWPDUMathlib.cayley_transform_unitary`: Invertibility of `1 + A`
  and exact unitarity `Uᴴ * U = 1` of the Cayley transform
  `U = (1 - A) * (1 + A)⁻¹` for any skew-Hermitian `A : Matrix (Fin N) (Fin N) ℂ`.
* `SchrodingerWPDUMathlib.birkhoff_mul_closed` and
  `SchrodingerWPDUMathlib.birkhoff_l2_contraction`: Multiplicative closure and
  exact `ℓ²` spectral contraction (`‖M x‖₂² ≤ ‖x‖₂²`) for arbitrary `N × N`
  doubly stochastic matrices in the Birkhoff polytope `B_N`.
* `SchrodingerWPDUMathlib.density_matrix_duality_identity`,
  `SchrodingerWPDUMathlib.density_matrix_duality_le_one`,
  `SchrodingerWPDUMathlib.density_matrix_duality_nonneg`, and
  `SchrodingerWPDUMathlib.density_matrix_duality_eq_one_iff`: Exact
  `0 ≤ V²(ρ) + D²(ρ) ≤ 1` complementarity bounds and pure-state saturation for
  any `2 × 2` positive semidefinite density matrix `ρ`.
-/

open scoped BigOperators Matrix ComplexConjugate

namespace SchrodingerWPDUMathlib

public section

/-! ### Theorem 1: Strang SSFM Complex Exponential Phase Unitarity over `ℂ^N` -/

/-- Exact `ℓ²` norm-squared preservation under arbitrary `N`-dimensional
real-phase exponential rotation `ψ k ↦ Complex.exp (-(Complex.I * θ k)) * ψ k`. -/
theorem strang_exp_phase_preserves_l2 {N : ℕ}
    (θ : Fin N → ℝ) (ψ : Fin N → ℂ) :
    ∑ k : Fin N, ‖Complex.exp (-(Complex.I * (θ k : ℂ))) * ψ k‖ ^ 2 =
      ∑ k : Fin N, ‖ψ k‖ ^ 2 := by
  refine Finset.sum_congr rfl fun k _ => ?_
  have h_unit : ‖Complex.exp (-(Complex.I * (θ k : ℂ)))‖ = 1 := by
    have h_eq : -(Complex.I * (θ k : ℂ)) = ((-θ k : ℝ) : ℂ) * Complex.I := by
      push_cast
      ring
    rw [h_eq]
    exact Complex.norm_exp_ofReal_mul_I (-θ k)
  rw [norm_mul, h_unit, one_mul]

/-! ### Theorem 2: `N`-Dimensional Cayley Transform Unitarity over `ℂ^{N×N}` -/

/-- Algebraic core of Cayley transform unitarity for any `N × N` skew-Hermitian
complex matrix `A` satisfying `Aᴴ = -A`. -/
theorem cayley_skew_hermitian_core {N : ℕ}
    (A : Matrix (Fin N) (Fin N) ℂ) (h_skew : Aᴴ = -A) :
    (1 - A)ᴴ * (1 - A) = (1 + A)ᴴ * (1 + A) := by
  rw [Matrix.conjTranspose_sub, Matrix.conjTranspose_add,
    Matrix.conjTranspose_one, h_skew]
  simp only [sub_eq_add_neg, mul_add, add_mul, one_mul, mul_one,
    mul_neg, neg_mul, neg_neg]
  abel

/-- For any skew-Hermitian matrix `A` (`Aᴴ = -A`), the real part of the
quadratic form `⟨v, A v⟩` vanishes identically. -/
theorem skew_hermitian_quad_re_zero {N : ℕ}
    (A : Matrix (Fin N) (Fin N) ℂ) (h_skew : Aᴴ = -A) (v : Fin N → ℂ) :
    (∑ i : Fin N, star (v i) * (A.mulVec v) i).re = 0 := by
  have h_conj :
      star (∑ i : Fin N, star (v i) * (A.mulVec v) i) =
        -(∑ i : Fin N, star (v i) * (A.mulVec v) i) := by
    simp only [Matrix.mulVec, dotProduct, Finset.mul_sum,
      star_sum, star_mul, star_star]
    rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hij : star (A i j) = -(A j i) := by
      have h := congrFun (congrFun h_skew j) i
      simpa [Matrix.conjTranspose_apply, Matrix.neg_apply] using h
    rw [hij]
    ring
  have h_re : (star (∑ i : Fin N, star (v i) * (A.mulVec v) i)).re =
      (∑ i : Fin N, star (v i) * (A.mulVec v) i).re := by
    simp
  rw [h_conj, Complex.neg_re] at h_re
  linarith

/-- For any skew-Hermitian matrix `A`, `1 + A` has trivial kernel. -/
theorem cayley_one_add_ker_trivial {N : ℕ}
    (A : Matrix (Fin N) (Fin N) ℂ) (h_skew : Aᴴ = -A)
    (v : Fin N → ℂ) (hv : (1 + A).mulVec v = 0) : v = 0 := by
  have h_quad : ∑ i : Fin N, star (v i) * ((1 + A).mulVec v) i = 0 := by
    simp [hv]
  have h_split :
      ∑ i : Fin N, star (v i) * ((1 + A).mulVec v) i =
        (∑ i : Fin N, star (v i) * v i) +
          (∑ i : Fin N, star (v i) * (A.mulVec v) i) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Matrix.add_mulVec, Matrix.one_mulVec, Pi.add_apply, mul_add]
  have h_re0 : ((∑ i : Fin N, star (v i) * v i) +
      (∑ i : Fin N, star (v i) * (A.mulVec v) i)).re = 0 := by
    rw [← h_split, h_quad, Complex.zero_re]
  rw [Complex.add_re, skew_hermitian_quad_re_zero A h_skew v, add_zero] at h_re0
  have h_norm_sum : ∑ i : Fin N, ‖v i‖ ^ 2 = 0 := by
    have h_eq : ∑ i : Fin N, ‖v i‖ ^ 2 = (∑ i : Fin N, star (v i) * v i).re := by
      rw [Complex.re_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Complex.star_def, Complex.conj_mul']
      norm_cast
    rw [h_eq, h_re0]
  have h_each : ∀ i ∈ (Finset.univ : Finset (Fin N)), ‖v i‖ ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg _).mp h_norm_sum
  funext i
  have hi : ‖v i‖ ^ 2 = 0 := h_each i (Finset.mem_univ i)
  exact norm_eq_zero.mp (sq_eq_zero_iff.mp hi)

/-- For any skew-Hermitian matrix `A`, `1 + A` is invertible (`IsUnit (1 + A)`). -/
theorem cayley_one_add_isUnit {N : ℕ}
    (A : Matrix (Fin N) (Fin N) ℂ) (h_skew : Aᴴ = -A) :
    IsUnit (1 + A) := by
  rw [Matrix.isUnit_iff_isUnit_det]
  by_contra h_not_unit
  rw [isUnit_iff_ne_zero, not_not] at h_not_unit
  obtain ⟨v, hv_ne, hv_zero⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr h_not_unit
  exact hv_ne (cayley_one_add_ker_trivial A h_skew v hv_zero)

/-- For any dimension `N` and any skew-Hermitian matrix `A`, the Cayley
transform `U = (1 - A) * (1 + A)⁻¹` is strictly unitary: `Uᴴ * U = 1`. -/
theorem cayley_transform_unitary {N : ℕ}
    (A : Matrix (Fin N) (Fin N) ℂ) (h_skew : Aᴴ = -A) :
    let U := (1 - A) * (1 + A)⁻¹
    Uᴴ * U = 1 := by
  intro U
  have h_unit : IsUnit (1 + A) := cayley_one_add_isUnit A h_skew
  have h_det : IsUnit (1 + A).det := (Matrix.isUnit_iff_isUnit_det _).mp h_unit
  have h_inv_right : (1 + A) * (1 + A)⁻¹ = 1 := Matrix.mul_nonsing_inv _ h_det
  have h_adj_inv : ((1 + A)⁻¹)ᴴ * (1 + A)ᴴ = 1 := by
    rw [← Matrix.conjTranspose_mul, h_inv_right, Matrix.conjTranspose_one]
  calc
    Uᴴ * U = ((1 - A) * (1 + A)⁻¹)ᴴ * ((1 - A) * (1 + A)⁻¹) := rfl
    _ = ((1 + A)⁻¹)ᴴ * (1 - A)ᴴ * ((1 - A) * (1 + A)⁻¹) := by
      rw [Matrix.conjTranspose_mul]
    _ = ((1 + A)⁻¹)ᴴ * ((1 - A)ᴴ * (1 - A)) * (1 + A)⁻¹ := by
      simp only [Matrix.mul_assoc]
    _ = ((1 + A)⁻¹)ᴴ * ((1 + A)ᴴ * (1 + A)) * (1 + A)⁻¹ := by
      rw [cayley_skew_hermitian_core A h_skew]
    _ = (((1 + A)⁻¹)ᴴ * (1 + A)ᴴ) * ((1 + A) * (1 + A)⁻¹) := by
      simp only [Matrix.mul_assoc]
    _ = 1 * 1 := by
      rw [h_adj_inv, h_inv_right]
    _ = 1 := one_mul 1

/-! ### Theorem 3: `N`-Dimensional Birkhoff Polytope `B_N` Closure & Contraction -/

/-- Predicate characterizing an `N × N` real doubly stochastic matrix
(element of the Birkhoff polytope `B_N`). -/
structure DoublyStochastic (N : ℕ) (M : Matrix (Fin N) (Fin N) ℝ) : Prop where
  /-- All matrix entries are non-negative. -/
  nonneg : ∀ i j, 0 ≤ M i j
  /-- Every row sums to `1`. -/
  row_sum : ∀ i, ∑ j : Fin N, M i j = 1
  /-- Every column sums to `1`. -/
  col_sum : ∀ j, ∑ i : Fin N, M i j = 1

/-- Multiplicative closure of the `N × N` Birkhoff polytope `B_N`. -/
theorem birkhoff_mul_closed {N : ℕ}
    {M K : Matrix (Fin N) (Fin N) ℝ}
    (hM : DoublyStochastic N M) (hK : DoublyStochastic N K) :
    DoublyStochastic N (M * K) where
  nonneg i j := by
    rw [Matrix.mul_apply]
    exact Finset.sum_nonneg fun k _ => mul_nonneg (hM.nonneg i k) (hK.nonneg k j)
  row_sum i := by
    simp only [Matrix.mul_apply]
    rw [Finset.sum_comm]
    have h_factor :
        ∑ k : Fin N, ∑ j : Fin N, M i k * K k j =
          ∑ k : Fin N, M i k * ∑ j : Fin N, K k j := by
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [← Finset.mul_sum]
    rw [h_factor]
    simp only [hK.row_sum, mul_one]
    exact hM.row_sum i
  col_sum j := by
    simp only [Matrix.mul_apply]
    rw [Finset.sum_comm]
    have h_factor :
        ∑ k : Fin N, ∑ i : Fin N, M i k * K k j =
          ∑ k : Fin N, (∑ i : Fin N, M i k) * K k j := by
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [← Finset.sum_mul]
    rw [h_factor]
    simp only [hM.col_sum, one_mul]
    exact hK.col_sum j

/-- Exact `ℓ²` spectral contraction (`‖M x‖₂² ≤ ‖x‖₂²`) for any `N × N`
doubly stochastic matrix `M ∈ B_N` and vector `x : Fin N → ℝ`. -/
theorem birkhoff_l2_contraction {N : ℕ}
    {M : Matrix (Fin N) (Fin N) ℝ} (hM : DoublyStochastic N M) (x : Fin N → ℝ) :
    ∑ i : Fin N, (M.mulVec x i) ^ 2 ≤ ∑ j : Fin N, (x j) ^ 2 := by
  have h_row : ∀ i : Fin N,
      (M.mulVec x i) ^ 2 ≤ ∑ j : Fin N, M i j * (x j) ^ 2 := by
    intro i
    have h_cs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin N))
      (fun j => Real.sqrt (M i j)) (fun j => Real.sqrt (M i j) * x j)
    have h_lhs :
        ∑ j : Fin N, Real.sqrt (M i j) * (Real.sqrt (M i j) * x j) =
          M.mulVec x i := by
      simp only [Matrix.mulVec, dotProduct]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← mul_assoc, Real.mul_self_sqrt (hM.nonneg i j)]
    have h_r1 : ∑ j : Fin N, (Real.sqrt (M i j)) ^ 2 = 1 := by
      have h_sq : ∑ j : Fin N, (Real.sqrt (M i j)) ^ 2 = ∑ j : Fin N, M i j :=
        Finset.sum_congr rfl fun j _ => Real.sq_sqrt (hM.nonneg i j)
      rw [h_sq, hM.row_sum i]
    have h_r2 :
        ∑ j : Fin N, (Real.sqrt (M i j) * x j) ^ 2 =
          ∑ j : Fin N, M i j * (x j) ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [mul_pow, Real.sq_sqrt (hM.nonneg i j)]
    rw [h_lhs, h_r1, h_r2, one_mul] at h_cs
    exact h_cs
  calc
    ∑ i : Fin N, (M.mulVec x i) ^ 2
        ≤ ∑ i : Fin N, ∑ j : Fin N, M i j * (x j) ^ 2 :=
      Finset.sum_le_sum fun i _ => h_row i
    _ = ∑ j : Fin N, ∑ i : Fin N, M i j * (x j) ^ 2 := Finset.sum_comm
    _ = ∑ j : Fin N, (∑ i : Fin N, M i j) * (x j) ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← Finset.sum_mul]
    _ = ∑ j : Fin N, (x j) ^ 2 := by
      simp only [hM.col_sum, one_mul]

/-! ### Theorem 4: Exact `2 × 2` Density-Matrix Complementarity over `ℝ` & `ℂ` -/

/-- Exact algebraic identity `V²(ρ) + D²(ρ) = 2 * Tr(ρ²) - 1` for a `2 × 2`
Hermitian matrix with diagonal `(p₁, p₂)` and off-diagonal coherence `r`. -/
theorem density_matrix_duality_identity (p₁ p₂ : ℝ) (r : ℂ) :
    let d_sq : ℝ := 2 * (p₁ ^ 2 + p₂ ^ 2) - 1
    let v_sq : ℝ := 4 * ‖r‖ ^ 2
    let tr_rho2 : ℝ := p₁ ^ 2 + p₂ ^ 2 + 2 * ‖r‖ ^ 2
    v_sq + d_sq = 2 * tr_rho2 - 1 := by
  ring

/-- Upper complementarity bound `V²(ρ) + D²(ρ) ≤ 1` for any `2 × 2` PSD
density matrix `ρ` satisfying `p₁ + p₂ = 1` and `‖r‖² ≤ p₁ * p₂`. -/
theorem density_matrix_duality_le_one (p₁ p₂ : ℝ) (r : ℂ)
    (h_trace : p₁ + p₂ = 1) (h_psd : ‖r‖ ^ 2 ≤ p₁ * p₂) :
    let d_sq : ℝ := 2 * (p₁ ^ 2 + p₂ ^ 2) - 1
    let v_sq : ℝ := 4 * ‖r‖ ^ 2
    v_sq + d_sq ≤ 1 := by
  dsimp only
  have h_sq : (p₁ + p₂) ^ 2 = 1 := by
    rw [h_trace]
    norm_num
  nlinarith

/-- Non-negativity `0 ≤ V²(ρ) + D²(ρ)` for any trace-1 `2 × 2` Hermitian matrix. -/
theorem density_matrix_duality_nonneg (p₁ p₂ : ℝ) (r : ℂ)
    (h_trace : p₁ + p₂ = 1) :
    let d_sq : ℝ := 2 * (p₁ ^ 2 + p₂ ^ 2) - 1
    let v_sq : ℝ := 4 * ‖r‖ ^ 2
    0 ≤ v_sq + d_sq := by
  dsimp only
  have h_sq : 0 ≤ (p₁ - p₂) ^ 2 := sq_nonneg (p₁ - p₂)
  have h_r : 0 ≤ ‖r‖ ^ 2 := sq_nonneg ‖r‖
  have h_sum : (p₁ + p₂) ^ 2 = 1 := by
    rw [h_trace]
    norm_num
  nlinarith

/-- Exact pure-state saturation: `V²(ρ) + D²(ρ) = 1 ↔ ‖r‖² = p₁ * p₂`. -/
theorem density_matrix_duality_eq_one_iff (p₁ p₂ : ℝ) (r : ℂ)
    (h_trace : p₁ + p₂ = 1) :
    let d_sq : ℝ := 2 * (p₁ ^ 2 + p₂ ^ 2) - 1
    let v_sq : ℝ := 4 * ‖r‖ ^ 2
    (v_sq + d_sq = 1) ↔ ‖r‖ ^ 2 = p₁ * p₂ := by
  dsimp only
  have h_sq : (p₁ + p₂) ^ 2 = 1 := by
    rw [h_trace]
    norm_num
  constructor <;> intro h <;> nlinarith

end

end SchrodingerWPDUMathlib
