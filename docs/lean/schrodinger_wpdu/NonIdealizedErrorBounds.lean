module

public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Data.Matrix.Mul
public import SchrodingerWPDUMathlib
public import HybridInterleavedFeasibility

/-!
# Formal Non-Idealized Error Bounds (Finite-Step Sinkhorn, Strang BCH, STE)

This module closes the gap between idealized continuous/asymptotic physical
definitions and finite-step neural operator implementations with zero-`sorry`,
kernel-checked Lean 4 + Mathlib theorems:

1. **Finite-Step Sinkhorn Spectral Bound & Counterexample**:
   * `NonIdealizedErrorBounds.finite_step_sinkhorn_l2_bound`: Any row-stochastic
     finite-step Sinkhorn iterate `M` with column-sum defect `∑ i, M i j ≤ 1 + ε`
     (`ε ≥ 0`) satisfies `‖M x‖₂² ≤ (1 + ε) * ‖x‖₂²` for all `x : Fin N → ℝ`.
   * `NonIdealizedErrorBounds.finite_step_sinkhorn_can_exceed_one`: Constructive
     `2 × 2` witness proving that finite-step row-stochastic matrices with
     `ε > 0` can strictly exceed `‖x‖₂²` (`9/8 > 1`), showing why the `1 + ε`
     defect factor is mathematically necessary.
2. **Strang Splitting Exact Order-2 Cancellation & Order-3 BCH Commutator**:
   * `NonIdealizedErrorBounds.strang_order2_exact`: For arbitrary non-commuting
     matrices `A, B : Matrix (Fin N) (Fin N) ℂ`, the `O(Δt²)` Taylor
     coefficient of `exp(Δt/2 · A) exp(Δt · B) exp(Δt/2 · A)` matches
     `exp(Δt · (A + B))` identically.
   * `NonIdealizedErrorBounds.strang_order3_commutator_defect`: The exact
     leading `O(Δt³)` truncation defect equals
     `(-1/24) • [A, [A, B]] + (1/12) • [B, [B, A]]`.
   * `NonIdealizedErrorBounds.strang_order3_zero_if_commute`: When `A * B = B * A`,
     the `O(Δt³)` defect vanishes identically.
3. **FastSigmoid Surrogate Gradient Bounds**:
   * `NonIdealizedErrorBounds.fast_sigmoid_surrogate_bounds`: For any sharpness
     `β > 0` and input `u : ℝ`, `g_β(u) = 1 / (1 + β |u|)²` satisfies
     `0 < g_β(u) ≤ 1` and `g_β(0) = 1`.
-/

open scoped BigOperators Matrix

namespace NonIdealizedErrorBounds

public section

/-! ### Part 1: Finite-Step Sinkhorn Explicit `ℓ²` Bound & Counterexample -/

/-- Explicit finite-step Sinkhorn `ℓ²` spectral bound: if `M` is row-stochastic
(after a row-normalization step) and has column-sum defect at most `ε ≥ 0`
(`∀ j, ∑ i, M i j ≤ 1 + ε`), then `‖M x‖₂² ≤ (1 + ε) * ‖x‖₂²`. -/
theorem finite_step_sinkhorn_l2_bound {N : ℕ}
    {M : Matrix (Fin N) (Fin N) ℝ}
    (hRow : HybridInterleavedFeasibility.RowStochastic N M)
    (ε : ℝ) (hCol : ∀ j : Fin N, ∑ i : Fin N, M i j ≤ 1 + ε)
    (x : Fin N → ℝ) :
    ∑ i : Fin N, (M.mulVec x i) ^ 2 ≤
      (1 + ε) * ∑ j : Fin N, (x j) ^ 2 := by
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
      rw [← mul_assoc, Real.mul_self_sqrt (hRow.nonneg i j)]
    have h_r1 : ∑ j : Fin N, (Real.sqrt (M i j)) ^ 2 = 1 := by
      have h_sq : ∑ j : Fin N, (Real.sqrt (M i j)) ^ 2 = ∑ j : Fin N, M i j :=
        Finset.sum_congr rfl fun j _ => Real.sq_sqrt (hRow.nonneg i j)
      rw [h_sq, hRow.row_sum i]
    have h_r2 :
        ∑ j : Fin N, (Real.sqrt (M i j) * x j) ^ 2 =
          ∑ j : Fin N, M i j * (x j) ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [mul_pow, Real.sq_sqrt (hRow.nonneg i j)]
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
    _ ≤ ∑ j : Fin N, (1 + ε) * (x j) ^ 2 :=
      Finset.sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_right (hCol j) (sq_nonneg (x j))
    _ = (1 + ε) * ∑ j : Fin N, (x j) ^ 2 := (Finset.mul_sum _ _ _).symm

/-- Constructive necessity of the `1 + ε` defect factor: a `2 × 2`
row-stochastic finite-step Sinkhorn iterate with column sums `(3/2, 1/2)`
strictly amplifies the `ℓ²` energy of `x = (1, 0)` from `1` to `9/8 > 1`. -/
theorem finite_step_sinkhorn_can_exceed_one :
    let M : Matrix (Fin 2) (Fin 2) ℝ := ![![3 / 4, 1 / 4], ![3 / 4, 1 / 4]]
    let x : Fin 2 → ℝ := ![1, 0]
    HybridInterleavedFeasibility.RowStochastic 2 M ∧
      ∑ j : Fin 2, (x j) ^ 2 = 1 ∧
      ∑ i : Fin 2, (M.mulVec x i) ^ 2 = 9 / 8 := by
  intro M x
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨?_, ?_⟩
    · intro i j
      fin_cases i <;> fin_cases j <;> norm_num [M]
    · intro i
      fin_cases i <;> norm_num [M, Fin.sum_univ_two]
  · norm_num [x, Fin.sum_univ_two]
  · simp [M, x, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
    norm_num

/-! ### Part 2: Strang Splitting Exact Order-2 Match & Order-3 BCH Commutator -/

/-- Matrix commutator `[X, Y] = X * Y - Y * X`. -/
def comm {N : ℕ} (X Y : Matrix (Fin N) (Fin N) ℂ) :
    Matrix (Fin N) (Fin N) ℂ :=
  X * Y - Y * X

/-- Order-2 Taylor coefficient of exact evolution `exp(h (A + B))`. -/
noncomputable def exactCoeff2 {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℂ) :
    Matrix (Fin N) (Fin N) ℂ :=
  (1 / 2 : ℂ) • ((A + B) * (A + B))

/-- Order-2 Taylor coefficient of symmetric Strang splitting
`exp((h / 2) A) * exp(h B) * exp((h / 2) A)`. -/
noncomputable def strangCoeff2 {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℂ) :
    Matrix (Fin N) (Fin N) ℂ :=
  (1 / 8 : ℂ) • (A * A) + (1 / 4 : ℂ) • (A * A) + (1 / 8 : ℂ) • (A * A) +
    (1 / 2 : ℂ) • (A * B) + (1 / 2 : ℂ) • (B * A) + (1 / 2 : ℂ) • (B * B)

/-- Exact order-2 cancellation: for arbitrary non-commuting matrices `A, B`,
the `O(h²)` coefficient of Strang splitting matches `exp(h (A + B))`
identically. -/
theorem strang_order2_exact {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℂ) :
    strangCoeff2 A B = exactCoeff2 A B := by
  simp only [strangCoeff2, exactCoeff2, Matrix.add_mul, Matrix.mul_add]
  ext i j
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  ring

/-- Order-3 Taylor coefficient of exact evolution `exp(h (A + B))`. -/
noncomputable def exactCoeff3 {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℂ) :
    Matrix (Fin N) (Fin N) ℂ :=
  (1 / 6 : ℂ) • ((A + B) * (A + B) * (A + B))

/-- Order-3 Taylor coefficient of symmetric Strang splitting
`exp((h / 2) A) * exp(h B) * exp((h / 2) A)`. -/
noncomputable def strangCoeff3 {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℂ) :
    Matrix (Fin N) (Fin N) ℂ :=
  (1 / 6 : ℂ) • (A * A * A) + (1 / 6 : ℂ) • (B * B * B) +
    (1 / 8 : ℂ) • (A * A * B) + (1 / 8 : ℂ) • (B * A * A) +
    (1 / 4 : ℂ) • (A * B * A) + (1 / 4 : ℂ) • (A * B * B) +
    (1 / 4 : ℂ) • (B * B * A)

/-- Exact leading `O(h³)` BCH commutator defect of Strang splitting:
`strangCoeff3 A B - exactCoeff3 A B = (-1/24) • [A, [A, B]] + (1/12) • [B, [B, A]]`. -/
theorem strang_order3_commutator_defect {N : ℕ}
    (A B : Matrix (Fin N) (Fin N) ℂ) :
    strangCoeff3 A B - exactCoeff3 A B =
      (-1 / 24 : ℂ) • comm A (comm A B) +
        (1 / 12 : ℂ) • comm B (comm B A) := by
  simp only [strangCoeff3, exactCoeff3, comm,
    Matrix.add_mul, Matrix.mul_add, Matrix.sub_mul, Matrix.mul_sub,
    Matrix.mul_assoc]
  ext i j
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  ring

/-- Corollary: whenever `A` and `B` commute (`A * B = B * A`), the `O(h³)`
Strang splitting defect vanishes identically. -/
theorem strang_order3_zero_if_commute {N : ℕ}
    (A B : Matrix (Fin N) (Fin N) ℂ) (h_comm : A * B = B * A) :
    strangCoeff3 A B = exactCoeff3 A B := by
  have h_c1 : comm A B = 0 := sub_eq_zero.mpr h_comm
  have h_c2 : comm B A = 0 := sub_eq_zero.mpr h_comm.symm
  have h_diff := strang_order3_commutator_defect A B
  rw [h_c1, h_c2] at h_diff
  simp only [comm, Matrix.mul_zero, Matrix.zero_mul, sub_self, smul_zero,
    add_zero] at h_diff
  exact sub_eq_zero.mp h_diff

/-! ### Part 3: FastSigmoid Surrogate Gradient Strict Bounds -/

/-- FastSigmoid surrogate derivative `g_β(u) = 1 / (1 + β |u|)²`. -/
noncomputable def fastSigmoidSurrogate (β u : ℝ) : ℝ :=
  1 / (1 + β * |u|) ^ 2

/-- Strict positivity, unit upper bound, and peak normalization of the
FastSigmoid STE surrogate for all `β > 0` and `u : ℝ`. -/
theorem fast_sigmoid_surrogate_bounds (β u : ℝ) (hβ : 0 < β) :
    0 < fastSigmoidSurrogate β u ∧
      fastSigmoidSurrogate β u ≤ 1 ∧
      fastSigmoidSurrogate β 0 = 1 := by
  have h_ge_one : 1 ≤ 1 + β * |u| := by
    have h_prod : 0 ≤ β * |u| := mul_nonneg (le_of_lt hβ) (abs_nonneg u)
    linarith
  have h_sq_ge_one : 1 ≤ (1 + β * |u|) ^ 2 := by
    nlinarith
  have h_sq_pos : 0 < (1 + β * |u|) ^ 2 := by
    linarith
  refine ⟨?_, ?_, ?_⟩
  · exact div_pos one_pos h_sq_pos
  · exact (div_le_one h_sq_pos).mpr h_sq_ge_one
  · simp [fastSigmoidSurrogate]

end

end NonIdealizedErrorBounds
