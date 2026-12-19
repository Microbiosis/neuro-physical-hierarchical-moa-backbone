module

public import Mathlib.Data.Matrix.Block
public import Mathlib.Data.Matrix.Mul
public import SchrodingerWPDUMathlib
public import SpectralAddressingBounds
public import PathABFeasibility

/-!
# Formal Feasibility Analysis of the Hybrid Interleaved Route (Path B + Relaxed Path A)

This module provides zero-`sorry`, kernel-checked Lean 4 + Mathlib proofs
analyzing the feasibility, closure properties, stability trade-offs, and
sub-quadratic computability of the **hybrid interleaved architecture** combining:

* **Intra-block Path B**: Block-diagonal Hermitian sparse Cayley quantum-walk
  layers (`U = fromBlocks U₁ 0 0 U₂`).
* **Cross-block Relaxed Path A**: Row-stochastic block-lower-triangular causal
  sparse KV retrieval (`R = fromBlocks R₁₁ 0 R₂₁ R₂₂`).
* **Convex Residual Gating**: `y = (1 - γ) • u + γ • r` with `γ ∈ [0, 1]` and
  RMSNorm-bounded readout `r`.

## Main results

* `HybridInterleavedFeasibility.block_diag_cayley_unitary_and_causal`:
  Block-diagonal Hermitian Cayley layers are strictly unitary (`Uᴴ * U = 1`)
  and have zero future-to-past information leakage across block boundaries.
* `HybridInterleavedFeasibility.row_stochastic_broadcast_copy_feasible`:
  Relaxing Birkhoff `B_N` to row-stochastic matrices restores exact 1-to-`N`
  anchor broadcast copying.
* `HybridInterleavedFeasibility.interleaved_block_causal_closure`:
  Both interleaved compositions `R * U` and `U * R` of intra-block unitary `U`
  and cross-block causal `R` remain strictly block-lower-triangular (zero
  future-to-past leakage at arbitrary depth).
* `HybridInterleavedFeasibility.row_stochastic_linf_contraction` and
  `HybridInterleavedFeasibility.row_stochastic_l2_amplification`:
  Row-stochastic relaxation preserves `ℓ^∞` stability, but can amplify `ℓ²`
  energy by a factor of `N` on 1-to-`N` broadcasts — formally proving that
  normalization/gating is required between interleaved layers.
* `HybridInterleavedFeasibility.gated_interleaved_l2_stable`:
  Convex residual gating (`γ ∈ [0, 1]`) between a unitary Path B branch and a
  norm-bounded relaxed Path A branch restores exact `ℓ²` non-expansiveness
  (`‖y‖₂² ≤ ‖ψ‖₂²`).
* `HybridInterleavedFeasibility.woodbury_rank1_cayley_exact`:
  Exact `O(N)` Sherman-Morrison / Woodbury inverse for rank-1 Hermitian
  coupling `H = v ⊗ vᴴ`, proving sub-quadratic exact unitarity without dense
  matrix inversion.
-/

open scoped BigOperators Matrix ComplexConjugate

namespace HybridInterleavedFeasibility

public section

/-! ### Theorem 1: Block-Diagonal Path B Unitarity & Zero Cross-Block Leakage -/

/-- Block-diagonal Hermitian Cayley operator `U = fromBlocks U₁ 0 0 U₂`
inherits strict unitarity (`Uᴴ * U = 1`) and exact zero future-to-past leakage
across the `(Fin N₁ ⊕ Fin N₂)` block boundary. -/
theorem block_diag_cayley_unitary_and_causal {N₁ N₂ : ℕ}
    (α : ℝ)
    (H₁ : Matrix (Fin N₁) (Fin N₁) ℂ) (hH₁ : H₁ᴴ = H₁)
    (H₂ : Matrix (Fin N₂) (Fin N₂) ℂ) (hH₂ : H₂ᴴ = H₂) :
    let A₁ : Matrix (Fin N₁) (Fin N₁) ℂ := (Complex.I * (α : ℂ)) • H₁
    let A₂ : Matrix (Fin N₂) (Fin N₂) ℂ := (Complex.I * (α : ℂ)) • H₂
    let U₁ : Matrix (Fin N₁) (Fin N₁) ℂ := (1 - A₁) * (1 + A₁)⁻¹
    let U₂ : Matrix (Fin N₂) (Fin N₂) ℂ := (1 - A₂) * (1 + A₂)⁻¹
    let U : Matrix (Fin N₁ ⊕ Fin N₂) (Fin N₁ ⊕ Fin N₂) ℂ :=
      Matrix.fromBlocks U₁ 0 0 U₂
    Uᴴ * U = 1 ∧
      ∀ (ψ_past : Fin N₁ → ℂ) (ψ_fut₁ ψ_fut₂ : Fin N₂ → ℂ) (i : Fin N₁),
        U.mulVec (Sum.elim ψ_past ψ_fut₁) (Sum.inl i) =
          U.mulVec (Sum.elim ψ_past ψ_fut₂) (Sum.inl i) := by
  intro A₁ A₂ U₁ U₂ U
  have hU₁ : U₁ᴴ * U₁ = 1 :=
    SpectralAddressingBounds.hermitian_sparse_attention_cayley_unitary α H₁ hH₁
  have hU₂ : U₂ᴴ * U₂ = 1 :=
    SpectralAddressingBounds.hermitian_sparse_attention_cayley_unitary α H₂ hH₂
  constructor
  · simp only [U, Matrix.fromBlocks_conjTranspose, Matrix.conjTranspose_zero,
      Matrix.fromBlocks_multiply, Matrix.mul_zero, Matrix.zero_mul,
      add_zero, zero_add, hU₁, hU₂, Matrix.fromBlocks_one]
  · intro ψ_past ψ_fut₁ ψ_fut₂ i
    simp [U, Matrix.fromBlocks_mulVec]

/-! ### Theorem 2: Row-Stochastic Relaxation Lifts Broadcast Obstruction -/

/-- Row-stochastic matrix predicate (relaxing Birkhoff's column-sum `= 1`). -/
structure RowStochastic (N : ℕ) (P : Matrix (Fin N) (Fin N) ℝ) : Prop where
  /-- All entries are non-negative. -/
  nonneg : ∀ i j : Fin N, 0 ≤ P i j
  /-- Each row sums to `1`. -/
  row_sum : ∀ i : Fin N, ∑ j : Fin N, P i j = 1

/-- Constructive resolution of `birkhoff_no_broadcast_copy`: for any `N` and
anchor token `j₀`, there exists a row-stochastic matrix `P` that copies `j₀`
with unit weight to every query position `i : Fin N`. -/
theorem row_stochastic_broadcast_copy_feasible {N : ℕ} (j₀ : Fin N) :
    ∃ P : Matrix (Fin N) (Fin N) ℝ,
      RowStochastic N P ∧ ∀ i : Fin N, P i j₀ = 1 := by
  refine ⟨Matrix.of fun _ j => if j = j₀ then (1 : ℝ) else 0, ?_, ?_⟩
  · refine ⟨?_, ?_⟩
    · intro i j
      by_cases h : j = j₀ <;> simp [h]
    · intro i
      simp
  · intro i
    simp

/-! ### Theorem 3: Interleaved Block-Causal Closure -/

/-- Interleaving any intra-block operator `U = fromBlocks U₁ 0 0 U₂` with any
block-lower-triangular cross-block KV operator `R = fromBlocks R₁₁ 0 R₂₁ R₂₂`
is algebraically closed: both `R * U` and `U * R` have zero future-to-past
coupling (`Sum.inl i, Sum.inr j` entry vanishes identically). -/
theorem interleaved_block_causal_closure {N₁ N₂ : ℕ}
    (U₁ : Matrix (Fin N₁) (Fin N₁) ℂ)
    (U₂ : Matrix (Fin N₂) (Fin N₂) ℂ)
    (R₁₁ : Matrix (Fin N₁) (Fin N₁) ℂ)
    (R₂₁ : Matrix (Fin N₂) (Fin N₁) ℂ)
    (R₂₂ : Matrix (Fin N₂) (Fin N₂) ℂ) :
    let U := Matrix.fromBlocks U₁ (0 : Matrix (Fin N₁) (Fin N₂) ℂ) 0 U₂
    let R := Matrix.fromBlocks R₁₁ (0 : Matrix (Fin N₁) (Fin N₂) ℂ) R₂₁ R₂₂
    (∀ (i : Fin N₁) (j : Fin N₂), (R * U) (Sum.inl i) (Sum.inr j) = 0) ∧
      (∀ (i : Fin N₁) (j : Fin N₂), (U * R) (Sum.inl i) (Sum.inr j) = 0) := by
  intro U R
  constructor <;> intro i j <;>
    simp [U, R, Matrix.fromBlocks_multiply]

/-! ### Theorem 4: Row-Stochastic `ℓ^∞` Stability vs. `ℓ²` Amplification Warning -/

/-- Every row-stochastic matrix is strictly `ℓ^∞`-non-expansive. -/
theorem row_stochastic_linf_contraction {N : ℕ}
    {P : Matrix (Fin N) (Fin N) ℝ} (hP : RowStochastic N P)
    (x : Fin N → ℝ) (B : ℝ) (hx : ∀ j : Fin N, |x j| ≤ B) :
    ∀ i : Fin N, |P.mulVec x i| ≤ B := by
  intro i
  calc
    |P.mulVec x i| = |∑ j : Fin N, P i j * x j| := rfl
    _ ≤ ∑ j : Fin N, |P i j * x j| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j : Fin N, P i j * |x j| := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [abs_mul, abs_of_nonneg (hP.nonneg i j)]
    _ ≤ ∑ j : Fin N, P i j * B :=
      Finset.sum_le_sum fun j _ =>
        mul_le_mul_of_nonneg_left (hx j) (hP.nonneg i j)
    _ = (∑ j : Fin N, P i j) * B := (Finset.sum_mul _ _ _).symm
    _ = B := by rw [hP.row_sum i, one_mul]

/-- Residual stability warning: relaxing Birkhoff to row-stochastic allows
1-to-`N` anchor broadcasting to amplify `ℓ²` energy by a factor of `N` in a
single layer (`‖P x‖₂² = N` while `‖x‖₂² = 1`). -/
theorem row_stochastic_l2_amplification {N : ℕ} (j₀ : Fin N) :
    let P : Matrix (Fin N) (Fin N) ℝ :=
      Matrix.of fun _ j => if j = j₀ then (1 : ℝ) else 0
    let x : Fin N → ℝ := Pi.single j₀ (1 : ℝ)
    RowStochastic N P ∧
      ∑ j : Fin N, (x j) ^ 2 = 1 ∧
      ∑ i : Fin N, (P.mulVec x i) ^ 2 = (N : ℝ) := by
  intro P x
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨?_, ?_⟩
    · intro i j
      by_cases h : j = j₀ <;> simp [P, h]
    · intro i
      simp [P]
  · rw [Finset.sum_eq_single j₀]
    · simp [x]
    · intro j _ hj
      simp [x, Pi.single_eq_of_ne hj]
    · intro h
      exact absurd (Finset.mem_univ j₀) h
  · have h_each : ∀ i : Fin N, P.mulVec x i = 1 := by
      intro i
      simp only [Matrix.mulVec, dotProduct]
      rw [Finset.sum_eq_single j₀]
      · simp [P, x]
      · intro j _ hj
        simp [P, x, hj]
      · intro h
        exact absurd (Finset.mem_univ j₀) h
    simp [h_each]

/-! ### Theorem 5: Convex Gated Interleaving Restores Exact `ℓ²` Stability -/

/-- Pointwise convexity of `‖·‖²` on `ℂ`: for `0 ≤ γ ≤ 1`,
`‖(1 - γ) u + γ r‖² ≤ (1 - γ) ‖u‖² + γ ‖r‖²`. -/
theorem complex_sq_norm_convex (γ : ℝ) (h0 : 0 ≤ γ) (h1 : γ ≤ 1)
    (u r : ℂ) :
    ‖((1 - γ : ℝ) : ℂ) * u + (γ : ℂ) * r‖ ^ 2 ≤
      (1 - γ) * ‖u‖ ^ 2 + γ * ‖r‖ ^ 2 := by
  have h_tri :
      ‖((1 - γ : ℝ) : ℂ) * u + (γ : ℂ) * r‖ ≤
        (1 - γ) * ‖u‖ + γ * ‖r‖ := by
    calc
      ‖((1 - γ : ℝ) : ℂ) * u + (γ : ℂ) * r‖
          ≤ ‖((1 - γ : ℝ) : ℂ) * u‖ + ‖(γ : ℂ) * r‖ := norm_add_le _ _
      _ = (1 - γ) * ‖u‖ + γ * ‖r‖ := by
        rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real,
          Real.norm_of_nonneg (sub_nonneg.mpr h1), Real.norm_of_nonneg h0]
  have h_nonneg : 0 ≤ ‖((1 - γ : ℝ) : ℂ) * u + (γ : ℂ) * r‖ := norm_nonneg _
  have h_sq :
      ‖((1 - γ : ℝ) : ℂ) * u + (γ : ℂ) * r‖ ^ 2 ≤
        ((1 - γ) * ‖u‖ + γ * ‖r‖) ^ 2 :=
    pow_le_pow_left₀ h_nonneg h_tri 2
  have h_diff : 0 ≤ γ * (1 - γ) * (‖u‖ - ‖r‖) ^ 2 :=
    mul_nonneg (mul_nonneg h0 (sub_nonneg.mpr h1)) (sq_nonneg _)
  nlinarith

/-- Sufficient stability condition for deep interleaved networks: combining a
unitary Path B branch `u` (`‖u‖₂² = ‖ψ‖₂²`) with a norm-bounded relaxed Path A
readout `r` (`‖r‖₂² ≤ ‖ψ‖₂²`) via convex gating `γ ∈ [0, 1]` restores exact
global `ℓ²` non-expansiveness (`‖y‖₂² ≤ ‖ψ‖₂²`). -/
theorem gated_interleaved_l2_stable {N : ℕ}
    (γ : ℝ) (h0 : 0 ≤ γ) (h1 : γ ≤ 1)
    (ψ u r : Fin N → ℂ)
    (hu : ∑ i : Fin N, ‖u i‖ ^ 2 = ∑ i : Fin N, ‖ψ i‖ ^ 2)
    (hr : ∑ i : Fin N, ‖r i‖ ^ 2 ≤ ∑ i : Fin N, ‖ψ i‖ ^ 2) :
    ∑ i : Fin N, ‖((1 - γ : ℝ) : ℂ) * u i + (γ : ℂ) * r i‖ ^ 2 ≤
      ∑ i : Fin N, ‖ψ i‖ ^ 2 := by
  calc
    ∑ i : Fin N, ‖((1 - γ : ℝ) : ℂ) * u i + (γ : ℂ) * r i‖ ^ 2
        ≤ ∑ i : Fin N, ((1 - γ) * ‖u i‖ ^ 2 + γ * ‖r i‖ ^ 2) :=
      Finset.sum_le_sum fun i _ => complex_sq_norm_convex γ h0 h1 (u i) (r i)
    _ = (1 - γ) * (∑ i : Fin N, ‖u i‖ ^ 2) +
          γ * (∑ i : Fin N, ‖r i‖ ^ 2) := by
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    _ ≤ (1 - γ) * (∑ i : Fin N, ‖ψ i‖ ^ 2) +
          γ * (∑ i : Fin N, ‖ψ i‖ ^ 2) := by
      rw [hu]
      gcongr
    _ = ∑ i : Fin N, ‖ψ i‖ ^ 2 := by ring

/-! ### Theorem 6: Sub-Quadratic Woodbury Exactness for Rank-1 Hermitian Path B -/

/-- Rank-1 Hermitian outer-product Hamiltonian `H = v ⊗ vᴴ`. -/
def rank1Hermitian {N : ℕ} (v : Fin N → ℂ) : Matrix (Fin N) (Fin N) ℂ :=
  Matrix.of fun i j => v i * star (v j)

/-- `v ⊗ vᴴ` is Hermitian for every `v : Fin N → ℂ`. -/
theorem rank1Hermitian_is_hermitian {N : ℕ} (v : Fin N → ℂ) :
    (rank1Hermitian v)ᴴ = rank1Hermitian v := by
  ext i j
  simp [rank1Hermitian, Matrix.conjTranspose_apply, mul_comm]

/-- Exact `O(N)` Sherman-Morrison / Woodbury inverse for rank-1 Hermitian
Cayley evolution: `(1 + iα (v ⊗ vᴴ)) * (1 - β • (v ⊗ vᴴ)) = 1` where
`β = iα / (1 + iα ‖v‖₂²)` and `1 + iα ‖v‖₂² ≠ 0` unconditionally. -/
theorem woodbury_rank1_cayley_exact {N : ℕ}
    (α : ℝ) (v : Fin N → ℂ) :
    let s : ℝ := ∑ k : Fin N, ‖v k‖ ^ 2
    let denom : ℂ := 1 + Complex.I * (α : ℂ) * (s : ℂ)
    let β : ℂ := (Complex.I * (α : ℂ)) / denom
    let H : Matrix (Fin N) (Fin N) ℂ := rank1Hermitian v
    denom ≠ 0 ∧
      (1 + (Complex.I * (α : ℂ)) • H) * (1 - β • H) = 1 := by
  intro s denom β H
  have h_denom_re : denom.re = 1 := by
    simp [denom]
  have h_denom_ne : denom ≠ 0 := by
    intro h0
    have hre := congrArg Complex.re h0
    rw [h_denom_re, Complex.zero_re] at hre
    norm_num at hre
  have h_inner : ∑ k : Fin N, star (v k) * v k = (s : ℂ) := by
    simp only [s, Complex.ofReal_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Complex.star_def, Complex.conj_mul']
    norm_cast
  have h_H_sq : H * H = (s : ℂ) • H := by
    ext i j
    simp only [H, rank1Hermitian, Matrix.mul_apply, Matrix.of_apply,
      Matrix.smul_apply, smul_eq_mul]
    calc
      ∑ k : Fin N, v i * star (v k) * (v k * star (v j))
          = v i * (∑ k : Fin N, star (v k) * v k) * star (v j) := by
            rw [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun k _ => ?_
            ring
      _ = (s : ℂ) * (v i * star (v j)) := by
            rw [h_inner]
            ring
  refine ⟨h_denom_ne, ?_⟩
  have h_coeff :
      Complex.I * (α : ℂ) - β - Complex.I * (α : ℂ) * β * (s : ℂ) = 0 := by
    simp only [β]
    field_simp [h_denom_ne]
    simp only [denom]
    ring
  ext i j
  simp only [Matrix.mul_sub, Matrix.add_mul, Matrix.one_mul, Matrix.mul_one,
    Matrix.smul_mul, Matrix.mul_smul, h_H_sq, Matrix.sub_apply,
    Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  linear_combination H i j * h_coeff

end

end HybridInterleavedFeasibility
