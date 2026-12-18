module

public import Mathlib.Analysis.SpecialFunctions.Complex.Circle
public import Mathlib.Data.Matrix.Mul
public import SchrodingerWPDUMathlib
public import SpectralAddressingBounds

/-!
# Formal Feasibility Analysis of Path A (Born + Birkhoff) vs. Path B (Hermitian Cayley)

This module provides zero-`sorry`, kernel-checked Lean 4 + Mathlib proofs
characterizing both the **guarantees** and the **structural obstructions** of:

* **Path A**: Born-collapse-driven sparse particle KV memory with Birkhoff
  doubly stochastic mixing (`M ∈ B_N`).
* **Path B**: Hermitian sparse content-coupling Hamiltonian (`Hᴴ = H`) evolved
  by the Cayley unitary quantum-walk operator `U = (1 - iαH)(1 + iαH)⁻¹`.

## Main results

### Path A (Born Collapse + Birkhoff Mixing)
* `PathABFeasibility.born_collapse_simplex`: Born probabilities are
  non-negative and sum to `1` for any nonzero state `ψ`.
* `PathABFeasibility.born_collapse_phase_erasure`: Local phase rotations
  `ψ j ↦ exp (i * θ j) * ψ j` leave all Born weights identical, formally
  proving relative phase erasure at the measurement interface.
* `PathABFeasibility.birkhoff_no_broadcast_copy`: No doubly stochastic matrix
  `M ∈ B_N` can perform exact 1-to-many broadcast copying (`M i₁ j₀ = 1` and
  `M i₂ j₀ = 1` for `i₁ ≠ i₂`).
* `PathABFeasibility.birkhoff_strict_energy_dissipation`: Uniform `B₂` mixing
  strictly dissipates the `ℓ²` energy of an anti-symmetric mode `(1, -1)` from
  `2` to `0`.

### Path B (Hermitian Sparse Hamiltonian + Cayley Quantum Walk)
* `PathABFeasibility.cayley_quantum_walk_isUnit`: `1 + iαH` is unconditionally
  invertible for all real `α` and Hermitian `H`.
* `PathABFeasibility.cayley_quantum_walk_preserves_inner_product` and
  `PathABFeasibility.cayley_quantum_walk_l2_isometry`: The Cayley quantum-walk
  operator strictly preserves complex inner products and `ℓ²` energy (zero
  phase erasure, zero over-smoothing).
* `PathABFeasibility.hermitian_no_strict_causal_coupling`: Hermiticity forces
  `|H i j| = |H j i|` and `H j i = 0 → H i j = 0`, obstructing strictly
  unidirectional causal (autoregressive) attention.
* `PathABFeasibility.cayley_quantum_walk_injective`: Unitarity forces strict
  injectivity (`U ψ₁ = U ψ₂ → ψ₁ = ψ₂`), obstructing many-to-one forgetting or
  lossy compression within a purely unitary layer.
-/

open scoped BigOperators Matrix ComplexConjugate

namespace PathABFeasibility

public section

/-! ### Path A: Born-Collapse Probabilities & Phase-Erasure Obstruction -/

/-- Born probability weight at site `i` for a complex state `ψ : Fin N → ℂ`. -/
noncomputable def bornProb {N : ℕ} (ψ : Fin N → ℂ) (i : Fin N) : ℝ :=
  ‖ψ i‖ ^ 2 / ∑ j : Fin N, ‖ψ j‖ ^ 2

/-- Positive guarantee (A1): for any state with positive total energy, Born
weights form a valid probability distribution on the simplex. -/
theorem born_collapse_simplex {N : ℕ} (ψ : Fin N → ℂ)
    (h_pos : 0 < ∑ j : Fin N, ‖ψ j‖ ^ 2) :
    (∀ i : Fin N, 0 ≤ bornProb ψ i) ∧ ∑ i : Fin N, bornProb ψ i = 1 := by
  constructor
  · intro i
    exact div_nonneg (sq_nonneg ‖ψ i‖) (le_of_lt h_pos)
  · simp only [bornProb, div_eq_mul_inv, ← Finset.sum_mul]
    exact mul_inv_cancel₀ (ne_of_gt h_pos)

/-- Structural obstruction (A2 — Phase Erasure): arbitrary local phase rotations
`ψ j ↦ exp (i * θ j) * ψ j` leave every Born probability identical, so Born
scores cannot distinguish relative phase coherence. -/
theorem born_collapse_phase_erasure {N : ℕ}
    (θ : Fin N → ℝ) (ψ : Fin N → ℂ) (i : Fin N) :
    let ψ_rot : Fin N → ℂ := fun j => Complex.exp ((θ j : ℂ) * Complex.I) * ψ j
    bornProb ψ_rot i = bornProb ψ i := by
  intro ψ_rot
  have h_norm : ∀ j : Fin N, ‖ψ_rot j‖ = ‖ψ j‖ := by
    intro j
    simp only [ψ_rot, norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]
  simp only [bornProb, h_norm]

/-! ### Path A: Birkhoff Doubly Stochastic Broadcast & Dissipation Obstructions -/

/-- Structural obstruction (A3 — No 1-to-Many Broadcast Copy): because every
column of a Birkhoff doubly stochastic matrix `M ∈ B_N` sums to `1`, no `M ∈ B_N`
can copy a single key `j₀` with unit weight to two distinct query sites
`i₁ ≠ i₂`. -/
theorem birkhoff_no_broadcast_copy {N : ℕ}
    {M : Matrix (Fin N) (Fin N) ℝ}
    (hM : SchrodingerWPDUMathlib.DoublyStochastic N M)
    {i₁ i₂ j₀ : Fin N} (hne : i₁ ≠ i₂) :
    ¬ (M i₁ j₀ = 1 ∧ M i₂ j₀ = 1) := by
  rintro ⟨h1, h2⟩
  have h_pair_sub : ({i₁, i₂} : Finset (Fin N)) ⊆ Finset.univ :=
    Finset.subset_univ _
  have h_le :
      ∑ i ∈ ({i₁, i₂} : Finset (Fin N)), M i j₀ ≤
        ∑ i : Fin N, M i j₀ :=
    Finset.sum_le_sum_of_subset_of_nonneg h_pair_sub fun i _ _ => hM.nonneg i j₀
  rw [Finset.sum_pair hne, h1, h2, hM.col_sum j₀] at h_le
  linarith

/-- Structural obstruction (A4 — Strict Energy Dissipation / Over-Smoothing):
the uniform `2 × 2` Birkhoff matrix `M_{ij} = 1/2` belongs to `B₂`, yet
completely annihilates the energy of the anti-symmetric mode `(1, -1)`. -/
theorem birkhoff_strict_energy_dissipation :
    let M : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun _ _ => (1 / 2 : ℝ)
    let x : Fin 2 → ℝ := ![1, -1]
    SchrodingerWPDUMathlib.DoublyStochastic 2 M ∧
      ∑ i : Fin 2, (M.mulVec x i) ^ 2 = 0 ∧
      ∑ j : Fin 2, (x j) ^ 2 = 2 := by
  intro M x
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨?_, ?_, ?_⟩
    · intro i j
      norm_num [M]
    · intro i
      fin_cases i <;> norm_num [M, Fin.sum_univ_two]
    · intro j
      fin_cases j <;> norm_num [M, Fin.sum_univ_two]
  · simp [M, x, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · norm_num [x, Fin.sum_univ_two]

/-! ### Path B: Hermitian Cayley Quantum-Walk Positive Guarantees -/

/-- Positive guarantee (B1): for any real step `α` and Hermitian sparse
Hamiltonian `H`, the Cayley denominator `1 + iαH` is unconditionally invertible
(zero singular-matrix breakdown). -/
theorem cayley_quantum_walk_isUnit {N : ℕ}
    (α : ℝ) (H : Matrix (Fin N) (Fin N) ℂ) (hH : Hᴴ = H) :
    let A : Matrix (Fin N) (Fin N) ℂ := (Complex.I * (α : ℂ)) • H
    IsUnit (1 + A) := by
  intro A
  have h_skew : Aᴴ = -A :=
    SpectralAddressingBounds.hermitian_mul_I_skew_hermitian α H hH
  exact SchrodingerWPDUMathlib.cayley_one_add_isUnit A h_skew

/-- Helper: any unitary matrix `U` (`Uᴴ * U = 1`) preserves the standard
Hermitian inner product `∑ i, star (ψ i) * φ i`. -/
theorem unitary_preserves_inner_product {N : ℕ}
    (U : Matrix (Fin N) (Fin N) ℂ) (hU : Uᴴ * U = 1)
    (ψ φ : Fin N → ℂ) :
    ∑ i : Fin N, star (U.mulVec ψ i) * (U.mulVec φ i) =
      ∑ j : Fin N, star (ψ j) * φ j := by
  have h_expand :
      ∑ i : Fin N, star (U.mulVec ψ i) * (U.mulVec φ i) =
        ∑ j : Fin N, ∑ k : Fin N,
          star (ψ j) * ((Uᴴ * U) j k * φ k) := by
    calc
      ∑ i : Fin N, star (U.mulVec ψ i) * (U.mulVec φ i)
          = ∑ i : Fin N, ∑ j : Fin N, ∑ k : Fin N,
              star (U i j) * star (ψ j) * (U i k * φ k) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            simp only [Matrix.mulVec, dotProduct, star_sum, star_mul,
              Finset.sum_mul, Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            refine Finset.sum_congr rfl fun k _ => ?_
            ring
      _ = ∑ j : Fin N, ∑ i : Fin N, ∑ k : Fin N,
            star (U i j) * star (ψ j) * (U i k * φ k) := Finset.sum_comm
      _ = ∑ j : Fin N, ∑ k : Fin N, ∑ i : Fin N,
            star (U i j) * star (ψ j) * (U i k * φ k) := by
            refine Finset.sum_congr rfl fun j _ => Finset.sum_comm
      _ = ∑ j : Fin N, ∑ k : Fin N,
            star (ψ j) * ((Uᴴ * U) j k * φ k) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            refine Finset.sum_congr rfl fun k _ => ?_
            simp only [Matrix.mul_apply, Matrix.conjTranspose_apply,
              Finset.sum_mul, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            ring
  rw [h_expand, hU]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_eq_single j]
  · simp
  · intro k _ hkj
    have hjk : j ≠ k := hkj.symm
    simp [Matrix.one_apply_ne hjk]
  · intro hj
    exact absurd (Finset.mem_univ j) hj

/-- Helper: any unitary matrix `U` (`Uᴴ * U = 1`) induces an injective
linear action `U.mulVec`. -/
theorem unitary_injective {N : ℕ}
    (U : Matrix (Fin N) (Fin N) ℂ) (hU : Uᴴ * U = 1) :
    Function.Injective U.mulVec := by
  intro ψ₁ ψ₂ h_eq
  calc
    ψ₁ = (1 : Matrix (Fin N) (Fin N) ℂ).mulVec ψ₁ := (Matrix.one_mulVec ψ₁).symm
    _ = (Uᴴ * U).mulVec ψ₁ := by rw [hU]
    _ = Uᴴ.mulVec (U.mulVec ψ₁) := by rw [Matrix.mulVec_mulVec]
    _ = Uᴴ.mulVec (U.mulVec ψ₂) := by rw [h_eq]
    _ = (Uᴴ * U).mulVec ψ₂ := by rw [← Matrix.mulVec_mulVec]
    _ = (1 : Matrix (Fin N) (Fin N) ℂ).mulVec ψ₂ := by rw [hU]
    _ = ψ₂ := Matrix.one_mulVec ψ₂

/-- Positive guarantee (B2 — Phase-Coherence Preservation): the Hermitian
Cayley quantum-walk operator `U = (1 - iαH)(1 + iαH)⁻¹` strictly preserves
complex inner products between arbitrary states `ψ, φ`. -/
theorem cayley_quantum_walk_preserves_inner_product {N : ℕ}
    (α : ℝ) (H : Matrix (Fin N) (Fin N) ℂ) (hH : Hᴴ = H)
    (ψ φ : Fin N → ℂ) :
    let A : Matrix (Fin N) (Fin N) ℂ := (Complex.I * (α : ℂ)) • H
    let U : Matrix (Fin N) (Fin N) ℂ := (1 - A) * (1 + A)⁻¹
    ∑ i : Fin N, star (U.mulVec ψ i) * (U.mulVec φ i) =
      ∑ j : Fin N, star (ψ j) * φ j := by
  intro A U
  have hU : Uᴴ * U = 1 :=
    SpectralAddressingBounds.hermitian_sparse_attention_cayley_unitary α H hH
  exact unitary_preserves_inner_product U hU ψ φ

/-- Positive guarantee (B3 — Zero Energy Dissipation / Exact `ℓ²` Isometry):
the Hermitian Cayley quantum-walk operator preserves total `ℓ²` energy
identically for every state `ψ : Fin N → ℂ`. -/
theorem cayley_quantum_walk_l2_isometry {N : ℕ}
    (α : ℝ) (H : Matrix (Fin N) (Fin N) ℂ) (hH : Hᴴ = H)
    (ψ : Fin N → ℂ) :
    let A : Matrix (Fin N) (Fin N) ℂ := (Complex.I * (α : ℂ)) • H
    let U : Matrix (Fin N) (Fin N) ℂ := (1 - A) * (1 + A)⁻¹
    ∑ i : Fin N, ‖U.mulVec ψ i‖ ^ 2 = ∑ j : Fin N, ‖ψ j‖ ^ 2 := by
  intro A U
  have h_ip :
      ∑ i : Fin N, star (U.mulVec ψ i) * (U.mulVec ψ i) =
        ∑ j : Fin N, star (ψ j) * ψ j :=
    cayley_quantum_walk_preserves_inner_product α H hH ψ ψ
  have h_re := congrArg Complex.re h_ip
  have h_lhs :
      (∑ i : Fin N, star (U.mulVec ψ i) * U.mulVec ψ i).re =
        ∑ i : Fin N, ‖U.mulVec ψ i‖ ^ 2 := by
    rw [Complex.re_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Complex.star_def, Complex.conj_mul']
    norm_cast
  have h_rhs :
      (∑ j : Fin N, star (ψ j) * ψ j).re = ∑ j : Fin N, ‖ψ j‖ ^ 2 := by
    rw [Complex.re_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Complex.star_def, Complex.conj_mul']
    norm_cast
  rw [← h_lhs, ← h_rhs]
  exact h_re

/-! ### Path B: Causality & Compression Structural Obstructions -/

/-- Structural obstruction (B4 — Reciprocity / No Unidirectional Causal
Coupling): Hermiticity `Hᴴ = H` enforces `‖H i j‖ = ‖H j i‖` and
`H j i = 0 → H i j = 0`, so a purely Hermitian sparse Hamiltonian cannot
express strictly unidirectional causal (autoregressive) attention. -/
theorem hermitian_no_strict_causal_coupling {N : ℕ}
    (H : Matrix (Fin N) (Fin N) ℂ) (hH : Hᴴ = H) (i j : Fin N) :
    ‖H i j‖ = ‖H j i‖ ∧ (H j i = 0 → H i j = 0) := by
  have hij : star (H j i) = H i j := by
    have h := congrFun (congrFun hH i) j
    simpa [Matrix.conjTranspose_apply] using h
  constructor
  · rw [← hij, norm_star]
  · intro h_zero
    rw [← hij, h_zero, star_zero]

/-- Structural obstruction (B5 — Strict Injectivity / No Many-to-One
Forgetting): because the Cayley quantum-walk operator satisfies `Uᴴ * U = 1`,
it is strictly injective (`U ψ₁ = U ψ₂ → ψ₁ = ψ₂`) and cannot perform
many-to-one compression or distractor erasure on its own. -/
theorem cayley_quantum_walk_injective {N : ℕ}
    (α : ℝ) (H : Matrix (Fin N) (Fin N) ℂ) (hH : Hᴴ = H) :
    let A : Matrix (Fin N) (Fin N) ℂ := (Complex.I * (α : ℂ)) • H
    let U : Matrix (Fin N) (Fin N) ℂ := (1 - A) * (1 + A)⁻¹
    Function.Injective U.mulVec := by
  intro A U
  have hU : Uᴴ * U = 1 :=
    SpectralAddressingBounds.hermitian_sparse_attention_cayley_unitary α H hH
  exact unitary_injective U hU

end

end PathABFeasibility
