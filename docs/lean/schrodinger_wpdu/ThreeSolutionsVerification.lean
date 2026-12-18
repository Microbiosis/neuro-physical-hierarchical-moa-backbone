module

public import Mathlib.Data.Matrix.Block
public import Mathlib.Data.Matrix.Mul
public import SchrodingerWPDUMathlib
public import SpectralAddressingBounds
public import PathABFeasibility
public import HybridInterleavedFeasibility

/-!
# Formal Verification of the Three Solutions for the Hybrid Interleaved Route

This module provides zero-`sorry`, kernel-checked Lean 4 + Mathlib proofs
verifying the exact mathematical correctness, causal safety, and `K`-layer
stability of the three engineering solutions:

1. **Solution 1 (Arbitrary Rank-`r` Woodbury Cayley Evolution)**:
   * `ThreeSolutionsVerification.rank_r_woodbury_core_isUnit`: The `r × r`
     Woodbury core `S = 1 + iα (Vᴴ * V)` is unconditionally invertible for all
     `B, r : ℕ`, `α : ℝ`, and `V : Matrix (Fin B) (Fin r) ℂ`.
   * `ThreeSolutionsVerification.rank_r_woodbury_inverse_exact`:
     `(1 + iα V Vᴴ) * (1 - iα V S⁻¹ Vᴴ) = 1`.
   * `ThreeSolutionsVerification.rank_r_woodbury_cayley_unitary`: The
     `O(B r² + r³)` Woodbury Cayley operator
     `U_W = 1 - 2iα (V * S⁻¹ * Vᴴ)` equals `(1 - iα H)(1 + iα H)⁻¹` and is
     strictly unitary (`U_Wᴴ * U_W = 1`).

2. **Solution 2 (Causal Per-Token Energy-Matched Normalization & Phase
   Discrimination)**:
   * `ThreeSolutionsVerification.per_token_energy_matched_l2_bound`: Per-token
     norm-matched scaling `r̃_i = min(1, ‖ψ_i‖ / (‖r_i‖ + ε)) * r_i` guarantees
     `‖r̃_i‖ ≤ ‖ψ_i‖` pointwise and `∑ i, ‖r̃_i‖² ≤ ∑ i, ‖ψ_i‖²` globally
     without leaking future token norms across causal boundaries.
   * `ThreeSolutionsVerification.complex_inner_product_distinguishes_phase`:
     `Re ⟨q, q⟩ > 0 > Re ⟨q, -q⟩` for any `q ≠ 0`, proving that complex
     inner-product attention recovers relative phase discrimination lost by
     Born magnitudes.

3. **Solution 3 (`K`-Layer Deep Interleaved Stability & Block-Causal Closure)**:
   * `ThreeSolutionsVerification.deep_interleaved_k_layer_l2_bound`: By
     induction on depth `K`, stacking `K` convex-gated interleaved layers
     (unitary Path B + norm-matched relaxed Path A + `γ_ℓ ∈ [0, 1]`) satisfies
     `‖ψ_K‖₂² ≤ ‖ψ_0‖₂²` for arbitrary depth `K`.
   * `ThreeSolutionsVerification.deep_interleaved_k_layer_causal_closure`: By
     induction on depth `K`, multiplying `K` block-lower-triangular layers
     preserves zero future-to-past coupling identically.
-/

open scoped BigOperators Matrix ComplexConjugate

namespace ThreeSolutionsVerification

public section

/-! ### Solution 1: Arbitrary Rank-`r` Woodbury Cayley Exactness & Unitarity -/

/-- The `r × r` Gram matrix `Vᴴ * V` is Hermitian for any `V : Matrix (Fin B) (Fin r) ℂ`. -/
theorem rank_r_gram_hermitian {B r : ℕ} (V : Matrix (Fin B) (Fin r) ℂ) :
    (Vᴴ * V)ᴴ = Vᴴ * V := by
  rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]

/-- The `B × B` outer-product Hamiltonian `V * Vᴴ` is Hermitian. -/
theorem rank_r_outer_hermitian {B r : ℕ} (V : Matrix (Fin B) (Fin r) ℂ) :
    (V * Vᴴ)ᴴ = V * Vᴴ := by
  rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]

/-- Unconditional invertibility of the `r × r` Woodbury core matrix
`S = 1 + iα (Vᴴ * V)` for arbitrary `B, r : ℕ`, `α : ℝ`, and `V`. -/
theorem rank_r_woodbury_core_isUnit {B r : ℕ}
    (α : ℝ) (V : Matrix (Fin B) (Fin r) ℂ) :
    let S : Matrix (Fin r) (Fin r) ℂ :=
      1 + (Complex.I * (α : ℂ)) • (Vᴴ * V)
    IsUnit S := by
  intro S
  have h_skew :
      ((Complex.I * (α : ℂ)) • (Vᴴ * V))ᴴ =
        -((Complex.I * (α : ℂ)) • (Vᴴ * V)) :=
    SpectralAddressingBounds.hermitian_mul_I_skew_hermitian
      α (Vᴴ * V) (rank_r_gram_hermitian V)
  exact SchrodingerWPDUMathlib.cayley_one_add_isUnit _ h_skew

/-- Exact rank-`r` Woodbury inverse identity:
`(1 + iα (V * Vᴴ)) * (1 - iα (V * S⁻¹ * Vᴴ)) = 1`. -/
theorem rank_r_woodbury_inverse_exact {B r : ℕ}
    (α : ℝ) (V : Matrix (Fin B) (Fin r) ℂ) :
    let c : ℂ := Complex.I * (α : ℂ)
    let A : Matrix (Fin B) (Fin B) ℂ := c • (V * Vᴴ)
    let S : Matrix (Fin r) (Fin r) ℂ := 1 + c • (Vᴴ * V)
    let W : Matrix (Fin B) (Fin B) ℂ := 1 - c • (V * S⁻¹ * Vᴴ)
    (1 + A) * W = 1 := by
  intro c A S W
  have hS_unit : IsUnit S := rank_r_woodbury_core_isUnit α V
  have hS_det : IsUnit S.det := (Matrix.isUnit_iff_isUnit_det _).mp hS_unit
  have hS_inv : S * S⁻¹ = 1 := Matrix.mul_nonsing_inv S hS_det
  have h_assoc :
      (V * Vᴴ) * (V * S⁻¹ * Vᴴ) = V * ((Vᴴ * V) * S⁻¹) * Vᴴ := by
    simp only [Matrix.mul_assoc]
  have h_core :
      V * S⁻¹ * Vᴴ + c • (V * ((Vᴴ * V) * S⁻¹) * Vᴴ) = V * Vᴴ := by
    calc
      V * S⁻¹ * Vᴴ + c • (V * ((Vᴴ * V) * S⁻¹) * Vᴴ)
          = V * (S⁻¹ + c • ((Vᴴ * V) * S⁻¹)) * Vᴴ := by
            simp only [Matrix.mul_add, Matrix.add_mul,
              Matrix.mul_smul, Matrix.smul_mul]
      _ = V * ((1 + c • (Vᴴ * V)) * S⁻¹) * Vᴴ := by
            simp only [Matrix.add_mul, Matrix.one_mul, Matrix.smul_mul]
      _ = V * (S * S⁻¹) * Vᴴ := rfl
      _ = V * Vᴴ := by rw [hS_inv, Matrix.mul_one]
  calc
    (1 + A) * W
        = 1 + c • (V * Vᴴ) -
            c • (V * S⁻¹ * Vᴴ + c • (V * ((Vᴴ * V) * S⁻¹) * Vᴴ)) := by
          simp only [A, W, Matrix.mul_sub, Matrix.add_mul, Matrix.one_mul,
            Matrix.mul_one, Matrix.smul_mul, Matrix.mul_smul, h_assoc, smul_add]
    _ = 1 + c • (V * Vᴴ) - c • (V * Vᴴ) := by rw [h_core]
    _ = 1 := add_sub_cancel_right 1 _

/-- Exact equivalence and strict unitarity of the `O(B r² + r³)` Woodbury
Cayley operator `U_W = 1 - 2iα (V * S⁻¹ * Vᴴ)`: it equals `(1 - A)(1 + A)⁻¹`
and satisfies `U_Wᴴ * U_W = 1` identically. -/
theorem rank_r_woodbury_cayley_unitary {B r : ℕ}
    (α : ℝ) (V : Matrix (Fin B) (Fin r) ℂ) :
    let c : ℂ := Complex.I * (α : ℂ)
    let A : Matrix (Fin B) (Fin B) ℂ := c • (V * Vᴴ)
    let S : Matrix (Fin r) (Fin r) ℂ := 1 + c • (Vᴴ * V)
    let U_W : Matrix (Fin B) (Fin B) ℂ := 1 - (2 * c) • (V * S⁻¹ * Vᴴ)
    U_W = (1 - A) * (1 + A)⁻¹ ∧ U_Wᴴ * U_W = 1 := by
  intro c A S U_W
  let W : Matrix (Fin B) (Fin B) ℂ := 1 - c • (V * S⁻¹ * Vᴴ)
  have h_inv_W : (1 + A) * W = 1 := rank_r_woodbury_inverse_exact α V
  have hA_skew : Aᴴ = -A :=
    SpectralAddressingBounds.hermitian_mul_I_skew_hermitian
      α (V * Vᴴ) (rank_r_outer_hermitian V)
  have hA_unit : IsUnit (1 + A) :=
    SchrodingerWPDUMathlib.cayley_one_add_isUnit A hA_skew
  have hA_det : IsUnit (1 + A).det :=
    (Matrix.isUnit_iff_isUnit_det _).mp hA_unit
  have h_W_eq_inv : W = (1 + A)⁻¹ := by
    calc
      W = 1 * W := (Matrix.one_mul W).symm
      _ = ((1 + A)⁻¹ * (1 + A)) * W := by
        rw [Matrix.nonsing_inv_mul _ hA_det]
      _ = (1 + A)⁻¹ * ((1 + A) * W) := Matrix.mul_assoc _ _ _
      _ = (1 + A)⁻¹ := by rw [h_inv_W, Matrix.mul_one]
  have h_UW_eq : U_W = (1 - A) * (1 + A)⁻¹ := by
    have h_split : (1 - A) = (2 : ℂ) • (1 : Matrix (Fin B) (Fin B) ℂ) - (1 + A) := by
      ext i j
      simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply,
        smul_eq_mul]
      ring
    calc
      U_W = (2 : ℂ) • W - 1 := by
        ext i j
        simp only [U_W, W, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
        ring
      _ = (2 : ℂ) • W - (1 + A) * W := by rw [h_inv_W]
      _ = ((2 : ℂ) • (1 : Matrix (Fin B) (Fin B) ℂ) - (1 + A)) * W := by
        rw [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul]
      _ = (1 - A) * W := by rw [← h_split]
      _ = (1 - A) * (1 + A)⁻¹ := by rw [h_W_eq_inv]
  refine ⟨h_UW_eq, ?_⟩
  rw [h_UW_eq]
  exact SpectralAddressingBounds.hermitian_sparse_attention_cayley_unitary
    α (V * Vᴴ) (rank_r_outer_hermitian V)

/-! ### Solution 2: Causal Per-Token Energy-Matched Normalization & Phase -/

/-- Causal per-token energy-matched projection: scales each token `r i` solely
using its own norm `‖r i‖` and input anchor `‖ψ i‖` (zero future leakage). -/
noncomputable def perTokenEnergyMatched {N : ℕ}
    (ε : ℝ) (ψ r : Fin N → ℂ) (i : Fin N) : ℂ :=
  ((min 1 (‖ψ i‖ / (‖r i‖ + ε)) : ℝ) : ℂ) * r i

/-- Per-token energy-matched normalization strictly enforces `‖r̃ i‖ ≤ ‖ψ i‖`
at every token `i` and global `∑ i, ‖r̃ i‖² ≤ ∑ i, ‖ψ i‖²` for any `ε > 0`. -/
theorem per_token_energy_matched_l2_bound {N : ℕ}
    (ε : ℝ) (hε : 0 < ε) (ψ r : Fin N → ℂ) :
    (∀ i : Fin N, ‖perTokenEnergyMatched ε ψ r i‖ ≤ ‖ψ i‖) ∧
      ∑ i : Fin N, ‖perTokenEnergyMatched ε ψ r i‖ ^ 2 ≤
        ∑ i : Fin N, ‖ψ i‖ ^ 2 := by
  have h_pt : ∀ i : Fin N, ‖perTokenEnergyMatched ε ψ r i‖ ≤ ‖ψ i‖ := by
    intro i
    have h_den_pos : 0 < ‖r i‖ + ε := by linarith [norm_nonneg (r i)]
    have h_scale_nonneg : 0 ≤ min 1 (‖ψ i‖ / (‖r i‖ + ε)) := by
      exact le_min zero_le_one (div_nonneg (norm_nonneg _) (le_of_lt h_den_pos))
    have h_scale_le : min 1 (‖ψ i‖ / (‖r i‖ + ε)) ≤ ‖ψ i‖ / (‖r i‖ + ε) :=
      min_le_right _ _
    have h_norm :
        ‖perTokenEnergyMatched ε ψ r i‖ =
          min 1 (‖ψ i‖ / (‖r i‖ + ε)) * ‖r i‖ := by
      simp only [perTokenEnergyMatched, norm_mul, Complex.norm_real,
        Real.norm_of_nonneg h_scale_nonneg]
    rw [h_norm]
    calc
      min 1 (‖ψ i‖ / (‖r i‖ + ε)) * ‖r i‖
          ≤ (‖ψ i‖ / (‖r i‖ + ε)) * ‖r i‖ :=
        mul_le_mul_of_nonneg_right h_scale_le (norm_nonneg _)
      _ = ‖ψ i‖ * (‖r i‖ / (‖r i‖ + ε)) := by ring
      _ ≤ ‖ψ i‖ * 1 := by
        apply mul_le_mul_of_nonneg_left _ (norm_nonneg _)
        rw [div_le_one h_den_pos]
        linarith
      _ = ‖ψ i‖ := mul_one _
  refine ⟨h_pt, ?_⟩
  exact Finset.sum_le_sum fun i _ =>
    pow_le_pow_left₀ (norm_nonneg _) (h_pt i) 2

/-- Phase discrimination guarantee: unlike Born magnitudes, the real-part
complex inner product `Re ⟨q, k⟩` strictly separates in-phase (`+q`) from
anti-phase (`-q`) keys whenever `q ≠ 0`. -/
theorem complex_inner_product_distinguishes_phase {D : ℕ}
    (q : Fin D → ℂ) (hq : 0 < ∑ d : Fin D, ‖q d‖ ^ 2) :
    (∑ d : Fin D, star (q d) * (-q d)).re < 0 ∧
      0 < (∑ d : Fin D, star (q d) * q d).re := by
  have h_pos : (∑ d : Fin D, star (q d) * q d).re = ∑ d : Fin D, ‖q d‖ ^ 2 := by
    rw [Complex.re_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    rw [Complex.star_def, Complex.conj_mul']
    norm_cast
  have h_neg :
      (∑ d : Fin D, star (q d) * (-q d)).re = -(∑ d : Fin D, ‖q d‖ ^ 2) := by
    have h_eq :
        ∑ d : Fin D, star (q d) * (-q d) = -(∑ d : Fin D, star (q d) * q d) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun d _ => ?_
      ring
    rw [h_eq, Complex.neg_re, h_pos]
  rw [h_pos, h_neg]
  exact ⟨by linarith, hq⟩

/-! ### Solution 3: `K`-Layer Deep Interleaved Stability & Causal Closure -/

/-- `K`-layer recursive state trajectory under convex-gated interleaving of
unitary Path B (`uStep`) and energy-matched relaxed Path A (`rStep`). -/
noncomputable def deepInterleavedState {N : ℕ}
    (γ : ℕ → ℝ)
    (uStep rStep : ℕ → (Fin N → ℂ) → (Fin N → ℂ))
    (ψ₀ : Fin N → ℂ) : ℕ → (Fin N → ℂ)
  | 0 => ψ₀
  | k + 1 =>
      let prev := deepInterleavedState γ uStep rStep ψ₀ k
      fun i =>
        ((1 - γ k : ℝ) : ℂ) * uStep k prev i +
          (γ k : ℂ) * rStep k prev i

/-- Arbitrary-depth `K`-layer `ℓ²` stability theorem: if every layer `k` uses
an `ℓ²`-isometric Path B branch, an energy-matched Path A branch, and a convex
gate `γ k ∈ [0, 1]`, then `‖ψ_K‖₂² ≤ ‖ψ_0‖₂²` for all `K : ℕ`. -/
theorem deep_interleaved_k_layer_l2_bound {N : ℕ}
    (γ : ℕ → ℝ) (hγ : ∀ k : ℕ, 0 ≤ γ k ∧ γ k ≤ 1)
    (uStep rStep : ℕ → (Fin N → ℂ) → (Fin N → ℂ))
    (hu : ∀ (k : ℕ) (ψ : Fin N → ℂ),
      ∑ i : Fin N, ‖uStep k ψ i‖ ^ 2 = ∑ i : Fin N, ‖ψ i‖ ^ 2)
    (hr : ∀ (k : ℕ) (ψ : Fin N → ℂ),
      ∑ i : Fin N, ‖rStep k ψ i‖ ^ 2 ≤ ∑ i : Fin N, ‖ψ i‖ ^ 2)
    (ψ₀ : Fin N → ℂ) (K : ℕ) :
    ∑ i : Fin N, ‖deepInterleavedState γ uStep rStep ψ₀ K i‖ ^ 2 ≤
      ∑ i : Fin N, ‖ψ₀ i‖ ^ 2 := by
  induction K with
  | zero => exact le_rfl
  | succ k ih =>
      let prev := deepInterleavedState γ uStep rStep ψ₀ k
      have h_step :
          ∑ i : Fin N, ‖deepInterleavedState γ uStep rStep ψ₀ (k + 1) i‖ ^ 2 ≤
            ∑ i : Fin N, ‖prev i‖ ^ 2 :=
        HybridInterleavedFeasibility.gated_interleaved_l2_stable
          (γ k) (hγ k).1 (hγ k).2 prev (uStep k prev) (rStep k prev)
          (hu k prev) (hr k prev)
      exact le_trans h_step ih

/-- `K`-layer product of block operators on `Fin N₁ ⊕ Fin N₂`. -/
def deepBlockProduct {N₁ N₂ : ℕ}
    (layers : ℕ → Matrix (Fin N₁ ⊕ Fin N₂) (Fin N₁ ⊕ Fin N₂) ℂ) :
    ℕ → Matrix (Fin N₁ ⊕ Fin N₂) (Fin N₁ ⊕ Fin N₂) ℂ
  | 0 => 1
  | k + 1 => layers k * deepBlockProduct layers k

/-- Arbitrary-depth `K`-layer block-causal closure: if every interleaved layer
has zero future-to-past coupling (`layers k (inl i) (inr j) = 0`), then their
`K`-layer composition has strictly zero future-to-past coupling for all `K`. -/
theorem deep_interleaved_k_layer_causal_closure {N₁ N₂ : ℕ}
    (layers : ℕ → Matrix (Fin N₁ ⊕ Fin N₂) (Fin N₁ ⊕ Fin N₂) ℂ)
    (h_causal : ∀ (k : ℕ) (i : Fin N₁) (j : Fin N₂),
      layers k (Sum.inl i) (Sum.inr j) = 0)
    (K : ℕ) (i : Fin N₁) (j : Fin N₂) :
    deepBlockProduct layers K (Sum.inl i) (Sum.inr j) = 0 := by
  induction K generalizing i with
  | zero =>
      simp [deepBlockProduct]
  | succ k ih =>
      simp only [deepBlockProduct, Matrix.mul_apply, Fintype.sum_sum_type]
      have h_left :
          ∑ i' : Fin N₁,
            layers k (Sum.inl i) (Sum.inl i') *
              deepBlockProduct layers k (Sum.inl i') (Sum.inr j) = 0 := by
        refine Finset.sum_eq_zero fun i' _ => ?_
        rw [ih i', mul_zero]
      have h_right :
          ∑ j' : Fin N₂,
            layers k (Sum.inl i) (Sum.inr j') *
              deepBlockProduct layers k (Sum.inr j') (Sum.inr j) = 0 := by
        refine Finset.sum_eq_zero fun j' _ => ?_
        rw [h_causal k i j', zero_mul]
      rw [h_left, h_right, add_zero]

end

end ThreeSolutionsVerification
