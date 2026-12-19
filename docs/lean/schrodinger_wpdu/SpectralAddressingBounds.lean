module

public import Mathlib.Analysis.SpecialFunctions.Complex.Circle
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.Matrix.ToLin
public import SchrodingerWPDUMathlib

/-!
# Formal Bounds on Global Spectral Mixing vs. Sparse Content Addressing

This module provides zero-`sorry`, kernel-checked Lean 4 + Mathlib proofs
establishing the theoretical boundaries of data-independent global spectral
mixing operators and the exact recall and unitarity guarantees of sparse
content-based addressing coupled via a Hermitian Cayley quantum walk.

## Main results

* `SpectralAddressingBounds.circulant_shift_equivariant`,
  `SpectralAddressingBounds.circulant_superposition_crosstalk`, and
  `SpectralAddressingBounds.circulant_no_content_routing`: Any data-independent
  circulant (frequency-diagonal) operator is strictly shift-equivariant and
  cannot isolate one of two active source tokens by content without additive
  cross-talk.
* `SpectralAddressingBounds.fourier_single_mode_total_delocalization` and
  `SpectralAddressingBounds.fourier_single_mode_uniform_energy`: Every
  normalized inverse-DFT basis mode has uniform spatial amplitude `1 / √L` and
  uniform energy `1 / L` across all `L` positions (total spatial
  delocalization).
* `SpectralAddressingBounds.zero_crosstalk_requires_dim_ge_keys` and
  `SpectralAddressingBounds.linear_bottleneck_crosstalk_impossible`: Exact
  zero-crosstalk linear recall `Q * K = 1` of `N` independent keys through a
  `D`-dimensional linear state implies `N ≤ D`; for `N > D`, zero-crosstalk
  linear-superposition recall is impossible.
* `SpectralAddressingBounds.sparse_content_addressing_exact_recall` and
  `SpectralAddressingBounds.hermitian_sparse_attention_cayley_unitary`:
  Constructive proof that sparse content-based addressing achieves exact
  zero-crosstalk recall for arbitrary `N` (even `N ≫ D`) whenever keys are
  distinct, and that any Hermitian sparse attention Hamiltonian `Hᴴ = H`
  generates a strictly unitary Cayley evolution `Uᴴ * U = 1`.
-/

open scoped BigOperators Matrix ComplexConjugate

namespace SpectralAddressingBounds

public section

/-! ### Theorem 1: Circulant Shift-Equivariance & Content-Routing No-Go -/

/-- Cyclic spatial shift by `s` on `ZMod L`. -/
def cyclicShift {L : ℕ} (s : ZMod L) (x : ZMod L → ℂ) : ZMod L → ℂ :=
  fun i => x (i - s)

/-- Data-independent circulant (circular convolution / spectral diagonal)
operator with kernel `c` on `ZMod L`. -/
def circulantApply {L : ℕ} [NeZero L] (c : ZMod L → ℂ) (x : ZMod L → ℂ) :
    ZMod L → ℂ :=
  fun i => ∑ j : ZMod L, c (i - j) * x j

/-- Every data-independent circulant operator is strictly shift-equivariant. -/
theorem circulant_shift_equivariant {L : ℕ} [NeZero L]
    (c : ZMod L → ℂ) (s : ZMod L) (x : ZMod L → ℂ) :
    circulantApply c (cyclicShift s x) = cyclicShift s (circulantApply c x) := by
  funext i
  simp only [circulantApply, cyclicShift]
  refine Fintype.sum_equiv (Equiv.subRight s) _ _ fun j => ?_
  simp only [Equiv.subRight_apply]
  congr 2
  ring

/-- Action of a circulant operator on a single-site impulse `Pi.single j v`. -/
theorem circulantApply_single {L : ℕ} [NeZero L]
    (c : ZMod L → ℂ) (j : ZMod L) (v : ℂ) (i : ZMod L) :
    circulantApply c (Pi.single j v) i = c (i - j) * v := by
  simp only [circulantApply]
  rw [Finset.sum_eq_single j]
  · simp
  · intro k _ hk
    simp [Pi.single_eq_of_ne hk]
  · intro hj
    exact absurd (Finset.mem_univ j) hj

/-- Additive cross-talk theorem for data-independent circulant/spectral mixing:
if a single circulant kernel routes both `j₁` and `j₂` to query site `0` with
unit gain, then on any two-token superposition carrying values `v₁, v₂`, the
output at `0` is identically `v₁ + v₂`. -/
theorem circulant_superposition_crosstalk {L : ℕ} [NeZero L]
    (c : ZMod L → ℂ) (j₁ j₂ : ZMod L)
    (h1 : circulantApply c (Pi.single j₁ (1 : ℂ)) 0 = 1)
    (h2 : circulantApply c (Pi.single j₂ (1 : ℂ)) 0 = 1)
    (v₁ v₂ : ℂ) :
    circulantApply c (Pi.single j₁ v₁ + Pi.single j₂ v₂) 0 = v₁ + v₂ := by
  have hc1 : c (0 - j₁) = 1 := by
    simpa [circulantApply_single] using h1
  have hc2 : c (0 - j₂) = 1 := by
    simpa [circulantApply_single] using h2
  have hlin :
      circulantApply c (Pi.single j₁ v₁ + Pi.single j₂ v₂) 0 =
        circulantApply c (Pi.single j₁ v₁) 0 +
          circulantApply c (Pi.single j₂ v₂) 0 := by
    simp only [circulantApply, Pi.add_apply, mul_add, Finset.sum_add_distrib]
  rw [hlin, circulantApply_single, circulantApply_single, hc1, hc2,
    one_mul, one_mul]

/-- Corollary: no data-independent circulant kernel routing both `j₁` and `j₂`
to query site `0` can isolate `v₁` from a nonzero distractor `v₂ ≠ 0`. -/
theorem circulant_no_content_routing {L : ℕ} [NeZero L]
    (c : ZMod L → ℂ) (j₁ j₂ : ZMod L)
    (h1 : circulantApply c (Pi.single j₁ (1 : ℂ)) 0 = 1)
    (h2 : circulantApply c (Pi.single j₂ (1 : ℂ)) 0 = 1)
    (v₁ v₂ : ℂ) (hv₂ : v₂ ≠ 0) :
    circulantApply c (Pi.single j₁ v₁ + Pi.single j₂ v₂) 0 ≠ v₁ := by
  rw [circulant_superposition_crosstalk c j₁ j₂ h1 h2 v₁ v₂]
  intro h_eq
  apply hv₂
  exact add_left_cancel (h_eq.trans (add_zero v₁).symm)

/-! ### Theorem 2: Discrete Fourier Single-Mode Total Spatial Delocalization -/

/-- Normalized inverse-DFT basis vector at frequency mode `k₀` over `Fin L`. -/
noncomputable def invDFTMode (L : ℕ) (k₀ : Fin L) (j : Fin L) : ℂ :=
  ((1 / Real.sqrt (L : ℝ) : ℝ) : ℂ) *
    Complex.exp (Complex.I *
      ((2 * Real.pi * (k₀.val : ℝ) * (j.val : ℝ) / (L : ℝ) : ℝ) : ℂ))

/-- Every single-mode frequency-diagonal Fourier atom has uniform spatial
amplitude `1 / √L` at every spatial site `j`. -/
theorem fourier_single_mode_total_delocalization {L : ℕ}
    (k₀ j : Fin L) :
    ‖invDFTMode L k₀ j‖ = 1 / Real.sqrt (L : ℝ) := by
  simp only [invDFTMode, norm_mul]
  have h_nonneg : 0 ≤ 1 / Real.sqrt (L : ℝ) := by
    positivity
  have h_real : ‖((1 / Real.sqrt (L : ℝ) : ℝ) : ℂ)‖ = 1 / Real.sqrt (L : ℝ) := by
    rw [Complex.norm_real, Real.norm_of_nonneg h_nonneg]
  have h_phase :
      ‖Complex.exp (Complex.I *
        ((2 * Real.pi * (k₀.val : ℝ) * (j.val : ℝ) / (L : ℝ) : ℝ) : ℂ))‖ = 1 := by
    rw [mul_comm]
    exact Complex.norm_exp_ofReal_mul_I _
  rw [h_real, h_phase, mul_one]

/-- Total spatial delocalization of energy: a single frequency mode distributes
identical energy `1 / L` to every spatial site `j₁, j₂`, with total spatial
energy equal to `1`. -/
theorem fourier_single_mode_uniform_energy {L : ℕ} (hL : 0 < L)
    (k₀ j₁ j₂ : Fin L) :
    ‖invDFTMode L k₀ j₁‖ ^ 2 = ‖invDFTMode L k₀ j₂‖ ^ 2 ∧
      ∑ j : Fin L, ‖invDFTMode L k₀ j‖ ^ 2 = 1 := by
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hL_nonneg : (0 : ℝ) ≤ (L : ℝ) := le_of_lt hL_pos
  have hL_ne : (L : ℝ) ≠ 0 := ne_of_gt hL_pos
  constructor
  · rw [fourier_single_mode_total_delocalization k₀ j₁,
      fourier_single_mode_total_delocalization k₀ j₂]
  · have h_each : ∀ j : Fin L, ‖invDFTMode L k₀ j‖ ^ 2 = 1 / (L : ℝ) := by
      intro j
      rw [fourier_single_mode_total_delocalization k₀ j, div_pow, one_pow,
        Real.sq_sqrt hL_nonneg]
    simp only [h_each, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp [hL_ne]

/-! ### Theorem 3: Linear-Bottleneck Cross-Talk Impossibility (`N > D`) -/

/-- Exact zero-crosstalk linear recall of `N` independent keys through a
`D`-dimensional linear state (`Q * K = 1`) requires `N ≤ D`. -/
theorem zero_crosstalk_requires_dim_ge_keys {N D : ℕ}
    (Q : Matrix (Fin N) (Fin D) ℝ) (K : Matrix (Fin D) (Fin N) ℝ)
    (h_exact : Q * K = 1) :
    N ≤ D := by
  let f : (Fin D → ℝ) →ₗ[ℝ] (Fin N → ℝ) := Q.mulVecLin
  let g : (Fin N → ℝ) →ₗ[ℝ] (Fin D → ℝ) := K.mulVecLin
  have h_comp : f.comp g = LinearMap.id := by
    rw [← Matrix.mulVecLin_mul, h_exact, Matrix.mulVecLin_one]
  have h_inj : Function.Injective g := by
    intro x y hxy
    have hx : f (g x) = x := by
      simpa [LinearMap.comp_apply] using congrArg (fun T => T x) h_comp
    have hy : f (g y) = y := by
      simpa [LinearMap.comp_apply] using congrArg (fun T => T y) h_comp
    rw [← hx, ← hy, hxy]
  have h_rank : Module.finrank ℝ (Fin N → ℝ) ≤ Module.finrank ℝ (Fin D → ℝ) :=
    LinearMap.finrank_le_finrank_of_injective h_inj
  simpa [Module.finrank_fin_fun] using h_rank

/-- Impossibility wall for linear superposition memory: whenever the number of
stored keys `N` strictly exceeds the linear state dimension `D`, no linear
query-key factorization `(Q, K)` can achieve exact zero-crosstalk recall. -/
theorem linear_bottleneck_crosstalk_impossible {N D : ℕ} (hDN : D < N) :
    ¬ ∃ (Q : Matrix (Fin N) (Fin D) ℝ) (K : Matrix (Fin D) (Fin N) ℝ),
      Q * K = 1 := by
  rintro ⟨Q, K, h_exact⟩
  exact Nat.not_le.mpr hDN (zero_crosstalk_requires_dim_ge_keys Q K h_exact)

/-! ### Theorem 4: Sparse Content Addressing & Hermitian Cayley Unitarity -/

/-- Non-local sparse content-addressed readout over `N` key-value slots. -/
def sparseContentLookup {N : ℕ} {α : Type*} [DecidableEq α]
    (keys : Fin N → α) (vals : Fin N → ℂ) (q : α) : ℂ :=
  ∑ j : Fin N, (if keys j = q then (1 : ℂ) else 0) * vals j

/-- Constructive exact recall: sparse content-based addressing achieves exact
zero-crosstalk recall for arbitrary `N` (even `N ≫ D`) whenever keys are
distinct. -/
theorem sparse_content_addressing_exact_recall {N : ℕ} {α : Type*}
    [DecidableEq α] (keys : Fin N → α) (vals : Fin N → ℂ)
    (h_inj : Function.Injective keys) (i : Fin N) :
    sparseContentLookup keys vals (keys i) = vals i := by
  simp only [sparseContentLookup]
  rw [Finset.sum_eq_single i]
  · simp
  · intro j _ hji
    have h_ne : keys j ≠ keys i := fun h => hji (h_inj h)
    simp [h_ne]
  · intro hi
    exact absurd (Finset.mem_univ i) hi

/-- Multiplying any Hermitian matrix `H` (`Hᴴ = H`) by a purely imaginary
scalar `i * α` (`α : ℝ`) yields a skew-Hermitian generator `Aᴴ = -A`. -/
theorem hermitian_mul_I_skew_hermitian {N : ℕ}
    (α : ℝ) (H : Matrix (Fin N) (Fin N) ℂ) (hH : Hᴴ = H) :
    let A : Matrix (Fin N) (Fin N) ℂ := (Complex.I * (α : ℂ)) • H
    Aᴴ = -A := by
  intro A
  ext i j
  have hij : star (H j i) = H i j := by
    have h := congrFun (congrFun hH i) j
    simpa [Matrix.conjTranspose_apply] using h
  simp only [A, Matrix.conjTranspose_apply, Matrix.neg_apply,
    Matrix.smul_apply, smul_eq_mul, star_mul, Complex.star_def,
    Complex.conj_I, Complex.conj_ofReal]
  rw [← Complex.star_def, hij]
  ring

/-- Exact unitarity of Hermitian sparse content-attention coupled via the
Cayley transform `U = (1 - iαH)(1 + iαH)⁻¹`, reusing
`SchrodingerWPDUMathlib.cayley_transform_unitary`. -/
theorem hermitian_sparse_attention_cayley_unitary {N : ℕ}
    (α : ℝ) (H : Matrix (Fin N) (Fin N) ℂ) (hH : Hᴴ = H) :
    let A : Matrix (Fin N) (Fin N) ℂ := (Complex.I * (α : ℂ)) • H
    let U : Matrix (Fin N) (Fin N) ℂ := (1 - A) * (1 + A)⁻¹
    Uᴴ * U = 1 := by
  intro A U
  have h_skew : Aᴴ = -A := hermitian_mul_I_skew_hermitian α H hH
  exact SchrodingerWPDUMathlib.cayley_transform_unitary A h_skew

end

end SpectralAddressingBounds
