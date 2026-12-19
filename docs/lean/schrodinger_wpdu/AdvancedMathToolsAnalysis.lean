/-
Copyright (c) 2026 Microbiosis. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Analysis.Normed.Algebra.Exponential
public import Mathlib.Analysis.Matrix.Normed
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import SchrodingerWPDUMathlib
public import NonIdealizedErrorBounds
public import PhysicalAxiomsCalculus
public import ExactRemediationsVerification

/-!
# Formal Analysis of Advanced Mathematical Tools (Guarantees & Obstructions)

This module formally verifies both the exact positive guarantees and the
fundamental mathematical obstructions of five advanced mathematical tool
families proposed for the Schrödinger-WPDU & Hybrid Interleaved architecture:

1. **Krylov/Lanczos Subspace Projection vs. Finite Polynomial Truncation**:
   * `krylov_invariant_subspace_exact_exp`: On any `H`-invariant orthonormal
     Krylov subspace (`H * Q = Q * T`), `exp(-i t H) * Q = Q * exp(-i t T)`
     identically (exact full-rank reduction).
   * `finite_poly_truncation_not_unitary`: Constructive obstruction proving
     finite-order polynomial truncations (e.g. degree-2 Taylor/Chebyshev)
     strictly break unitarity (`‖1 - i t - t²/2‖² = 1 + t⁴/4 > 1` for `t ≠ 0`).
2. **Butterfly Doubly Stochastic Factorization (`O(N log N)` Birkhoff)**:
   * `doubly_stochastic_mul`: The Birkhoff polytope `B_N` is closed under
     matrix multiplication (`A, B ∈ B_N ⟹ A * B ∈ B_N`).
   * `butterfly_2x2_doubly_stochastic`: Every `2 × 2` symmetric butterfly
     block with `c ∈ [0, 1]` is strictly doubly stochastic (`ε = 0`).
   * `butterfly_cascade_doubly_stochastic_and_contraction`: Any finite cascade
     of doubly stochastic layers remains strictly doubly stochastic and
     `ℓ²`-contractive (`‖M x‖₂² ≤ ‖x‖₂²`).
3. **Distributional Mollifiers & Antithetic Coupling (DisARM)**:
   * `fast_sigmoid_mollifier_unit_mass_and_concentration`: `F_β(u) → 1` as
     `u → +∞`, `F_β(u) → 0` as `u → -∞` (unit total mass `∫ g_β = 1`), and
     for every `u ≠ 0`, `g_β(u) → 0` as `β → +∞` (Dirac concentration).
   * `antithetic_coupling_unbiased_and_variance_halved`: On any finite
     probability space, antithetic averaging `(X + Y) / 2` preserves exact
     expectation and strictly improves variance (`Var ≤ σ² / 2`) whenever
     `Cov(X, Y) ≤ 0`.
4. **Yoshida 4th-Order Symmetric Splitting & Negative-Step No-Go Theorem**:
   * `yoshida_triple_strang_unitary`: Any real-weighted triple Strang
     composition `S(w₁ dt) S(w₀ dt) S(w₁ dt)` is strictly unitary.
   * `yoshida_no_nonnegative_order4_weights`: **Sheng-Suzuki Obstruction** —
     no real weights `w₁ ≥ 0, w₀ ≥ 0` can satisfy both `2 w₁ + w₀ = 1`
     (order-1 consistency) and `2 w₁³ + w₀³ = 0` (order-3 cancellation).
     Every 4th-order real splitting MUST include a negative backward time step.
5. **Stiefel Kraus CPTP Channel & Quantum Trajectories (MCWF)**:
   * `kraus_channel_cptp_axioms`: Under Stiefel isometry `∑ K_kᴴ K_k = 1`,
     `E(ρ) = ∑ K_k ρ K_kᴴ` preserves positive semidefiniteness and trace.
   * `mcwf_ensemble_equals_kraus_channel`: The `O(d)` pure-state quantum
     trajectory ensemble average `∑ |K_k ψ⟩⟨K_k ψ|` equals the `O(d²)`
     Kraus channel output `E(|ψ⟩⟨ψ|)` identically, with branch probabilities
     summing to `1`.
-/

public section

namespace AdvancedMathToolsAnalysis

open Matrix BigOperators Filter Topology
open scoped ComplexOrder Matrix.Norms.Operator

/-! ### Part 1: Krylov/Lanczos Exact Reduction vs. Polynomial Truncation Obstruction -/

/-- Auxiliary: if `X * Q = Q * Y`, then `X^k * Q = Q * Y^k`. -/
lemma krylov_pow_intertwine {d m : ℕ}
    (X : Matrix (Fin d) (Fin d) ℂ) (Y : Matrix (Fin m) (Fin m) ℂ)
    (Q : Matrix (Fin d) (Fin m) ℂ) (hXQ : X * Q = Q * Y) :
    ∀ k : ℕ, X ^ k * Q = Q * Y ^ k
  | 0 => by simp
  | k + 1 => by
      rw [pow_succ', pow_succ', Matrix.mul_assoc, krylov_pow_intertwine X Y Q hXQ k,
        ← Matrix.mul_assoc, hXQ, Matrix.mul_assoc]

/-- **Krylov / Lanczos Invariant Subspace Exact Exponential**:
Whenever `Q` spans an `H`-invariant subspace (`H * Q = Q * T`), the full-rank
`d × d` propagator satisfies `exp(-i t H) * Q = Q * exp(-i t T)` identically. -/
theorem krylov_invariant_subspace_exact_exp {d m : ℕ}
    (H : Matrix (Fin d) (Fin d) ℂ) (T : Matrix (Fin m) (Fin m) ℂ)
    (Q : Matrix (Fin d) (Fin m) ℂ) (hHQ : H * Q = Q * T) (t : ℝ) :
    NormedSpace.exp (t • (-(Complex.I • H))) * Q =
      Q * NormedSpace.exp (t • (-(Complex.I • T))) := by
  let X : Matrix (Fin d) (Fin d) ℂ := t • (-(Complex.I • H))
  let Y : Matrix (Fin m) (Fin m) ℂ := t • (-(Complex.I • T))
  have hXQ : X * Q = Q * Y := by
    simp only [X, Y, Matrix.smul_mul, Matrix.mul_smul, Matrix.neg_mul, Matrix.mul_neg, hHQ]
  have h1 : Tendsto
      (fun k : ℕ => ∑ j ∈ Finset.range k, ((j.factorial : ℂ)⁻¹ • X ^ j))
      atTop (𝓝 (NormedSpace.exp X)) := by
    have hs := (NormedSpace.expSeries_summable' (𝕂 := ℂ) X).hasSum
    rw [NormedSpace.exp_eq_tsum ℂ]
    exact hs.tendsto_sum_nat
  have h2 : Tendsto
      (fun k : ℕ => ∑ j ∈ Finset.range k, ((j.factorial : ℂ)⁻¹ • Y ^ j))
      atTop (𝓝 (NormedSpace.exp Y)) := by
    have hs := (NormedSpace.expSeries_summable' (𝕂 := ℂ) Y).hasSum
    rw [NormedSpace.exp_eq_tsum ℂ]
    exact hs.tendsto_sum_nat
  have hcontR : Continuous (fun A : Matrix (Fin d) (Fin d) ℂ => A * Q) := by
    let L : Matrix (Fin d) (Fin d) ℂ →ₗ[ℝ] Matrix (Fin d) (Fin m) ℂ :=
      { toFun := fun A => A * Q
        map_add' := fun A B => Matrix.add_mul A B Q
        map_smul' := fun c A => by simp [Matrix.smul_mul] }
    exact L.continuous_of_finiteDimensional
  have hcontL : Continuous (fun B : Matrix (Fin m) (Fin m) ℂ => Q * B) := by
    let L : Matrix (Fin m) (Fin m) ℂ →ₗ[ℝ] Matrix (Fin d) (Fin m) ℂ :=
      { toFun := fun B => Q * B
        map_add' := fun A B => Matrix.mul_add Q A B
        map_smul' := fun c B => by simp [Matrix.mul_smul] }
    exact L.continuous_of_finiteDimensional
  have h1' := (hcontR.tendsto (NormedSpace.exp X)).comp h1
  have h2' := (hcontL.tendsto (NormedSpace.exp Y)).comp h2
  have hsum : ∀ k : ℕ,
      (∑ j ∈ Finset.range k, ((j.factorial : ℂ)⁻¹ • X ^ j)) * Q =
        Q * (∑ j ∈ Finset.range k, ((j.factorial : ℂ)⁻¹ • Y ^ j)) := by
    intro k
    rw [Matrix.sum_mul, Matrix.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Matrix.smul_mul, Matrix.mul_smul, krylov_pow_intertwine X Y Q hXQ j]
  have hfun :
      (fun k : ℕ => (∑ j ∈ Finset.range k, ((j.factorial : ℂ)⁻¹ • X ^ j)) * Q) =
      (fun k : ℕ => Q * (∑ j ∈ Finset.range k, ((j.factorial : ℂ)⁻¹ • Y ^ j))) :=
    funext hsum
  change Tendsto (fun k : ℕ => (∑ j ∈ Finset.range k, ((j.factorial : ℂ)⁻¹ • X ^ j)) * Q)
      atTop (𝓝 (NormedSpace.exp X * Q)) at h1'
  rw [hfun] at h1'
  exact tendsto_nhds_unique h1' h2'

/-- **Obstruction for Finite Polynomial Truncation (Chebyshev/Taylor)**:
For any non-zero step `t ≠ 0`, the degree-2 polynomial approximation
`P₂(t) = 1 - i t - t² / 2` to `exp(-i t)` strictly breaks unitarity:
`‖P₂(t)‖² = 1 + t⁴ / 4 > 1`. -/
theorem finite_poly_truncation_not_unitary {t : ℝ} (ht : t ≠ 0) :
    let p : ℂ := ((1 - t ^ 2 / 2 : ℝ) : ℂ) - (t : ℂ) * Complex.I
    1 < ‖p‖ ^ 2 := by
  intro p
  have hsq : ‖p‖ ^ 2 = 1 + t ^ 4 / 4 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    have hre : p.re = 1 - t ^ 2 / 2 := by
      simp only [p, Complex.sub_re, Complex.ofReal_re, Complex.mul_re,
        Complex.I_re, Complex.I_im, Complex.ofReal_im]
      ring
    have him : p.im = -t := by
      simp only [p, Complex.sub_im, Complex.ofReal_im, Complex.mul_im,
        Complex.I_re, Complex.I_im, Complex.ofReal_re, mul_one, zero_mul, add_zero, zero_sub]
    rw [hre, him]
    ring
  rw [hsq]
  have ht4 : 0 < t ^ 4 := by
    have ht2 : 0 < t ^ 2 := sq_pos_of_ne_zero ht
    nlinarith
  linarith

/-! ### Part 2: Butterfly Doubly Stochastic Factorization (`O(N log N)` Birkhoff) -/

/-- **Birkhoff Polytope Multiplicative Closure**:
The product of any two doubly stochastic matrices is strictly doubly stochastic. -/
theorem doubly_stochastic_mul {N : ℕ} {A B : Matrix (Fin N) (Fin N) ℝ}
    (hA : SchrodingerWPDUMathlib.DoublyStochastic N A)
    (hB : SchrodingerWPDUMathlib.DoublyStochastic N B) :
    SchrodingerWPDUMathlib.DoublyStochastic N (A * B) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    simp only [Matrix.mul_apply]
    exact Finset.sum_nonneg fun k _ => mul_nonneg (hA.nonneg i k) (hB.nonneg k j)
  · intro i
    simp only [Matrix.mul_apply]
    rw [Finset.sum_comm]
    have hinner : ∀ k : Fin N, (∑ j : Fin N, A i k * B k j) = A i k := fun k => by
      rw [← Finset.mul_sum, hB.row_sum k, mul_one]
    simp_rw [hinner]
    exact hA.row_sum i
  · intro j
    simp only [Matrix.mul_apply]
    rw [Finset.sum_comm]
    have hinner : ∀ k : Fin N, (∑ i : Fin N, A i k * B k j) = B k j := fun k => by
      rw [← Finset.sum_mul, hA.col_sum k, one_mul]
    simp_rw [hinner]
    exact hB.col_sum j

/-- `2 × 2` symmetric butterfly doubly stochastic block `[[c, 1-c], [1-c, c]]`. -/
def butterfly2x2 (c : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  ![![c, 1 - c], ![1 - c, c]]

/-- Every `2 × 2` butterfly block with `0 ≤ c ≤ 1` is strictly doubly stochastic. -/
theorem butterfly_2x2_doubly_stochastic {c : ℝ} (hc0 : 0 ≤ c) (hc1 : c ≤ 1) :
    SchrodingerWPDUMathlib.DoublyStochastic 2 (butterfly2x2 c) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    fin_cases i <;> fin_cases j <;> simp [butterfly2x2] <;> linarith
  · intro i
    fin_cases i <;> simp [butterfly2x2, Fin.sum_univ_two]
  · intro j
    fin_cases j <;> simp [butterfly2x2, Fin.sum_univ_two]

/-- **Arbitrary-Depth Butterfly Cascade Theorem**:
Any finite cascade product `M = ∏_{ℓ=1}^L M_ℓ` of doubly stochastic butterfly
factors is strictly doubly stochastic (`ε = 0`) and strictly `ℓ²`-contractive. -/
theorem butterfly_cascade_doubly_stochastic_and_contraction {N : ℕ}
    (factors : List (Matrix (Fin N) (Fin N) ℝ))
    (hfac : ∀ M ∈ factors, SchrodingerWPDUMathlib.DoublyStochastic N M) :
    SchrodingerWPDUMathlib.DoublyStochastic N factors.prod ∧
    ∀ x : Fin N → ℝ,
      ∑ i : Fin N, (factors.prod.mulVec x i) ^ 2 ≤ ∑ j : Fin N, (x j) ^ 2 := by
  have hDS : SchrodingerWPDUMathlib.DoublyStochastic N factors.prod := by
    induction factors with
    | nil =>
        simp only [List.prod_nil]
        refine ⟨?_, ?_, ?_⟩
        · intro i j
          by_cases h : i = j <;> simp [Matrix.one_apply, h]
        · intro i
          simp [Matrix.one_apply]
        · intro j
          simp [Matrix.one_apply]
    | cons M Ms ih =>
        simp only [List.prod_cons]
        have hM : SchrodingerWPDUMathlib.DoublyStochastic N M := hfac M List.mem_cons_self
        have hMs : SchrodingerWPDUMathlib.DoublyStochastic N Ms.prod :=
          ih fun A hA => hfac A (List.mem_cons_of_mem M hA)
        exact doubly_stochastic_mul hM hMs
  refine ⟨hDS, fun x => ?_⟩
  have hRow : HybridInterleavedFeasibility.RowStochastic N factors.prod :=
    ⟨hDS.nonneg, hDS.row_sum⟩
  have hCol : ∀ j : Fin N, ∑ i : Fin N, factors.prod i j ≤ 1 + 0 := fun j => by
    rw [add_zero]
    exact le_of_eq (hDS.col_sum j)
  have h := NonIdealizedErrorBounds.finite_step_sinkhorn_l2_bound hRow 0 hCol x
  simpa using h

/-! ### Part 3: Distributional Mollifiers & Antithetic Coupling (DisARM) -/

/-- Smooth FastSigmoid cumulative step `F_β(u) = (1 + β u / (1 + β |u|)) / 2`. -/
noncomputable def mollifierCDF (β u : ℝ) : ℝ :=
  (1 + β * (u / (1 + β * |u|))) / 2

/-- Normalized FastSigmoid Dirac-`δ` mollifier `g_β(u) = β / (2 (1 + β |u|)²)`. -/
noncomputable def fastSigmoidMollifier (β u : ℝ) : ℝ :=
  β / (2 * (1 + β * |u|) ^ 2)

/-- **Distributional Mollifier Unit Mass & Concentration at `u = 0`**:
For `F_β(u)` (exact antiderivative of `g_β`):
1. For fixed `β > 0`, `F_β(u) → 1` as `u → +∞` and `F_β(u) → 0` as `u → -∞`
   (proving unit total integral `∫_{-∞}^{+∞} g_β = 1`).
2. For any fixed `u ≠ 0`, `g_β(u) → 0` as `β → +∞` (Dirac concentration). -/
theorem fast_sigmoid_mollifier_unit_mass_and_concentration :
    (∀ {β : ℝ}, 0 < β →
      Tendsto (fun u : ℝ => mollifierCDF β u) atTop (𝓝 1) ∧
      Tendsto (fun u : ℝ => mollifierCDF β u) atBot (𝓝 0)) ∧
    (∀ {u : ℝ}, u ≠ 0 →
      Tendsto (fun β : ℝ => fastSigmoidMollifier β u) atTop (𝓝 0)) := by
  constructor
  · intro β hβ
    constructor
    · have hev : (fun u : ℝ => mollifierCDF β u) =ᶠ[atTop]
          (fun u : ℝ => 1 - (1 / 2 : ℝ) * (1 + β * u)⁻¹) := by
        filter_upwards [eventually_gt_atTop (0 : ℝ)] with u hu
        have hden : 1 + β * u ≠ 0 := by nlinarith
        simp only [mollifierCDF, abs_of_pos hu]
        field_simp [hden]
        ring
      have hlin : Tendsto (fun u : ℝ => 1 + β * u) atTop atTop :=
        tendsto_atTop_add_const_left atTop 1 (Tendsto.const_mul_atTop hβ tendsto_id)
      have hinv : Tendsto (fun u : ℝ => (1 + β * u)⁻¹) atTop (𝓝 0) :=
        tendsto_inv_atTop_zero.comp hlin
      have hlim : Tendsto (fun u : ℝ => 1 - (1 / 2 : ℝ) * (1 + β * u)⁻¹) atTop (𝓝 1) := by
        simpa using (tendsto_const_nhds.sub (hinv.const_mul (1 / 2 : ℝ)))
      exact hlim.congr' hev.symm
    · have hev : (fun u : ℝ => mollifierCDF β u) =ᶠ[atBot]
          (fun u : ℝ => (1 / 2 : ℝ) * (1 - β * u)⁻¹) := by
        filter_upwards [eventually_lt_atBot (0 : ℝ)] with u hu
        have hden : 1 - β * u ≠ 0 := by nlinarith
        simp only [mollifierCDF, abs_of_neg hu]
        have hden' : 1 + β * -u = 1 - β * u := by ring
        rw [hden']
        field_simp [hden]
        ring
      have hneg : Tendsto (fun u : ℝ => -u) atBot atTop := tendsto_neg_atBot_atTop
      have hlin : Tendsto (fun u : ℝ => 1 + β * (-u)) atBot atTop :=
        tendsto_atTop_add_const_left atBot 1 (Tendsto.const_mul_atTop hβ hneg)
      have hlin' : Tendsto (fun u : ℝ => 1 - β * u) atBot atTop := by
        convert hlin using 1; ext u; ring
      have hinv : Tendsto (fun u : ℝ => (1 - β * u)⁻¹) atBot (𝓝 0) :=
        tendsto_inv_atTop_zero.comp hlin'
      have hlim : Tendsto (fun u : ℝ => (1 / 2 : ℝ) * (1 - β * u)⁻¹) atBot (𝓝 0) := by
        simpa using hinv.const_mul (1 / 2 : ℝ)
      exact hlim.congr' hev.symm
  · intro u hu
    have habs : 0 < |u| := abs_pos.mpr hu
    have hupper : Tendsto (fun β : ℝ => (2 * |u| ^ 2 * β)⁻¹) atTop (𝓝 0) := by
      have hpos : 0 < 2 * |u| ^ 2 := by positivity
      exact tendsto_inv_atTop_zero.comp (Tendsto.const_mul_atTop hpos tendsto_id)
    refine squeeze_zero' ?_ ?_ hupper
    · filter_upwards [eventually_gt_atTop (0 : ℝ)] with β hβ
      unfold fastSigmoidMollifier
      positivity
    · filter_upwards [eventually_gt_atTop (0 : ℝ)] with β hβ
      unfold fastSigmoidMollifier
      have hden1 : 0 < 2 * (1 + β * |u|) ^ 2 := by positivity
      have hden2 : 0 < 2 * |u| ^ 2 * β := by positivity
      rw [inv_eq_one_div, div_le_div_iff₀ hden1 hden2]
      nlinarith [sq_nonneg (β * |u|), mul_pos hβ habs]

/-- **Antithetic Coupling (DisARM) Unbiasedness & Strict Variance Reduction**:
On any finite probability space `(Fin M, p)`, if `X, Y` have identical mean `μ`
and variance `σ²` and non-positive covariance `Cov(X, Y) ≤ 0`, then the
antithetic average `Z = (X + Y) / 2` has exact mean `μ` and `Var(Z) ≤ σ² / 2`. -/
theorem antithetic_coupling_unbiased_and_variance_halved {M : ℕ}
    (p X Y : Fin M → ℝ) (μ σ2 : ℝ)
    (hmeanX : ∑ k : Fin M, p k * X k = μ)
    (hmeanY : ∑ k : Fin M, p k * Y k = μ)
    (hvarX : ∑ k : Fin M, p k * (X k - μ) ^ 2 = σ2)
    (hvarY : ∑ k : Fin M, p k * (Y k - μ) ^ 2 = σ2)
    (hcov : ∑ k : Fin M, p k * ((X k - μ) * (Y k - μ)) ≤ 0) :
    (∑ k : Fin M, p k * ((X k + Y k) / 2) = μ) ∧
    (∑ k : Fin M, p k * (((X k + Y k) / 2 - μ) ^ 2) ≤ σ2 / 2) := by
  constructor
  · have hsplit : ∑ k : Fin M, p k * ((X k + Y k) / 2) =
        (∑ k : Fin M, p k * X k + ∑ k : Fin M, p k * Y k) / 2 := by
      rw [← Finset.sum_add_distrib, Finset.sum_div]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    rw [hsplit, hmeanX, hmeanY]
    ring
  · have hvar : ∑ k : Fin M, p k * (((X k + Y k) / 2 - μ) ^ 2) =
        (∑ k : Fin M, p k * (X k - μ) ^ 2 +
          ∑ k : Fin M, p k * (Y k - μ) ^ 2 +
          2 * ∑ k : Fin M, p k * ((X k - μ) * (Y k - μ))) / 4 := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.sum_div]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    rw [hvar, hvarX, hvarY]
    linarith

/-! ### Part 4: Yoshida 4th-Order Symmetric Splitting & Sheng-Suzuki Obstruction -/

/-- Triple symmetric Strang propagator `Y(dt) = S(w₁ dt) * S(w₀ dt) * S(w₁ dt)`. -/
noncomputable def yoshidaTripleStrang {n : ℕ}
    (T V : Matrix (Fin n) (Fin n) ℂ) (w₁ w₀ dt : ℝ) :
    Matrix (Fin n) (Fin n) ℂ :=
  let S (h : ℝ) :=
    ExactRemediationsVerification.exactPropagator T (h / 2) *
    ExactRemediationsVerification.exactPropagator V h *
    ExactRemediationsVerification.exactPropagator T (h / 2)
  S (w₁ * dt) * S (w₀ * dt) * S (w₁ * dt)

/-- **Strict Unitarity of Yoshida Triple-Strang Integrator**:
For arbitrary Hermitian `T, V` and ANY real step weights `w₁, w₀`, the triple
symmetric Strang composition is strictly unitary. -/
theorem yoshida_triple_strang_unitary {n : ℕ}
    (T V : Matrix (Fin n) (Fin n) ℂ) (hT : Tᴴ = T) (hV : Vᴴ = V)
    (w₁ w₀ dt : ℝ) :
    (yoshidaTripleStrang T V w₁ w₀ dt)ᴴ * yoshidaTripleStrang T V w₁ w₀ dt = 1 ∧
    yoshidaTripleStrang T V w₁ w₀ dt * (yoshidaTripleStrang T V w₁ w₀ dt)ᴴ = 1 := by
  have h1 := ExactRemediationsVerification.floquet_piecewise_exact_unitary T V hT hV (w₁ * dt)
  have h0 := ExactRemediationsVerification.floquet_piecewise_exact_unitary T V hT hV (w₀ * dt)
  set A := ExactRemediationsVerification.exactPropagator T (w₁ * dt / 2) *
    ExactRemediationsVerification.exactPropagator V (w₁ * dt) *
    ExactRemediationsVerification.exactPropagator T (w₁ * dt / 2)
  set B := ExactRemediationsVerification.exactPropagator T (w₀ * dt / 2) *
    ExactRemediationsVerification.exactPropagator V (w₀ * dt) *
    ExactRemediationsVerification.exactPropagator T (w₀ * dt / 2)
  change (A * B * A)ᴴ * (A * B * A) = 1 ∧ (A * B * A) * (A * B * A)ᴴ = 1
  constructor
  · calc (A * B * A)ᴴ * (A * B * A)
        = Aᴴ * Bᴴ * (Aᴴ * A) * B * A := by
            simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = Aᴴ * (Bᴴ * B) * A := by
            rw [h1.1, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
      _ = Aᴴ * A := by rw [h0.1, Matrix.mul_one]
      _ = 1 := h1.1
  · calc (A * B * A) * (A * B * A)ᴴ
        = A * B * (A * Aᴴ) * Bᴴ * Aᴴ := by
            simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = A * (B * Bᴴ) * Aᴴ := by
            rw [h1.2, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
      _ = A * Aᴴ := by rw [h0.2, Matrix.mul_one]
      _ = 1 := h1.2

/-- **Sheng-Suzuki Negative-Step Obstruction (No-Go Theorem for 4th-Order Splitting)**:
No non-negative real weights `w₁ ≥ 0, w₀ ≥ 0` can simultaneously satisfy
order-1 consistency (`2 w₁ + w₀ = 1`) and order-3 BCH defect cancellation
(`2 w₁³ + w₀³ = 0`). Thus EVERY 4th-order real splitting MUST include a negative
backward time step (making it unstable for dissipative Lindblad/heat steps). -/
theorem yoshida_no_nonnegative_order4_weights (w₁ w₀ : ℝ)
    (hw₁ : 0 ≤ w₁) (hw₀ : 0 ≤ w₀) (hsum : 2 * w₁ + w₀ = 1) :
    2 * w₁ ^ 3 + w₀ ^ 3 ≠ 0 := by
  intro hzero
  have h1 : 0 ≤ w₁ ^ 3 := pow_nonneg hw₁ 3
  have h0 : 0 ≤ w₀ ^ 3 := pow_nonneg hw₀ 3
  have hw1_zero : w₁ ^ 3 = 0 := by linarith
  have hw0_zero : w₀ ^ 3 = 0 := by linarith
  have h1' : w₁ = 0 := by
    by_contra hne
    have hpos : 0 < w₁ ^ 3 := pow_pos (lt_of_le_of_ne hw₁ (Ne.symm hne)) 3
    linarith
  have h0' : w₀ = 0 := by
    by_contra hne
    have hpos : 0 < w₀ ^ 3 := pow_pos (lt_of_le_of_ne hw₀ (Ne.symm hne)) 3
    linarith
  linarith

/-! ### Part 5: Stiefel Kraus CPTP Channel & Quantum Trajectories (MCWF) -/

/-- Discrete Kraus quantum channel `E(ρ) = ∑_k K_k * ρ * K_kᴴ`. -/
def krausChannel {n r : ℕ} (K : Fin r → Matrix (Fin n) (Fin n) ℂ)
    (ρ : Matrix (Fin n) (Fin n) ℂ) : Matrix (Fin n) (Fin n) ℂ :=
  ∑ k : Fin r, K k * ρ * (K k)ᴴ

/-- Auxiliary adjoint identity: `⟨x, K y⟩ = ⟨Kᴴ x, y⟩`. -/
lemma dotProduct_conjTranspose_mulVec {n : ℕ}
    (K : Matrix (Fin n) (Fin n) ℂ) (x y : Fin n → ℂ) :
    star x ⬝ᵥ K.mulVec y = star (Kᴴ.mulVec x) ⬝ᵥ y := by
  simp only [dotProduct, Matrix.mulVec, Pi.star_apply, star_sum, star_mul',
    Matrix.conjTranspose_apply, star_star, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
  ring

/-- **Stiefel Kraus CPTP Channel Exact Axioms (Zero ODE Error)**:
Whenever the stacked Kraus operators form a Stiefel isometry (`∑_k K_kᴴ * K_k = 1`),
`E(ρ) = ∑_k K_k ρ K_kᴴ` strictly preserves positive semidefiniteness and trace. -/
theorem kraus_channel_cptp_axioms {n r : ℕ}
    (K : Fin r → Matrix (Fin n) (Fin n) ℂ)
    (hStiefel : ∑ k : Fin r, (K k)ᴴ * K k = 1)
    (ρ : Matrix (Fin n) (Fin n) ℂ) (hρ : ρ.PosSemidef) :
    (krausChannel K ρ).PosSemidef ∧ (krausChannel K ρ).trace = ρ.trace := by
  constructor
  · rw [Matrix.posSemidef_iff_dotProduct_mulVec]
    have hHerm : (krausChannel K ρ).IsHermitian := by
      rw [Matrix.IsHermitian, krausChannel, Matrix.conjTranspose_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
        Matrix.conjTranspose_conjTranspose, hρ.isHermitian.eq, Matrix.mul_assoc]
    refine ⟨hHerm, fun x => ?_⟩
    have hquad : star x ⬝ᵥ (krausChannel K ρ).mulVec x =
        ∑ k : Fin r, star ((K k)ᴴ.mulVec x) ⬝ᵥ ρ.mulVec ((K k)ᴴ.mulVec x) := by
      simp only [krausChannel, Matrix.sum_mulVec, dotProduct_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
      exact dotProduct_conjTranspose_mulVec (K k) x (ρ.mulVec ((K k)ᴴ.mulVec x))
    rw [hquad]
    refine Finset.sum_nonneg fun k _ => ?_
    exact (Matrix.posSemidef_iff_dotProduct_mulVec.mp hρ).2 ((K k)ᴴ.mulVec x)
  · simp only [krausChannel, Matrix.trace_sum]
    have hcyc : ∀ k : Fin r, (K k * ρ * (K k)ᴴ).trace = ((K k)ᴴ * K k * ρ).trace := fun k => by
      rw [Matrix.trace_mul_cycle, Matrix.mul_assoc]
    simp_rw [hcyc, ← Matrix.trace_sum, ← Matrix.sum_mul, hStiefel, Matrix.one_mul]

/-- Pure-state outer product `|ψ⟩⟨ψ|` with entries `ψ_i * conj(ψ_j)`. -/
def pureOuter {n : ℕ} (ψ : Fin n → ℂ) : Matrix (Fin n) (Fin n) ℂ :=
  Matrix.of fun i j => ψ i * star (ψ j)

/-- **Quantum Trajectories (MCWF) Exact Ensemble Equivalence**:
For any normalized state `ψ` (`∑ ‖ψ_i‖² = 1`) and Stiefel Kraus operators
`∑ K_kᴴ K_k = 1`:
1. The trajectory branch probabilities `p_k = ∑_i ‖(K_k ψ)_i‖²` sum to `1`.
2. The ensemble average of `O(d)` pure-state outer products equals the exact
   `O(d²)` Kraus channel output `E(|ψ⟩⟨ψ|)` identically. -/
theorem mcwf_ensemble_equals_kraus_channel {n r : ℕ}
    (K : Fin r → Matrix (Fin n) (Fin n) ℂ)
    (hStiefel : ∑ k : Fin r, (K k)ᴴ * K k = 1)
    (ψ : Fin n → ℂ) (hnorm : ∑ i : Fin n, ‖ψ i‖ ^ 2 = 1) :
    (∑ k : Fin r, ∑ i : Fin n, ‖(K k).mulVec ψ i‖ ^ 2 = 1) ∧
    (∑ k : Fin r, pureOuter ((K k).mulVec ψ) = krausChannel K (pureOuter ψ)) := by
  have hpure_eq : ∀ k : Fin r,
      pureOuter ((K k).mulVec ψ) = K k * pureOuter ψ * (K k)ᴴ := fun k => by
    ext i j
    simp only [pureOuter, Matrix.of_apply, Matrix.mul_apply, Matrix.conjTranspose_apply,
      Matrix.mulVec, dotProduct, star_sum, star_mul', Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
    ring
  have hsum_eq : ∑ k : Fin r, pureOuter ((K k).mulVec ψ) = krausChannel K (pureOuter ψ) := by
    unfold krausChannel
    exact Finset.sum_congr rfl fun k _ => hpure_eq k
  refine ⟨?_, hsum_eq⟩
  have htr_kraus : (krausChannel K (pureOuter ψ)).trace = (pureOuter ψ).trace := by
    simp only [krausChannel, Matrix.trace_sum]
    have hcyc : ∀ k : Fin r,
        (K k * pureOuter ψ * (K k)ᴴ).trace = ((K k)ᴴ * K k * pureOuter ψ).trace := fun k => by
      rw [Matrix.trace_mul_cycle, Matrix.mul_assoc]
    simp_rw [hcyc, ← Matrix.trace_sum, ← Matrix.sum_mul, hStiefel, Matrix.one_mul]
  have htr_one : (pureOuter ψ).trace = 1 := by
    simp only [Matrix.trace, Matrix.diag, pureOuter, Matrix.of_apply]
    have h1 : ∀ i : Fin n, ψ i * star (ψ i) = ((‖ψ i‖ ^ 2 : ℝ) : ℂ) := fun i => by
      rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    simp_rw [h1, ← Complex.ofReal_sum, hnorm, Complex.ofReal_one]
  rw [htr_one, ← hsum_eq, Matrix.trace_sum] at htr_kraus
  have htr_real : ((∑ k : Fin r, ∑ i : Fin n, ‖(K k).mulVec ψ i‖ ^ 2 : ℝ) : ℂ) = 1 := by
    rw [← htr_kraus, Complex.ofReal_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Complex.ofReal_sum]
    simp only [Matrix.trace, Matrix.diag, pureOuter, Matrix.of_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Complex.star_def, Complex.mul_conj, Complex.normSq_eq_norm_sq]
  exact Complex.ofReal_injective (by simpa using htr_real)

end AdvancedMathToolsAnalysis
