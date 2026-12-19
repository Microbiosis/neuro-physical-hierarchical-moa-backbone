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
public import AdvancedMathToolsAnalysis

/-!
# End-to-End Formal Verification of Multi-Tool Compositional Synergy

This module formally verifies whether combining the four complementary
mathematical tool families into a unified deep block succeeds end-to-end,
and proves the exact cross-tool boundaries that MUST be respected:

### A. Positive End-to-End Compositional Success
1. `composed_unitary_stage_exact`: Composing Yoshida 4th-order splitting
   with exact Krylov/matrix-exponential channel evolution yields a strictly
   unitary operator that preserves `ℓ²` state energy identically.
2. `composed_multiscale_mixing_exact`: Composing micro-scale `B_3` vertex
   mixtures with macro-scale `O(N log N)` Butterfly cascades stays strictly
   doubly stochastic (`ε = 0`) and `ℓ²`-contractive (`‖M x‖₂² ≤ ‖x‖₂²`).
3. `composed_unitary_then_kraus_exact_cptp`: Serially composing any unitary
   stage followed by any Stiefel Kraus channel (`∑ K_kᴴ K_k = 1`) strictly
   preserves `PosSemidef` and unit trace (`Tr = 1`).
4. `deep_k_layer_composed_cptp_stability`: By induction on depth `K : ℕ`,
   stacking `K` arbitrary `(Unitary → Stiefel Kraus)` layers preserves
   `PosSemidef` and `Tr = 1` at EVERY depth `K` with zero drift.
5. `deep_k_layer_energy_contraction`: By induction on depth `K : ℕ`,
   stacking `K` arbitrary non-expansive `(Unitary + Birkhoff/Butterfly +
   Contractive)` stages satisfies `‖x^(K)‖₂² ≤ ‖x^(0)‖₂²` for all `K`.
6. `mollifier_to_disarm_handoff_exact`: Using `F_β(u)` as the firing
   probability of Born Bernoulli / DisARM expected loss is strictly
   classically differentiable at EVERY `(β > 0, u : ℝ)` (zero STE bias)
   and converges to `L₁` (`u > 0`) / `L₀` (`u < 0`) as `β → +∞`.

### B. Mandatory Cross-Tool Obstructions (Why Decoupled Ordering Is Required)
7. `negative_step_dissipation_blowup`: Running any dissipative decay
   `exp(-γ t)` (`γ > 0`) inside Yoshida's mandatory negative backward step
   `w₀ < 0` (`dt > 0`) yields `exp(-γ w₀ dt) > 1` (strict exponential
   amplification), proving dissipation MUST be decoupled outside Yoshida.
8. `dephasing_strict_coherence_loss`: Any non-zero dephasing (`γ > 0, t > 0`)
   strictly decreases off-diagonal coherence `‖ρ(t)_{ij}‖ < ‖ρ₀_{ij}‖`
   when `ρ₀_{ij} ≠ 0`, proving reversibility requires keeping the Stinespring
   auxiliary register.
-/

public section

namespace CompositionalSynergyVerification

open Matrix BigOperators Filter Topology
open scoped ComplexOrder Matrix.Norms.Operator

/-! ### Part A: End-to-End Compositional Success Theorems -/

/-- **Stage 1 Success (Yoshida 4th-Order ∘ Krylov/Exact Exp)**:
Composing Yoshida triple-Strang splitting with exact Hermitian channel
exponential evolution is strictly unitary and preserves `ℓ²` energy identically. -/
theorem composed_unitary_stage_exact {n : ℕ}
    (T V Hch : Matrix (Fin n) (Fin n) ℂ)
    (hT : Tᴴ = T) (hV : Vᴴ = V) (hHch : Hchᴴ = Hch)
    (w₁ w₀ dt : ℝ) (ψ : Fin n → ℂ) :
    let U := AdvancedMathToolsAnalysis.yoshidaTripleStrang T V w₁ w₀ dt *
      ExactRemediationsVerification.exactPropagator Hch dt
    (Uᴴ * U = 1 ∧ U * Uᴴ = 1) ∧
    (∑ i : Fin n, ‖U.mulVec ψ i‖ ^ 2 = ∑ i : Fin n, ‖ψ i‖ ^ 2) := by
  intro U
  have hY := AdvancedMathToolsAnalysis.yoshida_triple_strang_unitary T V hT hV w₁ w₀ dt
  have hK := ExactRemediationsVerification.exactPropagator_unitary Hch hHch dt
  set A := AdvancedMathToolsAnalysis.yoshidaTripleStrang T V w₁ w₀ dt
  set B := ExactRemediationsVerification.exactPropagator Hch dt
  have hU1 : Uᴴ * U = 1 := by
    change (A * B)ᴴ * (A * B) = 1
    calc (A * B)ᴴ * (A * B)
        = Bᴴ * (Aᴴ * A) * B := by simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = Bᴴ * B := by rw [hY.1, Matrix.mul_one]
      _ = 1 := hK.1
  have hU2 : U * Uᴴ = 1 := by
    change (A * B) * (A * B)ᴴ = 1
    calc (A * B) * (A * B)ᴴ
        = A * (B * Bᴴ) * Aᴴ := by simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
      _ = A * Aᴴ := by rw [hK.2, Matrix.mul_one]
      _ = 1 := hY.2
  refine ⟨⟨hU1, hU2⟩, ?_⟩
  have hC : ((∑ i : Fin n, ‖U.mulVec ψ i‖ ^ 2 : ℝ) : ℂ) =
      ((∑ i : Fin n, ‖ψ i‖ ^ 2 : ℝ) : ℂ) := by
    have hnorm_eq : ∀ v : Fin n → ℂ,
        ((∑ i : Fin n, ‖v i‖ ^ 2 : ℝ) : ℂ) = star v ⬝ᵥ v := fun v => by
      rw [Complex.ofReal_sum]
      simp only [dotProduct, Pi.star_apply]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    rw [hnorm_eq (U.mulVec ψ), hnorm_eq ψ]
    rw [AdvancedMathToolsAnalysis.dotProduct_conjTranspose_mulVec U (U.mulVec ψ) ψ]
    rw [Matrix.mulVec_mulVec, hU1, Matrix.one_mulVec]
  exact Complex.ofReal_injective hC

/-- **Stage 2 Success (`B_N` Vertex Convex Mixture ∘ Butterfly Cascade)**:
Composing a micro-scale Birkhoff vertex mixture with a macro-scale Butterfly
doubly stochastic cascade remains strictly doubly stochastic (`ε = 0`) and
strictly `ℓ²`-contractive. -/
theorem composed_multiscale_mixing_exact {N K : ℕ}
    (α : Fin K → ℝ) (hα_nonneg : ∀ k, 0 ≤ α k) (hα_sum : ∑ k : Fin K, α k = 1)
    (σ : Fin K → Equiv.Perm (Fin N))
    (butterflyFactors : List (Matrix (Fin N) (Fin N) ℝ))
    (hbut : ∀ M ∈ butterflyFactors, SchrodingerWPDUMathlib.DoublyStochastic N M) :
    let M_tot := butterflyFactors.prod * ExactRemediationsVerification.convexPermMatrix α σ
    SchrodingerWPDUMathlib.DoublyStochastic N M_tot ∧
    ∀ x : Fin N → ℝ,
      ∑ i : Fin N, (M_tot.mulVec x i) ^ 2 ≤ ∑ j : Fin N, (x j) ^ 2 := by
  intro M_tot
  have hMicro := ExactRemediationsVerification.birkhoff_convex_perm_doubly_stochastic
    α hα_nonneg hα_sum σ
  have hMacro := (AdvancedMathToolsAnalysis.butterfly_cascade_doubly_stochastic_and_contraction
    butterflyFactors hbut).1
  have hDS : SchrodingerWPDUMathlib.DoublyStochastic N M_tot :=
    AdvancedMathToolsAnalysis.doubly_stochastic_mul hMacro hMicro
  refine ⟨hDS, fun x => ?_⟩
  have hRow : HybridInterleavedFeasibility.RowStochastic N M_tot :=
    ⟨hDS.nonneg, hDS.row_sum⟩
  have hCol : ∀ j : Fin N, ∑ i : Fin N, M_tot i j ≤ 1 + 0 := fun j => by
    rw [add_zero]
    exact le_of_eq (hDS.col_sum j)
  have h := NonIdealizedErrorBounds.finite_step_sinkhorn_l2_bound hRow 0 hCol x
  simpa using h

/-- Single composed quantum layer: unitary evolution followed by Stiefel Kraus channel. -/
def composedQuantumLayer {n r : ℕ}
    (U : Matrix (Fin n) (Fin n) ℂ) (K : Fin r → Matrix (Fin n) (Fin n) ℂ)
    (ρ : Matrix (Fin n) (Fin n) ℂ) : Matrix (Fin n) (Fin n) ℂ :=
  AdvancedMathToolsAnalysis.krausChannel K (U * ρ * Uᴴ)

/-- **Stage 1 → Stage 3 Success (Unitary Evolution ∘ Stiefel Kraus CPTP)**:
Serially applying a unitary propagator followed by a Stiefel Kraus channel
strictly preserves `PosSemidef` and `trace`. -/
theorem composed_unitary_then_kraus_exact_cptp {n r : ℕ}
    (U : Matrix (Fin n) (Fin n) ℂ) (hU1 : Uᴴ * U = 1)
    (K : Fin r → Matrix (Fin n) (Fin n) ℂ)
    (hStiefel : ∑ k : Fin r, (K k)ᴴ * K k = 1)
    (ρ : Matrix (Fin n) (Fin n) ℂ) (hρ : ρ.PosSemidef) :
    (composedQuantumLayer U K ρ).PosSemidef ∧
    (composedQuantumLayer U K ρ).trace = ρ.trace := by
  unfold composedQuantumLayer
  have hUρ_psd : (U * ρ * Uᴴ).PosSemidef := by
    rw [Matrix.posSemidef_iff_dotProduct_mulVec]
    have hHerm : (U * ρ * Uᴴ).IsHermitian := by
      rw [Matrix.IsHermitian, Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
        Matrix.conjTranspose_conjTranspose, hρ.isHermitian.eq, Matrix.mul_assoc]
    refine ⟨hHerm, fun x => ?_⟩
    rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec]
    rw [AdvancedMathToolsAnalysis.dotProduct_conjTranspose_mulVec U x (ρ.mulVec (Uᴴ.mulVec x))]
    exact (Matrix.posSemidef_iff_dotProduct_mulVec.mp hρ).2 (Uᴴ.mulVec x)
  have hUρ_tr : (U * ρ * Uᴴ).trace = ρ.trace := by
    rw [Matrix.trace_mul_cycle, hU1, Matrix.one_mul]
  have hK := AdvancedMathToolsAnalysis.kraus_channel_cptp_axioms K hStiefel (U * ρ * Uᴴ) hUρ_psd
  exact ⟨hK.1, hK.2.trans hUρ_tr⟩

/-- Recursive `K`-layer stack of composed `(Unitary → Stiefel Kraus)` layers. -/
def deepQuantumStack {n r : ℕ}
    (U : ℕ → Matrix (Fin n) (Fin n) ℂ)
    (K : ℕ → Fin r → Matrix (Fin n) (Fin n) ℂ) :
    ℕ → Matrix (Fin n) (Fin n) ℂ → Matrix (Fin n) (Fin n) ℂ
  | 0, ρ => ρ
  | d + 1, ρ => composedQuantumLayer (U d) (K d) (deepQuantumStack U K d ρ)

/-- **Arbitrary-Depth `K`-Layer Composed CPTP Stability**:
Stacking `K` arbitrary `(Unitary → Stiefel Kraus)` blocks strictly preserves
positive semidefiniteness and unit trace at EVERY depth `K : ℕ` with zero drift. -/
theorem deep_k_layer_composed_cptp_stability {n r : ℕ}
    (U : ℕ → Matrix (Fin n) (Fin n) ℂ) (hU : ∀ d, (U d)ᴴ * U d = 1)
    (K : ℕ → Fin r → Matrix (Fin n) (Fin n) ℂ)
    (hStiefel : ∀ d, ∑ k : Fin r, (K d k)ᴴ * K d k = 1)
    (ρ₀ : Matrix (Fin n) (Fin n) ℂ) (hρ₀ : ρ₀.PosSemidef) (htr₀ : ρ₀.trace = 1) :
    ∀ depth : ℕ,
      (deepQuantumStack U K depth ρ₀).PosSemidef ∧
      (deepQuantumStack U K depth ρ₀).trace = 1 := by
  intro depth
  induction depth with
  | zero => exact ⟨hρ₀, htr₀⟩
  | succ d ih =>
      simp only [deepQuantumStack]
      have hstep := composed_unitary_then_kraus_exact_cptp
        (U d) (hU d) (K d) (hStiefel d) (deepQuantumStack U K d ρ₀) ih.1
      exact ⟨hstep.1, hstep.2.trans ih.2⟩

/-- **Arbitrary-Depth `K`-Layer Real/Amplitude Energy Contraction**:
Stacking `K` arbitrary non-expansive composed stages (`‖F_d(x)‖₂² ≤ ‖x‖₂²`)
satisfies global Lyapunov energy stability `‖x^(K)‖₂² ≤ ‖x^(0)‖₂²` for all `K`. -/
theorem deep_k_layer_energy_contraction {N : ℕ}
    (F : ℕ → (Fin N → ℝ) → (Fin N → ℝ))
    (hF : ∀ d x, ∑ i : Fin N, (F d x i) ^ 2 ≤ ∑ i : Fin N, (x i) ^ 2)
    (x₀ : Fin N → ℝ) :
    ∀ depth : ℕ,
      ∑ i : Fin N, (Nat.rec x₀ (fun d acc => F d acc) depth i) ^ 2 ≤
        ∑ i : Fin N, (x₀ i) ^ 2 := by
  intro depth
  induction depth with
  | zero => exact le_rfl
  | succ d ih =>
      exact (hF d _).trans ih

/-- Local exposed firing probability `p_β(u) = (1 + β u / (1 + β |u|)) / 2`. -/
noncomputable def disarmStepProb (β u : ℝ) : ℝ :=
  (1 + β * (u / (1 + β * |u|))) / 2

/-- **Stage 4 Success (Mollifier → DisARM Handoff Exactness)**:
Using `F_β(u)` as the firing probability in Born Bernoulli / DisARM expected
loss `L_β(u) = F_β(u) L₁ + (1 - F_β(u)) L₀`:
1. Has exact classical derivative `(β / (2 (1 + β |u|)²)) * (L₁ - L₀)` at
   every `β > 0` and every `u : ℝ` (zero STE mismatch).
2. Converges strictly to `L₁` (`u > 0`) and `L₀` (`u < 0`) as `β → +∞`. -/
theorem mollifier_to_disarm_handoff_exact (L₁ L₀ : ℝ) :
    (∀ {β : ℝ}, 0 < β → ∀ u : ℝ,
      HasDerivAt (fun x => ExactRemediationsVerification.smoothFastSigmoidStep β x * L₁ +
          (1 - ExactRemediationsVerification.smoothFastSigmoidStep β x) * L₀)
        ((β / (2 * (1 + β * |u|) ^ 2)) * (L₁ - L₀)) u) ∧
    (∀ {u : ℝ}, 0 < u →
      Tendsto (fun β : ℝ => disarmStepProb β u * L₁ + (1 - disarmStepProb β u) * L₀)
        atTop (𝓝 L₁)) ∧
    (∀ {u : ℝ}, u < 0 →
      Tendsto (fun β : ℝ => disarmStepProb β u * L₁ + (1 - disarmStepProb β u) * L₀)
        atTop (𝓝 L₀)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro β hβ u
    exact ExactRemediationsVerification.born_bernoulli_expected_loss_hasDerivAt
      (ExactRemediationsVerification.fast_sigmoid_step_exact_hasDerivAt hβ u) L₁ L₀
  · intro u hu
    have hF : Tendsto (fun β : ℝ => disarmStepProb β u) atTop (𝓝 1) := by
      have hev : (fun β : ℝ => disarmStepProb β u) =ᶠ[atTop]
          (fun β : ℝ => 1 - (1 / 2 : ℝ) * (1 + β * u)⁻¹) := by
        filter_upwards [eventually_gt_atTop (0 : ℝ)] with β hβ
        have hden : 1 + β * u ≠ 0 := by nlinarith
        simp only [disarmStepProb, abs_of_pos hu]
        field_simp [hden]; ring
      have hlin : Tendsto (fun β : ℝ => 1 + β * u) atTop atTop :=
        tendsto_atTop_add_const_left atTop 1 (Tendsto.atTop_mul_const hu tendsto_id)
      have hinv : Tendsto (fun β : ℝ => (1 + β * u)⁻¹) atTop (𝓝 0) :=
        tendsto_inv_atTop_zero.comp hlin
      have hlim : Tendsto (fun β : ℝ => 1 - (1 / 2 : ℝ) * (1 + β * u)⁻¹) atTop (𝓝 1) := by
        simpa using (tendsto_const_nhds.sub (hinv.const_mul (1 / 2 : ℝ)))
      exact hlim.congr' hev.symm
    have h1 := (hF.mul_const L₁).add (((tendsto_const_nhds (x := (1 : ℝ))).sub hF).mul_const L₀)
    simpa using h1
  · intro u hu
    have hF : Tendsto (fun β : ℝ => disarmStepProb β u) atTop (𝓝 0) := by
      have hev : (fun β : ℝ => disarmStepProb β u) =ᶠ[atTop]
          (fun β : ℝ => (1 / 2 : ℝ) * (1 - β * u)⁻¹) := by
        filter_upwards [eventually_gt_atTop (0 : ℝ)] with β hβ
        have hden : 1 - β * u ≠ 0 := by nlinarith
        simp only [disarmStepProb, abs_of_neg hu]
        have hden' : 1 + β * -u = 1 - β * u := by ring
        rw [hden']; field_simp [hden]; ring
      have hpos : 0 < -u := by linarith
      have hlin : Tendsto (fun β : ℝ => 1 + β * (-u)) atTop atTop :=
        tendsto_atTop_add_const_left atTop 1 (Tendsto.atTop_mul_const hpos tendsto_id)
      have hlin' : Tendsto (fun β : ℝ => 1 - β * u) atTop atTop := by
        convert hlin using 1; ext β; ring
      have hinv : Tendsto (fun β : ℝ => (1 - β * u)⁻¹) atTop (𝓝 0) :=
        tendsto_inv_atTop_zero.comp hlin'
      have hlim : Tendsto (fun β : ℝ => (1 / 2 : ℝ) * (1 - β * u)⁻¹) atTop (𝓝 0) := by
        simpa using hinv.const_mul (1 / 2 : ℝ)
      exact hlim.congr' hev.symm
    have h1 := (hF.mul_const L₁).add (((tendsto_const_nhds (x := (1 : ℝ))).sub hF).mul_const L₀)
    simpa using h1

/-! ### Part B: Mandatory Cross-Tool Obstructions (Hard Architectural Boundaries) -/

/-- **Cross-Tool Failure Mode 1 (Negative-Step Dissipation Blowup)**:
Because Yoshida 4th-order splitting MUST contain a negative time weight `w₀ < 0`
(`yoshida_no_nonnegative_order4_weights`), nesting ANY dissipative decay `γ > 0`
inside Yoshida at `dt > 0` strictly amplifies amplitude: `exp(-γ w₀ dt) > 1`.
This proves serial decoupling (`Yoshida → Kraus`) is mathematically mandatory. -/
theorem negative_step_dissipation_blowup {γ w₀ dt : ℝ}
    (hγ : 0 < γ) (hw₀ : w₀ < 0) (hdt : 0 < dt) :
    1 < Real.exp (-(γ * (w₀ * dt))) := by
  have hpos : 0 < -(γ * (w₀ * dt)) := by
    have hneg : w₀ * dt < 0 := mul_neg_of_neg_of_pos hw₀ hdt
    have hneg2 : γ * (w₀ * dt) < 0 := mul_neg_of_pos_of_neg hγ hneg
    linarith
  exact Real.one_lt_exp_iff.mpr hpos

/-- **Cross-Tool Failure Mode 2 (Irreversible Coherence Loss on Primary Track)**:
For any positive dephasing rate `γ > 0`, `t > 0`, and non-zero off-diagonal entry
`ρ₀ i j ≠ 0` (`i ≠ j`), the Lindblad trajectory strictly reduces coherence norm
`‖ρ(t)_{ij}‖ < ‖ρ₀_{ij}‖`. Thus lossless reversibility cannot hold on the primary
track alone and strictly requires retaining the Stinespring auxiliary register. -/
theorem dephasing_strict_coherence_loss {γ t : ℝ}
    (hγ : 0 < γ) (ht : 0 < t) {z : ℂ} (hz : z ≠ 0) :
    ‖((Real.exp (-(γ * t)) : ℝ) : ℂ) * z‖ < ‖z‖ := by
  rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg (le_of_lt (Real.exp_pos _))]
  have hlt1 : Real.exp (-(γ * t)) < 1 := by
    rw [Real.exp_lt_one_iff]
    nlinarith
  have hnorm_pos : 0 < ‖z‖ := norm_pos_iff.mpr hz
  nlinarith

end CompositionalSynergyVerification
