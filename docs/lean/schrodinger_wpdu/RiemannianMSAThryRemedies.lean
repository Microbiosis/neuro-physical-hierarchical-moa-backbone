/-
Copyright (c) 2026 Microbiosis. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import RiemannianMSAOriAxioms

/-!
# Formal Verification of Exact Theoretical Remedies for Riemannian MSA Failures

This module formally verifies the **zero-bias theoretical remedies** for the three
degeneracy / failure modes identified in `RiemannianMSAOriAxioms.lean`:

1. `common_subspace_projection_posDef_and_conformal`: **Remedy #1 (Zero-Ridge
   Common-Support Subspace Projection)** — Projecting symmetric matrices `G` onto a
   common non-degenerate support subspace spanned by `Q : ℝ^{m × r}` (where
   `∀ w ≠ 0, (Q w)ᵀ G (Q w) > 0`) yields a strictly SPD matrix `Qᵀ G Q` with **zero
   ridge (`ε = 0`)** while preserving exact conformal scaling `Qᵀ (c G) Q = c (Qᵀ G Q)`.
2. `graph_embedding_time_pullback_posDef`: **Remedy #2a (Graph-Embedded Input-Time
   Pullback Metric)** — Augmenting `φ(p, t)` to `φ̃(p, t) = (φ(p, t), α t)` (`α > 0`)
   guarantees that whenever the spatial Jacobian `J_p` is injective, the full
   `(m + 1) × (m + 1)` graph pullback metric `J̃ᵀ J̃` is **strictly SPD (`Matrix.PosDef`)
   even at equilibrium attractors where `dh/dt = 0`**.
3. `lnn_input_driven_attractor_nonvanishing_deriv`: **Remedy #2b (Input-Driven LNN
   Pullback Non-Collapse)** — Differentiating the exact LNN trajectory w.r.t. the
   synaptic drive `A` yields exact sensitivity `(f / (1/τ + f)) (1 - exp(-(1/τ + f) t))`,
   which converges as `t → +∞` to the **strictly positive** equilibrium sensitivity
   `f / (1/τ + f) > 0` (whenever `τ > 0, f > 0`).
4. `bernoulli_fisher_rao_metric_posDef`: **Remedy #3a (SNN Statistical Manifold
   Fisher–Rao Metric)** — For an independent Bernoulli SNN spiking distribution with
   firing probabilities `p_i ∈ (0, 1)` and injective probability Jacobian `J_p`, the
   Fisher–Rao metric `G_FR = J_pᵀ diag(1 / (p_i (1 - p_i))) J_p` is strictly SPD
   (`Matrix.PosDef`), eliminating Heaviside non-differentiability.
5. `bernoulli_fisher_rao_threshold_exact`: **Remedy #3b (Exact Threshold Fisher–Rao
   Information for Fast-Sigmoid SNN)** — At threshold `u = 0` (`p(0) = 1/2`,
   `p'(0) = β / 2`), the scalar Bernoulli Fisher–Rao metric equals `β² > 0`.
-/

public section

namespace RiemannianMSAThryRemedies

open Matrix BigOperators Filter Topology

/-! ### Remedy #1: Zero-Ridge Common-Support Subspace Projection -/

/-- **Theorem 1 (Zero-Ridge Subspace Projection Preserves SPD & Exact Conformal Scaling)**:
If `G : ℝ^{m × m}` is symmetric and strictly positive on the subspace spanned by
`Q : ℝ^{m × r}` (`∀ w ≠ 0, (Q *ᵥ w) ⬝ᵥ G *ᵥ (Q *ᵥ w) > 0`), then:
1. `Qᵀ * G * Q` is strictly SPD (`Matrix.PosDef`) with zero ridge (`ε = 0`).
2. Conformal scaling commutes identically: `Qᵀ * (c • G) * Q = c • (Qᵀ * G * Q)`. -/
theorem common_subspace_projection_posDef_and_conformal {m r : ℕ}
    (G : Matrix (Fin m) (Fin m) ℝ) (Q : Matrix (Fin m) (Fin r) ℝ)
    (hSym : Gᵀ = G)
    (hPos : ∀ w : Fin r → ℝ, w ≠ 0 → 0 < dotProduct (Q.mulVec w) (G.mulVec (Q.mulVec w)))
    (c : ℝ) :
    (Qᵀ * G * Q).PosDef ∧
    Qᵀ * (c • G) * Q = c • (Qᵀ * G * Q) := by
  constructor
  · rw [Matrix.posDef_iff_dotProduct_mulVec]
    refine ⟨?_, fun {w} hw => ?_⟩
    · rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial,
        Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
        hSym, Matrix.mul_assoc]
    · simp only [star_trivial]
      have hquad : dotProduct w ((Qᵀ * G * Q).mulVec w) =
          dotProduct (Q.mulVec w) (G.mulVec (Q.mulVec w)) := by
        rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
          Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
      rw [hquad]
      exact hPos w hw
  · rw [Matrix.mul_smul, Matrix.smul_mul]

/-! ### Remedy #2a: Graph-Embedded Input-Time Pullback Metric -/

/-- Graph-embedded Jacobian `J̃ : ℝ^{(N + 1) × (m + 1)}` for `φ̃(p, t) = (φ(p, t), α t)`
with spatial Jacobian `J_p`, temporal velocity `v_t`, and time anchor `α`. -/
def graphAugmentedJacobian {N m : ℕ}
    (Jp : Matrix (Fin N) (Fin m) ℝ) (vt : Fin N → ℝ) (α : ℝ) :
    Matrix (Fin N ⊕ Unit) (Fin m ⊕ Unit) ℝ :=
  Matrix.fromBlocks Jp (Matrix.of fun i _ => vt i) 0 (Matrix.of fun _ _ => α)

/-- **Theorem 2 (Graph-Embedded Input-Time Pullback Metric Is SPD Even at Attractors)**:
Whenever `α ≠ 0` and the spatial Jacobian `J_p` has trivial kernel (`∀ u, J_p *ᵥ u = 0 → u = 0`),
the graph-embedded pullback metric `J̃ᵀ * J̃` is **strictly SPD (`Matrix.PosDef`)** for ANY
temporal velocity `v_t` — including `v_t = 0` at equilibrium attractors! -/
theorem graph_embedding_time_pullback_posDef {N m : ℕ}
    (Jp : Matrix (Fin N) (Fin m) ℝ) (vt : Fin N → ℝ) {α : ℝ}
    (hα : α ≠ 0)
    (hinj : ∀ u : Fin m → ℝ, Jp.mulVec u = 0 → u = 0) :
    ((graphAugmentedJacobian Jp vt α)ᵀ * graphAugmentedJacobian Jp vt α).PosDef := by
  have hHerm :
      ((graphAugmentedJacobian Jp vt α)ᵀ * graphAugmentedJacobian Jp vt α).IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial,
      Matrix.transpose_mul, Matrix.transpose_transpose]
  have hquad : ∀ z : Fin m ⊕ Unit → ℝ,
      dotProduct z (((graphAugmentedJacobian Jp vt α)ᵀ * graphAugmentedJacobian Jp vt α).mulVec z) =
        ∑ k : Fin N ⊕ Unit, (graphAugmentedJacobian Jp vt α |>.mulVec z k) ^ 2 := fun z => by
    rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
    simp [dotProduct, sq]
  rw [Matrix.posDef_iff_dotProduct_mulVec]
  refine ⟨hHerm, fun {z} hz => ?_⟩
  simp only [star_trivial]
  rw [hquad z]
  have hJz_ne : (graphAugmentedJacobian Jp vt α).mulVec z ≠ 0 := by
    intro hzero
    apply hz
    have hbot : (graphAugmentedJacobian Jp vt α).mulVec z (Sum.inr ()) = 0 :=
      congrFun hzero (Sum.inr ())
    have hbot_val : (graphAugmentedJacobian Jp vt α).mulVec z (Sum.inr ()) =
        α * z (Sum.inr ()) := by
      unfold graphAugmentedJacobian
      simp [Matrix.mulVec, dotProduct, Fintype.sum_sum_type]
    rw [hbot_val] at hbot
    have hzr : z (Sum.inr ()) = 0 := (mul_eq_zero.mp hbot).resolve_left hα
    have htop : Jp.mulVec (fun i => z (Sum.inl i)) = 0 := by
      funext i
      have hi := congrFun hzero (Sum.inl i)
      unfold graphAugmentedJacobian at hi
      simp only [Matrix.mulVec, dotProduct, Fintype.sum_sum_type, Matrix.fromBlocks_apply₁₁,
        Matrix.fromBlocks_apply₁₂, Matrix.of_apply, Fintype.sum_unique, hzr, mul_zero,
        add_zero] at hi
      exact hi
    have hzl : (fun i => z (Sum.inl i)) = 0 := hinj _ htop
    funext x
    cases x with
    | inl i => exact congrFun hzl i
    | inr u =>
        cases u
        exact hzr
  have hex : ∃ k : Fin N ⊕ Unit, (graphAugmentedJacobian Jp vt α).mulVec z k ≠ 0 := by
    by_contra hall
    push Not at hall
    exact hJz_ne (funext hall)
  rcases hex with ⟨k₀, hk₀⟩
  exact Finset.sum_pos' (fun k _ => sq_nonneg _) ⟨k₀, Finset.mem_univ k₀, sq_pos_of_ne_zero hk₀⟩

/-! ### Remedy #2b: Input-Driven LNN Pullback Non-Collapse -/

/-- Local exact LNN closed-form flow `h(t)` for calculus differentiation. -/
noncomputable def lnnFlowLocal (τ f A h₀ t : ℝ) : ℝ :=
  (f * A) / (1 / τ + f) +
    (h₀ - (f * A) / (1 / τ + f)) * Real.exp (-((1 / τ + f) * t))

/-- **Theorem 3 (Input-Driven LNN Sensitivity Converges to Strictly Positive Equilibrium)**:
Differentiating the exact LNN trajectory `lnnFlow τ f A h₀ t` with respect to synaptic
drive `A` yields exact sensitivity `(f / (1/τ + f)) * (1 - exp(-(1/τ + f) t))`, which
converges as `t → +∞` to `f / (1/τ + f) > 0` (whenever `τ > 0, f > 0`). -/
theorem lnn_input_driven_attractor_nonvanishing_deriv {τ f h₀ : ℝ}
    (hτ : 0 < τ) (hf : 0 < f) :
    (∀ A t : ℝ, HasDerivAt
      (fun a : ℝ => lnnFlowLocal τ f a h₀ t)
      ((f / (1 / τ + f)) * (1 - Real.exp (-((1 / τ + f) * t)))) A) ∧
    Tendsto
      (fun t : ℝ => (f / (1 / τ + f)) * (1 - Real.exp (-((1 / τ + f) * t))))
      atTop (𝓝 (f / (1 / τ + f))) ∧
    0 < f / (1 / τ + f) := by
  have hrate : 0 < 1 / τ + f := by
    have h1 : 0 < 1 / τ := one_div_pos.mpr hτ
    linarith
  refine ⟨?_, ?_, div_pos hf hrate⟩
  · intro A t
    have hrew : (fun a : ℝ => lnnFlowLocal τ f a h₀ t) =
        (fun a : ℝ =>
          ((f / (1 / τ + f)) * (1 - Real.exp (-((1 / τ + f) * t)))) * a +
            h₀ * Real.exp (-((1 / τ + f) * t))) := by
      funext a
      unfold lnnFlowLocal
      ring
    rw [hrew]
    simpa using ((hasDerivAt_id A).const_mul
      ((f / (1 / τ + f)) * (1 - Real.exp (-((1 / τ + f) * t))))).add_const
      (h₀ * Real.exp (-((1 / τ + f) * t)))
  · have hlin : Tendsto (fun t : ℝ => -((1 / τ + f) * t)) atTop atBot :=
      tendsto_neg_atTop_atBot.comp (Tendsto.const_mul_atTop hrate tendsto_id)
    have hexp : Tendsto (fun t : ℝ => Real.exp (-((1 / τ + f) * t))) atTop (𝓝 0) :=
      Real.tendsto_exp_atBot.comp hlin
    have hsub : Tendsto (fun t : ℝ => 1 - Real.exp (-((1 / τ + f) * t))) atTop (𝓝 1) := by
      simpa using tendsto_const_nhds.sub hexp
    simpa using hsub.const_mul (f / (1 / τ + f))

/-! ### Remedy #3: Bernoulli Fisher–Rao Statistical Manifold Metric for SNN Spikes -/

/-- Multi-channel independent Bernoulli Fisher–Rao metric
`G_FR = J_pᵀ * diag(1 / (p_i * (1 - p_i))) * J_p`. -/
noncomputable def bernoulliFisherRao {N m : ℕ}
    (p : Fin N → ℝ) (Jp : Matrix (Fin N) (Fin m) ℝ) :
    Matrix (Fin m) (Fin m) ℝ :=
  Jpᵀ * Matrix.diagonal (fun i => 1 / (p i * (1 - p i))) * Jp

/-- **Theorem 4 (SNN Bernoulli Fisher–Rao Metric Is Strictly SPD)**:
Whenever every channel firing probability satisfies `0 < p_i < 1` (e.g. Fast-Sigmoid
mollifier `F_β(u_i)`) and the probability Jacobian `J_p` has trivial kernel, the
Fisher–Rao information matrix `G_FR` is strictly SPD (`Matrix.PosDef`). -/
theorem bernoulli_fisher_rao_metric_posDef {N m : ℕ}
    (p : Fin N → ℝ) (Jp : Matrix (Fin N) (Fin m) ℝ)
    (hp0 : ∀ i, 0 < p i) (hp1 : ∀ i, p i < 1)
    (hinj : ∀ v : Fin m → ℝ, Jp.mulVec v = 0 → v = 0) :
    (bernoulliFisherRao p Jp).PosDef := by
  unfold bernoulliFisherRao
  set D := Matrix.diagonal (fun i : Fin N => 1 / (p i * (1 - p i)))
  have hSym : Dᵀ = D := Matrix.diagonal_transpose _
  have hPos : ∀ v : Fin m → ℝ, v ≠ 0 →
      0 < dotProduct (Jp.mulVec v) (D.mulVec (Jp.mulVec v)) := fun v hv => by
    have hquad : dotProduct (Jp.mulVec v) (D.mulVec (Jp.mulVec v)) =
        ∑ i : Fin N, (1 / (p i * (1 - p i))) * (Jp.mulVec v i) ^ 2 := by
      simp only [D, Matrix.mulVec_diagonal, dotProduct]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [hquad]
    have hJv_ne : Jp.mulVec v ≠ 0 := fun h0 => hv (hinj v h0)
    have hex : ∃ i : Fin N, Jp.mulVec v i ≠ 0 := by
      by_contra hall
      push Not at hall
      exact hJv_ne (funext hall)
    rcases hex with ⟨i₀, hi₀⟩
    have hw_pos : ∀ i, 0 < 1 / (p i * (1 - p i)) := fun i =>
      one_div_pos.mpr (mul_pos (hp0 i) (sub_pos.mpr (hp1 i)))
    exact Finset.sum_pos'
      (fun i _ => mul_nonneg (le_of_lt (hw_pos i)) (sq_nonneg _))
      ⟨i₀, Finset.mem_univ i₀, mul_pos (hw_pos i₀) (sq_pos_of_ne_zero hi₀)⟩
  exact (common_subspace_projection_posDef_and_conformal D Jp hSym hPos 1).1

/-- **Theorem 5 (Exact Threshold Bernoulli Fisher–Rao Information for Fast-Sigmoid SNN)**:
At threshold `u = 0`, `p(0) = 1/2` and `p'(0) = β / 2`, yielding exact Fisher–Rao
information `(p'(0))² / (p(0) * (1 - p(0))) = β² > 0`. -/
theorem bernoulli_fisher_rao_threshold_exact {β : ℝ} (hβ : 0 < β) :
    ((β / 2) ^ 2) / ((1 / 2 : ℝ) * (1 - 1 / 2)) = β ^ 2 ∧ 0 < β ^ 2 := by
  constructor
  · ring
  · exact sq_pos_of_pos hβ

end RiemannianMSAThryRemedies
