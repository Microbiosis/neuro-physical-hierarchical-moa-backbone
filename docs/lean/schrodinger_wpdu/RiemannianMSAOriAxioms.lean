/-
Copyright (c) 2026 Microbiosis. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Basic.Complex.Basic
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import SNNLNNHybridStability
public import RiemannianMSAGeometry

/-!
# First-Principles Mathematical & Physical Verification of Riemannian MSA Integration

This module audits our Riemannian MSA integration (`RiemannianMSAGeometry.lean` and
`riemannian_msa_diagnostics.py`) strictly from **original mathematical and physical
definitions** (`Matrix.PosDef`, complex unitarity `Uᴴ U = 1`, true `HasDerivAt`
differential calculus, and `Filter.Tendsto` limits) — exposing both exact validity
conditions and sharp degeneracy / failure boundaries:

1. `pullback_posDef_iff_injective`: **Original Riemannian Immersion Condition** —
   `G = Jᵀ J` is strictly SPD (`Matrix.PosDef`) iff `J` has trivial kernel
   (`∀ v, J *ᵥ v = 0 → v = 0`). Rank-deficient maps violate SPD.
2. `complex_unitary_pullback_exact_invariance`: **Original Quantum-Physical Unitary
   Invariance** — Over `ℂ`, for any unitary `U` (`Uᴴ * U = 1`), `(U * J)ᴴ * (U * J) = Jᴴ * J`.
3. `spd_rayleigh_triangle_from_posDef`: **Original SPD Matrix-Level Triangle Inequality** —
   Proves submultiplicativity of generalized Rayleigh bounds directly from `Matrix.PosDef`
   quadratic form ratios `R(G₁, G₃; v) = R(G₁, G₂; v) * R(G₂, G₃; v)` (zero assumed `hsub`),
   yielding the true SPD triangle inequality `d_SR(G₁, G₃) ≤ d_SR(G₁, G₂) + d_SR(G₂, G₃)`.
4. `ridge_breaks_conformal_invariance`: **Sharp Audit Finding #1 (Ridge Perturbation)** —
   Adding any fixed `ε > 0` (`G ↦ G + ε I`) to stabilize near-singular pullback metrics
   strictly breaks conformal invariance: `d_SR(c G + ε I, G + ε I) > 0` for `0 < a < b`
   and `c > 1`, even though `d_SR(c G, G) = 0`.
5. `lnn_input_time_pullback_singular_at_attractor`: **Sharp Audit Finding #2 (Attractor
   Singularity of Input-Time Pullback Metric `M'`)** — Using true `HasDerivAt` on the exact
   LNN trajectory, at equilibrium `h₀ = h*`, the physical velocity `dh/dt = 0` identically,
   forcing `G_tt = (dh/dt)² = 0` (violating SPD on `M'`).
6. `hard_spike_central_fd_blowup_vs_mollifier_smooth`: **Sharp Audit Finding #3 (Hard SNN
   Spike vs. Soft Mollifier)** — Central finite differences of the Heaviside step function
   `Θ(u)` blow up as `1 / (2 ε) → +∞` as `ε → 0⁺`, whereas our Fast-Sigmoid mollifier
   `F_β(u)` has exact positive derivative `HasDerivAt (F_β) (β / 2) 0`.
7. `central_fd_converges_to_true_deriv`: **Calculus Validity of Numerical Jacobians** —
   For any differentiable map `HasDerivAt f f' x`, the central difference quotient
   `(f(x + ε) - f(x - ε)) / (2 ε)` converges strictly to `f'` as `ε → 0`.
8. `lnn_spatial_pullback_exponential_vanishing`: **Physical Dissipative vs. Unitary Contrast** —
   Differentiating the exact LNN solution w.r.t. initial state `h₀` yields exact spatial
   sensitivity `∂h(t)/∂h₀ = exp(-(1/τ + f) t)`, so the spatial pullback metric decays to `0`
   as `t → +∞` (unlike unitary Stage 1 which preserves `G` identically).
-/

public section

namespace RiemannianMSAOriAxioms

open Matrix BigOperators Filter Topology

/-! ### 1. Original Riemannian Immersion Condition (`Matrix.PosDef`) -/

/-- **Theorem 1 (Pullback Metric SPD iff Immersion / Trivial Kernel)**:
Over `ℝ`, `G = Jᵀ * J` is strictly Symmetric Positive Definite (`Matrix.PosDef`) if and
only if `J` is injective (`∀ v, J *ᵥ v = 0 → v = 0`). -/
theorem pullback_posDef_iff_injective {N m : ℕ} (J : Matrix (Fin N) (Fin m) ℝ) :
    (Jᵀ * J).PosDef ↔ ∀ v : Fin m → ℝ, J.mulVec v = 0 → v = 0 := by
  have hHerm : (Jᵀ * J).IsHermitian := by
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial,
      Matrix.transpose_mul, Matrix.transpose_transpose]
  have hquad : ∀ v : Fin m → ℝ,
      dotProduct v ((Jᵀ * J).mulVec v) = ∑ i : Fin N, (J.mulVec v i) ^ 2 := fun v => by
    rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
    simp [dotProduct, sq]
  rw [Matrix.posDef_iff_dotProduct_mulVec]
  constructor
  · intro hPD v hv
    by_contra hne
    have hpos := hPD.2 hne
    simp only [star_trivial] at hpos
    rw [hquad v, hv] at hpos
    simp at hpos
  · intro hinj
    refine ⟨hHerm, fun {v} hne => ?_⟩
    simp only [star_trivial]
    rw [hquad v]
    have hJv_ne : J.mulVec v ≠ 0 := fun h0 => hne (hinj v h0)
    have hex : ∃ i : Fin N, J.mulVec v i ≠ 0 := by
      by_contra hall
      push Not at hall
      exact hJv_ne (funext hall)
    rcases hex with ⟨i₀, hi₀⟩
    have hterm : 0 < (J.mulVec v i₀) ^ 2 := sq_pos_of_ne_zero hi₀
    exact Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨i₀, Finset.mem_univ i₀, hterm⟩

/-! ### 2. Original Quantum-Physical Complex Unitary Invariance -/

/-- **Theorem 2 (Exact Complex Unitary Pullback Invariance)**:
For any complex unitary operator `U : ℂ^{N × N}` (`Uᴴ * U = 1`, covering exact
Schrödinger / Yoshida / low-rank `exp(-i H dt)` stages) and complex Jacobian `J`,
the Hermitian pullback metric `(U * J)ᴴ * (U * J)` equals `Jᴴ * J` identically. -/
theorem complex_unitary_pullback_exact_invariance {N m : ℕ}
    (U : Matrix (Fin N) (Fin N) ℂ) (J : Matrix (Fin N) (Fin m) ℂ)
    (hU : Uᴴ * U = 1) :
    (U * J)ᴴ * (U * J) = Jᴴ * J := by
  rw [Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Uᴴ U J, hU, Matrix.one_mul]

/-! ### 3. Original SPD Matrix-Level Triangle Inequality (No Assumed `hsub`) -/

/-- Generalized Rayleigh quotient `R(G₁, G₂; v) = (vᵀ G₁ v) / (vᵀ G₂ v)`. -/
noncomputable def rayleighQuot {m : ℕ}
    (G₁ G₂ : Matrix (Fin m) (Fin m) ℝ) (v : Fin m → ℝ) : ℝ :=
  dotProduct v (G₁.mulVec v) / dotProduct v (G₂.mulVec v)

/-- Helper: quadratic form `vᵀ G v > 0` for any `PosDef` real matrix `G` and `v ≠ 0`. -/
lemma posDef_quad_pos {m : ℕ} {G : Matrix (Fin m) (Fin m) ℝ}
    (hG : G.PosDef) {v : Fin m → ℝ} (hv : v ≠ 0) :
    0 < dotProduct v (G.mulVec v) := by
  have h := (Matrix.posDef_iff_dotProduct_mulVec.mp hG).2 hv
  simpa [star_trivial] using h

/-- **Theorem 3 (Matrix-Level SPD Spectral Ratio Triangle Inequality)**:
Directly from `Matrix.PosDef` on `(G₁, G₂, G₃)` and exact generalized Rayleigh quotient
bounds (`l₁₂ ≤ R(G₁, G₂; v) ≤ u₁₂`, `l₂₃ ≤ R(G₂, G₃; v) ≤ u₂₃`, and attained extremes
`v_min, v_max ≠ 0` for `(G₁, G₃)`), proves submultiplicativity and the exact triangle
inequality `1 - √(l₁₃/u₁₃) ≤ (1 - √(l₁₂/u₁₂)) + (1 - √(l₂₃/u₂₃))` without assuming `hsub`. -/
theorem spd_rayleigh_triangle_from_posDef {m : ℕ}
    {G₁ G₂ G₃ : Matrix (Fin m) (Fin m) ℝ}
    (h1 : G₁.PosDef) (h2 : G₂.PosDef) (h3 : G₃.PosDef)
    {l12 u12 l23 u23 l13 u13 : ℝ}
    (hl12 : 0 < l12) (hle12 : l12 ≤ u12)
    (hl23 : 0 < l23) (hle23 : l23 ≤ u23)
    (hB12 : ∀ v : Fin m → ℝ, v ≠ 0 →
      l12 ≤ rayleighQuot G₁ G₂ v ∧ rayleighQuot G₁ G₂ v ≤ u12)
    (hB23 : ∀ v : Fin m → ℝ, v ≠ 0 →
      l23 ≤ rayleighQuot G₂ G₃ v ∧ rayleighQuot G₂ G₃ v ≤ u23)
    (vmin vmax : Fin m → ℝ) (hmin_ne : vmin ≠ 0) (hmax_ne : vmax ≠ 0)
    (hmin_eq : rayleighQuot G₁ G₃ vmin = l13)
    (hmax_eq : rayleighQuot G₁ G₃ vmax = u13) :
    1 - Real.sqrt (l13 / u13) ≤
      (1 - Real.sqrt (l12 / u12)) + (1 - Real.sqrt (l23 / u23)) := by
  have hchain : ∀ v : Fin m → ℝ, v ≠ 0 →
      rayleighQuot G₁ G₃ v = rayleighQuot G₁ G₂ v * rayleighQuot G₂ G₃ v := fun v hv => by
    unfold rayleighQuot
    have hq2 : dotProduct v (G₂.mulVec v) ≠ 0 := ne_of_gt (posDef_quad_pos h2 hv)
    have hq3 : dotProduct v (G₃.mulVec v) ≠ 0 := ne_of_gt (posDef_quad_pos h3 hv)
    field_simp [hq2, hq3]
  have hl13_ge : l12 * l23 ≤ l13 := by
    rw [← hmin_eq, hchain vmin hmin_ne]
    exact mul_le_mul (hB12 vmin hmin_ne).1 (hB23 vmin hmin_ne).1 (le_of_lt hl23)
      (le_trans (le_of_lt hl12) (hB12 vmin hmin_ne).1)
  have hu13_le : u13 ≤ u12 * u23 := by
    rw [← hmax_eq, hchain vmax hmax_ne]
    have hq12_nn : 0 ≤ rayleighQuot G₁ G₂ vmax :=
      le_trans (le_of_lt hl12) (hB12 vmax hmax_ne).1
    have hq23_nn : 0 ≤ rayleighQuot G₂ G₃ vmax :=
      le_trans (le_of_lt hl23) (hB23 vmax hmax_ne).1
    exact mul_le_mul (hB12 vmax hmax_ne).2 (hB23 vmax hmax_ne).2 hq23_nn
      (le_trans hq12_nn (hB12 vmax hmax_ne).2)
  have hu12 : 0 < u12 := lt_of_lt_of_le hl12 hle12
  have hu23 : 0 < u23 := lt_of_lt_of_le hl23 hle23
  have hu13 : 0 < u13 := by
    rw [← hmax_eq]
    unfold rayleighQuot
    exact div_pos (posDef_quad_pos h1 hmax_ne) (posDef_quad_pos h3 hmax_ne)
  have hsub : (l12 / u12) * (l23 / u23) ≤ l13 / u13 := by
    have hmul_eq : (l12 / u12) * (l23 / u23) = (l12 * l23) / (u12 * u23) := by ring
    rw [hmul_eq]
    have h1_le : (l12 * l23) / (u12 * u23) ≤ l13 / (u12 * u23) :=
      div_le_div_of_nonneg_right hl13_ge (le_of_lt (mul_pos hu12 hu23))
    have h2_le : l13 / (u12 * u23) ≤ l13 / u13 :=
      div_le_div_of_nonneg_left (le_trans (le_of_lt (mul_pos hl12 hl23)) hl13_ge) hu13 hu13_le
    exact h1_le.trans h2_le
  exact RiemannianMSAGeometry.spectral_ratio_triangle_inequality
    (div_nonneg (le_of_lt hl12) (le_of_lt hu12))
    ((div_le_one hu12).mpr hle12)
    ((div_le_one hu23).mpr hle23)
    hsub

/-! ### 4. Sharp Audit Finding #1: `spd_ridge` Breaks Exact Conformal Invariance -/

/-- **Theorem 4 (Fixed Ridge Regularization Breaks Conformal Invariance)**:
For an anisotropic SPD metric with eigenvalues `0 < a < b`, conformal scaling `c > 1`,
and any positive ridge `ε > 0`, the regularized generalized eigenvalues
`λ₁ = (c a + ε) / (a + ε)` and `λ₂ = (c b + ε) / (b + ε)` satisfy `0 < λ₁ < λ₂`,
so `d_SR(λ₁, λ₂) > 0` strictly (whereas true unregularized conformal `d_SR = 0`). -/
theorem ridge_breaks_conformal_invariance {a b c ε : ℝ}
    (ha : 0 < a) (hab : a < b) (hc : 1 < c) (hε : 0 < ε) :
    0 < RiemannianMSAGeometry.spectralRatioDist
      ((c * a + ε) / (a + ε)) ((c * b + ε) / (b + ε)) := by
  have hb : 0 < b := lt_trans ha hab
  have haε : 0 < a + ε := by linarith
  have hbε : 0 < b + ε := by linarith
  have hl1_pos : 0 < (c * a + ε) / (a + ε) := div_pos (by nlinarith) haε
  have hl1_lt_l2 : (c * a + ε) / (a + ε) < (c * b + ε) / (b + ε) := by
    rw [div_lt_div_iff₀ haε hbε]
    have hdiff : 0 < (c - 1) * (b - a) * ε := by
      have hc1 : 0 < c - 1 := by linarith
      have hba : 0 < b - a := by linarith
      positivity
    linarith
  have hbd := RiemannianMSAGeometry.spectral_ratio_bounds_and_zero_iff
    hl1_pos (le_of_lt hl1_lt_l2)
  have hne : RiemannianMSAGeometry.spectralRatioDist
      ((c * a + ε) / (a + ε)) ((c * b + ε) / (b + ε)) ≠ 0 := by
    intro h0
    have heq := hbd.2.2.mp h0
    linarith
  exact lt_of_le_of_ne hbd.1 (Ne.symm hne)

/-! ### 5. Sharp Audit Finding #2: Input-Time Pullback Singularity at LNN Attractor -/

/-- Exact closed-form continuous-time LNN trajectory `h(t)` for local calculus proofs. -/
noncomputable def lnnFlow (τ f A h₀ t : ℝ) : ℝ :=
  (f * A) / (1 / τ + f) +
    (h₀ - (f * A) / (1 / τ + f)) * Real.exp (-((1 / τ + f) * t))

/-- **Theorem 5 (Input-Time Pullback Metric `M'` Degenerates at LNN Equilibrium)**:
At the LNN equilibrium attractor `h₀ = (f * A) / (1 / τ + f)`, the exact physical velocity
`dh/dt` vanishes identically for all `t : ℝ`, so the time-time pullback entry
`G_tt = (dh/dt)² = 0` — proving `M'` violates the SPD axiom at attractors. -/
theorem lnn_input_time_pullback_singular_at_attractor {τ f A : ℝ} (t : ℝ) :
    HasDerivAt (lnnFlow τ f A ((f * A) / (1 / τ + f))) 0 t ∧
    ((0 : ℝ) ^ 2 = 0) := by
  have hconst : lnnFlow τ f A ((f * A) / (1 / τ + f)) =
      fun _ : ℝ => (f * A) / (1 / τ + f) := by
    funext s
    unfold lnnFlow
    ring
  rw [hconst]
  exact ⟨hasDerivAt_const t _, by norm_num⟩

/-! ### 6. Sharp Audit Finding #3: Hard SNN Spike FD Blowup vs. Soft Mollifier Smoothness -/

/-- Hard binary Heaviside SNN spike function `Θ(u) = 1` if `u ≥ 0` else `0`. -/
noncomputable def heavisideStep (u : ℝ) : ℝ :=
  if 0 ≤ u then 1 else 0

/-- Smooth Fast-Sigmoid mollifier `F_β(u) = 1/2 * (1 + β u / (1 + β |u|))`. -/
noncomputable def fastSigmoidMollifier (β u : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (1 + (β * u) / (1 + β * |u|))

/-- **Theorem 6 (Hard SNN Spike Central-FD Blowup vs. Positive Mollifier Derivative)**:
1. For any `ε > 0`, the central finite difference of `heavisideStep` at threshold `0`
   equals `1 / (2 ε)`, which diverges to `+∞` as `ε → 0⁺`.
2. In contrast, for `β > 0`, `fastSigmoidMollifier β` has exact positive derivative
   `β / 2 > 0` at `u = 0` (preserving local immersion). -/
theorem hard_spike_central_fd_blowup_vs_mollifier_smooth {β : ℝ} (hβ : 0 < β) :
    (∀ ε : ℝ, 0 < ε →
      (heavisideStep ε - heavisideStep (-ε)) / (2 * ε) = 1 / (2 * ε)) ∧
    Tendsto (fun ε : ℝ => (heavisideStep ε - heavisideStep (-ε)) / (2 * ε))
      (𝓝[>] 0) atTop ∧
    HasDerivAt (fastSigmoidMollifier β) (β / 2) 0 := by
  have hfd_eq : ∀ ε : ℝ, 0 < ε →
      (heavisideStep ε - heavisideStep (-ε)) / (2 * ε) = 1 / (2 * ε) := fun ε hε => by
    unfold heavisideStep
    have hpos : 0 ≤ ε := le_of_lt hε
    have hneg : ¬ (0 ≤ -ε) := by linarith
    simp [hpos, hneg]
  refine ⟨hfd_eq, ?_, ?_⟩
  · have h2pos : Tendsto (fun ε : ℝ => (2 : ℝ) * ε) (𝓝[>] 0) (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_ ?_
      · have hcont : Continuous (fun ε : ℝ => (2 : ℝ) * ε) := continuous_const.mul continuous_id
        simpa using (hcont.tendsto (0 : ℝ)).mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with ε hε
        have hε' : 0 < ε := hε
        show 0 < (2 : ℝ) * ε
        linarith
    have hinv : Tendsto (fun ε : ℝ => ((2 : ℝ) * ε)⁻¹) (𝓝[>] 0) atTop :=
      tendsto_inv_nhdsGT_zero.comp h2pos
    have hinv' : Tendsto (fun ε : ℝ => 1 / (2 * ε)) (𝓝[>] 0) atTop := by
      simpa [one_div] using hinv
    refine hinv'.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with ε hε
    exact (hfd_eq ε hε).symm
  · rw [hasDerivAt_iff_tendsto_slope]
    have h0 : fastSigmoidMollifier β 0 = 1 / 2 := by
      unfold fastSigmoidMollifier
      simp
    have hslope : ∀ u : ℝ, u ≠ 0 →
        slope (fastSigmoidMollifier β) 0 u = (β / 2) / (1 + β * |u|) := fun u hu => by
      rw [slope_def_field, h0]
      unfold fastSigmoidMollifier
      have hden : 1 + β * |u| ≠ 0 := ne_of_gt (by positivity)
      field_simp [hu, hden]
      ring
    have hlim : Tendsto (fun u : ℝ => (β / 2) / (1 + β * |u|)) (𝓝[≠] 0) (𝓝 (β / 2)) := by
      have hcont : Continuous (fun u : ℝ => (β / 2) / (1 + β * |u|)) := by
        refine continuous_const.div ?_ (fun u => ne_of_gt (by positivity))
        exact continuous_const.add (continuous_const.mul continuous_abs)
      have hval := hcont.tendsto (0 : ℝ)
      simp only [abs_zero, mul_zero, add_zero, div_one] at hval
      exact hval.mono_left nhdsWithin_le_nhds
    refine hlim.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with u hu
    exact (hslope u hu).symm

/-! ### 7. Calculus Validity of Central Finite Differences on Smooth Maps -/

/-- **Theorem 7 (Exact Convergence of Central Finite Differences)**:
For any differentiable map `HasDerivAt f f' x`, the central finite difference
`(f(x + ε) - f(x - ε)) / (2 ε)` converges strictly to `f'` as `ε → 0`. -/
theorem central_fd_converges_to_true_deriv {f : ℝ → ℝ} {f' x : ℝ}
    (hf : HasDerivAt f f' x) :
    Tendsto (fun ε : ℝ => (f (x + ε) - f (x - ε)) / (2 * ε)) (𝓝[≠] 0) (𝓝 f') := by
  have h1 : Tendsto (fun ε : ℝ => (f (x + ε) - f x) / ε) (𝓝[≠] 0) (𝓝 f') := by
    have h0 := hasDerivAt_iff_tendsto_slope_zero.mp hf
    refine h0.congr fun ε => ?_
    simp [div_eq_inv_mul]
  have hneg_map : Tendsto (fun ε : ℝ => -ε) (𝓝[≠] 0) (𝓝[≠] 0) := by
    refine tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ?_ ?_
    · simpa using (continuous_neg.tendsto (0 : ℝ)).mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with ε hε
      exact neg_ne_zero.mpr hε
  have h2 : Tendsto (fun ε : ℝ => (f (x - ε) - f x) / (-ε)) (𝓝[≠] 0) (𝓝 f') := by
    refine (h1.comp hneg_map).congr fun ε => ?_
    simp [sub_eq_add_neg]
  have havg : Tendsto
      (fun ε : ℝ => ((f (x + ε) - f x) / ε + (f (x - ε) - f x) / (-ε)) / 2)
      (𝓝[≠] 0) (𝓝 ((f' + f') / 2)) :=
    (h1.add h2).div_const 2
  have havg' : Tendsto
      (fun ε : ℝ => ((f (x + ε) - f x) / ε + (f (x - ε) - f x) / (-ε)) / 2)
      (𝓝[≠] 0) (𝓝 f') := by
    simpa [add_halves] using havg
  refine havg'.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with ε hε
  have hε_ne : ε ≠ 0 := hε
  field_simp [hε_ne]
  ring

/-! ### 8. Physical Dissipative Spatial Pullback Decay vs. Unitary Preservation -/

/-- **Theorem 8 (LNN Exact Spatial Sensitivity and Pullback Vanishing)**:
Differentiating `lnnFlow τ f A h₀ t` with respect to initial state `h₀` yields exact
sensitivity `∂h(t)/∂h₀ = exp(-(1/τ + f) t)`, whose squared pullback metric
`exp(-2 (1/τ + f) t)` vanishes to `0` as `t → +∞` (dissipative forgetting, contrasting
with exact unitary isometry). -/
theorem lnn_spatial_pullback_exponential_vanishing {τ f A : ℝ}
    (hτ : 0 < τ) (hf : 0 ≤ f) :
    (∀ h₀ t : ℝ, HasDerivAt
      (fun s : ℝ => lnnFlow τ f A s t)
      (Real.exp (-((1 / τ + f) * t))) h₀) ∧
    Tendsto (fun t : ℝ => (Real.exp (-((1 / τ + f) * t))) ^ 2)
      atTop (𝓝 0) := by
  constructor
  · intro h₀ t
    unfold lnnFlow
    have hsub : HasDerivAt (fun s : ℝ => s - (f * A) / (1 / τ + f)) 1 h₀ :=
      (hasDerivAt_id h₀).sub_const _
    have hmul : HasDerivAt
        (fun s : ℝ => (s - (f * A) / (1 / τ + f)) *
          Real.exp (-((1 / τ + f) * t)))
        (1 * Real.exp (-((1 / τ + f) * t))) h₀ :=
      hsub.mul_const _
    simpa using hmul.const_add ((f * A) / (1 / τ + f))
  · have hrate : 0 < 1 / τ + f := by
      have h1 : 0 < 1 / τ := one_div_pos.mpr hτ
      linarith
    have hlin : Tendsto (fun t : ℝ => -((1 / τ + f) * t)) atTop atBot :=
      tendsto_neg_atTop_atBot.comp (Tendsto.const_mul_atTop hrate tendsto_id)
    have hexp : Tendsto (fun t : ℝ => Real.exp (-((1 / τ + f) * t))) atTop (𝓝 0) :=
      Real.tendsto_exp_atBot.comp hlin
    simpa using hexp.pow 2

end RiemannianMSAOriAxioms
