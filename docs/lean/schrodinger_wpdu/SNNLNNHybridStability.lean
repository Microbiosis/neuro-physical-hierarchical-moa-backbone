/-
Copyright (c) 2026 Microbiosis. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import SchrodingerWPDUMathlib
public import HybridInterleavedFeasibility
public import NonIdealizedErrorBounds

/-!
# Formal Verification of SNN–LNN Coupled Bounded Attractor and Event-Triggered Stability

This module formally verifies the dynamical invariants and hard stability boundaries
of a hybrid Spiking Neural Network (SNN) + Liquid Neural Network (LNN / LTC-CfC)
coupled system:

### Part 1: LNN Continuous-Time Dynamics and Bounded Attractor
1. `lnn_effective_time_constant_bounds`: For `τ > 0` and `0 ≤ f ≤ f_max`, the
   input-dependent liquid time constant `τ_eff = τ / (1 + τ f)` satisfies strict
   two-sided bounds `τ / (1 + τ f_max) ≤ τ_eff ≤ τ` and `0 < τ_eff`.
2. `lnn_exact_ode_and_attractor_limit`: The closed-form LNN trajectory
   `h(t) = h* + (h₀ - h*) exp(-(1/τ + f) t)` satisfies the exact classical LTC ODE
   `HasDerivAt h (-(1/τ + f) * h t + f * A) t` everywhere and converges strictly to
   the attractor `h* = f A / (1/τ + f)` as `t → +∞`.
3. `lnn_bounded_attractor_invariant_box`: For any `τ > 0`, `f ≥ 0`, `t ≥ 0`, and
   box radius `R ≥ |A|`, `|h₀| ≤ R` implies `|h(t)| ≤ R` (forward-invariant bounded
   attractor box).

### Part 2: Event-Triggered SNN–LNN Switching Stability
4. `event_triggered_silent_contraction`: During SNN silent intervals (`f = 0`),
   pure analytical relaxation satisfies `|exp(-dt / τ) * h| ≤ |h|`, with strict
   contraction whenever `dt > 0` and `h ≠ 0`.
5. `event_triggered_single_step_invariant`: For ANY event gate `g ∈ [0, 1]`
   (covering both hard binary SNN spikes `g ∈ {0, 1}` and smooth mollifier gates
   `g = F_β(u) ∈ (0, 1)`), any `τ > 0`, `f ≥ 0`, `dt ≥ 0`, and `|A| ≤ R`,
   `|h| ≤ R` implies `|h_next| ≤ R`.
6. `event_triggered_arbitrary_horizon_stability`: By induction on `K : ℕ`, any
   time-varying sequence of event gates `g_k ∈ [0, 1]`, conductances `f_k ≥ 0`,
   potentials `|A_k| ≤ R`, and steps `dt_k ≥ 0` preserves `|h_K| ≤ R` for all `K`
   (global arbitrary-horizon stability under arbitrary switching).

### Part 3: Coupled SNN Membrane, Doubly-Stochastic Mixing, and Deep `ℓ²` Stability
7. `snn_membrane_reset_bounded_lyapunov`: Leaky SNN membrane integration with
   bounded drive `|u| ≤ R` and threshold reset `0 ≤ θ ≤ 2 R` preserves `|v'| ≤ R`
   across both subthreshold and spiking regimes.
8. `coupled_snn_lnn_multichannel_l2_contraction`: Composing any doubly-stochastic
   mixing matrix `M` (`B_3` / Butterfly) with convex SNN–LNN gating `γ ∈ [0, 1]`
   satisfies `∑_i y_i² ≤ (1 - γ) ∑_i h_i² + γ ∑_i v_i² ≤ max(‖h‖₂², ‖v‖₂²)`.
9. `coupled_snn_lnn_k_layer_l2_stability`: By induction on depth `K : ℕ`, stacking
   `K` coupled SNN–LNN layers preserves global `ℓ²` energy `‖x^(K)‖₂² ≤ ‖x^(0)‖₂²`.

### Part 4: Sharp Instability Boundary (Mandatory Decoupling Outside Negative Steps)
10. `lnn_negative_step_attractor_blowup`: Running LNN relaxation under any negative
    time step `dt < 0` (e.g. Yoshida's `w₀ < 0`) strictly amplifies any non-zero
    deviation from the attractor: `|h(dt) - h*| > |h₀ - h*|`.
-/

public section

namespace SNNLNNHybridStability

open Matrix BigOperators Filter Topology

/-! ### Part 1: LNN Continuous-Time Dynamics and Bounded Attractor -/

/-- Effective liquid time constant `τ_eff(τ, f) = τ / (1 + τ * f)`. -/
noncomputable def liquidTauEff (τ f : ℝ) : ℝ :=
  τ / (1 + τ * f)

/-- Effective relaxation rate `α(τ, f) = 1 / τ + f`. -/
noncomputable def liquidRate (τ f : ℝ) : ℝ :=
  1 / τ + f

/-- Exact LNN equilibrium attractor `h*(τ, f, A) = (f * A) / (1 / τ + f)`. -/
noncomputable def liquidAttractor (τ f A : ℝ) : ℝ :=
  (f * A) / liquidRate τ f

/-- Exact closed-form continuous-time LNN trajectory `h(t)`. -/
noncomputable def liquidTrajectory (τ f A h₀ t : ℝ) : ℝ :=
  liquidAttractor τ f A +
    (h₀ - liquidAttractor τ f A) * Real.exp (-(liquidRate τ f * t))

/-- Helper: `liquidRate τ f > 0` whenever `τ > 0` and `f ≥ 0`. -/
lemma liquidRate_pos {τ f : ℝ} (hτ : 0 < τ) (hf : 0 ≤ f) :
    0 < liquidRate τ f := by
  unfold liquidRate
  have h1 : 0 < 1 / τ := one_div_pos.mpr hτ
  linarith

/-- Helper: `|liquidAttractor τ f A| ≤ |A|` whenever `τ > 0` and `f ≥ 0`. -/
lemma abs_liquidAttractor_le {τ f A : ℝ} (hτ : 0 < τ) (hf : 0 ≤ f) :
    |liquidAttractor τ f A| ≤ |A| := by
  unfold liquidAttractor liquidRate
  have hrate : 0 < 1 / τ + f := by
    have h1 : 0 < 1 / τ := one_div_pos.mpr hτ
    linarith
  have hle : f ≤ 1 / τ + f := by
    have h1 : 0 < 1 / τ := one_div_pos.mpr hτ
    linarith
  rw [abs_div, abs_mul, abs_of_nonneg hf, abs_of_pos hrate]
  rw [div_le_iff₀ hrate]
  have hA : 0 ≤ |A| := abs_nonneg A
  nlinarith

/-- **Theorem 1 (Liquid Time-Constant Two-Sided Bounds)**:
For `τ > 0` and bounded input conductance `0 ≤ f ≤ f_max`, the adaptive liquid
time constant satisfies `0 < τ / (1 + τ f_max) ≤ τ_eff ≤ τ`. -/
theorem lnn_effective_time_constant_bounds {τ f f_max : ℝ}
    (hτ : 0 < τ) (hf : 0 ≤ f) (hf_max : f ≤ f_max) :
    0 < liquidTauEff τ f ∧
    τ / (1 + τ * f_max) ≤ liquidTauEff τ f ∧
    liquidTauEff τ f ≤ τ := by
  unfold liquidTauEff
  have hden : 0 < 1 + τ * f := by nlinarith
  have hden_max : 0 < 1 + τ * f_max := by nlinarith
  have hden_le : 1 + τ * f ≤ 1 + τ * f_max := by nlinarith
  have hden_ge1 : 1 ≤ 1 + τ * f := by nlinarith
  refine ⟨div_pos hτ hden, ?_, ?_⟩
  · exact div_le_div_of_nonneg_left (le_of_lt hτ) hden hden_le
  · rw [div_le_iff₀ hden]
    nlinarith

/-- **Theorem 2 (Exact LNN ODE and Exponential Attractor Convergence)**:
The closed-form trajectory `h(t)` satisfies the exact classical LTC ODE
`dh/dt = -(1/τ + f) h(t) + f A` at every `t : ℝ`, and converges strictly to
`h*` as `t → +∞` whenever `τ > 0` and `f ≥ 0`. -/
theorem lnn_exact_ode_and_attractor_limit {τ f A h₀ : ℝ}
    (hτ : 0 < τ) (hf : 0 ≤ f) :
    (∀ t : ℝ, HasDerivAt (liquidTrajectory τ f A h₀)
      (-(liquidRate τ f) * liquidTrajectory τ f A h₀ t + f * A) t) ∧
    Tendsto (liquidTrajectory τ f A h₀) atTop (𝓝 (liquidAttractor τ f A)) := by
  have hrate_pos : 0 < liquidRate τ f := liquidRate_pos hτ hf
  have hrate_ne : liquidRate τ f ≠ 0 := ne_of_gt hrate_pos
  constructor
  · intro t
    unfold liquidTrajectory
    have hlin : HasDerivAt (fun s : ℝ => -(liquidRate τ f * s)) (-(liquidRate τ f)) t := by
      have h1 : HasDerivAt (fun s : ℝ => liquidRate τ f * s) (liquidRate τ f) t := by
        simpa using (hasDerivAt_id t).const_mul (liquidRate τ f)
      exact h1.neg
    have hexp : HasDerivAt (fun s : ℝ => Real.exp (-(liquidRate τ f * s)))
        (Real.exp (-(liquidRate τ f * t)) * (-(liquidRate τ f))) t :=
      hlin.exp
    have hmul := hexp.const_mul (h₀ - liquidAttractor τ f A)
    have hadd := hmul.const_add (liquidAttractor τ f A)
    have hEq :
        (h₀ - liquidAttractor τ f A) *
          (Real.exp (-(liquidRate τ f * t)) * -(liquidRate τ f)) =
        -(liquidRate τ f) *
          (liquidAttractor τ f A +
            (h₀ - liquidAttractor τ f A) * Real.exp (-(liquidRate τ f * t))) +
          f * A := by
      have hattr : liquidRate τ f * liquidAttractor τ f A = f * A := by
        unfold liquidAttractor
        field_simp [hrate_ne]
      linarith
    rwa [hEq] at hadd
  · unfold liquidTrajectory
    have hlin : Tendsto (fun s : ℝ => -(liquidRate τ f * s)) atTop atBot := by
      have hpos : Tendsto (fun s : ℝ => liquidRate τ f * s) atTop atTop :=
        Tendsto.const_mul_atTop hrate_pos tendsto_id
      exact tendsto_neg_atTop_atBot.comp hpos
    have hexp : Tendsto (fun s : ℝ => Real.exp (-(liquidRate τ f * s))) atTop (𝓝 0) :=
      Real.tendsto_exp_atBot.comp hlin
    have hmul := hexp.const_mul (h₀ - liquidAttractor τ f A)
    simpa using hmul.const_add (liquidAttractor τ f A)

/-- **Theorem 3 (Forward-Invariant Bounded Attractor Box)**:
For any `τ > 0`, `f ≥ 0`, `t ≥ 0`, and box radius `R ≥ |A|`, if `|h₀| ≤ R` then
`|h(t)| ≤ R`. Thus LNN trajectories never escape `[-R, R]` regardless of input
conductance magnitude `f ≥ 0`. -/
theorem lnn_bounded_attractor_invariant_box {τ f A h₀ t R : ℝ}
    (hτ : 0 < τ) (hf : 0 ≤ f) (ht : 0 ≤ t)
    (hA : |A| ≤ R) (hh₀ : |h₀| ≤ R) :
    |liquidTrajectory τ f A h₀ t| ≤ R := by
  have hrate : 0 < liquidRate τ f := liquidRate_pos hτ hf
  have hE_pos : 0 < Real.exp (-(liquidRate τ f * t)) := Real.exp_pos _
  have hE_le1 : Real.exp (-(liquidRate τ f * t)) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    nlinarith
  have hattr : |liquidAttractor τ f A| ≤ R :=
    (abs_liquidAttractor_le hτ hf).trans hA
  set e := Real.exp (-(liquidRate τ f * t))
  have hrew : liquidTrajectory τ f A h₀ t =
      (1 - e) * liquidAttractor τ f A + e * h₀ := by
    unfold liquidTrajectory
    ring
  rw [hrew]
  calc |(1 - e) * liquidAttractor τ f A + e * h₀|
      ≤ |(1 - e) * liquidAttractor τ f A| + |e * h₀| := abs_add_le _ _
    _ = (1 - e) * |liquidAttractor τ f A| + e * |h₀| := by
        rw [abs_mul, abs_mul, abs_of_nonneg (by linarith), abs_of_pos hE_pos]
    _ ≤ (1 - e) * R + e * R := by
        have h1 : (1 - e) * |liquidAttractor τ f A| ≤ (1 - e) * R :=
          mul_le_mul_of_nonneg_left hattr (by linarith)
        have h2 : e * |h₀| ≤ e * R :=
          mul_le_mul_of_nonneg_left hh₀ (le_of_lt hE_pos)
        linarith
    _ = R := by ring

/-! ### Part 2: Event-Triggered SNN–LNN Switching Stability -/

/-- Event-triggered SNN–LNN single step with gate `g ∈ [0, 1]`.
When `g = 0` (silent), applies pure analytical relaxation `exp(-dt/τ) * h`;
when `g = 1` (spike), applies full LNN liquid update `liquidTrajectory τ f A h dt`. -/
noncomputable def eventTriggeredStep (τ f A dt g h : ℝ) : ℝ :=
  (1 - g) * (Real.exp (-(dt / τ)) * h) + g * liquidTrajectory τ f A h dt

/-- **Theorem 4 (Silent-Regime Contraction)**:
During SNN silent intervals (`f = 0`), pure analytical decay satisfies
`|exp(-dt / τ) * h| ≤ |h|`, and strictly contracts whenever `dt > 0` and `h ≠ 0`. -/
theorem event_triggered_silent_contraction {τ dt h : ℝ}
    (hτ : 0 < τ) (hdt : 0 ≤ dt) :
    |Real.exp (-(dt / τ)) * h| ≤ |h| ∧
    (0 < dt → h ≠ 0 → |Real.exp (-(dt / τ)) * h| < |h|) := by
  have he_pos : 0 < Real.exp (-(dt / τ)) := Real.exp_pos _
  have he_le1 : Real.exp (-(dt / τ)) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    have hdiv : 0 ≤ dt / τ := div_nonneg hdt (le_of_lt hτ)
    linarith
  rw [abs_mul, abs_of_pos he_pos]
  constructor
  · have hh : 0 ≤ |h| := abs_nonneg h
    nlinarith
  · intro hdt_pos hh_ne
    have hdiv_pos : 0 < dt / τ := div_pos hdt_pos hτ
    have he_lt1 : Real.exp (-(dt / τ)) < 1 := by
      rw [Real.exp_lt_one_iff]
      linarith
    have hh_pos : 0 < |h| := abs_pos.mpr hh_ne
    nlinarith

/-- **Theorem 5 (Event-Triggered Single-Step Invariant Box)**:
For ANY event gate `g ∈ [0, 1]` (hard binary SNN spike or soft mollifier gate),
`τ > 0`, `f ≥ 0`, `dt ≥ 0`, and `|A| ≤ R`, if `|h| ≤ R` then
`|eventTriggeredStep τ f A dt g h| ≤ R`. -/
theorem event_triggered_single_step_invariant {τ f A dt g h R : ℝ}
    (hτ : 0 < τ) (hf : 0 ≤ f) (hdt : 0 ≤ dt)
    (hg0 : 0 ≤ g) (hg1 : g ≤ 1)
    (hA : |A| ≤ R) (hh : |h| ≤ R) :
    |eventTriggeredStep τ f A dt g h| ≤ R := by
  unfold eventTriggeredStep
  have hsil : |Real.exp (-(dt / τ)) * h| ≤ R :=
    (event_triggered_silent_contraction hτ hdt).1.trans hh
  have hact : |liquidTrajectory τ f A h dt| ≤ R :=
    lnn_bounded_attractor_invariant_box hτ hf hdt hA hh
  calc |(1 - g) * (Real.exp (-(dt / τ)) * h) + g * liquidTrajectory τ f A h dt|
      ≤ |(1 - g) * (Real.exp (-(dt / τ)) * h)| + |g * liquidTrajectory τ f A h dt| :=
        abs_add_le _ _
    _ = (1 - g) * |Real.exp (-(dt / τ)) * h| + g * |liquidTrajectory τ f A h dt| := by
        rw [abs_mul (1 - g), abs_mul g, abs_of_nonneg (by linarith), abs_of_nonneg hg0]
    _ ≤ (1 - g) * R + g * R := by
        have h1 : (1 - g) * |Real.exp (-(dt / τ)) * h| ≤ (1 - g) * R :=
          mul_le_mul_of_nonneg_left hsil (by linarith)
        have h2 : g * |liquidTrajectory τ f A h dt| ≤ g * R :=
          mul_le_mul_of_nonneg_left hact hg0
        linarith
    _ = R := by ring

/-- Recursive `K`-step event-triggered SNN–LNN trajectory with time-varying
parameters `(τ_k, f_k, A_k, dt_k, g_k)`. -/
noncomputable def eventTriggeredRollout
    (τ f A dt g : ℕ → ℝ) (h₀ : ℝ) : ℕ → ℝ
  | 0 => h₀
  | k + 1 => eventTriggeredStep (τ k) (f k) (A k) (dt k) (g k)
      (eventTriggeredRollout τ f A dt g h₀ k)

/-- **Theorem 6 (Arbitrary-Horizon Event-Triggered Switching Stability)**:
Under ANY time-varying sequence of event gates `g_k ∈ [0, 1]`, conductances
`f_k ≥ 0`, time constants `τ_k > 0`, steps `dt_k ≥ 0`, and bounded potentials
`|A_k| ≤ R`, the coupled trajectory remains strictly inside `[-R, R]` at every
step `K : ℕ` (zero switching instability or chattering divergence). -/
theorem event_triggered_arbitrary_horizon_stability
    (τ f A dt g : ℕ → ℝ) (h₀ R : ℝ)
    (hτ : ∀ k, 0 < τ k) (hf : ∀ k, 0 ≤ f k) (hdt : ∀ k, 0 ≤ dt k)
    (hg0 : ∀ k, 0 ≤ g k) (hg1 : ∀ k, g k ≤ 1)
    (hA : ∀ k, |A k| ≤ R) (hh₀ : |h₀| ≤ R) :
    ∀ K : ℕ, |eventTriggeredRollout τ f A dt g h₀ K| ≤ R := by
  intro K
  induction K with
  | zero => exact hh₀
  | succ k ih =>
      simp only [eventTriggeredRollout]
      exact event_triggered_single_step_invariant
        (hτ k) (hf k) (hdt k) (hg0 k) (hg1 k) (hA k) ih

/-! ### Part 3: Coupled SNN Membrane, Doubly-Stochastic Mixing, and Deep `ℓ²` Stability -/

/-- **Theorem 7 (Leaky SNN Membrane with Spike Reset Boundedness)**:
For leak `λ ∈ [0, 1]`, bounded LNN synaptic drive `|u| ≤ R`, membrane state
`|v| ≤ R`, and threshold `0 ≤ θ ≤ 2 R`:
1. Without spike (`s = 0`), `|λ v + (1 - λ) u| ≤ R`.
2. With spike reset (`s = 1`, triggered when `λ v + (1 - λ) u ≥ θ`),
   `|λ v + (1 - λ) u - θ| ≤ R`. -/
theorem snn_membrane_reset_bounded_lyapunov {lam v u θ R : ℝ}
    (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1)
    (hv : |v| ≤ R) (hu : |u| ≤ R) (hθ0 : 0 ≤ θ) (hθ2 : θ ≤ 2 * R) :
    |lam * v + (1 - lam) * u| ≤ R ∧
    (θ ≤ lam * v + (1 - lam) * u → |lam * v + (1 - lam) * u - θ| ≤ R) := by
  have hpre : |lam * v + (1 - lam) * u| ≤ R := by
    calc |lam * v + (1 - lam) * u|
        ≤ |lam * v| + |(1 - lam) * u| := abs_add_le _ _
      _ = lam * |v| + (1 - lam) * |u| := by
          have h1m : 0 ≤ 1 - lam := by linarith
          rw [abs_mul lam v, abs_mul (1 - lam) u, abs_of_nonneg hlam0, abs_of_nonneg h1m]
      _ ≤ lam * R + (1 - lam) * R := by
          have h1 : lam * |v| ≤ lam * R := mul_le_mul_of_nonneg_left hv hlam0
          have h2 : (1 - lam) * |u| ≤ (1 - lam) * R :=
            mul_le_mul_of_nonneg_left hu (by linarith)
          linarith
      _ = R := by ring
  refine ⟨hpre, fun hfire => ?_⟩
  have hupper : lam * v + (1 - lam) * u ≤ R := (abs_le.mp hpre).2
  rw [abs_le]
  constructor <;> linarith

/-- **Theorem 8 (Multichannel Doubly-Stochastic SNN–LNN Fusion `ℓ²` Contraction)**:
Mixing the LNN vector `h` via any doubly-stochastic matrix `M` (e.g. `B_3` or
Butterfly cascade) and fusing with SNN vector `v` via convex gate `γ ∈ [0, 1]`
satisfies exact `ℓ²` energy contraction bounded by `max(‖h‖₂², ‖v‖₂²)`. -/
theorem coupled_snn_lnn_multichannel_l2_contraction {N : ℕ}
    (M : Matrix (Fin N) (Fin N) ℝ)
    (hDS : SchrodingerWPDUMathlib.DoublyStochastic N M)
    (γ : ℝ) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1)
    (h v : Fin N → ℝ) :
    ∑ i : Fin N, ((1 - γ) * M.mulVec h i + γ * v i) ^ 2 ≤
      (1 - γ) * (∑ j : Fin N, (h j) ^ 2) + γ * (∑ j : Fin N, (v j) ^ 2) ∧
    ∑ i : Fin N, ((1 - γ) * M.mulVec h i + γ * v i) ^ 2 ≤
      max (∑ j : Fin N, (h j) ^ 2) (∑ j : Fin N, (v j) ^ 2) := by
  have hRow : HybridInterleavedFeasibility.RowStochastic N M :=
    ⟨hDS.nonneg, hDS.row_sum⟩
  have hCol : ∀ j : Fin N, ∑ i : Fin N, M i j ≤ 1 + 0 := fun j => by
    rw [add_zero]
    exact le_of_eq (hDS.col_sum j)
  have hM_l2 : ∑ i : Fin N, (M.mulVec h i) ^ 2 ≤ ∑ j : Fin N, (h j) ^ 2 := by
    simpa using NonIdealizedErrorBounds.finite_step_sinkhorn_l2_bound hRow 0 hCol h
  have hpt : ∀ i : Fin N,
      ((1 - γ) * M.mulVec h i + γ * v i) ^ 2 ≤
        (1 - γ) * (M.mulVec h i) ^ 2 + γ * (v i) ^ 2 := fun i => by
    have hsq : 0 ≤ γ * (1 - γ) * (M.mulVec h i - v i) ^ 2 := by
      have hprod : 0 ≤ γ * (1 - γ) := mul_nonneg hγ0 (by linarith)
      exact mul_nonneg hprod (sq_nonneg _)
    nlinarith
  have hsum :
      ∑ i : Fin N, ((1 - γ) * M.mulVec h i + γ * v i) ^ 2 ≤
        (1 - γ) * (∑ i : Fin N, (M.mulVec h i) ^ 2) + γ * (∑ i : Fin N, (v i) ^ 2) := by
    calc ∑ i : Fin N, ((1 - γ) * M.mulVec h i + γ * v i) ^ 2
        ≤ ∑ i : Fin N, ((1 - γ) * (M.mulVec h i) ^ 2 + γ * (v i) ^ 2) :=
          Finset.sum_le_sum fun i _ => hpt i
      _ = (1 - γ) * (∑ i : Fin N, (M.mulVec h i) ^ 2) +
            γ * (∑ i : Fin N, (v i) ^ 2) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  have hbound :
      ∑ i : Fin N, ((1 - γ) * M.mulVec h i + γ * v i) ^ 2 ≤
        (1 - γ) * (∑ j : Fin N, (h j) ^ 2) + γ * (∑ j : Fin N, (v j) ^ 2) := by
    have h1 : (1 - γ) * (∑ i : Fin N, (M.mulVec h i) ^ 2) ≤
        (1 - γ) * (∑ j : Fin N, (h j) ^ 2) :=
      mul_le_mul_of_nonneg_left hM_l2 (by linarith)
    linarith
  refine ⟨hbound, ?_⟩
  set Eh := ∑ j : Fin N, (h j) ^ 2
  set Ev := ∑ j : Fin N, (v j) ^ 2
  have hmax1 : Eh ≤ max Eh Ev := le_max_left _ _
  have hmax2 : Ev ≤ max Eh Ev := le_max_right _ _
  have hcomb : (1 - γ) * Eh + γ * Ev ≤ max Eh Ev := by
    have h1 : (1 - γ) * Eh ≤ (1 - γ) * max Eh Ev :=
      mul_le_mul_of_nonneg_left hmax1 (by linarith)
    have h2 : γ * Ev ≤ γ * max Eh Ev :=
      mul_le_mul_of_nonneg_left hmax2 hγ0
    linarith
  exact hbound.trans hcomb

/-- Recursive `K`-layer stack of coupled SNN–LNN fusion layers. -/
def coupledSNNLNNStack {N : ℕ}
    (M : ℕ → Matrix (Fin N) (Fin N) ℝ)
    (S : ℕ → (Fin N → ℝ) → (Fin N → ℝ))
    (γ : ℕ → ℝ) (x₀ : Fin N → ℝ) : ℕ → (Fin N → ℝ)
  | 0 => x₀
  | d + 1 => fun i =>
      let prev := coupledSNNLNNStack M S γ x₀ d
      (1 - γ d) * (M d).mulVec prev i + γ d * S d prev i

/-- **Theorem 9 (Arbitrary-Depth `K`-Layer Coupled SNN–LNN `ℓ²` Stability)**:
Stacking `K` coupled SNN–LNN blocks where each layer mixes via a doubly-stochastic
matrix `M_d` and gates convexly with a contractive SNN branch `S_d` preserves
`‖x^(K)‖₂² ≤ ‖x^(0)‖₂²` for all `K : ℕ`. -/
theorem coupled_snn_lnn_k_layer_l2_stability {N : ℕ}
    (M : ℕ → Matrix (Fin N) (Fin N) ℝ)
    (hDS : ∀ d, SchrodingerWPDUMathlib.DoublyStochastic N (M d))
    (S : ℕ → (Fin N → ℝ) → (Fin N → ℝ))
    (hS : ∀ d x, ∑ i : Fin N, (S d x i) ^ 2 ≤ ∑ i : Fin N, (x i) ^ 2)
    (γ : ℕ → ℝ) (hγ0 : ∀ d, 0 ≤ γ d) (hγ1 : ∀ d, γ d ≤ 1)
    (x₀ : Fin N → ℝ) :
    ∀ K : ℕ,
      ∑ i : Fin N, (coupledSNNLNNStack M S γ x₀ K i) ^ 2 ≤
        ∑ i : Fin N, (x₀ i) ^ 2 := by
  intro K
  induction K with
  | zero => exact le_rfl
  | succ d ih =>
      simp only [coupledSNNLNNStack]
      set prev := coupledSNNLNNStack M S γ x₀ d
      have hstep := (coupled_snn_lnn_multichannel_l2_contraction
        (M d) (hDS d) (γ d) (hγ0 d) (hγ1 d) prev (S d prev)).2
      have hmax : max (∑ j : Fin N, (prev j) ^ 2) (∑ j : Fin N, (S d prev j) ^ 2) ≤
          ∑ j : Fin N, (prev j) ^ 2 :=
        max_le le_rfl (hS d prev)
      exact (hstep.trans hmax).trans ih

/-! ### Part 4: Sharp Instability Boundary (Negative Time-Step Attractor Blowup) -/

/-- **Theorem 10 (Negative Time-Step LNN Attractor Blowup)**:
If LNN relaxation (`τ > 0`, `f ≥ 0`) is mistakenly evaluated under a negative
time step `dt < 0` (such as Yoshida's mandatory backward step `w₀ < 0`), then
for any state not already at equilibrium (`h₀ ≠ h*`), the distance to the
attractor strictly increases: `|h(dt) - h*| > |h₀ - h*|`. -/
theorem lnn_negative_step_attractor_blowup {τ f A h₀ dt : ℝ}
    (hτ : 0 < τ) (hf : 0 ≤ f) (hdt : dt < 0)
    (hne : h₀ ≠ liquidAttractor τ f A) :
    |h₀ - liquidAttractor τ f A| <
      |liquidTrajectory τ f A h₀ dt - liquidAttractor τ f A| := by
  have hrate : 0 < liquidRate τ f := liquidRate_pos hτ hf
  have harg_pos : 0 < -(liquidRate τ f * dt) := by nlinarith
  have hexp_gt1 : 1 < Real.exp (-(liquidRate τ f * dt)) :=
    Real.one_lt_exp_iff.mpr harg_pos
  have hdiff_ne : h₀ - liquidAttractor τ f A ≠ 0 := sub_ne_zero.mpr hne
  have hdiff_pos : 0 < |h₀ - liquidAttractor τ f A| := abs_pos.mpr hdiff_ne
  unfold liquidTrajectory
  rw [add_sub_cancel_left, abs_mul, abs_of_pos (Real.exp_pos _)]
  nlinarith

end SNNLNNHybridStability
