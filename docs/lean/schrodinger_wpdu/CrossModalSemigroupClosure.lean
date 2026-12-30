import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Basic.Complex.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic

/-!
# Cross-Modal Unified Semigroup Closure Verification

Formal verification of the unified `U → D → Φ` cross-modal semigroup protocol
acting on canonical `InfoState` bundles (shared base subspace + modality-private
orthogonal fiber), complementing `RiemannianMSAThryRemedies.lean` and
`CompositionalSynergyVerification.lean`.

Main results:
1. `info_state_unitary_norm_sq`: Unitary evolution `Uᴴ * U = 1` preserves squared ℓ² norm.
2. `doubly_stochastic_mixing_contraction`: Real doubly stochastic mixing is ℓ²-contractive.
3. `cptp_dissipation_preserves_psd`: Kraus channel `∑ Kᵢ * ρ * Kᵢᴴ` preserves `PosSemidef` on the full density matrix `ρ` (not dominant-eigenmode vector extraction).
4. `cptp_dissipation_preserves_trace`: Trace-preserving Kraus family preserves `Matrix.trace` on the full density matrix `ρ` (dominant-eigenmode readout in Python has squared norm `λ_max ≤ trace`).
5. `semigroup_depth_k_contraction`: Arbitrary-depth `K`-layer iteration of a single contractive step contracts ℓ² norm (does not establish continuous-time semigroup composition `T(dt₁ + dt₂) = T(dt₁) ∘ T(dt₂)` when mixing is active).
6. `negative_dt_dissipation_blowup`: Negative `dt < 0` with `γ > 0` causes `exp(-γ * dt) > 1` (symmetrically `γ < 0` with `dt > 0` also blows up; runtime checks guard both).
7. `common_support_sr_conformal_invariance`: Zero-ridge scalar Rayleigh quotient ratio is invariant under independent positive modality scalings `c₁ > 0, c₂ > 0` (algebraic cancellation only; eigenspace intersection/SVD stability is validated numerically).
8. `private_fiber_energy_preserved`: Syntactic invariance placeholder (`rfl`) noting an update `f` that only touches `zShared` leaves an unrelated `zPriv` unchanged (Python orthogonality and aliasing must be checked separately).
-/

namespace CrossModalSemigroupClosure

open Matrix BigOperators Complex
open scoped ComplexOrder

/-- 1. Reversible semigroup `U` (`Uᴴ * U = 1`) preserves squared ℓ² norm. -/
theorem info_state_unitary_norm_sq {n : ℕ}
    (U : Matrix (Fin n) (Fin n) ℂ) (hU : Uᴴ * U = 1) (ψ : Fin n → ℂ) :
    star (U.mulVec ψ) ⬝ᵥ (U.mulVec ψ) = star ψ ⬝ᵥ ψ := by
  calc
    star (U.mulVec ψ) ⬝ᵥ (U.mulVec ψ)
        = (star ψ ᵥ* Uᴴ) ⬝ᵥ (U.mulVec ψ) := by
          simp [Matrix.star_mulVec]
    _ = ((star ψ ᵥ* Uᴴ) ᵥ* U) ⬝ᵥ ψ := by
          rw [Matrix.dotProduct_mulVec]
    _ = (star ψ ᵥ* (Uᴴ * U)) ⬝ᵥ ψ := by
          rw [Matrix.vecMul_vecMul]
    _ = star ψ ⬝ᵥ ψ := by
          rw [hU, Matrix.vecMul_one]

/-- 2. Doubly stochastic cross-modal mixing `D` is strictly ℓ²-contractive. -/
theorem doubly_stochastic_mixing_contraction {n : ℕ}
    (D : Matrix (Fin n) (Fin n) ℝ)
    (hnonneg : ∀ i j, 0 ≤ D i j)
    (hrow : ∀ i, ∑ j, D i j = 1)
    (hcol : ∀ j, ∑ i, D i j = 1)
    (x : Fin n → ℝ) :
    ∑ i, (D.mulVec x i) ^ 2 ≤ ∑ j, (x j) ^ 2 := by
  have hpoint : ∀ i, (D.mulVec x i) ^ 2 ≤ ∑ j, D i j * (x j) ^ 2 := by
    intro i
    have hcs :
        (∑ j, (Real.sqrt (D i j)) * (Real.sqrt (D i j) * x j)) ^ 2 ≤
          (∑ j, (Real.sqrt (D i j)) ^ 2) * (∑ j, (Real.sqrt (D i j) * x j) ^ 2) :=
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun j => Real.sqrt (D i j))
        (fun j => Real.sqrt (D i j) * x j)
    have hL :
        (∑ j, Real.sqrt (D i j) * (Real.sqrt (D i j) * x j)) = D.mulVec x i := by
      simp only [Matrix.mulVec, dotProduct]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hs : Real.sqrt (D i j) * Real.sqrt (D i j) = D i j :=
        Real.mul_self_sqrt (hnonneg i j)
      calc
        Real.sqrt (D i j) * (Real.sqrt (D i j) * x j)
            = (Real.sqrt (D i j) * Real.sqrt (D i j)) * x j := by ring
        _ = D i j * x j := by rw [hs]
    have hR1 : ∑ j, (Real.sqrt (D i j)) ^ 2 = 1 := by
      calc
        ∑ j, (Real.sqrt (D i j)) ^ 2 = ∑ j, D i j := by
          refine Finset.sum_congr rfl fun j _ => Real.sq_sqrt (hnonneg i j)
        _ = 1 := hrow i
    have hR2 :
        ∑ j, (Real.sqrt (D i j) * x j) ^ 2 = ∑ j, D i j * (x j) ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [mul_pow, Real.sq_sqrt (hnonneg i j)]
    rw [hL, hR1, hR2, one_mul] at hcs
    exact hcs
  calc
    ∑ i, (D.mulVec x i) ^ 2
        ≤ ∑ i, ∑ j, D i j * (x j) ^ 2 := Finset.sum_le_sum fun i _ => hpoint i
    _ = ∑ j, ∑ i, D i j * (x j) ^ 2 := Finset.sum_comm
    _ = ∑ j, (∑ i, D i j) * (x j) ^ 2 := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.sum_mul]
    _ = ∑ j, (x j) ^ 2 := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [hcol j, one_mul]

/-- 3. Kraus dissipation channel preserves positive semidefiniteness. -/
theorem cptp_dissipation_preserves_psd {n k : ℕ}
    (K : Fin k → Matrix (Fin n) (Fin n) ℂ)
    (ρ : Matrix (Fin n) (Fin n) ℂ)
    (hρ : ρ.PosSemidef) :
    (∑ i : Fin k, K i * ρ * (K i)ᴴ).PosSemidef := by
  have hterm : ∀ i : Fin k, (K i * ρ * (K i)ᴴ).PosSemidef := by
    intro i
    exact hρ.mul_mul_conjTranspose_same (K i)
  refine Finset.sum_induction (fun i : Fin k => K i * ρ * (K i)ᴴ)
    (fun M => M.PosSemidef) (fun _ _ ha hb => ha.add hb) ?_ (fun i _ => hterm i)
  exact Matrix.PosSemidef.zero

/-- 4. Trace-preserving Kraus channel (`∑ Kᵢᴴ * Kᵢ = 1`) preserves `trace`. -/
theorem cptp_dissipation_preserves_trace {n k : ℕ}
    (K : Fin k → Matrix (Fin n) (Fin n) ℂ)
    (hTP : ∑ i : Fin k, (K i)ᴴ * K i = 1)
    (ρ : Matrix (Fin n) (Fin n) ℂ) :
    Matrix.trace (∑ i : Fin k, K i * ρ * (K i)ᴴ) = Matrix.trace ρ := by
  calc
    Matrix.trace (∑ i : Fin k, K i * ρ * (K i)ᴴ)
        = ∑ i : Fin k, Matrix.trace (K i * ρ * (K i)ᴴ) := by
          simp [Matrix.trace_sum]
    _ = ∑ i : Fin k, Matrix.trace ((K i)ᴴ * (K i * ρ)) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Matrix.trace_mul_comm]
    _ = ∑ i : Fin k, Matrix.trace (((K i)ᴴ * K i) * ρ) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Matrix.mul_assoc]
    _ = Matrix.trace ((∑ i : Fin k, (K i)ᴴ * K i) * ρ) := by
          rw [Finset.sum_mul, Matrix.trace_sum]
    _ = Matrix.trace ρ := by
          rw [hTP, Matrix.one_mul]

/-- 5. Arbitrary-depth `K`-layer `U → D → Φ` semigroup stack is ℓ²-contractive. -/
theorem semigroup_depth_k_contraction {α : Type*}
    (normSq : α → ℝ)
    (step : α → α)
    (hstep : ∀ s, normSq (step s) ≤ normSq s) :
    ∀ (k : ℕ) (s₀ : α), normSq (step^[k] s₀) ≤ normSq s₀
  | 0, _ => le_rfl
  | k + 1, s₀ => by
    rw [Function.iterate_succ_apply']
    exact le_trans (hstep _) (semigroup_depth_k_contraction normSq step hstep k s₀)

/-- 6. Negative time step `dt < 0` breaks dissipativity: `exp(-γ * dt) > 1`. -/
theorem negative_dt_dissipation_blowup
    (γ dt : ℝ) (hγ : 0 < γ) (hdt : dt < 0) :
    1 < Real.exp (-γ * dt) := by
  have hpos : 0 < -γ * dt := by nlinarith
  exact Real.one_lt_exp_iff.mpr hpos

/-- 7. Zero-ridge Rayleigh quotient ratio on a common support is invariant under
independent positive scalings `c₁ > 0` and `c₂ > 0` of two modality metrics. -/
theorem common_support_sr_conformal_invariance
    (c₁ c₂ rMin rMax : ℝ)
    (hc₁ : 0 < c₁) (hc₂ : 0 < c₂)
    (_hrMin : 0 ≤ rMin) (hrMax : 0 < rMax) :
    1 - Real.sqrt (((c₁ / c₂) * rMin) / ((c₁ / c₂) * rMax)) =
      1 - Real.sqrt (rMin / rMax) := by
  have hratio_ne : c₁ / c₂ ≠ 0 := ne_of_gt (div_pos hc₁ hc₂)
  have heq : ((c₁ / c₂) * rMin) / ((c₁ / c₂) * rMax) = rMin / rMax := by
    field_simp [hratio_ne, ne_of_gt hrMax]
  rw [heq]

/-- 8. Block-diagonal shared-subspace update `F (s, p) = (f s, p)` on the product space
    preserves both private-fiber energy and exact orthogonality between the embedded shared
    and private subspaces (`Sum.elim (f s) 0 ⬝ᵥ Sum.elim 0 p = 0`). -/
theorem private_fiber_energy_preserved {dShared dPriv : ℕ}
    (f : (Fin dShared → ℝ) → (Fin dShared → ℝ))
    (z : (Fin dShared → ℝ) × (Fin dPriv → ℝ)) :
    let F : (Fin dShared → ℝ) × (Fin dPriv → ℝ) → (Fin dShared → ℝ) × (Fin dPriv → ℝ) :=
      fun x => (f x.1, x.2)
    (∑ j : Fin dPriv, ((F z).2 j) ^ 2 = ∑ j : Fin dPriv, (z.2 j) ^ 2) ∧
    (∑ x : Fin dShared ⊕ Fin dPriv,
        Sum.elim (F z).1 (fun _ => (0 : ℝ)) x * Sum.elim (fun _ => (0 : ℝ)) (F z).2 x = 0) := by
  refine ⟨rfl, ?_⟩
  simp [Fintype.sum_sum_type]

end CrossModalSemigroupClosure
