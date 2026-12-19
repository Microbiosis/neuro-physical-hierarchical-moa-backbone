/-
Copyright (c) 2026 Microbiosis. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Analysis.Normed.Algebra.Exponential
public import Mathlib.Analysis.Matrix.Normed
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.InverseFunctionTheorem.Deriv
public import SchrodingerWPDUMathlib

/-!
# Verification Under Original Physical Axioms and Exact Calculus Definitions

This module verifies our quantum-inspired neural operators directly against the
**original physical axioms and exact real/complex calculus definitions** (genuine
analytic matrix exponential `NormedSpace.exp`, exact Fréchet/real derivatives
`HasDerivAt`, `DifferentiableAt`, `Filter.Tendsto`, and quantum density-matrix
axioms `Matrix.PosSemidef` + unit trace + purity), explicitly certifying both
what passes strictly and what strictly fails under exact physical/calculus axioms.
-/

public section

namespace PhysicalAxiomsCalculus

open Matrix BigOperators Filter Topology
open scoped ComplexOrder Matrix.Norms.Operator

/-! ### Part 1: Continuous-Time Quantum Mechanics (Stone, Schrödinger, von Neumann) -/

/-- Auxiliary: `conjTranspose` as a continuous additive map preserves `NormedSpace.exp`. -/
theorem exp_conjTranspose {n : ℕ} (X : Matrix (Fin n) (Fin n) ℂ) :
    (NormedSpace.exp X)ᴴ = NormedSpace.exp (Xᴴ) := by
  have h1 : Tendsto (fun m : ℕ => ∑ k ∈ Finset.range m, ((k.factorial : ℂ)⁻¹ • X ^ k))
      atTop (𝓝 (NormedSpace.exp X)) := by
    have hs := (NormedSpace.expSeries_summable' (𝕂 := ℂ) X).hasSum
    rw [NormedSpace.exp_eq_tsum ℂ]
    exact hs.tendsto_sum_nat
  have h2 : Tendsto (fun m : ℕ => ∑ k ∈ Finset.range m, ((k.factorial : ℂ)⁻¹ • (Xᴴ) ^ k))
      atTop (𝓝 (NormedSpace.exp (Xᴴ))) := by
    have hs := (NormedSpace.expSeries_summable' (𝕂 := ℂ) (Xᴴ)).hasSum
    rw [NormedSpace.exp_eq_tsum ℂ]
    exact hs.tendsto_sum_nat
  have hcont : Continuous (fun M : Matrix (Fin n) (Fin n) ℂ => Mᴴ) := by
    let L : Matrix (Fin n) (Fin n) ℂ →ₗ[ℝ] Matrix (Fin n) (Fin n) ℂ :=
      { toFun := Matrix.conjTranspose
        map_add' := Matrix.conjTranspose_add
        map_smul' := fun r M => by
          ext i j
          simp [Matrix.conjTranspose_apply, Complex.real_smul] }
    exact L.continuous_of_finiteDimensional
  have h1' := (hcont.tendsto (NormedSpace.exp X)).comp h1
  have hfun : (fun m : ℕ => (∑ k ∈ Finset.range m, ((k.factorial : ℂ)⁻¹ • X ^ k))ᴴ) =
      (fun m : ℕ => ∑ k ∈ Finset.range m, ((k.factorial : ℂ)⁻¹ • (Xᴴ) ^ k)) := by
    ext m i j
    simp only [Matrix.conjTranspose_sum, Matrix.conjTranspose_smul,
      Matrix.conjTranspose_pow, star_inv₀, Complex.star_def, map_natCast]
  change Tendsto (fun m : ℕ => (∑ k ∈ Finset.range m, ((k.factorial : ℂ)⁻¹ • X ^ k))ᴴ)
      atTop (𝓝 ((NormedSpace.exp X)ᴴ)) at h1'
  rw [hfun] at h1'
  exact tendsto_nhds_unique h1' h2

/-- Continuous-time Schrödinger unitary propagator `U(t) = exp(t • (-I • H))`. -/
noncomputable def schrodingerPropagator {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    Matrix (Fin n) (Fin n) ℂ :=
  NormedSpace.exp (t • (-(Complex.I • H)))

/-- **Stone's Theorem (Finite-Dimensional)**: For any Hermitian Hamiltonian `Hᴴ = H`
and any real time `t : ℝ`, the analytic matrix exponential `U(t) = exp(-i t H)` is
strictly unitary: `U(t)ᴴ * U(t) = 1` and `U(t) * U(t)ᴴ = 1`. -/
theorem stone_unitary_evolution {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (hH : Hᴴ = H) (t : ℝ) :
    (schrodingerPropagator H t)ᴴ * schrodingerPropagator H t = 1 ∧
    schrodingerPropagator H t * (schrodingerPropagator H t)ᴴ = 1 := by
  unfold schrodingerPropagator
  rw [exp_conjTranspose]
  have hA : (t • (-(Complex.I • H)))ᴴ = -(t • (-(Complex.I • H))) := by
    rw [Matrix.conjTranspose_smul, Matrix.conjTranspose_neg, Matrix.conjTranspose_smul, hH]
    simp [smul_neg]
  rw [hA]
  have hcomm1 : Commute (-(t • (-(Complex.I • H)))) (t • (-(Complex.I • H))) :=
    Commute.neg_left (Commute.refl _)
  have hcomm2 : Commute (t • (-(Complex.I • H))) (-(t • (-(Complex.I • H)))) :=
    Commute.neg_right (Commute.refl _)
  constructor
  · have h1 := NormedSpace.exp_add_of_commute hcomm1
    rw [neg_add_cancel, NormedSpace.exp_zero] at h1
    exact h1.symm
  · have h2 := NormedSpace.exp_add_of_commute hcomm2
    rw [add_neg_cancel, NormedSpace.exp_zero] at h2
    exact h2.symm

/-- **Exact Continuous-Time Schrödinger Equation (Operator Form)**:
For any `H : Matrix (Fin n) (Fin n) ℂ` and any `t : ℝ`,
`d/dt U(t) = (-i H) * U(t)` in the exact sense of `HasDerivAt`. -/
theorem schrodinger_propagator_ode_exact {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    HasDerivAt (schrodingerPropagator H)
      (-(Complex.I • H) * schrodingerPropagator H t) t := by
  unfold schrodingerPropagator
  have h := hasDerivAt_exp_smul_const (-(Complex.I • H)) t
  have hcomm : Commute (NormedSpace.exp (t • (-(Complex.I • H)))) (-(Complex.I • H)) :=
    (Commute.smul_left (Commute.refl _) t).exp_left
  rw [← hcomm.eq]
  exact h

/-- **Exact Continuous-Time Schrödinger Equation (State Vector Form)**:
For `ψ(t) = exp(-i t H) *ᵥ ψ₀`, for every `t : ℝ` and every component `i`,
`d/dt ψ_i(t) = ((-i H) *ᵥ ψ(t))_i` in the exact sense of `HasDerivAt`. -/
theorem schrodinger_state_ode_exact {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ)
    (ψ₀ : Fin n → ℂ) (t : ℝ) (i : Fin n) :
    HasDerivAt (fun s => (schrodingerPropagator H s).mulVec ψ₀ i)
      ((-(Complex.I • H)).mulVec ((schrodingerPropagator H t).mulVec ψ₀) i) t := by
  let L : Matrix (Fin n) (Fin n) ℂ →L[ℝ] ℂ :=
    LinearMap.toContinuousLinearMap
      { toFun := fun M => M.mulVec ψ₀ i
        map_add' := fun M N => by
          have := Matrix.add_mulVec M N ψ₀
          exact congr_fun this i
        map_smul' := fun r M => by
          simp [Matrix.mulVec, dotProduct, Finset.mul_sum, mul_assoc] }
  have hcomp : HasDerivAt (fun s => L (schrodingerPropagator H s))
      (L (-(Complex.I • H) * schrodingerPropagator H t)) t :=
    L.hasFDerivAt.comp_hasDerivAt t (schrodinger_propagator_ode_exact H t)
  have hval : L (-(Complex.I • H) * schrodingerPropagator H t) =
      (-(Complex.I • H)).mulVec ((schrodingerPropagator H t).mulVec ψ₀) i := by
    simp only [L, LinearMap.coe_toContinuousLinearMap', LinearMap.coe_mk, AddHom.coe_mk,
      Matrix.mulVec_mulVec]
  rwa [hval] at hcomp

/-- **Exact Continuous-Time von Neumann Equation**:
For any Hermitian Hamiltonian `Hᴴ = H`, initial density matrix `ρ₀`, and
`ρ(t) = U(t) * ρ₀ * U(t)ᴴ`, the exact calculus derivative is
`d/dt ρ(t) = -i (H * ρ(t) - ρ(t) * H)`. -/
theorem von_neumann_ode_exact {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) (hH : Hᴴ = H)
    (ρ₀ : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    HasDerivAt (fun s => schrodingerPropagator H s * ρ₀ * (schrodingerPropagator H s)ᴴ)
      (-(Complex.I • (H * (schrodingerPropagator H t * ρ₀ * (schrodingerPropagator H t)ᴴ) -
        (schrodingerPropagator H t * ρ₀ * (schrodingerPropagator H t)ᴴ) * H))) t := by
  have hU := schrodinger_propagator_ode_exact H t
  have hU_dag_pt : ∀ s : ℝ, (schrodingerPropagator H s)ᴴ =
      NormedSpace.exp (s • (Complex.I • H)) := fun s => by
    unfold schrodingerPropagator
    rw [exp_conjTranspose]
    have hA : (s • (-(Complex.I • H)))ᴴ = s • (Complex.I • H) := by
      rw [Matrix.conjTranspose_smul, Matrix.conjTranspose_neg, Matrix.conjTranspose_smul, hH]
      simp
    rw [hA]
  have hU_dag : HasDerivAt (fun s => (schrodingerPropagator H s)ᴴ)
      ((schrodingerPropagator H t)ᴴ * (Complex.I • H)) t := by
    have hfun : (fun s => (schrodingerPropagator H s)ᴴ) =
        (fun s => NormedSpace.exp (s • (Complex.I • H))) := funext hU_dag_pt
    rw [hfun, hU_dag_pt t]
    exact hasDerivAt_exp_smul_const (Complex.I • H) t
  have hleft := hU.mul_const ρ₀
  have hprod := hleft.mul hU_dag
  have hderiv_eq :
      (-(Complex.I • H) * schrodingerPropagator H t * ρ₀) * (schrodingerPropagator H t)ᴴ +
      (schrodingerPropagator H t * ρ₀) * ((schrodingerPropagator H t)ᴴ * (Complex.I • H)) =
      -(Complex.I • (H * (schrodingerPropagator H t * ρ₀ * (schrodingerPropagator H t)ᴴ) -
        (schrodingerPropagator H t * ρ₀ * (schrodingerPropagator H t)ᴴ) * H)) := by
    simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.neg_mul,
      Matrix.mul_assoc, smul_sub, neg_sub]
    abel
  rwa [hderiv_eq] at hprod

/-! ### Part 2: Original Quantum State Axioms & Born Measurement Collapse -/

/-- Outer-product pure-state density matrix `ρ = |ψ⟩⟨ψ|` with `ρ_{ij} = ψ_i * conj(ψ_j)`. -/
def pureDensityMatrix {n : ℕ} (ψ : Fin n → ℂ) : Matrix (Fin n) (Fin n) ℂ :=
  Matrix.of fun i j => ψ i * star (ψ j)

/-- **Quantum State Axioms for Pure States**:
For any normalized state `∑ i, ‖ψ i‖² = 1`, `ρ = |ψ⟩⟨ψ|` satisfies:
1. Hermiticity (`ρ.IsHermitian`),
2. Positive semidefiniteness (`ρ.PosSemidef`),
3. Unit trace (`ρ.trace = 1`),
4. Idempotency (`ρ * ρ = ρ`) and unit purity (`(ρ * ρ).trace = 1`). -/
theorem pure_state_density_matrix_axioms {n : ℕ} (ψ : Fin n → ℂ)
    (hnorm : ∑ i : Fin n, ‖ψ i‖ ^ 2 = 1) :
    (pureDensityMatrix ψ).IsHermitian ∧
    (pureDensityMatrix ψ).PosSemidef ∧
    (pureDensityMatrix ψ).trace = 1 ∧
    pureDensityMatrix ψ * pureDensityMatrix ψ = pureDensityMatrix ψ ∧
    (pureDensityMatrix ψ * pureDensityMatrix ψ).trace = 1 := by
  have hnormC : ∑ i : Fin n, star (ψ i) * ψ i = 1 := by
    have h1 : ∀ i : Fin n, star (ψ i) * ψ i = ((‖ψ i‖ ^ 2 : ℝ) : ℂ) := fun i => by
      rw [Complex.star_def, mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    simp_rw [h1, ← Complex.ofReal_sum, hnorm, Complex.ofReal_one]
  have hHerm : (pureDensityMatrix ψ).IsHermitian := by
    ext i j
    simp [pureDensityMatrix, Matrix.conjTranspose_apply, mul_comm]
  have hPSD : (pureDensityMatrix ψ).PosSemidef := by
    rw [Matrix.posSemidef_iff_dotProduct_mulVec]
    refine ⟨hHerm, fun x => ?_⟩
    have heq : star x ⬝ᵥ (pureDensityMatrix ψ).mulVec x =
        star (∑ i : Fin n, star (ψ i) * x i) * (∑ i : Fin n, star (ψ i) * x i) := by
      simp only [dotProduct, Matrix.mulVec, pureDensityMatrix, Matrix.of_apply,
        Pi.star_apply, star_sum, star_mul', star_star, Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
      ring
    rw [heq]
    exact star_mul_self_nonneg _
  have hTrace : (pureDensityMatrix ψ).trace = 1 := by
    simp only [Matrix.trace, Matrix.diag, pureDensityMatrix, Matrix.of_apply]
    simpa [mul_comm] using hnormC
  have hIdem : pureDensityMatrix ψ * pureDensityMatrix ψ = pureDensityMatrix ψ := by
    ext i j
    simp only [Matrix.mul_apply, pureDensityMatrix, Matrix.of_apply]
    have hfac : ∑ k : Fin n, ψ i * star (ψ k) * (ψ k * star (ψ j)) =
        ψ i * (∑ k : Fin n, star (ψ k) * ψ k) * star (ψ j) := by
      rw [Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun k _ => ?_
      ring
    rw [hfac, hnormC, mul_one]
  refine ⟨hHerm, hPSD, hTrace, hIdem, ?_⟩
  rw [hIdem, hTrace]

/-- Decohered post-measurement density matrix `ρ_post = diag(|ψ_k|²)` under Born collapse. -/
noncomputable def bornPostCollapseDensity {n : ℕ} (ψ : Fin n → ℂ) : Matrix (Fin n) (Fin n) ℂ :=
  Matrix.diagonal fun i => ((‖ψ i‖ ^ 2 : ℝ) : ℂ)

/-- **Born Projective Collapse Axioms & Strict Purity Drop**:
Under Born projective measurement in the computational basis:
1. `ρ_post` remains positive semidefinite and unit-trace (`ρ_post.trace = 1`),
2. Its purity `∑ |ψ_k|⁴ ≤ 1`,
3. Whenever `ψ` is in a non-trivial superposition (`∃ i ≠ j, ψ i ≠ 0 ∧ ψ j ≠ 0`),
   purity drops strictly: `∑ |ψ_k|⁴ < 1` (proving Born collapse is non-unitary). -/
theorem born_collapse_axioms_and_purity_drop {n : ℕ} (ψ : Fin n → ℂ)
    (hnorm : ∑ i : Fin n, ‖ψ i‖ ^ 2 = 1) :
    (bornPostCollapseDensity ψ).PosSemidef ∧
    (bornPostCollapseDensity ψ).trace = 1 ∧
    ∑ i : Fin n, (‖ψ i‖ ^ 2) ^ 2 ≤ 1 ∧
    ((∃ i j : Fin n, i ≠ j ∧ ψ i ≠ 0 ∧ ψ j ≠ 0) →
      ∑ i : Fin n, (‖ψ i‖ ^ 2) ^ 2 < 1) := by
  have hPSD : (bornPostCollapseDensity ψ).PosSemidef := by
    apply Matrix.PosSemidef.diagonal
    intro i
    exact Complex.zero_le_real.mpr (sq_nonneg _)
  have hTrace : (bornPostCollapseDensity ψ).trace = 1 := by
    simp only [bornPostCollapseDensity, Matrix.trace_diagonal, ← Complex.ofReal_sum,
      hnorm, Complex.ofReal_one]
  have hle1 : ∀ i : Fin n, ‖ψ i‖ ^ 2 ≤ 1 := fun i => by
    calc ‖ψ i‖ ^ 2 ≤ ∑ k : Fin n, ‖ψ k‖ ^ 2 :=
          Finset.single_le_sum (f := fun k => ‖ψ k‖ ^ 2)
            (fun k _ => sq_nonneg _) (Finset.mem_univ i)
      _ = 1 := hnorm
  have hPurityLe : ∑ i : Fin n, (‖ψ i‖ ^ 2) ^ 2 ≤ 1 := by
    calc ∑ i : Fin n, (‖ψ i‖ ^ 2) ^ 2
        ≤ ∑ i : Fin n, ‖ψ i‖ ^ 2 := by
          refine Finset.sum_le_sum fun i _ => ?_
          nlinarith [sq_nonneg (‖ψ i‖), hle1 i]
      _ = 1 := hnorm
  refine ⟨hPSD, hTrace, hPurityLe, ?_⟩
  rintro ⟨i, j, hij, hi, hj⟩
  have hi_pos : 0 < ‖ψ i‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hi)
  have hj_pos : 0 < ‖ψ j‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hj)
  have hi_lt1 : ‖ψ i‖ ^ 2 < 1 := by
    have h2 : ‖ψ i‖ ^ 2 + ‖ψ j‖ ^ 2 ≤ ∑ k : Fin n, ‖ψ k‖ ^ 2 := by
      have hsub : ({i, j} : Finset (Fin n)) ⊆ Finset.univ := Finset.subset_univ _
      have hsum := Finset.sum_le_sum_of_subset_of_nonneg hsub
        (f := fun k => ‖ψ k‖ ^ 2) (fun k _ _ => sq_nonneg _)
      rwa [Finset.sum_pair hij] at hsum
    linarith
  have hstrict_i : (‖ψ i‖ ^ 2) ^ 2 < ‖ψ i‖ ^ 2 := by nlinarith
  calc ∑ k : Fin n, (‖ψ k‖ ^ 2) ^ 2
      < ∑ k : Fin n, ‖ψ k‖ ^ 2 := by
        refine Finset.sum_lt_sum (fun k _ => ?_) ⟨i, Finset.mem_univ i, hstrict_i⟩
        nlinarith [sq_nonneg (‖ψ k‖), hle1 k]
    _ = 1 := hnorm

/-! ### Part 3: Exact Calculus Verification of Strang Splitting & Cayley Integrator -/

/-- Exact Strang splitting propagator `S(t) = exp((t/2) A) * exp(t B) * exp((t/2) A)`. -/
noncomputable def strangOp {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    Matrix (Fin n) (Fin n) ℂ :=
  NormedSpace.exp ((t / 2 : ℝ) • A) *
    NormedSpace.exp (t • B) *
    NormedSpace.exp ((t / 2 : ℝ) • A)

/-- First derivative of `strangOp A B` at arbitrary `t : ℝ`. -/
noncomputable def strangOpDeriv {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    Matrix (Fin n) (Fin n) ℂ :=
  ((NormedSpace.exp ((t / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) * NormedSpace.exp (t • B) +
    NormedSpace.exp ((t / 2 : ℝ) • A) * (NormedSpace.exp (t • B) * B)) *
      NormedSpace.exp ((t / 2 : ℝ) • A) +
  (NormedSpace.exp ((t / 2 : ℝ) • A) * NormedSpace.exp (t • B)) *
    (NormedSpace.exp ((t / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A))

/-- Auxiliary `HasDerivAt` for `t ↦ exp((t/2) • A)`. -/
lemma hasDerivAt_exp_half_smul {n : ℕ} (A : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    HasDerivAt (fun s : ℝ => NormedSpace.exp ((s / 2 : ℝ) • A))
      (NormedSpace.exp ((t / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) t := by
  have heq : (fun s : ℝ => NormedSpace.exp ((s / 2 : ℝ) • A)) =
      (fun s : ℝ => NormedSpace.exp (s • ((1 / 2 : ℝ) • A))) := by
    ext s i j
    rw [smul_smul]
    ring_nf
  rw [heq]
  have h := hasDerivAt_exp_smul_const ((1 / 2 : ℝ) • A) t
  have harg : t • ((1 / 2 : ℝ) • A) = (t / 2 : ℝ) • A := by rw [smul_smul]; ring_nf
  rwa [harg] at h

/-- Exact 1st derivative of Strang splitting at any `t : ℝ`. -/
theorem strang_hasDerivAt {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℂ) (t : ℝ) :
    HasDerivAt (strangOp A B) (strangOpDeriv A B t) t := by
  unfold strangOp strangOpDeriv
  have hA := hasDerivAt_exp_half_smul A t
  have hB := hasDerivAt_exp_smul_const B t
  exact (hA.mul hB).mul hA

/-- **Exact Calculus Order-1 & Order-2 Match of Strang Splitting with `exp(t(A+B))`**:
Using genuine `NormedSpace.exp` and `HasDerivAt` for arbitrary non-commuting `A, B`:
1. `S(0) = exp(0) = 1`,
2. `S'(0) = A + B = (d/dt exp(t(A+B)))|_{t=0}`,
3. `S''(0) = (A + B)² = (d²/dt² exp(t(A+B)))|_{t=0}`. -/
theorem strang_exact_calculus_order2 {n : ℕ} (A B : Matrix (Fin n) (Fin n) ℂ) :
    strangOp A B 0 = 1 ∧
    HasDerivAt (strangOp A B) (A + B) 0 ∧
    HasDerivAt (strangOpDeriv A B) ((A + B) * (A + B)) 0 := by
  refine ⟨?_, ?_, ?_⟩
  · simp [strangOp, NormedSpace.exp_zero]
  · have h := strang_hasDerivAt A B 0
    have hval : strangOpDeriv A B 0 = A + B := by
      ext i j
      simp only [strangOpDeriv, zero_div, zero_smul, NormedSpace.exp_zero,
        one_mul, mul_one, Matrix.add_apply, Matrix.smul_apply, Complex.real_smul]
      push_cast
      ring
    rwa [hval] at h
  · unfold strangOpDeriv
    have hA := hasDerivAt_exp_half_smul A (0 : ℝ)
    have hB := hasDerivAt_exp_smul_const B (0 : ℝ)
    have h1 := ((hA.mul_const ((1 / 2 : ℝ) • A)).mul hB).add (hA.mul (hB.mul_const B))
    have h2 := h1.mul hA
    have h3 := (hA.mul hB).mul (hA.mul_const ((1 / 2 : ℝ) • A))
    have htot := h2.add h3
    simp only [Pi.add_apply, Pi.mul_apply] at htot
    have hval :
        (((NormedSpace.exp ((0 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) *
          NormedSpace.exp ((0 : ℝ) • B) +
          (NormedSpace.exp ((0 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) *
            (NormedSpace.exp ((0 : ℝ) • B) * B)) +
          ((NormedSpace.exp ((0 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) *
            (NormedSpace.exp ((0 : ℝ) • B) * B) +
          NormedSpace.exp ((0 / 2 : ℝ) • A) *
            (NormedSpace.exp ((0 : ℝ) • B) * B * B))) *
          NormedSpace.exp ((0 / 2 : ℝ) • A) +
        ((NormedSpace.exp ((0 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) * NormedSpace.exp ((0 : ℝ) • B) +
          NormedSpace.exp ((0 / 2 : ℝ) • A) * (NormedSpace.exp ((0 : ℝ) • B) * B)) *
          (NormedSpace.exp ((0 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) +
        (((NormedSpace.exp ((0 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) * NormedSpace.exp ((0 : ℝ) • B) +
          NormedSpace.exp ((0 / 2 : ℝ) • A) * (NormedSpace.exp ((0 : ℝ) • B) * B)) *
          (NormedSpace.exp ((0 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A)) +
        (NormedSpace.exp ((0 / 2 : ℝ) • A) * NormedSpace.exp ((0 : ℝ) • B)) *
          (NormedSpace.exp ((0 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A) * ((1 / 2 : ℝ) • A))) =
        (A + B) * (A + B) := by
      simp only [zero_div, zero_smul, NormedSpace.exp_zero, one_mul, mul_one,
        Matrix.mul_smul, Matrix.smul_mul, smul_smul, Matrix.add_mul, Matrix.mul_add]
      ext i j
      simp only [Matrix.add_apply, Matrix.smul_apply, Complex.real_smul]
      push_cast
      ring
    exact htot.congr_deriv hval

/-- **Exact Calculus 1st-Order Match of Cayley Propagator with `exp(-i t H)`**:
For any `H : Matrix (Fin n) (Fin n) ℂ` and `t : ℝ`, define the Cayley propagator
`C(t) = Ring.inverse (1 + (i t / 2) H) * (1 - (i t / 2) H)`.
At `t = 0`, `C(0) = 1` and its exact calculus derivative is `C'(0) = -i H`,
matching `(d/dt exp(-i t H))|_{t=0}` identically. -/
theorem cayley_exact_deriv1_at_zero {n : ℕ} (H : Matrix (Fin n) (Fin n) ℂ) :
    HasDerivAt (fun t : ℝ => Ring.inverse (1 + (t / 2 : ℝ) • (Complex.I • H)) *
        (1 - (t / 2 : ℝ) • (Complex.I • H)))
      (-(Complex.I • H)) 0 := by
  let K : Matrix (Fin n) (Fin n) ℂ := (1 / 2 : ℝ) • (Complex.I • H)
  have hf_pt : ∀ t : ℝ, (1 : Matrix (Fin n) (Fin n) ℂ) + (t / 2 : ℝ) • (Complex.I • H) =
      1 + t • K := fun t => by
    simp only [K, smul_smul]; congr 2; ring
  have hg_pt : ∀ t : ℝ, (1 : Matrix (Fin n) (Fin n) ℂ) - (t / 2 : ℝ) • (Complex.I • H) =
      1 - t • K := fun t => by
    simp only [K, smul_smul]; congr 2; ring
  have hfun : (fun t : ℝ => Ring.inverse (1 + (t / 2 : ℝ) • (Complex.I • H)) *
        (1 - (t / 2 : ℝ) • (Complex.I • H))) =
      (fun t : ℝ => Ring.inverse ((1 : Matrix (Fin n) (Fin n) ℂ) + t • K) *
        ((1 : Matrix (Fin n) (Fin n) ℂ) - t • K)) := by
    ext t i j
    rw [hf_pt t, hg_pt t]
  rw [hfun]
  have hf : HasDerivAt (fun t : ℝ => (1 : Matrix (Fin n) (Fin n) ℂ) + t • K) K 0 := by
    have h1 := (hasDerivAt_const (0 : ℝ) (1 : Matrix (Fin n) (Fin n) ℂ)).add
      ((hasDerivAt_id (0 : ℝ)).smul_const K)
    have h1' : (0 : Matrix (Fin n) (Fin n) ℂ) + (1 : ℝ) • K = K := by simp
    rwa [h1'] at h1
  have hg : HasDerivAt (fun t : ℝ => (1 : Matrix (Fin n) (Fin n) ℂ) - t • K) (-K) 0 := by
    have h1 := (hasDerivAt_const (0 : ℝ) (1 : Matrix (Fin n) (Fin n) ℂ)).sub
      ((hasDerivAt_id (0 : ℝ)).smul_const K)
    have h1' : (0 : Matrix (Fin n) (Fin n) ℂ) - (1 : ℝ) • K = -K := by simp
    rwa [h1'] at h1
  have hinv_fderiv := hasFDerivAt_ringInverse (𝕜 := ℝ) (1 : (Matrix (Fin n) (Fin n) ℂ)ˣ)
  have hf0 : HasDerivAt (fun t : ℝ => (1 : Matrix (Fin n) (Fin n) ℂ) + t • K) K (0 : ℝ) := hf
  have h0val : (1 : Matrix (Fin n) (Fin n) ℂ) + (0 : ℝ) • K =
      ↑(1 : (Matrix (Fin n) (Fin n) ℂ)ˣ) := by
    simp
  rw [← h0val] at hinv_fderiv
  have hinv_comp := hinv_fderiv.comp_hasDerivAt (0 : ℝ) hf0
  have hinv : HasDerivAt (fun t : ℝ => Ring.inverse ((1 : Matrix (Fin n) (Fin n) ℂ) + t • K))
      (-K) 0 := by
    have hval : (-((ContinuousLinearMap.mulLeftRight ℝ (Matrix (Fin n) (Fin n) ℂ))
        ↑(1 : (Matrix (Fin n) (Fin n) ℂ)ˣ)⁻¹) ↑(1 : (Matrix (Fin n) (Fin n) ℂ)ˣ)⁻¹) K = -K := by
      simp [ContinuousLinearMap.mulLeftRight_apply]
    rwa [hval] at hinv_comp
  have hprod := hinv.mul hg
  have hderiv_eq : (-K) * ((1 : Matrix (Fin n) (Fin n) ℂ) - (0 : ℝ) • K) +
      Ring.inverse ((1 : Matrix (Fin n) (Fin n) ℂ) + (0 : ℝ) • K) * (-K) =
      -(Complex.I • H) := by
    ext i j
    simp only [zero_smul, add_zero, sub_zero, Ring.inverse_one, one_mul, mul_one,
      Matrix.neg_apply, Matrix.add_apply, Matrix.smul_apply, Complex.real_smul, K]
    push_cast
    ring
  rwa [hderiv_eq] at hprod

/-- **Honest Finite-Step Obstruction for Cayley vs. `exp(-i t H)`**:
Even in 1D (`H = 1`, Hermitian), at finite step `t = 2 π`, the Cayley value
`(1 - i π) / (1 + i π)` is strictly NOT equal to `exp(-2 π i) = 1`. -/
theorem cayley_ne_exp_at_finite_dt :
    ((1 - (Real.pi : ℂ) * Complex.I) / (1 + (Real.pi : ℂ) * Complex.I)) ≠
      Complex.exp (-(2 * Real.pi * Complex.I)) := by
  have hexp : Complex.exp (-(2 * Real.pi * Complex.I)) = 1 := by
    have h1 : -(2 * (Real.pi : ℂ) * Complex.I) = ((-2 * Real.pi : ℝ) : ℂ) * Complex.I := by
      push_cast; ring
    rw [h1, Complex.exp_mul_I]
    simp
  rw [hexp]
  intro hEq
  have hden : (1 + (Real.pi : ℂ) * Complex.I) ≠ 0 := by
    intro h0
    have hre := congr_arg Complex.re h0
    simp at hre
  rw [div_eq_iff hden, one_mul] at hEq
  have him := congr_arg Complex.im hEq
  simp at him
  linarith [Real.pi_pos]

/-! ### Part 4: Exact Calculus Verification of Heaviside Spiking vs. FastSigmoid STE -/

/-- Exact Heaviside step activation `Θ(u) = 1` for `u ≥ 0`, `0` for `u < 0`. -/
noncomputable def heaviside (u : ℝ) : ℝ :=
  if 0 ≤ u then 1 else 0

/-- **Exact Calculus Obstruction 1**: The original Heaviside step function `Θ(u)`
is strictly NOT continuous and NOT differentiable at the firing threshold `u = 0`. -/
theorem heaviside_not_differentiable_at_zero : ¬ DifferentiableAt ℝ heaviside 0 := by
  intro hdiff
  have hcont : ContinuousAt heaviside 0 := hdiff.continuousAt
  have hlim := hcont.tendsto
  have hzero : heaviside 0 = 1 := by simp [heaviside]
  rw [hzero] at hlim
  have hmem : Set.Ioi (1 / 2 : ℝ) ∈ 𝓝 (1 : ℝ) := isOpen_Ioi.mem_nhds (by norm_num)
  have hpre : heaviside ⁻¹' Set.Ioi (1 / 2 : ℝ) ∈ 𝓝 (0 : ℝ) := hlim hmem
  rcases Metric.mem_nhds_iff.mp hpre with ⟨ε, hε, hball⟩
  have hneg_mem : (-ε / 2) ∈ Metric.ball (0 : ℝ) ε := by
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_neg (by linarith)]
    linarith
  have hval : (1 / 2 : ℝ) < heaviside (-ε / 2) := hball hneg_mem
  have h0 : heaviside (-ε / 2) = 0 := by
    simp only [heaviside, ite_eq_right_iff]
    intro h; linarith
  linarith

/-- **Exact Calculus Obstruction 2**: At every non-zero point `u ≠ 0`, the exact
classical derivative of `Θ(u)` is identically `0` (zero gradient signal everywhere). -/
theorem heaviside_hasDerivAt_zero_of_ne {u : ℝ} (hu : u ≠ 0) :
    HasDerivAt heaviside 0 u := by
  rcases lt_or_gt_of_ne hu with hlt | hgt
  · have hev : heaviside =ᶠ[𝓝 u] fun _ => (0 : ℝ) := by
      filter_upwards [isOpen_Iio.mem_nhds hlt] with x hx
      simp [heaviside, not_le.mpr hx]
    exact (hasDerivAt_const u (0 : ℝ)).congr_of_eventuallyEq hev
  · have hev : heaviside =ᶠ[𝓝 u] fun _ => (1 : ℝ) := by
      filter_upwards [isOpen_Ioi.mem_nhds hgt] with x hx
      simp [heaviside, le_of_lt hx]
    exact (hasDerivAt_const u (1 : ℝ)).congr_of_eventuallyEq hev

/-- Smooth primitive of the FastSigmoid surrogate: `σ_β(u) = u / (1 + β |u|)`. -/
noncomputable def fastSigmoidPrimitive (β u : ℝ) : ℝ :=
  u / (1 + β * |u|)

/-- **Exact Calculus Derivative of FastSigmoid Primitive**:
For every `β > 0` and EVERY `u : ℝ` (including `u = 0`!), `σ_β(u) = u / (1 + β |u|)`
is genuinely differentiable in classical calculus with exact derivative
`σ_β'(u) = 1 / (1 + β |u|)²`. -/
theorem fast_sigmoid_primitive_hasDerivAt {β : ℝ} (hβ : 0 < β) (u : ℝ) :
    HasDerivAt (fastSigmoidPrimitive β) (1 / (1 + β * |u|) ^ 2) u := by
  rcases lt_trichotomy u 0 with hlt | rfl | hgt
  · have hpos : 1 - β * u ≠ 0 := by nlinarith
    have hev : fastSigmoidPrimitive β =ᶠ[𝓝 u] fun x => x / (1 - β * x) := by
      filter_upwards [isOpen_Iio.mem_nhds hlt] with x hx
      simp [fastSigmoidPrimitive, abs_of_neg hx, sub_eq_add_neg]
    have hnum : HasDerivAt (fun x : ℝ => x) 1 u := hasDerivAt_id u
    have hden : HasDerivAt (fun x : ℝ => 1 - β * x) (-β) u := by
      have h1 := (hasDerivAt_const u (1 : ℝ)).sub ((hasDerivAt_id u).const_mul β)
      have hval : (0 : ℝ) - β * 1 = -β := by ring
      rwa [hval] at h1
    have hdiv := hnum.div hden hpos
    have hres : (1 * (1 - β * u) - u * -β) / (1 - β * u) ^ 2 = 1 / (1 + β * |u|) ^ 2 := by
      rw [abs_of_neg hlt]; ring
    rw [hres] at hdiv
    exact hdiv.congr_of_eventuallyEq hev
  · rw [hasDerivAt_iff_tendsto_slope_zero]
    have heq : (fun t : ℝ =>
        t⁻¹ • (fastSigmoidPrimitive β (0 + t) - fastSigmoidPrimitive β 0)) =ᶠ[𝓝[≠] 0]
        (fun t : ℝ => 1 / (1 + β * |t|)) := by
      filter_upwards [self_mem_nhdsWithin] with t ht
      have ht0 : t ≠ 0 := ht
      simp only [zero_add, fastSigmoidPrimitive, abs_zero, mul_zero, add_zero, zero_div, sub_zero,
        smul_eq_mul]
      field_simp [ht0]
    have hlim : Tendsto (fun t : ℝ => 1 / (1 + β * |t|)) (𝓝[≠] 0) (𝓝 (1 / (1 + β * |0|) ^ 2)) := by
      have hcont : ContinuousAt (fun t : ℝ => 1 / (1 + β * |t|)) 0 :=
        continuousAt_const.div
          (continuousAt_const.add (continuousAt_const.mul continuous_abs.continuousAt))
          (by norm_num)
      have hval : (1 : ℝ) / (1 + β * |0|) = 1 / (1 + β * |0|) ^ 2 := by norm_num
      rw [← hval]
      exact hcont.tendsto.mono_left nhdsWithin_le_nhds
    exact hlim.congr' heq.symm
  · have hpos : 1 + β * u ≠ 0 := by nlinarith
    have hev : fastSigmoidPrimitive β =ᶠ[𝓝 u] fun x => x / (1 + β * x) := by
      filter_upwards [isOpen_Ioi.mem_nhds hgt] with x hx
      simp [fastSigmoidPrimitive, abs_of_pos hx]
    have hnum : HasDerivAt (fun x : ℝ => x) 1 u := hasDerivAt_id u
    have hden : HasDerivAt (fun x : ℝ => 1 + β * x) β u := by
      have h1 := (hasDerivAt_const u (1 : ℝ)).add ((hasDerivAt_id u).const_mul β)
      have hval : (0 : ℝ) + β * 1 = β := by ring
      rwa [hval] at h1
    have hdiv := hnum.div hden hpos
    have hres : (1 * (1 + β * u) - u * β) / (1 + β * u) ^ 2 = 1 / (1 + β * |u|) ^ 2 := by
      rw [abs_of_pos hgt]; ring
    rw [hres] at hdiv
    exact hdiv.congr_of_eventuallyEq hev

/-- Smooth FastSigmoid approximation to the Heaviside step:
`F_β(u) = (1 + β u / (1 + β |u|)) / 2`. -/
noncomputable def fastSigmoidStep (β u : ℝ) : ℝ :=
  (1 + β * fastSigmoidPrimitive β u) / 2

/-- **Exact Sharp-Limit Convergence (`u > 0`)**:
As `β → +∞`, `F_β(u) → 1 = Θ(u)` for every `u > 0`. -/
theorem fast_sigmoid_step_tendsto_heaviside_pos {u : ℝ} (hu : 0 < u) :
    Tendsto (fun β : ℝ => fastSigmoidStep β u) atTop (𝓝 (heaviside u)) := by
  have hH : heaviside u = 1 := by simp [heaviside, le_of_lt hu]
  rw [hH]
  have hev : (fun β : ℝ => fastSigmoidStep β u) =ᶠ[atTop]
      (fun β : ℝ => 1 - (1 / 2) * (1 + β * u)⁻¹) := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with β hβ
    have hden : 1 + β * u ≠ 0 := by nlinarith
    simp only [fastSigmoidStep, fastSigmoidPrimitive, abs_of_pos hu]
    field_simp [hden]
    ring
  have hinv : Tendsto (fun β : ℝ => (1 + β * u)⁻¹) atTop (𝓝 0) := by
    have hlin : Tendsto (fun β : ℝ => 1 + β * u) atTop atTop :=
      tendsto_atTop_add_const_left atTop 1 (Tendsto.atTop_mul_const hu tendsto_id)
    exact tendsto_inv_atTop_zero.comp hlin
  have hlim : Tendsto (fun β : ℝ => 1 - (1 / 2 : ℝ) * (1 + β * u)⁻¹) atTop (𝓝 1) := by
    simpa using (tendsto_const_nhds.sub (hinv.const_mul (1 / 2 : ℝ)))
  exact hlim.congr' hev.symm

/-- **Exact Sharp-Limit Convergence (`u < 0`)**:
As `β → +∞`, `F_β(u) → 0 = Θ(u)` for every `u < 0`. -/
theorem fast_sigmoid_step_tendsto_heaviside_neg {u : ℝ} (hu : u < 0) :
    Tendsto (fun β : ℝ => fastSigmoidStep β u) atTop (𝓝 (heaviside u)) := by
  have hH : heaviside u = 0 := by simp [heaviside, not_le.mpr hu]
  rw [hH]
  have hev : (fun β : ℝ => fastSigmoidStep β u) =ᶠ[atTop]
      (fun β : ℝ => (1 / 2 : ℝ) * (1 - β * u)⁻¹) := by
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with β hβ
    have hden : 1 - β * u ≠ 0 := by nlinarith
    simp only [fastSigmoidStep, fastSigmoidPrimitive, abs_of_neg hu]
    have halg : (1 + β * (u / (1 + β * -u))) / 2 = (1 / 2 : ℝ) * (1 - β * u)⁻¹ := by
      have hden' : 1 + β * -u = 1 - β * u := by ring
      rw [hden']
      field_simp [hden]
      ring
    exact halg
  have hinv : Tendsto (fun β : ℝ => (1 - β * u)⁻¹) atTop (𝓝 0) := by
    have hpos : 0 < -u := by linarith
    have hlin : Tendsto (fun β : ℝ => 1 + β * (-u)) atTop atTop :=
      tendsto_atTop_add_const_left atTop 1 (Tendsto.atTop_mul_const hpos tendsto_id)
    have hlin' : Tendsto (fun β : ℝ => 1 - β * u) atTop atTop := by
      simpa [sub_eq_add_neg, mul_neg] using hlin
    exact tendsto_inv_atTop_zero.comp hlin'
  have hlim : Tendsto (fun β : ℝ => (1 / 2 : ℝ) * (1 - β * u)⁻¹) atTop (𝓝 0) := by
    simpa using (hinv.const_mul (1 / 2 : ℝ))
  exact hlim.congr' hev.symm

end PhysicalAxiomsCalculus
